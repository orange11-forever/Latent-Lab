"""Cross-process job ownership and the shared PyTorch child lifecycle."""

from __future__ import annotations

import errno
import os
import subprocess
import sys
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import BinaryIO

from .inference_adapter import WORKER_LOCK
from .store import TERMINAL, RunWriter, read_json

if os.name == "nt":
    import msvcrt
else:
    import fcntl


PROCESS_LOCK = "process.lock"
SCHEDULER_VERSION = 1


class RunOwnedElsewhere(RuntimeError):
    """Another process may still be writing to the workspace or to this run."""


def claim(path: Path) -> BinaryIO:
    """Non-blocking OS lease. Never replace or unlink this file while others may open it."""
    handle = path.open("a+b", buffering=0)
    try:
        handle.seek(0)
        if os.name == "nt":
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK} or getattr(exc, "winerror", None) in {32, 33}:
            raise RunOwnedElsewhere("另一个实例正在执行任务，请在发起任务的窗口操作，或等待任务结束。") from None
        raise
    return handle


def worker_alive(folder: Path) -> bool:
    """Worker liveness is independent of the timestamp of the last model event."""
    spec = read_json(folder / "spec.json") or {}
    if (spec.get("capture") or {}).get("scheduler") != SCHEDULER_VERSION:
        return False
    path = folder / (PROCESS_LOCK if spec.get("source") == "pytorch" else WORKER_LOCK)
    if path.exists():
        try:
            claim(path).close()
        except RunOwnedElsewhere:
            return True
    return False


def _after_child_exit(folder: Path) -> BinaryIO:
    # Windows virtual-environment launchers can exit before their Python child has
    # released the run directory. Never write a fallback status across that gap.
    while True:
        try:
            return claim(folder / PROCESS_LOCK)
        except RunOwnedElsewhere:
            time.sleep(.025)


def finish_run(folder: Path, status: str, message: str, *, phase: str, **extra) -> None:
    """Finalize only after ownership is known and the previous writer has stopped."""
    if (read_json(folder / "status.json") or {}).get("status") in TERMINAL:
        return
    # Preserve an incomplete UTF-8 line left by an abruptly terminated process.
    with (folder / "events.jsonl").open("a+b") as journal:
        if journal.tell():
            journal.seek(-1, os.SEEK_END)
            if journal.read(1) != b"\n":
                journal.write(b"\n")
    with closing(RunWriter(folder)) as writer:
        writer.event({"type": "error", "phase": phase, "status": status, "message": message, "t": 0, **extra})
        writer.status(status, phase=phase, **({"error": message} if status == "failed" else {}), **extra)


def exclusive_worker(fn):
    """The child retains its own lock even if its API process is killed."""
    @wraps(fn)
    def run(folder: Path) -> int:
        with claim(folder / PROCESS_LOCK):
            if (read_json(folder / "status.json") or {}).get("status") in TERMINAL:
                return 0
            if (folder / "cancel.flag").exists():
                finish_run(folder, "cancelled", "用户取消", phase="startup")
                return 0
            return fn(folder)
    return run


@dataclass
class _Child:
    process: subprocess.Popen
    folder: Path
    watcher: threading.Thread


class ProcessManager:
    """No idle threads. Each child has a single waiter until the OS confirms exit."""

    module: str
    label: str

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)
        self._procs: dict[str, _Child] = {}
        self._lock = threading.Lock()
        self._closed = False

    def start(self, run_dir: Path, spec: dict, custom_text: str | None = None) -> None:
        folder, rid = Path(run_dir), spec["id"]
        with self._lock:
            if self._closed or rid in self._procs:
                raise RuntimeError("执行器已关闭或任务已启动")
            with claim(folder / PROCESS_LOCK):
                state = (read_json(folder / "status.json") or {}).get("status")
                if state in TERMINAL:
                    return
                if state in {"running", "stalled"}:
                    raise RunOwnedElsewhere("工作进程已经启动，不能重复执行。")
                with closing(RunWriter(folder)) as writer:
                    writer.status("running", phase="starting")
            proc = None
            try:
                if custom_text is not None:
                    (folder / "corpus.txt").write_bytes(custom_text.encode("utf-8"))
                with (folder / "stdout.log").open("a", encoding="utf-8") as log:
                    proc = subprocess.Popen(
                        [sys.executable, "-m", self.module, str(folder.resolve())],
                        cwd=str(self.project_root), stdout=log, stderr=subprocess.STDOUT,
                    )
                watcher = threading.Thread(target=self._reap, args=(rid, proc, folder),
                                           name=f"latentlab-wait-{rid}", daemon=True)
                self._procs[rid] = _Child(proc, folder, watcher)
                watcher.start()
            except Exception as exc:
                self._procs.pop(rid, None)
                if proc is not None:
                    self._stop(proc)
                with _after_child_exit(folder):
                    finish_run(folder, "failed", f"{self.label}子进程启动失败（{type(exc).__name__}）", phase="startup")

    @staticmethod
    def _stop(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def _reap(self, rid: str, proc: subprocess.Popen, folder: Path) -> None:
        rc = proc.wait()
        try:
            with _after_child_exit(folder):
                if (folder / "cancel.flag").exists():
                    finish_run(folder, "cancelled", "用户取消", phase="cancel", exit_code=rc)
                else:
                    message = f"{self.label}子进程异常退出（退出码 {rc}），已保留中断前采集的数据"
                    finish_run(folder, "failed", message, phase="worker", exit_code=rc)
        finally:
            with self._lock:
                self._procs.pop(rid, None)

    def wait(self, rid: str) -> None:
        with self._lock:
            job = self._procs.get(rid)
        if job is not None:
            job.watcher.join()

    def cancel(self, rid: str, run_dir: Path) -> bool:
        folder = Path(run_dir)
        with self._lock:
            if (read_json(folder / "status.json") or {}).get("status") in TERMINAL:
                return False
            job = self._procs.get(rid)
            if not job:
                with claim(folder / PROCESS_LOCK):
                    finish_run(folder, "cancelled", "用户取消", phase="cancel")
                return True
            (job.folder / "cancel.flag").touch()
        try:
            job.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._stop(job.process)
        job.watcher.join()
        return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            jobs = list(self._procs.items())
        for rid, job in jobs:
            self.cancel(rid, job.folder)
            job.watcher.join()
