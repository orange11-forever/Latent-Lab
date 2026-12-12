"""One on-demand FIFO per workspace, shared by manual jobs and whole sweeps."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import BinaryIO

from .inference import InferenceRunner
from .inference_adapter import WORKER_LOCK
from .jobs import PROCESS_LOCK, SCHEDULER_VERSION, ProcessManager, RunOwnedElsewhere, claim, finish_run
from .store import TERMINAL, Store, read_json


class WorkspaceScheduler:
    def __init__(self, store: Store, train: ProcessManager, probe: ProcessManager,
                 inference: InferenceRunner, recover_sweeps: Callable[[], None]):
        self.store = store
        self._lock = store.workspace_lock
        self._train, self._probe, self._inference = train, probe, inference
        self._recover_sweeps = recover_sweeps
        self._queue: deque[tuple[Callable[[], None], Callable[[str], None]]] = deque()
        self._worker: threading.Thread | None = None
        self._owner: BinaryIO | None = None
        self._active: str | None = None
        self._closed = False
        self._pending_recovery = True
        self.recover_if_idle()

    def recover_if_idle(self) -> None:
        """A child can outlive a dead owner. Recheck on the next poll without a permanent observer thread."""
        if not self._pending_recovery:
            return
        try:
            with self.admit():
                pass
        except RunOwnedElsewhere:
            # An observer may still read the workspace. It must never recover a live queue.
            pass

    def _recover(self) -> None:
        for folder in self.store.runs_dir.glob("run-*"):
            if (read_json(folder / "status.json") or {}).get("status") not in {"queued", "running", "stalled"}:
                continue
            spec = read_json(folder / "spec.json") or {}
            if (spec.get("capture") or {}).get("scheduler") != SCHEDULER_VERSION:
                continue
            if spec.get("source") == "pytorch":
                # Parent may have died while a child was still computing. A child starting
                # after recovery rechecks terminal state under this same lock.
                with claim(folder / PROCESS_LOCK):
                    finish_run(folder, "cancelled", "上次服务已退出，未完成的任务已中止。",
                               phase="recovery", interrupted=True)
            else:
                # Preserve completed trials and mark only an interrupted trial as cancelled.
                self._inference.cancel(folder.name, folder)
        self._recover_sweeps()

    @contextmanager
    def admit(self) -> Iterator[None]:
        """Serialize admission and hold an OS lease until the last job has exited."""
        with self._lock:
            if self._closed:
                raise RunOwnedElsewhere("工作台正在关闭，无法启动新任务。")
            if self._owner is None:
                owner = claim(self.store.root / ".scheduler.lock")
                try:
                    # The byte survives an unclean exit. Avoid rescanning history on
                    # every submission, even across multiple open service instances.
                    if self._pending_recovery or owner.read(1):
                        self._recover()
                        self._pending_recovery = False
                    owner.write(b"1")
                except BaseException:
                    owner.close()
                    raise
                self._owner = owner
            try:
                yield
            finally:
                if self._worker is None:
                    self._release()

    def _release(self) -> None:
        owner, self._owner = self._owner, None
        if owner is not None:
            with owner:
                owner.truncate(0)

    def enqueue(self, task: Callable[[], None], failed: Callable[[str], None]) -> None:
        """Caller holds admit() from before assigning the task ID."""
        self._queue.append((task, failed))
        if self._worker is None:
            try:
                self._worker = threading.Thread(target=self._dispatch, daemon=True, name="latentlab-scheduler")
                self._worker.start()
            except Exception as exc:
                self._worker = None
                self._queue.pop()
                failed(f"调度线程启动失败（{type(exc).__name__}）")

    def _dispatch(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._worker = None
                    self._release()
                    return
                task, failed = self._queue.popleft()
            try:
                task()
            except Exception as exc:
                try:
                    failed(f"调度任务失败（{type(exc).__name__}）")
                except Exception:
                    logging.exception("无法保存任务的失败状态")

    def create_run(self, body: dict, meta: dict, custom_text: str | None) -> dict:
        capture = {**(body.get("capture") or {}), "scheduler": SCHEDULER_VERSION}
        spec = self.store.create_run({**body, "capture": capture}, meta)
        if custom_text is not None:
            folder = self.store.run_dir(spec["id"])
            try:
                (folder / "corpus.txt").write_bytes(custom_text.encode("utf-8"))
            except OSError as exc:
                finish_run(folder, "failed", f"写入冻结语料失败（{type(exc).__name__}）", phase="startup")
        return spec

    def submit(self, body: dict, meta: dict, custom_text: str | None = None) -> dict:
        with self.admit():
            spec = self.create_run(body, meta, custom_text)
            folder = self.store.run_dir(spec["id"])
            self.enqueue(lambda: self.execute(spec), lambda message: finish_run(folder, "failed", message, phase="startup"))
            return spec

    def _manager(self, spec: dict) -> ProcessManager | InferenceRunner:
        if spec["source"] != "pytorch":
            return self._inference
        return self._probe if spec.get("kind") == "inference" else self._train

    def execute(self, spec: dict, stop: threading.Event | None = None) -> None:
        """Do not admit a successor until the OS process or HTTP worker has exited."""
        rid = spec["id"]
        manager = self._manager(spec)
        folder = self.store.run_dir(rid)
        with self._lock:
            if self.store.status(rid)["status"] in TERMINAL:
                return
            if self._closed or (stop is not None and stop.is_set()):
                finish_run(folder, "cancelled", "执行前已取消", phase="queue")
                return
            try:
                manager.start(folder, spec)
            except Exception as exc:
                finish_run(folder, "failed", f"任务启动失败（{type(exc).__name__}）", phase="startup")
                return
            self._active = rid
        try:
            manager.wait(rid)
            finish_run(folder, "failed", "工作进程未写入终态就已退出", phase="worker")
        finally:
            with self._lock:
                self._active = None

    def cancel_run(self, rid: str) -> None:
        with self._lock:
            run = self.store.get_run(rid, with_summary=False)
            if run["status"]["status"] in TERMINAL:
                return
            folder = self.store.run_dir(rid)
            manager = self._manager(run["spec"])
            if self._active != rid:
                with self.admit():
                    if (run["spec"].get("capture") or {}).get("scheduler") == SCHEDULER_VERSION:
                        lock = PROCESS_LOCK if run["spec"]["source"] == "pytorch" else WORKER_LOCK
                        with claim(folder / lock):
                            finish_run(folder, "cancelled", "排队期间已取消", phase="queue")
                    else:
                        manager.cancel(rid, folder)
                return
        manager.cancel(rid, folder)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            worker, active = self._worker, self._active
            if active:
                folder = self.store.run_dir(active)
                manager = self._manager(read_json(folder / "spec.json"))
        if active:
            manager.cancel(active, folder)
        if worker is not None:
            worker.join()
        for manager in (self._inference, self._train, self._probe):
            manager.close()
