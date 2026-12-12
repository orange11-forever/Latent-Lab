"""外部推理后端注册、实验冻结和串行测量。"""

from __future__ import annotations

import asyncio
import copy
import math
import os
import threading
import time
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import httpx

from .inference_adapter import WORKER_LOCK, InferenceAdapter, InferenceError
from .jobs import RunOwnedElsewhere, claim, finish_run
from .ollama import DEFAULT_URL as OLLAMA_URL, OllamaClient
from .openai_compatible import OpenAICompatibleClient
from .store import STALL_SECONDS, TERMINAL, RunWriter, read_event_file, read_json, summarize_inference


class EndpointChanged(ValueError):
    """请求期待的服务地址与创建实验时看到的地址不同。"""


def _claim_owner(folder: Path) -> BinaryIO:
    return claim(folder / WORKER_LOCK)


def _legacy_idle(folder: Path) -> float:
    last = (folder / "status.json").stat().st_mtime
    for name in ("heartbeat", "events.jsonl"):
        try:
            last = max(last, (folder / name).stat().st_mtime)
        except FileNotFoundError:
            pass
    try:
        heartbeat = float((folder / "heartbeat").read_text(encoding="utf-8"))
        if math.isfinite(heartbeat):
            last = max(last, heartbeat)
    except (FileNotFoundError, ValueError):
        pass
    return time.time() - last


def _finish_interrupted(folder: Path, owner: BinaryIO) -> bool:
    if (read_json(folder / "status.json", {}) or {}).get("status") not in {"queued", "running", "stalled"}:
        return False
    spec = read_json(folder / "spec.json") or {}
    owner.seek(0)
    # 建档后尚未启动的新版运行同样参与锁协议。旧规格由新版执行时会在锁文件中写入标记。
    verified = (spec.get("capture") or {}).get("worker_lock") == WORKER_LOCK or owner.read(1) == b"1"
    if not verified and _legacy_idle(folder) <= STALL_SECONDS:
        raise RunOwnedElsewhere(f"旧版记录仍有近期活动，无法核实执行者是否退出。请从原实例终止，"
                                f"或在连续 {STALL_SECONDS} 秒没有活动后结束本地记录。")
    journal = folder / "events.jsonl"
    with journal.open("a+b") as out:
        if out.tell():
            out.seek(-1, os.SEEK_END)
            if out.read(1) != b"\n":
                out.write(b"\n")  # 给崩溃时的残行定界，保留既有字节。
    events, _ = read_event_file(journal)
    last = events[-1] if events else {}
    message = "运行没有活动工作者，已按请求结束记录。" if verified else "已结束长时间无活动的旧版记录，原执行进程状态无法核实。"
    with closing(RunWriter(folder)) as writer:
        if last.get("type") == "error":
            # 上次停止时可能已经落盘错误事件，只差状态文件写入。
            state = "cancelled" if last.get("status") == "cancelled" or last.get("message") == "用户取消" else "failed"
            writer.status(state, error=last.get("message", message), interrupted=bool(last.get("interrupted")))
            return True
        trials = summarize_inference(spec.get("source", ""), events)["trials"]
        if trials and trials[-1]["status"] == "running":
            scope = {"trial": trials[-1]["trial"]}
        else:
            scope = {"phase": "recovery"}
        writer.event({"type": "error", "status": "cancelled", "interrupted": True,
                      **scope, "t": last.get("t", 0), "message": message})
        writer.status("cancelled", error=message, interrupted=True)
    return True


class InferenceRegistry:
    def __init__(self, *, ollama_url: str | None = None, openai_url: str | None = None,
                 transport: Any = None, adapters: Iterable[InferenceAdapter] | None = None):
        if adapters is None:
            native_url = ollama_url if ollama_url is not None else os.environ.get("OLLAMA_HOST_URL") or OLLAMA_URL
            adapters = [OllamaClient(native_url, transport), OpenAICompatibleClient(openai_url, transport)]
        self._adapters = {adapter.source: adapter for adapter in adapters}
        self._lock = threading.Lock()

    def get(self, backend: str) -> InferenceAdapter:
        with self._lock:
            return self._adapters[backend]

    def statuses(self) -> dict[str, dict]:
        with self._lock:
            adapters = dict(self._adapters)
        return {name: adapter.status() for name, adapter in adapters.items()}

    def set_url(self, backend: str, url: str) -> dict:
        with self._lock:
            adapter = self._adapters[backend].at_url(url)
            self._adapters[backend] = adapter
        return adapter.status()

    def for_request(self, backend: str, req: dict) -> InferenceAdapter:
        adapter = copy.copy(self.get(backend))
        if req.get("base_url") is not None and adapter.normalize_url(req["base_url"]) != adapter.base_url:
            raise EndpointChanged("推理服务地址已变更，请确认当前地址后重新创建实验")
        return adapter

    def build_spec(self, backend: str, req: dict) -> dict:
        return self.for_request(backend, req).build_spec(req)


@dataclass
class _ActiveRun:
    owner: BinaryIO
    worker: threading.Thread | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    loop: asyncio.AbstractEventLoop | None = None
    task: asyncio.Task | None = None

    def check_cancelled(self) -> None:
        if self.stop.is_set():
            raise asyncio.CancelledError


class InferenceRunner:
    def __init__(self, registry: InferenceRegistry):
        self.registry = registry
        self._jobs: dict[str, _ActiveRun] = {}
        self._lock = threading.Lock()
        self._closed = False

    def start(self, run_dir: Path, spec: dict) -> None:
        adapter = self.registry.get(spec["source"])
        environment = spec["environment"]
        frozen_url = environment.get("base_url") or environment.get("ollama_url") or adapter.base_url
        adapter = adapter.at_url(frozen_url)
        with self._lock:
            if self._closed or spec["id"] in self._jobs:
                raise ValueError("执行器已关闭或该运行正在执行")
            owner = _claim_owner(Path(run_dir))
            try:
                if (read_json(Path(run_dir) / "status.json", {}) or {}).get("status") in TERMINAL:
                    owner.close()
                    return
                if owner.read(1) != b"1":
                    owner.write(b"1")
                job = _ActiveRun(owner)
                job.worker = threading.Thread(target=self._run, args=(Path(run_dir), spec, adapter, job),
                                              name=f"latentlab-inference-{spec['id']}", daemon=True)
                self._jobs[spec["id"]] = job
                job.worker.start()
            except Exception as exc:
                self._jobs.pop(spec["id"], None)
                with owner:
                    finish_run(run_dir, "failed", f"推理线程启动失败（{type(exc).__name__}）", phase="startup")
            except BaseException:
                owner.close()
                raise

    def wait(self, rid: str) -> None:
        with self._lock:
            job = self._jobs.get(rid)
        if job and job.worker:
            job.worker.join()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            jobs = list(self._jobs)
        for rid in jobs:
            self.cancel(rid)
        for rid in jobs:
            self.wait(rid)

    def cancel(self, rid: str, run_dir: Path | None = None) -> bool:
        with self._lock:
            job = self._jobs.get(rid)
            if job is not None:
                if not job.stop.is_set():
                    job.stop.set()
                    if job.loop is not None and job.task is not None:
                        job.loop.call_soon_threadsafe(job.task.cancel)
                return True
        if run_dir is None:
            return False
        folder = Path(run_dir)
        if (read_json(folder / "status.json", {}) or {}).get("status") in TERMINAL:
            return False
        with _claim_owner(folder) as owner:
            return _finish_interrupted(folder, owner)

    def _run(self, run_dir: Path, spec: dict, adapter: InferenceAdapter, job: _ActiveRun) -> None:
        try:
            asyncio.run(self._measure(run_dir, spec, adapter, job))
        except Exception as exc:
            finish_run(run_dir, "failed", f"推理线程异常退出（{type(exc).__name__}）", phase="worker")
        finally:
            with self._lock:
                job.owner.close()
                if self._jobs.get(spec["id"]) is job:
                    del self._jobs[spec["id"]]

    async def _measure(self, run_dir: Path, spec: dict, adapter: InferenceAdapter, job: _ActiveRun) -> None:
        writer = RunWriter(run_dir)
        trial = None
        phase = "between_trials"
        started = time.perf_counter()
        status, message = "done", None
        with self._lock:
            job.loop = asyncio.get_running_loop()
            job.task = asyncio.current_task()
        try:
            writer.status("running", phase="connecting")
            job.check_cancelled()
            timeout = httpx.Timeout(10.0, read=600.0)
            async with httpx.AsyncClient(**adapter.http_settings(), timeout=timeout) as client:
                if spec["config"].get("warmup", False):
                    phase = "warmup"
                    writer.status("running", phase=phase, read_timeout_s=timeout.read)
                    writer.event({"type": "warmup", "stage": "start", "t": 0})
                    started = time.perf_counter()
                    await adapter.warmup(client, spec)
                    job.check_cancelled()
                    writer.event({"type": "warmup", "stage": "done", "t": time.perf_counter() - started})
                    phase = "between_trials"
                for index in range(1, spec["config"].get("repetitions", 1) + 1):
                    job.check_cancelled()
                    trial = index
                    writer.status("running", phase="generating", read_timeout_s=timeout.read)
                    writer.event({"type": "start", "trial": trial, "t": 0.0, "wall": time.time()})
                    started = time.perf_counter()
                    async for received_at, event in adapter.generate(client, spec):
                        job.check_cancelled()
                        writer.event({**event, "trial": trial, "t": received_at - started})
                        if event["type"] == "final":
                            trial = None
                    if trial is not None:
                        raise InferenceError("推理数据流缺少结束事件")
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            status, message = "cancelled", "用户取消"
        except Exception as exc:
            # 上游可能在错误正文或异常里回显请求头和提示词。
            status = "failed"
            message = str(exc) if isinstance(exc, InferenceError) else f"推理请求失败（{type(exc).__name__}）"
        finally:
            with self._lock:
                if job.stop.is_set():
                    status, message = "cancelled", "用户取消"
                job.task = None
                job.loop = None
                try:
                    if message:
                        scope = {"trial": trial} if trial is not None else {"phase": phase}
                        writer.event({"type": "error", **scope, "status": status,
                                      "t": time.perf_counter() - started, "message": message})
                finally:
                    writer.close()
                writer.status(status, **({"error": message} if status == "failed" else {}))
