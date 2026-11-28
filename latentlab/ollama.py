"""链路 A：Ollama。

只记录 Ollama 自己报告的数据和工作台测得的数据，两者分开标注。
Ollama 不提供模型内部数据，这里也不会生成或补齐这类数据。
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .store import RunWriter

DEFAULT_URL = "http://127.0.0.1:11434"


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_URL):
        self.base_url = base_url.rstrip("/")

    def _get(self, path: str, timeout: float = 3.0) -> Any:
        r = httpx.get(self.base_url + path, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body: dict, timeout: float = 10.0) -> Any:
        r = httpx.post(self.base_url + path, json=body, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def status(self) -> dict:
        try:
            version = self._get("/api/version").get("version")
        except Exception as e:  # noqa: BLE001
            return {"connected": False, "url": self.base_url, "error": f"无法连接 Ollama：{type(e).__name__}"}
        out: dict[str, Any] = {"connected": True, "url": self.base_url, "version": version}
        try:
            out["models"] = [
                {"name": m["name"], "digest": m.get("digest"), "size": m.get("size"),
                 "details": m.get("details", {}), "remote": bool(m.get("remote_host"))}
                for m in self._get("/api/tags").get("models", [])
            ]
        except Exception:  # noqa: BLE001
            out["models"] = []
        try:
            out["loaded"] = [m["name"] for m in self._get("/api/ps").get("models", [])]
        except Exception:  # noqa: BLE001
            out["loaded"] = []
        return out

    def model_info(self, name: str) -> dict:
        """记录模型的精确身份：digest、参数量、量化方式。同名不等于同一个模型。"""
        info: dict[str, Any] = {"name": name}
        try:
            for m in self._get("/api/tags").get("models", []):
                if m["name"] == name:
                    info["digest"] = m.get("digest")
                    info["size_bytes"] = m.get("size")
                    info["modified_at"] = m.get("modified_at")
        except Exception:  # noqa: BLE001
            pass
        try:
            show = self._post("/api/show", {"model": name})
            d = show.get("details", {})
            info.update({
                "family": d.get("family"),
                "parameter_size": d.get("parameter_size"),
                "quantization": d.get("quantization_level"),
                "format": d.get("format"),
                "capabilities": show.get("capabilities"),
            })
        except Exception:  # noqa: BLE001
            pass
        return info


def build_spec(client: OllamaClient, req: dict) -> dict:
    """在运行开始前冻结全部条件。"""
    st = client.status()
    if not st.get("connected"):
        raise RuntimeError(st.get("error", "Ollama 未连接"))
    model = req["model"]
    options = {k: v for k, v in (req.get("options") or {}).items() if v is not None}
    return {
        "source": "ollama",
        "kind": "inference",
        "model": client.model_info(model),
        "input": {"prompt": req["prompt"], "system": req.get("system") or None,
                  "prompt_chars": len(req["prompt"])},
        "config": {"options": options, "think": req.get("think"), "keep_alive": req.get("keep_alive")},
        "capture": {
            "method": "POST /api/generate（stream=true）",
            "server_reported": ["load_duration", "prompt_eval_count", "prompt_eval_duration",
                                "eval_count", "eval_duration", "total_duration"],
            "client_measured": ["首个分块到达时间", "每个流式分块的到达时间"],
            "not_available": {"attention": "Ollama 接口不提供", "activations": "Ollama 接口不提供"},
        },
        "environment": {
            "runtime": "Ollama",
            "ollama_version": st.get("version"),
            "ollama_url": client.base_url,
            "model_loaded_before_run": model in st.get("loaded", []),
        },
    }


class OllamaRunner:
    """在后台线程里执行一次生成，把数据写进运行目录。"""

    def __init__(self, client: OllamaClient):
        self.client = client
        self._cancel: dict[str, threading.Event] = {}

    def start(self, run_dir: Path, spec: dict) -> None:
        ev = threading.Event()
        self._cancel[spec["id"]] = ev
        threading.Thread(target=self._run, args=(Path(run_dir), spec, ev), daemon=True).start()

    def cancel(self, rid: str) -> bool:
        ev = self._cancel.get(rid)
        if ev:
            ev.set()
            return True
        return False

    def _run(self, run_dir: Path, spec: dict, cancel: threading.Event) -> None:
        w = RunWriter(run_dir)
        w.status("running")
        body: dict[str, Any] = {
            "model": spec["model"]["name"],
            "prompt": spec["input"]["prompt"],
            "stream": True,
            "options": spec["config"]["options"],
        }
        if spec["input"].get("system"):
            body["system"] = spec["input"]["system"]
        if spec["config"].get("think") is not None:
            body["think"] = spec["config"]["think"]
        if spec["config"].get("keep_alive"):
            body["keep_alive"] = spec["config"]["keep_alive"]
        t0 = time.perf_counter()
        w.event({"type": "start", "t": 0.0, "wall": time.time()})
        try:
            with httpx.stream("POST", self.client.base_url + "/api/generate", json=body,
                              timeout=httpx.Timeout(10.0, read=600.0)) as r:
                if r.status_code != 200:
                    r.read()
                    raise RuntimeError(f"Ollama 返回 {r.status_code}：{r.text[:300]}")
                for line in r.iter_lines():
                    if cancel.is_set():
                        w.event({"type": "error", "t": time.perf_counter() - t0, "message": "用户取消"})
                        w.status("cancelled")
                        return
                    if not line:
                        continue
                    t = time.perf_counter() - t0
                    msg = json.loads(line)
                    if msg.get("error"):
                        raise RuntimeError(msg["error"])
                    if msg.get("thinking"):
                        w.event({"type": "chunk", "t": t, "channel": "thinking", "text": msg["thinking"]})
                    if msg.get("response"):
                        w.event({"type": "chunk", "t": t, "channel": "response", "text": msg["response"]})
                    if msg.get("done"):
                        stats = {k: v for k, v in msg.items()
                                 if k not in ("response", "thinking", "context", "model", "created_at", "done")}
                        w.event({"type": "final", "t": t, "stats": stats})
            w.status("done")
        except Exception as e:  # noqa: BLE001
            w.event({"type": "error", "t": time.perf_counter() - t0, "message": str(e) or type(e).__name__})
            w.status("failed", error=str(e) or type(e).__name__)
        finally:
            w.close()
            self._cancel.pop(spec["id"], None)
