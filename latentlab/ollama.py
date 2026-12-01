"""Ollama 原生模型发现、空提示词预加载和 NDJSON 推理协议。"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from .inference_adapter import InferenceAdapter, InferenceError, check_response, json_object, response_object

DEFAULT_URL = "http://127.0.0.1:11434"


class OllamaClient(InferenceAdapter):
    source = "ollama"
    label = "Ollama"
    method = "POST /api/generate（stream=true，NDJSON）"
    metrics = ("load_duration", "prompt_eval_count", "prompt_eval_duration",
               "eval_count", "eval_duration", "total_duration")
    options = (
        "temperature", "num_predict", "num_ctx", "seed", "top_p", "top_k", "min_p",
        "repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty", "stop",
        "num_keep", "typical_p", "num_batch", "num_gpu", "main_gpu", "use_mmap", "num_thread",
        "draft_num_predict", "mirostat", "mirostat_tau", "mirostat_eta", "tfs_z", "use_mlock",
    )
    supports_warmup = supports_think = supports_keep_alive = True
    # 原生服务的硬件和采样参数随版本变化，旧实验的全部选项应原样传给该服务。
    supports_extra_options = True

    def __init__(self, base_url: str = DEFAULT_URL, transport: Any = None):
        super().__init__(base_url, transport)

    def discover(self, client: httpx.Client) -> dict:
        version = response_object(client.get(self.base_url + "/api/version")).get("version")
        result: dict = {"version": version, "models": []}
        try:
            tags = response_object(client.get(self.base_url + "/api/tags"))
            result["models"] = [
                {"name": m["name"], "digest": m.get("digest"), "size": m.get("size"),
                 "modified_at": m.get("modified_at"), "details": m.get("details", {}),
                 "remote": bool(m.get("remote_host"))}
                for m in tags["models"]
            ]
        except (httpx.HTTPError, InferenceError, KeyError, TypeError):
            pass
        try:
            ps = response_object(client.get(self.base_url + "/api/ps"))
            result["loaded"] = [m["name"] for m in ps["models"]]
        except (httpx.HTTPError, InferenceError, KeyError, TypeError):
            pass
        return result

    def model_info(self, name: str, status: dict | None = None) -> dict:
        info: dict[str, Any] = {"name": name}
        for model in (status if status is not None else self.status()).get("models", []):
            if name == model["name"]:
                info.update(digest=model.get("digest"), size_bytes=model.get("size"),
                            modified_at=model.get("modified_at"))
                break
        try:
            with httpx.Client(**self.http_settings(), timeout=10) as client:
                show = response_object(client.post(self.base_url + "/api/show", json={"model": name}))
            details = show.get("details") or {}
            info.update(family=details.get("family"), parameter_size=details.get("parameter_size"),
                        quantization=details.get("quantization_level"), format=details.get("format"),
                        capabilities=show.get("capabilities"))
        except (httpx.HTTPError, InferenceError, AttributeError):
            pass
        return info

    def environment(self, model: str, status: dict) -> dict:
        loaded = status.get("loaded")
        return {**super().environment(model, status), "ollama_version": status.get("version"),
                "ollama_url": self.base_url, "model_loaded_before_run": model in loaded if loaded is not None else None}

    async def warmup(self, client: httpx.AsyncClient, spec: dict) -> None:
        # 空提示词只加载模型。给预热单独的驻留时间，测量轮次仍使用冻结的 keep_alive。
        body = {"model": spec["model"]["name"], "prompt": "", "stream": False,
                "options": spec["config"]["options"], "keep_alive": "5m"}
        result = response_object(await client.post(self.base_url + "/api/generate", json=body))
        if result.get("done") is not True or result.get("done_reason") == "unload":
            raise InferenceError("Ollama 未确认预加载完成")

    async def generate(self, client: httpx.AsyncClient, spec: dict) -> AsyncIterator[tuple[float, dict]]:
        config = spec["config"]
        body = {"model": spec["model"]["name"], "prompt": spec["input"]["prompt"],
                "stream": True, "options": config["options"]}
        if spec["input"].get("system"):
            body["system"] = spec["input"]["system"]
        if config.get("think") is not None:
            body["think"] = config["think"]
        if config.get("keep_alive") not in (None, ""):
            body["keep_alive"] = config["keep_alive"]
        async with client.stream("POST", self.base_url + "/api/generate", json=body) as response:
            check_response(response)
            arrival_id = 0
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                arrival_id += 1
                received_at = time.perf_counter()
                msg = json_object(line)
                if not any(key in msg for key in ("done", "thinking", "response")):
                    raise InferenceError("Ollama 分块缺少生成字段")
                if "done" in msg and type(msg["done"]) is not bool:
                    raise InferenceError("Ollama 的 done 标记格式不正确")
                for key in ("thinking", "response"):
                    text = msg.get(key)
                    if text is not None and not isinstance(text, str):
                        raise InferenceError("Ollama 分块文本格式不正确")
                    if text:
                        yield received_at, {"type": "chunk", "arrival_id": arrival_id, "channel": key, "text": text}
                if msg.get("done") is True:
                    excluded = {"response", "thinking", "context", "model", "created_at", "done"}
                    stats = {k: value for k, value in msg.items() if k not in excluded}
                    for key in self.metrics:
                        value = stats.get(key)
                        if value is not None and (type(value) is not int or not 0 <= value < 2**63):
                            raise InferenceError("Ollama 返回了无效的原生统计值")
                    yield received_at, {"type": "final", "arrival_id": arrival_id, "stats": stats}
                    return
        raise InferenceError("Ollama 数据流在 done 结束标记前关闭")


def build_spec(client: OllamaClient, req: dict) -> dict:
    """供旧调用者使用的创建入口。"""
    return client.at_url(client.base_url).build_spec(req)


class OllamaRunner:
    """旧 Python 入口复用统一测量与取消逻辑。"""

    def __init__(self, client: OllamaClient):
        from .inference import InferenceRegistry, InferenceRunner

        self.client = client
        registry = InferenceRegistry(adapters=[client])
        self._runner = InferenceRunner(registry)

    def start(self, run_dir: Path, spec: dict) -> None:
        self._runner.start(run_dir, spec)

    def cancel(self, rid: str) -> bool:
        return self._runner.cancel(rid)
