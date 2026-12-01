"""外部推理适配器共用的 HTTP 边界、能力和实验配置。"""

from __future__ import annotations

import copy
import json
import math
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlsplit

import httpx

WORKER_LOCK = "inference.lock"


class InferenceError(RuntimeError):
    """可安全保存的诊断，不包含服务端原始响应或鉴权信息。"""


def normalize_base_url(value: str) -> str:
    message = "请填写有效的 HTTP 或 HTTPS 服务地址，地址不能包含凭据、查询参数或片段"
    if not isinstance(value, str):
        raise ValueError(message)
    value = value.strip()
    if any(c.isspace() or ord(c) < 32 for c in value) or any(c in value for c in ("?", "#", "\\")):
        raise ValueError(message)
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname or "@" in parts.netloc:
            raise ValueError(message)
        # urllib 和 HTTPX 都必须接受该端口；将异常转换为不带原始 URL 的诊断。
        if parts.port == 0:
            raise ValueError(message)
        url = httpx.URL(value)
    except (ValueError, httpx.InvalidURL):
        raise ValueError(message) from None
    return str(url).rstrip("/")


def check_response(response: httpx.Response) -> None:
    if not response.is_success:
        raise InferenceError(f"推理服务返回 HTTP {response.status_code}")


def _finite_float(literal: str) -> float:
    number = float(literal)
    if not math.isfinite(number):
        raise ValueError("无法表示该 JSON 数字")
    return number


def json_object(payload: str | bytes) -> dict:
    try:
        obj = json.loads(payload, parse_constant=_finite_float, parse_float=_finite_float)
    except (ValueError, UnicodeError):
        raise InferenceError("推理服务返回了无效的 JSON") from None
    if not isinstance(obj, dict):
        raise InferenceError("推理服务返回的 JSON 格式不正确")
    if obj.get("error"):
        raise InferenceError("推理服务在响应中报告错误")
    return obj


def response_object(response: httpx.Response) -> dict:
    check_response(response)
    return json_object(response.content)


class InferenceAdapter(ABC):
    source: str
    label: str
    method: str
    metrics: tuple[str, ...]
    options: tuple[str, ...]
    supports_warmup = False
    supports_think = False
    supports_keep_alive = False
    supports_extra_options = False

    def __init__(self, base_url: str, transport: Any = None):
        try:
            self.base_url = base_url
        except ValueError:
            # 单个保存的地址失效时，保留适配器供界面修复，并立即丢弃原始值。
            self._base_url = ""
        self.transport = transport

    @property
    def base_url(self) -> str:
        return self._base_url

    @base_url.setter
    def base_url(self, value: str) -> None:
        self._base_url = self.normalize_url(value)

    def normalize_url(self, value: str) -> str:
        return normalize_base_url(value)

    def at_url(self, value: str) -> InferenceAdapter:
        adapter = copy.copy(self)
        adapter.base_url = value
        return adapter

    def headers(self) -> dict[str, str]:
        return {}

    def http_settings(self) -> dict:
        # 服务可位于本机或局域网。认证和实验输入只发往该地址。
        return {"transport": self.transport, "headers": self.headers(),
                "trust_env": False, "follow_redirects": False}

    def status(self) -> dict:
        result = {
            "url": self.base_url,
            "capabilities": {"warmup": self.supports_warmup, "think": self.supports_think,
                             "keep_alive": self.supports_keep_alive, "options": list(self.options),
                             "additional_options": self.supports_extra_options},
        }
        if not self.base_url:
            return {**result, "connected": False, "error": f"{self.label} 的服务地址无效，请重新设置"}
        try:
            with httpx.Client(**self.http_settings(), timeout=3) as client:
                return {**result, **self.discover(client), "connected": True}
        except Exception as exc:
            detail = str(exc) if isinstance(exc, InferenceError) else type(exc).__name__
            return {**result, "connected": False, "error": f"无法连接 {self.label}（{detail}）"}

    @abstractmethod
    def discover(self, client: httpx.Client) -> dict:
        """返回模型列表及当前端点可观测的身份和加载状态。"""

    def model_info(self, name: str, status: dict | None = None) -> dict:
        return {"name": name}

    def environment(self, model: str, status: dict) -> dict:
        return {"runtime": self.label, "base_url": self.base_url}

    def validate_options(self, options: dict) -> None:
        if not self.supports_extra_options and options.keys() - set(self.options):
            raise ValueError(f"{self.label} 支持的 options 为 {', '.join(self.options)}")
        try:
            json.dumps(options, allow_nan=False)
        except (ValueError, TypeError):
            raise ValueError("推理参数必须使用有效的 JSON 数字和数据类型") from None

    def build_spec(self, req: dict) -> dict:
        model, prompt = req.get("model"), req.get("prompt")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("模型名称不能为空")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("提示词不能为空")
        repetitions, warmup = req.get("repetitions", 1), req.get("warmup", False)
        if type(repetitions) is not int or not 1 <= repetitions <= 20:
            raise ValueError("测量次数必须为 1 至 20 的整数")
        if type(warmup) is not bool or (warmup and not self.supports_warmup):
            raise ValueError(f"{self.label} 的预热设置不受支持")
        options = req.get("options")
        if options is not None and not isinstance(options, dict):
            raise ValueError("options 必须是对象")
        options = {k: v for k, v in (options or {}).items() if v is not None}
        self.validate_options(options)
        config = {"options": options, "warmup": warmup, "repetitions": repetitions}
        for field, supported in (("think", self.supports_think), ("keep_alive", self.supports_keep_alive)):
            if supported:
                config[field] = req.get(field)
            elif req.get(field) is not None:
                raise ValueError(f"{self.label} 不支持 {field}")
        status = self.status()
        if not status["connected"]:
            raise InferenceError(status["error"])
        return {
            "source": self.source, "kind": "inference", "model": self.model_info(model, status),
            "input": {"prompt": prompt, "system": req.get("system") or None, "prompt_chars": len(prompt)},
            "config": config, "environment": self.environment(model, status),
            "capture": {
                "method": self.method, "server_reported": list(self.metrics),
                "worker_lock": WORKER_LOCK,
                "client_measured": ["首个有内容的分块到达时间", "每个分块的到达时间", "本轮流式请求耗时"],
                "not_available": {"attention": f"{self.label} 接口不提供", "activations": f"{self.label} 接口不提供"},
            },
        }

    async def warmup(self, client: httpx.AsyncClient, spec: dict) -> None:
        raise InferenceError(f"{self.label} 不支持预热")

    @abstractmethod
    def generate(self, client: httpx.AsyncClient, spec: dict) -> AsyncIterator[tuple[float, dict]]:
        """每个 chunk/final 携带原始消息到达时的 perf_counter()，提前关闭的流抛出异常。"""
