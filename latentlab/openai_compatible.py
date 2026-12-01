"""OpenAI 兼容本地服务的模型发现和 Chat Completions SSE 协议。"""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from .inference_adapter import InferenceAdapter, InferenceError, check_response, json_object, response_object

DEFAULT_URL = "http://127.0.0.1:8000/v1"


def _origin(value: str) -> tuple:
    url = httpx.URL(value)
    return url.scheme, url.host, url.port


async def _sse_messages(response: httpx.Response) -> AsyncIterator[str]:
    """SSE 以空行分隔事件，多行 data 用换行连接，注释和心跳不计入分块。"""
    data: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "data":
            data.append(value)
        elif field == "event" and value.strip() == "error":
            raise InferenceError("兼容服务返回 SSE 错误事件")
    if data:
        yield "\n".join(data)


class OpenAICompatibleClient(InferenceAdapter):
    source = "openai_compatible"
    label = "OpenAI 兼容服务"
    method = "POST /chat/completions（stream=true，SSE）"
    metrics = ("usage.prompt_tokens", "usage.completion_tokens")
    options = ("max_tokens", "temperature", "top_p", "seed")

    def __init__(self, base_url: str | None = None, transport: Any = None):
        configured_url = os.environ.get("LATENTLAB_OPENAI_BASE_URL") or DEFAULT_URL
        # 密钥绑定于启动配置的源。可从设置文件恢复的地址不能改变此绑定。
        try:
            self._credential_origin = _origin(self.normalize_url(configured_url))
        except ValueError:
            self._credential_origin = None
        self._api_key = os.environ.get("LATENTLAB_OPENAI_API_KEY") if self._credential_origin else None
        super().__init__(base_url if base_url is not None else configured_url, transport)

    def normalize_url(self, value: str) -> str:
        url = super().normalize_url(value)
        return url + "/v1" if httpx.URL(url).path == "/" else url

    def headers(self) -> dict[str, str]:
        if self._api_key and _origin(self.base_url) == self._credential_origin:
            return {"Authorization": f"Bearer {self._api_key}"}
        return {}

    def validate_options(self, options: dict) -> None:
        super().validate_options(options)
        for key, value in options.items():
            if key in {"seed", "max_tokens"} and type(value) is not int:
                raise ValueError(f"{key} 必须为整数")
            if key == "max_tokens" and value < 1:
                raise ValueError("max_tokens 必须为正整数")
            if key in {"temperature", "top_p"}:
                upper = 2 if key == "temperature" else 1
                if type(value) not in (int, float) or not 0 <= value <= upper:
                    raise ValueError(f"{key} 必须在 0 到 {upper} 之间")

    def discover(self, client: httpx.Client) -> dict:
        data = response_object(client.get(self.base_url + "/models")).get("data")
        if not isinstance(data, list):
            raise InferenceError("模型列表缺少 data 数组")
        models = []
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                raise InferenceError("模型列表缺少模型 ID")
            models.append({"name": item["id"]})
        return {"models": models}

    async def generate(self, client: httpx.AsyncClient, spec: dict) -> AsyncIterator[tuple[float, dict]]:
        messages = []
        if spec["input"].get("system"):
            messages.append({"role": "system", "content": spec["input"]["system"]})
        messages.append({"role": "user", "content": spec["input"]["prompt"]})
        body = {"model": spec["model"]["name"], "messages": messages, "stream": True,
                "stream_options": {"include_usage": True}, **spec["config"]["options"]}
        stats: dict[str, Any] = {}
        async with client.stream("POST", self.base_url + "/chat/completions", json=body,
                                 headers={"Accept": "text/event-stream"}) as response:
            check_response(response)
            arrival_id = 0
            async for payload in _sse_messages(response):
                arrival_id += 1
                received_at = time.perf_counter()
                if payload.strip() == "[DONE]":
                    yield received_at, {"type": "final", "arrival_id": arrival_id, "stats": stats}
                    return
                msg = json_object(payload)
                choices, usage = msg.get("choices"), msg.get("usage")
                if not isinstance(choices, list):
                    raise InferenceError("兼容服务的 SSE 分块缺少 choices 数组")
                if isinstance(usage, dict):
                    stats["usage"] = usage
                    for name, key in (("prompt_tokens", "prompt_eval_count"), ("completion_tokens", "eval_count")):
                        count = usage.get(name)
                        if type(count) is int and 0 <= count < 2**63:
                            stats[key] = count
                for choice in choices:
                    if not isinstance(choice, dict):
                        raise InferenceError("兼容服务的 choices 格式不正确")
                    if choice.get("index", 0) != 0:
                        continue
                    reason = choice.get("finish_reason")
                    if isinstance(reason, str):
                        stats["done_reason"] = reason
                    delta = choice.get("delta")
                    if delta is None and reason is not None and "message" not in choice:
                        delta = {}
                    if not isinstance(delta, dict):
                        raise InferenceError("兼容服务的 delta 格式不正确")
                    thinking = delta.get("reasoning_content") or delta.get("reasoning")
                    for channel, value in (("thinking", thinking), ("response", delta.get("content"))):
                        if value is not None and not isinstance(value, str):
                            raise InferenceError("兼容服务的分块文本格式不正确")
                        if value:
                            yield received_at, {"type": "chunk", "arrival_id": arrival_id,
                                                "channel": channel, "text": value}
        raise InferenceError("兼容服务的数据流在 [DONE] 结束标记前关闭")
