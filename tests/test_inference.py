"""离线验证外部推理的真实 HTTP 请求、逐轮记录和历史记录兼容性。"""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from latentlab.store import STALL_SECONDS, RunWriter, Store, summarize


def test_summary_keeps_latest_trial_separate_and_aggregates_completed_trials():
    events = [
        {"type": "warmup", "stage": "done", "t": 120.0},
        {"type": "chunk", "trial": 1, "t": 1, "channel": "thinking", "text": "a"},
        {"type": "final", "trial": 1, "t": 4,
         "stats": {"eval_count": 10, "eval_duration": 1_000_000_000}},
        {"type": "chunk", "trial": 2, "t": 3, "channel": "response", "text": "b"},
        {"type": "final", "trial": 2, "t": 6,
         "stats": {"eval_count": 30, "eval_duration": 1_000_000_000}},
        {"type": "chunk", "trial": 3, "t": 1.5, "channel": "response", "text": "partial"},
        {"type": "error", "trial": 3, "t": 7, "status": "failed", "message": "unexpected EOF"},
    ]
    summary = summarize({"source": "ollama", "kind": "inference"}, events)
    assert summary["client"]["chunks"] == 1
    assert summary["client"]["ttft_s"] == 1.5
    assert summary["server"] is None
    assert [t["status"] for t in summary["trials"]] == ["done", "done", "failed"]
    assert summary["aggregate"] == {
        "ttft_s": {"n": 2, "mean": 2, "median": 2, "stddev": 1, "min": 1, "max": 3},
        "wall_s": {"n": 2, "mean": 5, "median": 5, "stddev": 1, "min": 4, "max": 6},
        "eval_tok_per_s": {"n": 2, "mean": 20, "median": 20, "stddev": 10, "min": 10, "max": 30},
    }


def test_legacy_unindexed_cold_run_and_unreported_timings():
    spec = {"source": "ollama", "kind": "inference", "config": {"options": {}},
            "environment": {"ollama_url": "http://localhost:11434", "model_loaded_before_run": False}}
    summary = summarize(spec, [
        {"type": "chunk", "t": 0.2, "text": "旧", "channel": "response"},
        {"type": "final", "t": 0.8, "stats": {"total_duration": 700_000_000, "eval_count": 2}},
    ])
    assert [t["trial"] for t in summary["trials"]] == [1]
    assert summary["trials"][0]["status"] == "done"
    assert summary["client"]["ttft_s"] == 0.2
    assert summary["server"]["total_s"] == 0.7
    assert summary["server"]["eval_s"] is None
    assert summary["derived"]["other_s"] is None
    assert summary["aggregate"]["wall_s"]["stddev"] == 0.0
    assert summary["aggregate"]["eval_tok_per_s"] == {
        "n": 0, "mean": None, "median": None, "stddev": None, "min": None, "max": None,
    }


@pytest.fixture
def store(tmp_path):
    db = Store(tmp_path)
    yield db
    db.db.close()


def make_registry(handler, **kwargs):
    from latentlab.inference import InferenceRegistry

    return InferenceRegistry(transport=httpx.MockTransport(handler), **kwargs)


def start_run(store, registry, backend, **kwargs):
    from latentlab.inference import InferenceRunner

    spec = registry.build_spec(backend, {"model": "demo", "prompt": "你好", **kwargs})
    spec = store.create_run(spec, {})
    runner = InferenceRunner(registry)
    runner.start(store.run_dir(spec["id"]), spec)
    return runner, spec["id"]


def finished(store, rid):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if store.status(rid)["status"] in {"done", "failed", "cancelled"}:
            return store.get_run(rid), store.all_events(rid)
        time.sleep(0.01)
    pytest.fail(f"运行未结束 {rid}")


def discovery(request):
    payload = {
        "/api/version": {"version": "1.2.3"},
        "/api/tags": {"models": [{"name": "demo", "digest": "abcd", "size": 123}]},
        "/api/ps": {"models": []},
        "/api/show": {"details": {"family": "demo"}, "capabilities": ["completion"]},
        "/v1/models": {"object": "list", "data": [{"id": "demo", "object": "model", "owned_by": "local"}]},
    }
    return httpx.Response(200, json=payload[request.url.path])


def test_ollama_preloads_once_then_measures_frozen_requests(store):
    from latentlab.inference import InferenceRunner

    calls = []

    def handle(request):
        if request.url.path != "/api/generate":
            return discovery(request)
        body = json.loads(request.content)
        calls.append((request.url.host, body))
        if body["prompt"] == "":
            return httpx.Response(200, json={"model": "demo", "done": True, "done_reason": "load"})
        return httpx.Response(200, text=(
            '{"thinking":"想","done":false}\n{"response":"好","done":false}\n'
            '{"done":true,"eval_count":5,"eval_duration":500000000,"done_reason":"stop"}\n'
        ))

    registry = make_registry(handle, ollama_url="http://first.test")
    spec = store.create_run(registry.build_spec("ollama", {
        "model": "demo", "prompt": "你好", "system": "教师", "think": False, "keep_alive": "2m",
        "options": {"num_ctx": 1024, "temperature": 0}, "repetitions": 2, "warmup": True,
    }), {})
    registry.set_url("ollama", "http://changed.test")
    InferenceRunner(registry).start(store.run_dir(spec["id"]), spec)
    run, events = finished(store, spec["id"])
    assert run["status"]["status"] == "done"
    assert spec["environment"]["model_loaded_before_run"] is False
    assert spec["environment"]["base_url"] == "http://first.test"
    assert [host for host, _ in calls] == ["first.test"] * 3
    assert [body["prompt"] for _, body in calls] == ["", "你好", "你好"]
    assert calls[0][1]["stream"] is False
    assert calls[0][1]["options"]["num_ctx"] == 1024
    assert calls[1][1] == calls[2][1] == {
        "model": "demo", "stream": True, "system": "教师", "prompt": "你好",
        "options": {"num_ctx": 1024, "temperature": 0}, "think": False, "keep_alive": "2m",
    }
    assert [(e["trial"], e["text"]) for e in events if e["type"] == "chunk"] == [
        (1, "想"), (1, "好"), (2, "想"), (2, "好"),
    ]
    assert [e["trial"] for e in events if e["type"] == "final"] == [1, 2]
    assert run["summary"]["aggregate"]["eval_tok_per_s"]["mean"] == 10
    assert run["summary"]["aggregate"]["wall_s"]["n"] == 2


def test_openai_normalizes_usage_and_isolates_key_from_saved_settings(store, monkeypatch):
    secret = "test-origin-key"
    monkeypatch.setenv("LATENTLAB_OPENAI_API_KEY", secret)
    monkeypatch.setenv("LATENTLAB_OPENAI_BASE_URL", "http://trusted.test/v1")
    calls = []

    def handle(request):
        calls.append((request.url.host, request.url.path, request.headers.get("Authorization")))
        if request.url.path == "/v1/models":
            return discovery(request)
        assert request.url.path == "/v1/chat/completions"
        assert json.loads(request.content) == {
            "model": "demo", "messages": [{"role": "system", "content": "规则"}, {"role": "user", "content": "你好"}],
            "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": 8, "temperature": 0, "top_p": 0.9, "seed": 0,
        }
        return httpx.Response(200, text=(
            ': keep-alive\r\n\r\nevent: message\r\ndata: {"choices":[{"index":0,\r\n'
            'data: "delta":{"role":"assistant"},"finish_reason":null}]}\r\n\r\n'
            'data: {"choices":[{"delta":{"reasoning_content":"想","content":"好"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":5,"total_tokens":5}}\n\n'
            'data: [DONE]\n\n'
        ))

    registry = make_registry(handle, openai_url="http://saved.test")
    assert registry.get("openai_compatible").status()["models"][0]["name"] == "demo"
    registry.set_url("openai_compatible", "http://trusted.test")
    _, rid = start_run(store, registry, "openai_compatible", repetitions=2, system="规则",
                       options={"temperature": 0, "top_p": 0.9, "seed": 0, "max_tokens": 8})
    run, events = finished(store, rid)
    registry.set_url("openai_compatible", "http://trusted.test:8100/v1")
    assert calls[0] == ("saved.test", "/v1/models", None)
    assert calls[-1] == ("trusted.test", "/v1/models", None)
    assert all(auth == f"Bearer {secret}" for _, _, auth in calls[1:-1])
    assert run["status"]["status"] == "done"
    assert run["spec"]["source"] == "openai_compatible"
    assert run["spec"]["environment"]["base_url"] == "http://trusted.test/v1"
    assert [(e["channel"], e["text"]) for e in events if e["type"] == "chunk"] == [
        ("thinking", "想"), ("response", "好"), ("thinking", "想"), ("response", "好"),
    ]
    assert run["summary"]["server"] == {
        "total_s": None, "load_s": None, "prompt_eval_count": 0, "prompt_eval_s": None,
        "eval_count": 5, "eval_s": None, "done_reason": "stop",
    }
    assert run["summary"]["aggregate"]["eval_tok_per_s"]["n"] == 0
    assert [e["stats"]["usage"] for e in events if e["type"] == "final"] == [
        {"prompt_tokens": 0, "completion_tokens": 5, "total_tokens": 5},
        {"prompt_tokens": 0, "completion_tokens": 5, "total_tokens": 5},
    ]
    assert secret not in json.dumps([run, events])


@pytest.mark.parametrize("backend,stream", [
    ("ollama", '{"response":"partial","done":false}\n'),
    ("ollama", '{"response":"partial","done":false}\nnot-json\n'),
    ("openai_compatible", 'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"stop"}]}\n\n'),
    ("openai_compatible", 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\ndata: bad\n\n'),
])
def test_incomplete_second_trial_is_preserved_and_never_counted(store, backend, stream):
    completions = []

    def handle(request):
        if request.url.path not in {"/api/generate", "/v1/chat/completions"}:
            return discovery(request)
        completions.append(request)
        if len(completions) == 1:
            complete = '{"done":true}\n' if backend == "ollama" else 'data: [DONE]\n\n'
            return httpx.Response(200, text=complete)
        return httpx.Response(200, text=stream)

    _, rid = start_run(store, make_registry(handle), backend, repetitions=3)
    run, events = finished(store, rid)
    assert run["status"]["status"] == "failed"
    assert len(completions) == 2
    assert [t["status"] for t in run["summary"]["trials"]] == ["done", "failed"]
    assert run["summary"]["aggregate"]["wall_s"]["n"] == 1
    assert run["summary"]["aggregate"]["ttft_s"]["n"] == 0
    assert any(e.get("trial") == 2 and e.get("text") == "partial" for e in events)


def test_cancel_interrupts_a_silent_backend_without_waiting_for_its_next_chunk(store):
    waiting, closed = threading.Event(), threading.Event()
    calls = []

    class SilentStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"response":"partial","done":false}\n'
            waiting.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    def handle(request):
        if request.url.path != "/api/generate":
            return discovery(request)
        calls.append(request)
        return httpx.Response(200, stream=SilentStream())

    runner, rid = start_run(store, make_registry(handle), "ollama", repetitions=2)
    assert waiting.wait(5)
    assert runner.cancel(rid)
    run, events = finished(store, rid)
    assert closed.wait(1)
    assert run["status"]["status"] == "cancelled"
    assert len(calls) == 1
    assert run["summary"]["trials"][0]["status"] == "cancelled"
    assert run["summary"]["aggregate"]["wall_s"]["n"] == 0
    assert any(e.get("text") == "partial" for e in events)


@pytest.mark.parametrize("changes", [
    {"repetitions": 0}, {"repetitions": 21}, {"repetitions": True}, {"repetitions": 1.5},
    {"warmup": True}, {"options": {"num_ctx": 100}}, {"think": True}, {"keep_alive": "5m"},
])
def test_invalid_protocol_is_rejected_before_contacting_openai(changes):
    def unexpected(_):
        pytest.fail("无效实验不应发起 HTTP 请求")

    with pytest.raises(ValueError):
        make_registry(unexpected).build_spec("openai_compatible", {"model": "demo", "prompt": "x", **changes})


@pytest.mark.parametrize("url", [
    "http://user:secret@localhost/v1", "http://localhost/v1?key=secret", "http://localhost/v1#secret",
    "file:///tmp/test", "http://@localhost/v1", "http://localhost:90000",
])
def test_sensitive_or_invalid_urls_are_rejected_without_echo(url):
    registry = make_registry(discovery)
    with pytest.raises(ValueError) as exc:
        registry.set_url("openai_compatible", url)
    assert "secret" not in str(exc.value)


def test_upstream_errors_never_persist_bearer_tokens(store, monkeypatch):
    secret = "test-upstream-echo-key"
    monkeypatch.setenv("LATENTLAB_OPENAI_API_KEY", secret)

    def handle(request):
        if request.url.path == "/v1/models":
            return discovery(request)
        return httpx.Response(401, json={"error": {"message": f"Invalid token {secret}"}})

    _, rid = start_run(store, make_registry(handle), "openai_compatible")
    run, events = finished(store, rid)
    assert run["status"]["status"] == "failed"
    assert "401" in run["status"]["error"]
    assert secret not in json.dumps([run, events])


def test_endpoint_guard_accepts_equivalent_roots_and_raises_distinct_conflict():
    from latentlab.inference import EndpointChanged

    calls = []

    def handle(request):
        calls.append(request)
        return discovery(request)

    registry = make_registry(handle, openai_url="http://saved.test")
    body = {"model": "demo", "prompt": "hi", "base_url": "http://saved.test:80/"}
    assert registry.build_spec("openai_compatible", body)["environment"]["base_url"] == "http://saved.test/v1"
    with pytest.raises(EndpointChanged):
        registry.build_spec("openai_compatible", {**body, "base_url": "http://old.test/v1"})
    assert len(calls) == 1


def test_native_options_from_older_or_newer_servers_reach_the_measured_request(store):
    seen = []

    def handle(request):
        if request.url.path != "/api/generate":
            return discovery(request)
        seen.append(json.loads(request.content))
        return httpx.Response(200, text='{"done":true,"prompt_eval_cached_count":3,"context":[1,2]}\n')

    options = {"stop": ["END"], "num_batch": 19, "penalize_newline": False, "numa": True}
    _, rid = start_run(store, make_registry(handle), "ollama", options=options, keep_alive="")
    run, events = finished(store, rid)
    assert run["status"]["status"] == "done"
    assert seen[0]["options"] == run["spec"]["config"]["options"] == options
    assert run["spec"]["config"]["warmup"] is False
    assert len(seen) == 1
    assert "keep_alive" not in seen[0]
    assert next(e["stats"] for e in events if e["type"] == "final") == {"prompt_eval_cached_count": 3}


def test_cancellation_between_trials_preserves_completed_measurement(store):
    closing = threading.Event()
    requests = []

    class FinalStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"response":"ok","done":true}\n'

        async def aclose(self):
            # 已读到原生结束标记，模拟服务仍在关闭连接。
            closing.set()
            await asyncio.Event().wait()

    def handle(request):
        if request.url.path != "/api/generate":
            return discovery(request)
        requests.append(request)
        return httpx.Response(200, stream=FinalStream())

    runner, rid = start_run(store, make_registry(handle), "ollama", repetitions=3)
    assert closing.wait(5)
    assert runner.cancel(rid)
    run, events = finished(store, rid)
    assert run["status"]["status"] == "cancelled"
    assert [t["status"] for t in run["summary"]["trials"]] == ["done"]
    assert run["summary"]["aggregate"]["wall_s"]["n"] == 1
    assert events[-1].get("phase") == "between_trials"
    assert len(requests) == 1


def test_failed_preload_never_starts_a_measurement(store):
    prompts = []

    def handle(request):
        if request.url.path != "/api/generate":
            return discovery(request)
        prompts.append(json.loads(request.content)["prompt"])
        return httpx.Response(200, json={"done": True, "done_reason": "unload"})

    _, rid = start_run(store, make_registry(handle), "ollama", repetitions=4, warmup=True)
    run, events = finished(store, rid)
    assert run["status"]["status"] == "failed"
    assert prompts == [""]
    assert run["summary"]["trials"] == []
    assert run["summary"]["aggregate"]["wall_s"]["n"] == 0
    assert events[-1].get("phase") == "warmup"


def test_invalid_native_stats_cannot_make_polling_results_non_json(store):
    def handle(request):
        if request.url.path != "/api/generate":
            return discovery(request)
        return httpx.Response(200, text='{"done":true,"eval_count":2,"eval_duration":NaN}\n')

    _, rid = start_run(store, make_registry(handle), "ollama")
    run, events = finished(store, rid)
    assert run["status"]["status"] == "failed"
    json.dumps([run, events], allow_nan=False)


@pytest.mark.parametrize("options", [
    {"temperature": float("nan")}, {"seed": True}, {"max_tokens": 0}, {"top_p": 2},
])
def test_invalid_options_do_not_create_an_unusable_spec(options):
    def unexpected(_):
        pytest.fail("无效实验不应发起 HTTP 请求")

    with pytest.raises(ValueError):
        make_registry(unexpected).build_spec("openai_compatible", {"model": "demo", "prompt": "x", "options": options})


def test_nonstreaming_choices_in_an_sse_envelope_are_not_counted_as_an_empty_completion(store):
    def handle(request):
        if request.url.path == "/v1/models":
            return discovery(request)
        return httpx.Response(200, text=(
            'data: {"choices":[{"message":{"role":"assistant","content":"not a delta"}}]}\n\n'
            'data: [DONE]\n\n'
        ))

    _, rid = start_run(store, make_registry(handle), "openai_compatible")
    run, _ = finished(store, rid)
    assert run["status"]["status"] == "failed"
    assert run["summary"]["aggregate"]["wall_s"]["n"] == 0


def test_one_native_message_has_one_arrival_timestamp_for_all_of_its_channels(store):
    def handle(request):
        if request.url.path != "/api/generate":
            return discovery(request)
        return httpx.Response(200, json={"response": "answer", "thinking": "reason", "done": True})

    _, rid = start_run(store, make_registry(handle), "ollama")
    run, events = finished(store, rid)
    assert run["status"]["status"] == "done"
    times = [e["t"] for e in events if e["type"] in {"chunk", "final"}]
    assert len(times) == 3 and len(set(times)) == 1


def test_authenticated_completion_does_not_follow_an_upstream_redirect(store, monkeypatch):
    secret = "redirect-test-key"
    monkeypatch.setenv("LATENTLAB_OPENAI_BASE_URL", "http://first.test")
    monkeypatch.setenv("LATENTLAB_OPENAI_API_KEY", secret)
    destinations = []

    def handle(request):
        destinations.append(request.url.host)
        if request.url.path == "/v1/models":
            return discovery(request)
        return httpx.Response(307, headers={"Location": "http://second.test/v1/chat/completions"})

    _, rid = start_run(store, make_registry(handle), "openai_compatible")
    run, events = finished(store, rid)
    assert run["status"]["status"] == "failed" and "307" in run["status"]["error"]
    assert destinations == ["first.test", "first.test"]
    assert secret not in json.dumps([run, events])


@pytest.mark.parametrize("source,bad_setting", [
    ("openai_compatible", "env"), ("openai_compatible", "saved"), ("ollama", "saved"),
])
def test_invalid_startup_endpoint_is_isolated_and_can_be_repaired(source, bad_setting, monkeypatch):
    secret = "invalid-config-test-key"
    bad_url = f"http://user:{secret}@private.test/?token={secret}"
    monkeypatch.setenv("LATENTLAB_OPENAI_API_KEY", secret)
    monkeypatch.setenv("LATENTLAB_OPENAI_BASE_URL", bad_url if bad_setting == "env" else "http://permitted.test")
    overrides = {}
    if bad_setting == "saved":
        overrides["openai_url" if source == "openai_compatible" else "ollama_url"] = bad_url
    calls = []

    def handle(request):
        calls.append((request.url.host, request.headers.get("Authorization")))
        return discovery(request)

    registry = make_registry(handle, **overrides)
    other = "ollama" if source == "openai_compatible" else "openai_compatible"
    statuses = registry.statuses()
    assert statuses[other]["connected"]
    assert not statuses[source]["connected"] and statuses[source]["url"] == ""
    assert secret not in json.dumps(statuses) and "private.test" not in json.dumps(statuses)
    with pytest.raises(RuntimeError) as error:
        registry.build_spec(source, {"model": "demo", "prompt": "hi"})
    assert secret not in str(error.value)
    # 即使修复为内置的兼容服务地址，失效的授权源也不应授权回退地址。
    assert registry.set_url(source, "http://127.0.0.1:8000")["connected"]
    assert calls[-1] == ("127.0.0.1", None)
    assert not any(host == "private.test" for host, _ in calls)


def test_invalid_optional_env_does_not_stop_the_history_api(tmp_path, monkeypatch):
    monkeypatch.setenv("LATENTLAB_DATA", str(tmp_path / "startup-data"))
    monkeypatch.setenv("LATENTLAB_OPENAI_BASE_URL", "http://localhost/v1?token=private")
    from fastapi.testclient import TestClient
    from latentlab.server import create_app

    app = create_app(tmp_path / "history")
    try:
        assert TestClient(app).get("/api/runs").json() == []
        status = app.state.inference_backends.get("openai_compatible").status()
        assert not status["connected"] and "private" not in json.dumps(status)
    finally:
        app.state.store.db.close()


def test_worker_start_failure_is_recorded_on_the_created_run(store, monkeypatch):
    def unavailable(_):
        raise RuntimeError("internal details must stay out of the journal")

    monkeypatch.setattr(threading.Thread, "start", unavailable)
    runner, rid = start_run(store, make_registry(discovery), "ollama")
    run, events = finished(store, rid)
    assert run["status"]["status"] == "failed" and run["status"]["error"]
    assert run["summary"]["trials"] == []
    assert events[-1]["type"] == "error"
    assert not runner.cancel(rid)
    assert "internal details" not in json.dumps([run, events])


@pytest.mark.parametrize("backend", ["ollama", "openai_compatible"])
def test_two_channels_in_one_wire_message_count_as_one_arrival_per_trial(store, backend):
    def handle(request):
        if request.url.path == "/api/generate":
            return httpx.Response(200, text=(
                '{"thinking":"a","response":"b","done":false}\n'
                '{"response":"c","done":true}\n'
            ))
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, text=(
                'data: {"choices":[{"delta":{"reasoning_content":"a","content":"b"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"c"}}]}\n\ndata: [DONE]\n\n'
            ))
        return discovery(request)

    _, rid = start_run(store, make_registry(handle), backend, repetitions=2)
    run, events = finished(store, rid)
    assert run["status"]["status"] == "done"
    for trial in run["summary"]["trials"]:
        client = trial["client"]
        assert [client["chunks"], client["response_chunks"], client["thinking_chunks"]] == [2, 2, 1]
        chunks = [e for e in events if e["type"] == "chunk" and e["trial"] == trial["trial"]]
        assert [e["text"] for e in chunks] == ["a", "b", "c"]
        assert [e["arrival_id"] for e in chunks] == [1, 1, 2]
        assert chunks[0]["t"] == chunks[1]["t"] == client["ttft_s"]


def test_equal_timestamps_in_v02_do_not_identify_a_wire_message():
    from latentlab.store import inference_arrivals

    chunks = [{"type": "chunk", "t": 0.1, "channel": c, "text": c} for c in ("thinking", "response")]
    summary = summarize({"source": "ollama"}, chunks)
    assert summary["client"]["chunks"] == 2
    assert inference_arrivals(chunks) == chunks


def test_cancel_after_worker_process_dies_preserves_complete_trial(store):
    from latentlab.inference import InferenceRunner, RunOwnedElsewhere

    registry = make_registry(discovery)
    spec = store.create_run(registry.build_spec("ollama", {"model": "demo", "prompt": "x", "repetitions": 3}), {})
    rid, folder = spec["id"], store.run_dir(spec["id"])
    script = """
import asyncio, json, sys, time
from pathlib import Path
import httpx
from latentlab.inference import InferenceRunner, InferenceRegistry

class Waiting(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'{"response":"partial","done":false}\\n'
        await asyncio.Event().wait()

calls = 0
def handle(request):
    global calls
    calls += 1
    if calls == 1:
        return httpx.Response(200, json={"response": "first", "done": True})
    return httpx.Response(200, stream=Waiting())

folder = Path(sys.argv[1])
runner = InferenceRunner(InferenceRegistry(transport=httpx.MockTransport(handle)))
runner.start(folder, json.loads((folder / "spec.json").read_text(encoding="utf-8")))
time.sleep(45)
"""
    process = subprocess.Popen([sys.executable, "-c", script, str(folder)], stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, text=True, cwd=Path(__file__).resolve().parents[1])
    peer = InferenceRunner(registry)
    try:
        deadline = time.monotonic() + 12
        while not any(e.get("text") == "partial" for e in store.all_events(rid)):
            assert process.poll() is None, process.stderr.read()
            assert time.monotonic() < deadline, "工作子进程未开始第二轮"
            time.sleep(0.02)
        (folder / "heartbeat").write_text(str(time.time() - STALL_SECONDS * 3), encoding="utf-8")
        assert store.status(rid)["status"] == "stalled"
        with pytest.raises(RunOwnedElsewhere):
            peer.cancel(rid, folder)
        assert not any(e["type"] == "error" for e in store.all_events(rid))
    finally:
        process.kill()
        process.communicate(timeout=8)

    # 新版进程已经退出，即使刚写过心跳也可立即确认没有工作者。
    (folder / "heartbeat").write_text(str(time.time()), encoding="utf-8")
    assert peer.cancel(rid, folder)
    run, events = finished(store, rid)
    assert run["status"]["status"] == "cancelled" and run["status"]["interrupted"]
    assert [t["status"] for t in run["summary"]["trials"]] == ["done", "cancelled"]
    assert run["summary"]["client"]["wall_s"] is None
    assert run["summary"]["aggregate"]["wall_s"]["n"] == 1
    assert events[-1].get("trial") == 2 and events[-1].get("interrupted")
    assert not peer.cancel(rid, folder)
    assert events == store.all_events(rid)


@pytest.mark.parametrize("state", ["queued", "running"])
def test_legacy_recovery_waits_for_stale_activity_and_preserves_journal_tail(store, state):
    from latentlab.inference import InferenceRunner, RunOwnedElsewhere

    spec = store.create_run({"source": "ollama", "kind": "inference", "model": {"name": "old"},
                             "config": {}, "input": {}, "environment": {}}, {})
    rid, folder = spec["id"], store.run_dir(spec["id"])
    if state == "running":
        writer = RunWriter(folder)
        writer.status("running")
        writer.event({"type": "chunk", "t": 0.25, "channel": "thinking", "text": "旧"})
        writer.close()
        with (folder / "events.jsonl").open("ab") as out:
            out.write(b'{"text":"\xe4')
    prefix = (folder / "events.jsonl").read_bytes()
    peer = InferenceRunner(make_registry(discovery))
    for _ in range(2):
        with pytest.raises(RunOwnedElsewhere):
            peer.cancel(rid, folder)
    assert (folder / "events.jsonl").read_bytes() == prefix
    old = time.time() - STALL_SECONDS * 3
    (folder / "heartbeat").write_text(str(old), encoding="utf-8")
    with pytest.raises(RunOwnedElsewhere):
        peer.cancel(rid, folder)
    for name in ("events.jsonl", "status.json", "heartbeat"):
        os.utime(folder / name, (old, old))
    assert peer.cancel(rid, folder)
    run, events = finished(store, rid)
    assert run["status"]["status"] == "cancelled" and run["status"]["interrupted"]
    assert "旧" in run["status"]["error"]
    assert (folder / "events.jsonl").read_bytes().startswith(prefix)
    assert events[-1]["interrupted"] and events[-1]["type"] == "error"
    assert len(run["summary"]["trials"]) == (1 if state == "running" else 0)
    assert run["summary"]["aggregate"]["wall_s"]["n"] == 0


def test_new_queued_run_can_be_closed_before_its_worker_starts(store, monkeypatch):
    from latentlab.inference import InferenceRunner

    registry = make_registry(discovery)
    spec = store.create_run(registry.build_spec("ollama", {"model": "demo", "prompt": "x"}), {})
    folder = store.run_dir(spec["id"])
    peer = InferenceRunner(registry)
    assert peer.cancel(spec["id"], folder)
    monkeypatch.setattr(threading.Thread, "start", lambda _: pytest.fail("已收尾的记录又启动了工作线程"))
    InferenceRunner(registry).start(folder, spec)
    run, events = finished(store, spec["id"])
    assert run["status"]["status"] == "cancelled"
    assert run["summary"]["trials"] == [] and len(events) == 1
