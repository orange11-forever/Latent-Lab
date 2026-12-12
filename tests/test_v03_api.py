"""v0.3 public routes, experiment provenance, and v0.2 compatibility."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from latentlab.compare import compare_runs
from latentlab.server import create_app


@pytest.fixture
def compatible_service():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/v1/models":
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"lab-model"}]}')

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["model"] == "lab-model" and body["stream"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"choices":[{"index":0,"delta":{"content":"answer"},"finish_reason":null}]}\n\n'
                b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1}}\n\n'
                b'data: [DONE]\n\n'
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()


def wait_for_run(client, rid):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        run = client.get(f"/api/runs/{rid}").json()
        if run["status"]["status"] in {"done", "failed", "cancelled"}:
            assert run["status"]["status"] == "done", run["status"]
            return run
        time.sleep(0.1)
    pytest.fail(f"{rid} did not finish")


def test_backend_routes_round_trip_and_trial_isolation(tmp_path, monkeypatch, compatible_service):
    monkeypatch.setenv("OLLAMA_HOST_URL", compatible_service)
    monkeypatch.setenv("LATENTLAB_OPENAI_BASE_URL", compatible_service + "/old")
    app = create_app(tmp_path)
    client = TestClient(app)
    updated = client.post("/api/inference/backends/openai_compatible/url", json={"url": compatible_service})
    assert updated.status_code == 200 and updated.json()["connected"]
    client.post("/api/probe/config", json={"hf_endpoint": "https://example.test"})
    restarted = create_app(tmp_path)
    client = TestClient(restarted)
    statuses = client.get("/api/inference/backends").json()
    assert statuses["openai_compatible"]["models"][0]["name"] == "lab-model"
    assert statuses["openai_compatible"]["url"] == compatible_service
    assert client.get("/api/probe/config").json()["hf_endpoint"] == "https://example.test"
    body = {
        "backend": "openai_compatible", "base_url": compatible_service, "model": "lab-model",
        "prompt": "test", "repetitions": 2, "options": {"max_tokens": 1},
    }
    assert client.post("/api/runs/inference", json={**body, "base_url": compatible_service + "/old"}).status_code == 409
    assert client.post("/api/runs/inference", json={**body, "repetitions": 0}).status_code in (400, 422)
    assert client.get("/api/runs").json() == []
    ids = []
    for prompt in ("test", "test 2"):
        response = client.post("/api/runs/inference", json={**body, "prompt": prompt})
        assert response.status_code == 200, response.text
        rid = response.json()["spec"]["id"]
        ids.append(rid)
        run = wait_for_run(client, rid)
        assert run["spec"]["environment"]["base_url"] == compatible_service
        assert run["summary"]["aggregate"]["wall_s"]["n"] == 2
        assert run["summary"]["server"]["eval_count"] == 1
        assert run["summary"]["server"].get("load_s") is None
        assert client.get(f"/api/runs/{rid}/replay").status_code == 400
    result = client.post("/api/runs/compare", json={"run_ids": ids}).json()
    assert result["comparison"]["changed_keys"] == ["input.prompt"]
    assert result["series"][ids[0]]["text"] == "answer"
    app.state.store.db.close()
    restarted.state.store.db.close()


def inference_record(rid, source="ollama", **config):
    return {"spec": {"id": rid, "kind": "inference", "source": source,
                     "config": config, "input": {"prompt": "test"}, "model": {"name": "lab"}}}


def test_controlled_conditions_and_legacy_defaults():
    legacy = inference_record("a")
    repeat = inference_record("b", repetitions=1, warmup=False)
    assert compare_runs([legacy, repeat])["control_status"] == "identical"
    repeat["spec"]["config"]["warmup"] = True
    assert compare_runs([legacy, repeat])["changed_keys"] == ["config.warmup"]
    repeat["spec"]["config"]["repetitions"] = 3
    assert compare_runs([legacy, repeat])["control_status"] == "multi_variable"
    left = inference_record("c", "openai_compatible", options={"max_tokens": 2})
    right = inference_record("d", "openai_compatible", options={"max_tokens": 3})
    assert compare_runs([left, right])["changed_keys"] == ["config.max_tokens"]
    assert not compare_runs([legacy, left])["can_overlay"]
    left["spec"]["environment"] = {"base_url": "http://localhost:8000/v1"}
    right["spec"]["environment"] = {"base_url": "http://localhost:1234/v1"}
    assert not compare_runs([left, right])["can_overlay"]
    for record in (left, right):
        record["spec"].update(source="pytorch", kind="training", config={})
    right["spec"]["config"]["lr_schedule"] = "constant"
    assert compare_runs([left, right])["control_status"] == "identical"
    right["spec"]["config"]["lr_schedule"] = "cosine"
    assert compare_runs([left, right])["changed_keys"] == ["config.lr_schedule"]
    right["spec"]["config"].update(lr_schedule="constant", batch_sampler="legacy_v02")
    assert compare_runs([left, right])["control_status"] == "identical"
    right["spec"]["config"]["batch_sampler"] = "all_windows"
    assert compare_runs([left, right])["changed_keys"] == ["config.batch_sampler"]


def test_train_replay_and_custom_corpus_clone(tmp_path):
    client = TestClient(create_app(tmp_path))
    body = {"dataset_id": "custom", "custom_text": "abcd xyz\n" * 90,
            "steps": 3, "batch_size": 2, "block_size": 8, "n_layer": 1,
            "n_head": 2, "d_model": 8, "device": "cpu", "lr_schedule": "linear"}
    assert client.post("/api/runs/pytorch-train", json={**body, "lr_schedule": "other"}).status_code in (400, 422)
    first = client.post("/api/runs/pytorch-train", json=body).json()["spec"]
    run = wait_for_run(client, first["id"])
    assert first["config"]["lr_schedule"] == "linear"
    assert run["events"] and run["summary"]["last_step"] == 3
    replay = f"/api/runs/{first['id']}/replay"
    overview = client.get(replay).json()
    checkpoints = [c for c in overview["checkpoints"] if c["available"]]
    pair = {"before": checkpoints[0]["id"], "after": checkpoints[-1]["id"]}
    frame = client.get(replay + "/compare", params=pair).json()
    assert frame["attention"]["delta"] and frame["after"]["step"] == 3
    assert client.get(replay + "/compare", params={**pair, "head": 2}).status_code == 400
    assert client.get("/api/runs/run-9999/replay").status_code == 404
    clone = {**body, "custom_text": None, "corpus_run_id": first["id"], "lr_schedule": "cosine"}
    second = client.post("/api/runs/pytorch-train", json=clone).json()["spec"]
    wait_for_run(client, second["id"])
    assert second["input"]["sha256"] == first["input"]["sha256"]
    comparison = client.post("/api/runs/compare", json={"run_ids": [first["id"], second["id"]]}).json()
    assert comparison["comparison"]["changed_keys"] == ["config.lr_schedule"]
    assert comparison["series"][first["id"]]["steps"][-1]["lr"] == 0


def test_old_diverged_metrics_can_be_served_as_json(tmp_path):
    app = create_app(tmp_path)
    record = app.state.store.create_run({
        "source": "pytorch", "kind": "training", "model": {"name": "old"},
        "config": {}, "input": {}, "environment": {},
    }, {})
    rid = record["id"]
    path = app.state.store.run_dir(rid) / "events.jsonl"
    path.write_text('{"type":"val","step":0,"val_loss":NaN}\n'
                    '{"type":"val","step":5,"val_loss":2.0}\n'
                    '{"type":"val","step":10,"val_loss":null}\n'
                    '{"type":"param","step":10,"update_norm":Infinity}\n', encoding="utf-8")
    client = TestClient(app)
    detail = client.get(f"/api/runs/{rid}").json()
    assert detail["summary"]["min_val_loss"] == 2.0
    assert detail["summary"]["last_val_loss"] is None
    assert detail["events"][-1]["update_norm"] is None
    assert client.get("/api/runs").status_code == 200


def test_authenticated_workbench_accepts_local_browser_origins(tmp_path, monkeypatch):
    monkeypatch.setenv("LATENTLAB_OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("LATENTLAB_DEV_ORIGINS", "http://localhost:5173")
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/runs", headers={"Origin": "http://localhost:5173"}).status_code == 200
    blocked = client.get("/api/runs", headers={"Origin": "https://unrelated.example"})
    assert blocked.status_code == 403
    assert "access-control-allow-origin" not in blocked.headers
