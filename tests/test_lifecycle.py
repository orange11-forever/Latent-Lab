"""Scheduler, interrupted children and sweep evidence on an isolated workspace."""
from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from latentlab import probe, trainer
from latentlab.inference import RunOwnedElsewhere
from latentlab.jobs import PROCESS_LOCK, SCHEDULER_VERSION, claim
from latentlab.server import create_app
from latentlab.store import TERMINAL, RunWriter, Store, read_json, write_json
from latentlab.sweep import _extract_item_metrics, available_sweep_variables


def until(fn, seconds=12):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = fn()
        if result:
            return result
        time.sleep(.03)
    pytest.fail("timed out while waiting for job")


def baseline(store, **changes):
    spec = store.create_run({
        "source": "ollama", "kind": "inference", "model": {"name": "tiny"},
        "input": {"prompt": "q"}, "config": {"options": {"temperature": 0.1}},
        "environment": {"base_url": "http://127.0.0.1:11434"}, **changes,
    }, {})
    with closing(RunWriter(store.run_dir(spec["id"]))) as writer:
        writer.status("done")
    return spec["id"]


@pytest.mark.parametrize("model,device", [("char_snapshot", "cuda"), ("local_dir", "cpu"), ("hf_hub", "cpu")])
def test_omit_ineffective_precision_and_invalid_lengths(model, device):
    spec = {"source": "pytorch", "kind": "inference", "model": {"source_type": model},
            "environment": {"device": device}, "config": {"max_seq_len": 16, "max_new_tokens": 4}}
    variables = {v["key"]: v for v in available_sweep_variables(spec)["variables"]}
    assert "config.dtype" not in variables
    assert max(variables["config.max_new_tokens"]["suggested"]) < 16
    assert "config.max_seq_len" in variables


def test_missing_validation_stays_missing():
    assert _extract_item_metrics("pytorch", "training", {"min_loss": .3, "max_grad_norm": .1}) == (None, .1)


def test_small_context_does_not_offer_clamped_or_duplicate_candidates():
    spec = {"source": "pytorch", "kind": "inference",
            "model": {"source_type": "char_snapshot", "context_length": 8},
            "environment": {"device": "cpu"}, "config": {"max_seq_len": 128, "max_new_tokens": 2}}
    variables = {v["key"]: v for v in available_sweep_variables(spec)["variables"]}
    assert "config.max_seq_len" not in variables
    steps = variables["config.max_new_tokens"]["suggested"]
    assert len(set(steps)) >= 2 and max(steps) < 8


def test_disabled_template_and_zero_generation_are_not_sweep_controls():
    spec = {"source": "pytorch", "kind": "inference", "model": {"source_type": "hf_hub"},
            "environment": {"device": "cpu"}, "config": {"max_new_tokens": 0}}
    result = available_sweep_variables({"spec": spec, "summary": {"resolved": {"chat_template_available": False}}})
    keys = {variable["key"] for variable in result["variables"]}
    assert keys == {"config.max_seq_len", "config.max_new_tokens"}


def test_external_static_validation_precedes_creation_and_network(tmp_path):
    app = create_app(tmp_path)
    store, jobs = app.state.store, app.state.sweep_mgr
    adapter = app.state.inference_backends.get("openai_compatible")
    adapter.transport = httpx.MockTransport(lambda request: httpx.Response(503))
    bid = baseline(store, source="openai_compatible", environment={"base_url": adapter.base_url})
    with pytest.raises(ValueError, match="temperature"):
        jobs.create_sweep(baseline_run_id=bid, variable_key="options.temperature", values=[0, 3.0])
    assert not store.list_questions() and not jobs.list_sweeps()
    jobs.close()
    store.db.close()


def test_scheduler_thread_failure_closes_queued_work_and_releases_workspace(tmp_path, monkeypatch):
    app = create_app(tmp_path)
    store, jobs = app.state.store, app.state.sweep_mgr
    bid = baseline(store)
    def unavailable(_):
        raise RuntimeError("cannot start a thread")
    monkeypatch.setattr(threading.Thread, "start", unavailable)
    spec = jobs.submit({"source": "pytorch", "kind": "training", "model": {}}, {})
    assert store.status(spec["id"])["status"] == "failed"
    sweep = jobs.create_sweep(baseline_run_id=bid, variable_key="options.temperature", values=[0, 1])
    assert sweep["status"] == "failed" and sweep["cancelled_count"] == sweep["total_count"]
    assert not jobs._cancel_flags
    with claim(tmp_path / ".scheduler.lock"):
        pass
    jobs.close()
    store.db.close()


def test_baseline_participates_in_every_sweep_comparison(tmp_path):
    app = create_app(tmp_path)
    store, sweeps = app.state.store, app.state.sweep_mgr
    bid = baseline(store, input={"prompt": "different"})
    ids = [baseline(store, config={"options": {"temperature": value}}) for value in (.2, .4)]
    sw = {"source": "ollama", "kind": "inference", "baseline_run_id": bid,
          "variable_key": "options.temperature", "items": [{"run_id": rid} for rid in ids]}
    result = sweeps.enrich_sweep(sw)
    assert result["comparison"]["control_status"] == "multi_variable"
    assert all(item["comparison"]["control_status"] == "multi_variable" for item in result["items"])
    assert result["success_count"] == 2
    frozen = store.get_run(bid)["spec"]
    frozen["id"] = ids[0]  # external origin collides with a local candidate
    result = sweeps.enrich_sweep({**sw, "baseline_run_id": None, "baseline_spec": frozen})
    assert result["comparison"]["control_status"] == "multi_variable"
    assert sweeps.enrich_sweep({**sw, "baseline_run_id": None})["comparison"]["control_status"] == "unverified"
    for i in [1, 2, 3]:
        write_json(tmp_path / f"sweeps/sweep-{i:04d}.json", {**sw, "id": f"sweep-{i:04d}", "seq": i})
    assert [record["seq"] for record in sweeps.list_sweeps(offset=1, limit=1)] == [2]
    sweeps.close()
    store.db.close()


@pytest.mark.parametrize("worker", [probe, trainer])
def test_cancel_flag_prevents_loading_and_is_not_a_failure(tmp_path, worker):
    write_json(tmp_path / "spec.json", {"id": "run-1"})
    (tmp_path / "cancel.flag").touch()
    assert worker._run_subprocess(tmp_path) == 0
    assert read_json(tmp_path / "status.json")["status"] == "cancelled"
    assert '"status": "cancelled"' in (tmp_path / "events.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("kind,manager", [("training", trainer.TrainingManager), ("inference", probe.ProbeManager)])
def test_process_creation_failure_is_terminal(tmp_path, monkeypatch, kind, manager):
    store = Store(tmp_path)
    spec = store.create_run({"source": "pytorch", "kind": kind, "model": {}}, {})
    executor = manager(Path.cwd())
    rid = spec["id"]
    def fail(*args, **kwargs):
        raise OSError("start denied")
    monkeypatch.setattr(subprocess, "Popen", fail)
    executor.start(store.run_dir(rid), spec)
    assert store.status(rid)["status"] == "failed"
    assert "启动" in store.status(rid)["error"]
    assert store.all_events(rid)[-1]["phase"] == "startup"
    assert not executor.cancel(rid, store.run_dir(rid))
    assert not (store.run_dir(rid) / "cancel.flag").exists()
    executor.close()
    store.db.close()


def test_reaper_waits_for_os_exit_before_successor_and_preserves_cancellation(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    children, overlap = [], []
    script = """
import sys, time
from pathlib import Path
from latentlab.jobs import exclusive_worker
from latentlab.store import RunWriter
@exclusive_worker
def child(folder):
    writer = RunWriter(folder)
    writer.status('running', phase='loading')
    if folder.name == 'run-0001':
        while not (folder / 'cancel.flag').exists():
            time.sleep(.01)
        writer.status('cancelled')
        time.sleep(.2)  # a terminal status alone does not mean resources are free
    elif folder.name == 'run-0002':
        sys.exit(17)
    else:
        writer.status('done')
    writer.close()
child(Path(sys.argv[1]))
"""
    def spawn(args, **kwargs):
        if children and children[-1].poll() is None:
            overlap.append(args[-1])
        child = real_popen([sys.executable, "-c", script, args[-1]], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(subprocess, "Popen", spawn)
    app = create_app(tmp_path)
    store, jobs = app.state.store, app.state.sweep_mgr
    try:
        ids = [jobs.submit({"source": "pytorch", "kind": kind, "model": {}}, {})["id"]
               for kind in ["inference", "training", "inference"]]
        until(lambda: store.status(ids[0]).get("phase") == "loading")
        (store.run_dir(ids[0]) / "heartbeat").write_text(str(time.time() - 200))
        assert store.status(ids[0])["worker_alive"]
        jobs.cancel_run(ids[0])
        until(lambda: store.status(ids[2])["status"] == "done")
        assert not overlap
        assert store.status(ids[0])["status"] == "cancelled"
        assert store.status(ids[1])["status"] == "failed" and store.status(ids[1])["exit_code"] == 17
    finally:
        jobs.close()
        store.db.close()
    assert len(children) == 3 and all(child.poll() is not None for child in children)


def test_orphan_process_lock_delays_recovery_until_child_exits(tmp_path):
    store = Store(tmp_path)
    spec = store.create_run({"source": "pytorch", "kind": "training",
                             "capture": {"scheduler": SCHEDULER_VERSION}}, {})
    folder = store.run_dir(spec["id"])
    with closing(RunWriter(folder)) as writer:
        writer.status("running", phase="training")
    (tmp_path / "sweeps").mkdir(exist_ok=True)
    sw = {"id": "sweep-0001", "status": "running", "kind": "training", "source": "pytorch",
          "items": [{"run_id": spec["id"], "status": "running"}, {"status": "pending"}]}
    write_json(tmp_path / "sweeps/sweep-0001.json", sw)
    store.db.close()
    with claim(folder / PROCESS_LOCK) as owner:
        with TestClient(create_app(tmp_path)) as client:
            assert client.get("/api/sweeps/sweep-0001").json()["status"] == "running"
            assert client.post(f"/api/runs/{spec['id']}/cancel").status_code == 409
            assert not (folder / "cancel.flag").exists()
            owner.close()
            until(lambda: client.get("/api/sweeps/sweep-0001").json()["status"] == "cancelled")
            result = client.get("/api/sweeps/sweep-0001").json()
            assert result["cancelled_count"] == 2 and result["interrupted"]
            assert read_json(folder / "status.json")["interrupted"]


def test_start_failure_does_not_strand_sweep_or_manual_jobs(tmp_path, monkeypatch):
    app = create_app(tmp_path)
    store, sweeps = app.state.store, app.state.sweep_mgr
    spec, _ = trainer.build_training_spec({"steps": 1, "device": "cpu", "data_split": "legacy_v1",
                                           "validation_mode": "legacy_v1"})
    spec["config"].pop("batch_sampler", None)
    bid = baseline(store, **spec)
    def fail(*args, **kwargs):
        raise PermissionError("start denied")
    monkeypatch.setattr(subprocess, "Popen", fail)
    sid = sweeps.create_sweep(baseline_run_id=bid, variable_key="config.lr", values=[.001, .002])["id"]
    manual = sweeps.submit(spec, {}, custom_text="frozen")
    assert (store.run_dir(manual["id"]) / "corpus.txt").read_text() == "frozen"
    until(lambda: store.status(manual["id"])["status"] == "failed")
    sw = sweeps.get_sweep(sid)
    assert sw["status"] == "failed" and sw["failed_count"] == 2
    for item in sw["items"]:
        assert item["status"] == "failed" and item["error"]
        assert store.get_run(item["run_id"])["spec"]["config"]["batch_sampler"] == "legacy_v02"
    sweeps.close()
    store.db.close()


class Paused(httpx.AsyncByteStream):
    def __init__(self, entered, released):
        self.entered, self.released = entered, released

    async def __aiter__(self):
        self.entered.set()
        while not self.released.is_set():
            await asyncio.sleep(.01)
        yield b'{"response":"answer","done":true}\n'


def fake_backend(app):
    entered, released = threading.Event(), threading.Event()
    requests = []
    def handler(request):
        if request.url.path == "/api/generate":
            requests.append(request)
            return httpx.Response(200, stream=Paused(entered, released))
        return httpx.Response(200, json={"models": [], "version": "test"})
    adapter = app.state.inference_backends.get("ollama")
    adapter.transport = httpx.MockTransport(handler)
    return entered, released, requests


def test_double_open_slow_worker_and_manual_fifo(tmp_path):
    first = create_app(tmp_path)
    job, store = first.state.sweep_mgr, first.state.store
    entered, released, requests = fake_backend(first)
    bid = baseline(store)
    sid = job.create_sweep(baseline_run_id=bid, variable_key="options.temperature", values=[.1, .4])["id"]
    assert entered.wait(5)
    rid = job.get_sweep(sid)["items"][0]["run_id"]
    try:
        (store.run_dir(rid) / "heartbeat").write_text(str(time.time() - 121))
        with TestClient(create_app(tmp_path)) as other:
            assert other.get(f"/api/sweeps/{sid}").json()["status"] == "running"
            assert other.post(f"/api/sweeps/{sid}/cancel").status_code == 409
            assert other.post(f"/api/runs/{rid}/cancel").status_code == 409
            with pytest.raises(RunOwnedElsewhere):
                other.app.state.sweep_mgr.submit({"source": "pytorch", "kind": "training"}, {})
        assert len(store.list_runs()) == 2
        body = first.state.inference_backends.build_spec("ollama", {"model": "tiny", "prompt": "q"})
        skip = job.submit(body, {})["id"]
        manual = job.submit(body, {})["id"]
        job.cancel_run(skip)
        assert store.status(skip)["status"] == "cancelled"
        assert store.status(manual)["status"] == "queued"
        assert len(requests) == 1 and store.status(rid)["status"] == "running"
        released.set()
        until(lambda: store.status(manual)["status"] in TERMINAL)
        assert len(requests) == 3 and store.status(manual)["status"] == "done"
        assert [it["status"] for it in job.get_sweep(sid)["items"]] == ["done", "done"]
    finally:
        released.set()
        job.close()
        store.db.close()


def test_shutdown_cancels_running_and_queued_then_releases_ownership(tmp_path):
    app = create_app(tmp_path)
    with TestClient(app):
        job, store = app.state.sweep_mgr, app.state.store
        entered, _, requests = fake_backend(app)
        body = app.state.inference_backends.build_spec("ollama", {"model": "tiny", "prompt": "q"})
        active, queued = [job.submit(body, {})["id"] for _ in range(2)]
        assert entered.wait(5)
    with TestClient(create_app(tmp_path)) as again:
        assert len(requests) == 1
        for rid in [active, queued]:
            assert again.get(f"/api/runs/{rid}").json()["status"]["status"] == "cancelled"
    assert not app.state.inference_runner._jobs


def test_terminated_service_recovery_and_no_replay_of_pending_work(tmp_path):
    # Simulated parent dies while waiting for generation. No Python finalizers run.
    script = """
import asyncio, os, sys, time, httpx
from pathlib import Path
from latentlab.server import create_app
class Blocked(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'{"response":"partial","done":false}\\n'
        await asyncio.Event().wait()
app = create_app(Path(sys.argv[1]))
def handler(request):
    if request.url.path == '/api/generate':
        return httpx.Response(200, stream=Blocked())
    return httpx.Response(200, json={'models': []})
app.state.inference_backends.get('ollama').transport = httpx.MockTransport(handler)
spec = app.state.inference_backends.build_spec('ollama', {'model':'tiny', 'prompt':'q'})
jobs = app.state.sweep_mgr
jobs.submit(spec, {})
jobs.submit(spec, {})
deadline = time.monotonic() + 40
while time.monotonic() < deadline and not (Path(sys.argv[1]) / "crash.flag").exists():
    time.sleep(.02)
os._exit(23)
"""
    with subprocess.Popen([sys.executable, "-c", script, str(tmp_path)]) as service:
        try:
            runs = tmp_path / "runs"
            until(lambda: (runs / "run-0002/status.json").exists() and
                  "partial" in (runs / "run-0001/events.jsonl").read_text(encoding="utf-8"))
            with TestClient(create_app(tmp_path)) as other:
                assert other.post("/api/runs/run-0001/cancel").status_code == 409
        finally:
            # In a Windows venv Popen can point to the launcher rather than the
            # interpreter. Exit the actual interpreter without running finalizers.
            (tmp_path / "crash.flag").touch()
            assert service.wait(timeout=8) == 23
    with TestClient(create_app(tmp_path)) as recovered:
        for rid in ("run-0001", "run-0002"):
            run = recovered.get(f"/api/runs/{rid}").json()
            assert run["status"]["status"] == "cancelled" and run["status"]["interrupted"]
            assert run["events"][-1].get("interrupted")
