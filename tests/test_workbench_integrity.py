"""Local workbench contracts, including recovery after interrupted imports."""
from __future__ import annotations

import json
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from latentlab import archive
from latentlab.server import create_app
from latentlab.store import RunWriter, Store, read_json, write_json


def record(store, qid=None, *, probe=False):
    spec = {
        "source": "pytorch", "kind": "inference" if probe else "training",
        "model": {"name": "tiny"}, "config": {}, "environment": {"device": "cpu"},
        "input": {"prompt": "PRIVATE_PROMPT", "name": "PRIVATE_DATASET"},
    }
    if probe:
        spec["model"].update(source_type="char_snapshot", snapshot_run_id="run-0001",
                             snapshot_tag="final", name="tiny@run-0001:final",
                             snapshot_path="/private/runs/run-0001/artifacts/snap_final.pt")
    rid = store.create_run(spec, {"question_id": qid, "label": "PRIVATE_LABEL"})["id"]
    d = store.run_dir(rid)
    writer = RunWriter(d)
    if probe:
        write_json(d / "artifacts" / "probe_overview.json", {
            "run_id": rid, "model": {"name": "tiny@run-0001:final", "dtype": "float32"},
        })
        writer.event({"type": "final", "stats": {"resolved": {"dtype": "float32"}}})
    else:
        writer.event({"type": "step", "step": 1, "loss": 1.5, "grad_norm": 2.5})
    writer.status("done")
    writer.close()
    return rid


def bundle(root):
    source = Store(root)
    qid = source.create_question("question")["id"]
    train = record(source, qid)
    probe = record(source, qid, probe=True)
    (root / "sweeps").mkdir(exist_ok=True)
    write_json(root / "sweeps/sweep-0001.json", {
        "id": "sweep-0001", "seq": 1, "question_id": qid, "baseline_run_id": train,
        "variable_key": "config.temperature", "source": "pytorch", "kind": "inference",
        "status": "done", "items": [{"run_id": probe, "status": "done", "value": 1.0}],
    })
    return archive.export_question_zip(source, qid)


def test_colliding_import_preserves_local_navigation_and_sweep(tmp_path):
    raw = bundle(tmp_path / "source")
    target = Store(tmp_path / "target")
    target.create_question("unrelated")
    record(target)
    record(target)
    restored = archive.import_bundle_zip(target, raw)
    assert restored["question_id"] == "q-0002"
    assert restored["run_ids"] == ["run-0003", "run-0004"]
    probe = target.run_dir("run-0004")
    ov = read_json(probe / "artifacts/probe_overview.json")
    assert ov["run_id"] == "run-0004"
    assert ov["model"]["name"] == "tiny@run-0003:final"
    assert restored["sweep_ids"] == ["sweep-0001"]
    sw = read_json(target.root / "sweeps/sweep-0001.json")
    assert (sw["question_id"], sw["baseline_run_id"], sw["items"][0]["run_id"]) == (
        "q-0002", "run-0003", "run-0004")
    again = archive.import_bundle_zip(target, raw)
    assert again["sweep_ids"] == ["sweep-0002"]
    assert read_json(target.root / "sweeps/sweep-0002.json")["items"][0]["run_id"] == "run-0006"


def test_independent_run_does_not_join_unrelated_question_or_parent(tmp_path):
    s = Store(tmp_path / "src")
    q = s.create_question("original")
    record(s, q["id"])
    p = record(s, q["id"], probe=True)
    target = Store(tmp_path / "target")
    target.create_question("unrelated")
    record(target)
    imp = archive.import_bundle_zip(target, archive.export_run_zip(s, p))
    r = target.get_run(imp["run_ids"][0])
    assert r["meta"]["question_id"] is None
    assert not r["spec"]["model"]["snapshot_run_id"]
    assert r["spec"]["model"]["origin_snapshot_run_id"] == "run-0001"
    assert imp["warnings"]


@pytest.mark.parametrize("where", ["run-0001", "run-0002", "index"])
def test_failed_bundle_is_invisible_after_reopen_and_retry(tmp_path, monkeypatch, where):
    raw = bundle(tmp_path / "src")
    dest = tmp_path / "target"
    s = Store(dest)
    keep = s.create_question("keep")
    original = Path.write_bytes

    def fail_write(path, data):
        if where in path.parts:
            raise OSError("simulated disk full")
        return original(path, data)

    def fail_index(*_):
        raise OSError("simulated index failure")

    with monkeypatch.context() as patch:
        if where == "index":
            patch.setattr(s, "_index_run", fail_index)
        else:
            patch.setattr(Path, "write_bytes", fail_write)
        with pytest.raises(OSError, match="simulated"):
            archive.import_bundle_zip(s, raw)
    assert len(s.list_questions()) == 1
    s.db.close()
    reopened = Store(dest)
    assert [q["id"] for q in reopened.list_questions()] == [keep["id"]]
    assert not list(reopened.runs_dir.iterdir())
    assert not list((dest / "sweeps").glob("sweep-*.json"))
    result = archive.import_bundle_zip(reopened, raw)
    assert result["run_ids"] == ["run-0001", "run-0002"]
    assert len(reopened.list_questions()) == 2


def test_terminal_history_reuses_summary_and_filters_before_read(tmp_path, monkeypatch):
    app = create_app(tmp_path)
    s = app.state.store
    rid = record(s)
    record(s, probe=True)
    client = TestClient(app)
    rows = client.get("/api/runs?kind=training&limit=1").json()
    assert rows[0]["summary"]["max_grad_norm"] == 2.5
    assert client.get("/api/runs?limit=1&offset=1").json() == rows
    assert client.get("/api/runs?limit=0").status_code == 422
    original = s.read_events
    reads = []

    def observe(key, offset=0):
        reads.append(key)
        return original(key, offset)
    monkeypatch.setattr(s, "read_events", observe)
    assert client.get("/api/runs?kind=training").json() == rows
    assert reads == []
    with (s.run_dir(rid) / "events.jsonl").open("a") as f:
        f.write('{"type":"step","step":2,"loss":1,"grad_norm":7}\n')
    assert s.get_run(rid)["summary"]["max_grad_norm"] == 7
    assert reads == [rid]
    s.db.close()
    reopened = Store(tmp_path)
    assert reopened.get_run(rid)["summary"]["max_grad_norm"] == 7
    reopened.db.close()
    (tmp_path / "latentlab.db").unlink()
    assert Store(tmp_path).get_run(rid)["summary"]["max_grad_norm"] == 7


def test_browser_origin_and_session_apply_even_without_model_key(tmp_path, monkeypatch):
    monkeypatch.delenv("LATENTLAB_OPENAI_API_KEY", raising=False)
    c = TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8765")
    origin = {"Origin": "http://127.0.0.1:8765"}
    assert c.get("/api/health").json()["ok"]
    for bad in ("https://unrelated.example", "http://localhost:2222", "null"):
        assert c.get("/api/session", headers={"Origin": bad}).status_code == 403
    url = "/api/questions"
    args = {"title": "browser"}
    assert c.post(url, json=args, headers=origin).status_code == 403
    token = c.get("/api/session", headers=origin).json()["token"]
    headers = {**origin, "X-LatentLab-Session": token}
    assert c.post(url, json=args, headers=headers).status_code == 200
    assert len(c.get(url).json()) == 1
    assert c.get("/api/session", headers={"Host": "unrelated.example"}).status_code in (400, 403)


def test_share_omits_free_text_paths_and_input_but_preserves_metrics(tmp_path):
    app = create_app(tmp_path)
    s = app.state.store
    qid = s.create_question("PRIVATE_TITLE", "PRIVATE_GUESS", "PRIVATE_VARIABLE")["id"]
    s.update_question(qid, {"note": "PRIVATE_NOTE", "conclusion": "unsupported"})
    record(s, qid)
    record(s, qid, probe=True)
    client = TestClient(app)
    path = f"/api/questions/{qid}/report.md"
    private = client.get(path).json()["markdown"]
    assert "PRIVATE_PROMPT" in private
    assert "不支持猜想" in private
    public = client.get(path + "?share=true").json()["markdown"]
    assert "PRIVATE_" not in public and "/private/" not in public
    assert "2.5000" in public and "float32" in public
    assert "不支持猜想" in public


def test_backup_limits_are_symmetric_and_upload_is_bounded(tmp_path, monkeypatch):
    app = create_app(tmp_path)
    rid = record(app.state.store)
    c = TestClient(app)
    monkeypatch.setattr(archive, "MAX_ZIP_BYTES", 128)
    assert c.get(f"/api/runs/{rid}/export.zip").status_code == 413
    assert c.post("/api/archive/import", content=b"x" * 129).status_code == 413
    monkeypatch.setattr(archive, "MAX_ZIP_BYTES", 10_000_000)
    monkeypatch.setattr(archive, "MAX_ARCHIVE_MEMBERS", 3)
    assert c.get(f"/api/runs/{rid}/export.zip").status_code == 413


def test_reopen_rolls_back_renamed_files_after_process_exit(tmp_path):
    incoming = tmp_path / "source.zip"
    incoming.write_bytes(bundle(tmp_path / "src"))
    target = tmp_path / "dest"
    s = Store(target)
    record(s)
    s.close()
    # Exit after the renames but before indexing, with no Python finally handlers.
    script = """
import os, sys
from pathlib import Path
from latentlab.archive import import_bundle_zip
from latentlab.store import Store
store = Store(Path(sys.argv[1]))
store.rebuild_index = lambda: os._exit(42)
import_bundle_zip(store, Path(sys.argv[2]).read_bytes())
"""
    proc = subprocess.run([sys.executable, "-c", script, str(target), str(incoming)], timeout=60)
    assert proc.returncode == 42
    assert (target / "questions/q-0001.json").is_file()
    reopened = Store(target)
    assert [r["spec"]["id"] for r in reopened.list_runs()] == ["run-0001"]
    assert not reopened.list_questions()
    assert not list((target / "sweeps").glob("*.json"))
    assert len(archive.import_bundle_zip(reopened, incoming.read_bytes())["run_ids"]) == 2
    reopened.close()


def test_completed_share_has_no_raw_inputs_in_download_and_stale_token_rejected(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1:8765") as client:
        origin = {"Origin": "http://127.0.0.1:8765"}
        stale = client.post("/api/questions", headers={**origin, "X-LatentLab-Session": "stale"},
                            json={"title": "not created"})
        assert stale.json()["code"] == "session_expired"
        assert client.get("/api/questions").json() == []
        q = client.post("/api/questions", json={"title": "personal project"}).json()
        public = client.get(f"/api/questions/{q['id']}/report.md?download=true&share=true")
        assert public.status_code == 200 and "personal project" not in public.text


def test_large_artifact_roundtrip_without_whole_member_buffers(tmp_path, monkeypatch):
    s = Store(tmp_path / "source")
    rid = record(s)
    path = s.run_dir(rid) / "artifacts" / "probe_attention.npy"
    import numpy as np
    np.save(path, np.zeros((2, 4, 768, 768), dtype=np.float16), allow_pickle=False)
    raw = archive.export_run_zip(s, rid)
    s.close()
    original = Path.write_bytes

    def limited_write(file, data):
        if len(data) > 4 * 1024 * 1024:
            raise OSError("whole artifact buffer")
        return original(file, data)

    monkeypatch.setattr(Path, "write_bytes", limited_write)
    dest = tmp_path / "dest"
    with TestClient(create_app(dest)) as client:
        response = client.post("/api/archive/import", files={"file": ("run.zip", raw, "application/zip")})
        assert response.status_code == 200, response.text
    with path.open("rb") as a, (dest / "runs" / rid / "artifacts" / path.name).open("rb") as b:
        assert hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest()


def test_report_checks_sweep_against_external_baseline_before_and_after_import(tmp_path):
    app = create_app(tmp_path / "source")
    store = app.state.store
    qid = store.create_question("sweep")["id"]
    ids = []
    for i, prompt in enumerate(["baseline", "candidate", "candidate"]):
        spec = store.create_run({
            "source": "ollama", "kind": "inference", "model": {"name": "test"},
            "input": {"prompt": prompt}, "config": {"options": {"temperature": i}},
            "environment": {"base_url": "http://127.0.0.1:11434"},
        }, {"question_id": qid if i else None})
        ids.append(spec["id"])
        write_json(store.run_dir(spec["id"]) / "status.json", {"status": "done"})
    sid = "sweep-0001"
    write_json(store.root / "sweeps" / f"{sid}.json", {
        "id": sid, "question_id": qid, "baseline_run_id": ids[0], "status": "done",
        "source": "ollama", "kind": "inference", "variable_key": "options.temperature",
        "items": [{"run_id": rid, "status": "done"} for rid in ids[1:]],
    })
    diff = app.state.sweep_mgr.get_sweep(sid)["comparison"]
    assert diff["control_status"] == "multi_variable"
    report = archive.generate_question_report_md(store, qid)
    assert diff["control_message"] in report
    dest = Store(tmp_path / "dest")
    archive.import_bundle_zip(dest, archive.export_question_zip(store, qid))
    assert diff["control_message"] in archive.generate_question_report_md(dest, qid)
