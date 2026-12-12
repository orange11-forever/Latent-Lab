"""Latent Lab v0.4 端到端测试：单变量扫参、离线 Markdown 报告、ZIP 归档导入导出与冻结打包子进程分发。"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import re
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import latentlab
from latentlab.__main__ import dispatch_frozen_worker
from latentlab.server import _default_data_dir, _resolve_web_dir, create_app
from latentlab.store import TERMINAL


def _wait_run_terminal(client: TestClient, rid: str, timeout: float = 45.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/runs/{rid}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"]["status"] in TERMINAL:
            return data
        time.sleep(0.1)
    raise TimeoutError(f"运行 {rid} 在 {timeout}s 内未进入终态")


def _wait_sweep_terminal(client: TestClient, sid: str, timeout: float = 90.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/sweeps/{sid}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in TERMINAL:
            return data
        time.sleep(0.12)
    raise TimeoutError(f"扫参 {sid} 在 {timeout}s 内未进入终态")


class _MockSSEState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.recorded_payloads: list[dict[str, Any]] = []
        self.hold_stream = False
        self.stream_entered = threading.Event()
        self.release_stream = threading.Event()


def _start_mock_openai_sse_server(state: _MockSSEState) -> tuple[ThreadingHTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
            return

        def do_GET(self) -> None:  # noqa: N802
            path_only = self.path.split("?", 1)[0].rstrip("/")
            if path_only.endswith("/models"):
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": "mock-qwen-0.5b", "object": "model"}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            path_only = self.path.split("?", 1)[0].rstrip("/")
            if not path_only.endswith("/chat/completions"):
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            with state.lock:
                state.recorded_payloads.append(payload)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            try:
                chunk1 = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "mock-qwen-0.5b",
                    "choices": [{"index": 0, "delta": {"content": "实验"}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

                if state.hold_stream:
                    state.stream_entered.set()
                    state.release_stream.wait(timeout=10.0)

                time.sleep(0.02)
                chunk2 = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "mock-qwen-0.5b",
                    "choices": [{"index": 0, "delta": {"content": "完成"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
                }
                self.wfile.write(f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, port


def test_version_and_frozen_worker_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert latentlab.__version__ == "0.4.0"

    # 普通主程序启动参数不应被子进程分发器拦截
    assert dispatch_frozen_worker(["LatentLab.exe"]) is None
    assert dispatch_frozen_worker(["LatentLab.exe", "--server", "--port", "8765"]) is None

    # 缺少 run_dir 参数时返回退出码 2，不会误弹窗
    assert dispatch_frozen_worker(["LatentLab.exe", "-m", "latentlab.trainer"]) == 2
    assert dispatch_frozen_worker(["LatentLab.exe", "--worker", "probe"]) == 2

    called: list[tuple[str, Path]] = []
    monkeypatch.setattr(
        "latentlab.trainer._run_subprocess",
        lambda p: (called.append(("trainer", p)), 0)[1],
    )
    monkeypatch.setattr(
        "latentlab.probe._run_subprocess",
        lambda p: (called.append(("probe", p)), 0)[1],
    )

    r1 = tmp_path / "run-0001"
    r2 = tmp_path / "run-0002"
    r3 = tmp_path / "run-0003"
    assert dispatch_frozen_worker(["LatentLab.exe", "-m", "latentlab.trainer", str(r1)]) == 0
    assert dispatch_frozen_worker(["LatentLab.exe", "-m", "latentlab.probe", str(r2)]) == 0
    assert dispatch_frozen_worker(["LatentLab.exe", "--worker", "trainer", str(r3)]) == 0
    assert called == [("trainer", r1), ("probe", r2), ("trainer", r3)]

    # 验证 PyInstaller 冻结态下的静态目录与默认数据目录解析
    fake_meipass = tmp_path / "_internal"
    (fake_meipass / "latentlab" / "web").mkdir(parents=True)
    (fake_meipass / "latentlab" / "web" / "index.html").write_text("<html></html>", encoding="utf-8")
    fake_dist = tmp_path / "dist" / "LatentLab"
    fake_dist.mkdir(parents=True)
    fake_exe = fake_dist / "LatentLab.exe"
    fake_exe.write_bytes(b"MZ")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_meipass), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert _resolve_web_dir() == fake_meipass / "latentlab" / "web"
    assert _default_data_dir() == fake_exe.resolve().parent / "data"


def test_pytorch_training_sweep_report_and_archive_roundtrip(tmp_path: Path) -> None:
    app1 = create_app(tmp_path / "workspace_1")
    client1 = TestClient(app1)

    # 1. 创建一条快速 CPU 训练基准运行
    base_resp = client1.post("/api/runs/pytorch-train", json={
        "dataset_id": "math_seq",
        "n_layer": 2,
        "n_head": 2,
        "d_model": 32,
        "dropout": 0.0,
        "lr": 0.001,
        "batch_size": 16,
        "block_size": 32,
        "steps": 20,
        "val_every": 10,
        "log_every": 5,
        "param_every": 10,
        "seed": 42,
        "device": "cpu",
        "label": "baseline-lr-1e-3",
    })
    assert base_resp.status_code == 200
    baseline_rid = base_resp.json()["spec"]["id"]
    _wait_run_terminal(client1, baseline_rid)

    # 2. 检查可扫参变量列表与前置校验拦截
    vars_resp = client1.get(f"/api/sweeps/variables/{baseline_rid}")
    assert vars_resp.status_code == 200
    vars_data = vars_resp.json()
    assert vars_data["source"] == "pytorch"
    assert vars_data["kind"] == "training"
    var_keys = {v["key"] for v in vars_data["variables"]}
    assert {"config.lr", "config.lr_schedule", "config.batch_size", "model.dropout", "config.seed"} <= var_keys

    # 拒绝重复值（包括 0.001 与 1e-3 归一化后相等）与少于 2 个值
    assert client1.post("/api/sweeps", json={
        "baseline_run_id": baseline_rid,
        "variable_key": "config.lr",
        "values": [0.001, 1e-3],
    }).status_code == 400
    assert client1.post("/api/sweeps", json={
        "baseline_run_id": baseline_rid,
        "variable_key": "config.lr",
        "values": [0.001],
    }).status_code == 400

    # 3. 发起 3 点学习率单变量扫参（包含极端发散值 1e35 验证容错继续能力！）
    sw_resp = client1.post("/api/sweeps", json={
        "baseline_run_id": baseline_rid,
        "variable_key": "config.lr",
        "values": [0.0005, 1e35, 0.003],
        "auto_create_question": True,
        "title": "学习率单变量梯度实验",
    })
    assert sw_resp.status_code == 200
    sid = sw_resp.json()["id"]
    qid = sw_resp.json()["question_id"]
    assert qid and qid.startswith("q-")

    done_sw = _wait_sweep_terminal(client1, sid)
    assert done_sw["status"] == "done"
    assert done_sw["metrics_meta"]["primary_key"] == "min_val_loss"
    assert done_sw["metrics_meta"]["secondary_key"] == "max_grad_norm"
    assert len(done_sw["items"]) == 3

    # 验证中间极端值即使发散失败，第 3 个正常学习率依然继续执行完成
    assert done_sw["items"][0]["status"] == "done"
    assert done_sw["items"][0]["primary_metric"] is not None
    assert done_sw["items"][1]["status"] in {"failed", "done"}
    assert done_sw["items"][2]["status"] == "done"
    assert done_sw["items"][2]["primary_metric"] is not None

    # 验证严格串行：候选运行按顺序逐个启动（前一次结束不晚于后一次结束，且序号递增）
    sweep_rids = [it["run_id"] for it in done_sw["items"]]
    assert all(r and r.startswith("run-") for r in sweep_rids)
    seqs = [int(r.split("-")[1]) for r in sweep_rids]
    assert seqs == sorted(seqs)

    # 验证自动单变量核验通过
    assert done_sw["comparison"] is not None
    assert done_sw["comparison"]["control_status"] == "single_variable"
    assert done_sw["comparison"]["changed_keys"] == ["config.lr"]

    # GET /api/sweeps 列表包含该扫参
    list_sw = client1.get(f"/api/sweeps?question_id={qid}")
    assert list_sw.status_code == 200
    assert any(s["id"] == sid for s in list_sw.json())

    # 4. 更新问题结论并校验离线 Markdown 实验报告生成
    patch_q = client1.patch(f"/api/questions/{qid}", json={
        "conclusion": "supported",
        "note": "学习率过大导致梯度爆炸发散，适中学习率收敛最快。",
    })
    assert patch_q.status_code == 200

    rep_json = client1.get(f"/api/questions/{qid}/report.md")
    assert rep_json.status_code == 200
    rep_payload = rep_json.json()
    assert rep_payload["question_id"] == qid
    assert rep_payload["filename"] == f"latentlab_{qid}_report.md"
    md = rep_payload["markdown"]
    assert "学习率单变量梯度实验" in md
    assert "数据支持猜想 (supported)" in md
    assert "学习率过大导致梯度爆炸发散" in md
    assert "单变量对照" in md
    assert "⚡ 学习率 (lr)" in md
    assert "最低验证 Loss" in md
    assert "<details>" in md
    assert "冻结的完整运行配置 (spec.json)" in md
    for r in sweep_rids:
        assert r in md

    rep_dl = client1.get(f"/api/questions/{qid}/report.md?download=true")
    assert rep_dl.status_code == 200
    assert rep_dl.headers["content-type"].startswith("text/markdown")
    assert f'filename="latentlab_{qid}_report.md"' in rep_dl.headers.get("content-disposition", "")
    assert re.sub(r"报告生成时间.*?\n", "", rep_dl.text) == re.sub(r"报告生成时间.*?\n", "", md)

    # 5. 导出问题完整 .zip 归档包 + 单次运行不含权重的轻量归档包
    first_good_rid = sweep_rids[0]
    run_zip_no_art = client1.get(f"/api/runs/{first_good_rid}/export.zip?include_artifacts=false")
    assert run_zip_no_art.status_code == 200
    with zipfile.ZipFile(io.BytesIO(run_zip_no_art.content), "r") as zf_light:
        names_light = set(zf_light.namelist())
        assert "manifest.json" in names_light
        assert "REPORT.md" in names_light
        assert not any(n.endswith(".pt") for n in names_light)

    q_zip_resp = client1.get(f"/api/questions/{qid}/export.zip")
    assert q_zip_resp.status_code == 200
    assert q_zip_resp.headers["content-type"] == "application/zip"
    bundle_bytes = q_zip_resp.content
    with zipfile.ZipFile(io.BytesIO(bundle_bytes), "r") as zf_full:
        names_full = set(zf_full.namelist())
        assert {"manifest.json", "REPORT.md", "question.json"} <= names_full
        assert any(n.endswith(".pt") for n in names_full)

    # 6. 导入至全新工作区：验证原始 ID 完整保留且演化回放对比（/replay/compare）正常可用
    app2 = create_app(tmp_path / "workspace_fresh")
    client2 = TestClient(app2)

    imp1 = client2.post(
        "/api/archive/import",
        content=bundle_bytes,
        headers={"Content-Type": "application/zip"},
    )
    assert imp1.status_code == 200
    imp1_data = imp1.json()
    assert imp1_data["ok"] is True
    assert imp1_data["question_id"] == qid
    assert imp1_data["run_ids"] == sweep_rids

    tl1 = client2.get(f"/api/runs/{first_good_rid}/replay")
    assert tl1.status_code == 200
    avail_steps = [c["id"] for c in tl1.json()["checkpoints"] if c["available"]]
    assert len(avail_steps) >= 2
    cmp1 = client2.get(
        f"/api/runs/{first_good_rid}/replay/compare",
        params={"before": avail_steps[0], "after": avail_steps[-1], "layer": 0, "head": 0},
    )
    assert cmp1.status_code == 200
    assert cmp1.json()["run_id"] == first_good_rid
    assert len(cmp1.json()["weight_deltas"]) > 0

    # 7. 将同一份归档包二次导入同一工作区：验证无冲突 ID 重映射 + origin_id 保留 + 回放依然通过指纹与血缘校验！
    imp2 = client2.post(
        "/api/archive/import",
        content=bundle_bytes,
        headers={"Content-Type": "application/zip"},
    )
    assert imp2.status_code == 200
    imp2_data = imp2.json()
    assert imp2_data["ok"] is True
    remapped_qid = imp2_data["question_id"]
    assert remapped_qid != qid

    remapped_rid = imp2_data["id_map"][first_good_rid]
    assert remapped_rid != first_good_rid

    remapped_run = client2.get(f"/api/runs/{remapped_rid}").json()
    assert remapped_run["spec"]["id"] == remapped_rid
    assert remapped_run["spec"]["origin_id"] == first_good_rid
    assert remapped_run["meta"]["question_id"] == remapped_qid

    cmp2 = client2.get(
        f"/api/runs/{remapped_rid}/replay/compare",
        params={"before": avail_steps[0], "after": avail_steps[-1], "layer": 0, "head": 0},
    )
    assert cmp2.status_code == 200
    assert cmp2.json()["run_id"] == remapped_rid
    assert cmp2.json()["attention"]["delta"] == cmp1.json()["attention"]["delta"]


def test_external_inference_sweep_and_cancellation(tmp_path: Path) -> None:
    sse_state = _MockSSEState()
    mock_srv, port = _start_mock_openai_sse_server(sse_state)
    try:
        app = create_app(tmp_path / "ext_data")
        client = TestClient(app)

        set_url = client.post(
            "/api/inference/backends/openai_compatible/url",
            json={"url": f"http://127.0.0.1:{port}/v1"},
        )
        assert set_url.status_code == 200
        assert set_url.json()["connected"] is True

        base_resp = client.post("/api/runs/inference", json={
            "backend": "openai_compatible",
            "model": "mock-qwen-0.5b",
            "prompt": "请解释单变量控制实验的意义",
            "options": {"temperature": 0.2, "max_tokens": 64},
            "repetitions": 1,
        })
        assert base_resp.status_code == 200
        baseline_rid = base_resp.json()["spec"]["id"]
        _wait_run_terminal(client, baseline_rid)

        vars_resp = client.get(f"/api/sweeps/variables/{baseline_rid}")
        assert vars_resp.status_code == 200
        ext_var_keys = {v["key"] for v in vars_resp.json()["variables"]}
        assert {"options.temperature", "options.top_p", "options.max_tokens"} <= ext_var_keys

        sse_state.recorded_payloads.clear()
        sw_resp = client.post("/api/sweeps", json={
            "baseline_run_id": baseline_rid,
            "variable_key": "options.temperature",
            "values": [0.0, 0.8],
            "auto_create_question": True,
        })
        assert sw_resp.status_code == 200
        sid = sw_resp.json()["id"]

        done_sw = _wait_sweep_terminal(client, sid)
        assert done_sw["status"] == "done"
        assert done_sw["metrics_meta"]["primary_key"] == "wall_s_median"
        assert done_sw["metrics_meta"]["secondary_key"] == "ttft_s_median"
        assert [it["status"] for it in done_sw["items"]] == ["done", "done"]
        assert all(it["primary_metric"] is not None for it in done_sw["items"])
        assert all(it["secondary_metric"] is not None for it in done_sw["items"])
        assert [p.get("temperature") for p in sse_state.recorded_payloads] == [0.0, 0.8]
        assert done_sw["comparison"]["control_status"] == "single_variable"
        assert done_sw["comparison"]["changed_keys"] == ["config.temperature"]

        # 测试进行中扫参取消：第 1 个候选阻塞在流式输出时取消，后续候选不再启动
        sse_state.hold_stream = True
        sse_state.stream_entered.clear()
        sse_state.release_stream.clear()

        cancel_sw_resp = client.post("/api/sweeps", json={
            "baseline_run_id": baseline_rid,
            "variable_key": "options.temperature",
            "values": [0.1, 0.5, 0.9],
            "auto_create_question": False,
        })
        assert cancel_sw_resp.status_code == 200
        cancel_sid = cancel_sw_resp.json()["id"]

        assert sse_state.stream_entered.wait(timeout=10.0)
        c_resp = client.post(f"/api/sweeps/{cancel_sid}/cancel")
        assert c_resp.status_code == 200
        sse_state.release_stream.set()

        final_cancelled = _wait_sweep_terminal(client, cancel_sid)
        assert final_cancelled["status"] == "cancelled"
        assert final_cancelled["items"][1]["status"] == "cancelled"
        assert final_cancelled["items"][1]["run_id"] is None
        assert final_cancelled["items"][2]["status"] == "cancelled"
        assert final_cancelled["items"][2]["run_id"] is None
    finally:
        sse_state.release_stream.set()
        mock_srv.shutdown()
        mock_srv.server_close()


def _make_zip(entries: dict[str, bytes], symlink_name: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, raw in entries.items():
            zf.writestr(name, raw)
        if symlink_name:
            info = zipfile.ZipInfo(symlink_name)
            info.external_attr = (0o120777 << 16)
            zf.writestr(info, b"/etc/passwd")
    return buf.getvalue()


def test_archive_security_rejections(tmp_path: Path) -> None:
    sec_dir = tmp_path / "sec_store"
    app = create_app(sec_dir)
    client = TestClient(app)

    # 1. 非 ZIP 字节流返回 400
    r_bad = client.post("/api/archive/import", content=b"not-a-valid-zip-stream")
    assert r_bad.status_code == 400

    # 2. Zip-Slip 路径穿越攻击返回 400，且父目录无任何越界文件落盘
    escape_payload = b'{"pwned": true}'
    zip_slip = _make_zip({
        "manifest.json": json.dumps({
            "format": "latentlab-bundle-v1",
            "version": "0.4.0",
            "files": {
                "../escape.json": {
                    "sha256": hashlib.sha256(escape_payload).hexdigest(),
                    "size": len(escape_payload),
                }
            },
        }).encode("utf-8"),
        "../escape.json": escape_payload,
    })
    r_slip = client.post("/api/archive/import", content=zip_slip)
    assert r_slip.status_code == 400
    assert not (tmp_path / "escape.json").exists()

    # 3. 符号链接条目返回 400
    zip_symlink = _make_zip(
        {"manifest.json": json.dumps({"format": "latentlab-bundle-v1", "files": {}}).encode("utf-8")},
        symlink_name="runs/run-0001/corpus.txt",
    )
    assert client.post("/api/archive/import", content=zip_symlink).status_code == 400

    # 4. SHA-256 哈希篡改检测返回 400
    q_bytes = json.dumps({"id": "q-0001", "title": "原始标题"}).encode("utf-8")
    tampered_q_bytes = json.dumps({"id": "q-0001", "title": "被篡改标题"}).encode("utf-8")
    zip_tampered = _make_zip({
        "manifest.json": json.dumps({
            "format": "latentlab-bundle-v1",
            "version": "0.4.0",
            "question_id": "q-0001",
            "run_ids": [],
            "files": {
                "question.json": {
                    "sha256": hashlib.sha256(q_bytes).hexdigest(),
                    "size": len(tampered_q_bytes),
                }
            },
        }).encode("utf-8"),
        "question.json": tampered_q_bytes,
    })
    assert client.post("/api/archive/import", content=zip_tampered).status_code == 400

    # 5. 恶意 pickle 载荷伪装成 .pt 权重文件，被 weights_only=True 拦截并返回 400
    class _Exploit:
        def __reduce__(self):
            return (os.getpid, ())

    malicious_pt = pickle.dumps(_Exploit())
    spec_raw = json.dumps({"id": "run-0001", "source": "pytorch", "kind": "training"}).encode("utf-8")
    zip_pickle = _make_zip({
        "manifest.json": json.dumps({
            "format": "latentlab-bundle-v1",
            "version": "0.4.0",
            "question_id": None,
            "run_ids": ["run-0001"],
            "files": {
                "runs/run-0001/spec.json": {
                    "sha256": hashlib.sha256(spec_raw).hexdigest(),
                    "size": len(spec_raw),
                },
                "runs/run-0001/artifacts/snap_best.pt": {
                    "sha256": hashlib.sha256(malicious_pt).hexdigest(),
                    "size": len(malicious_pt),
                },
            },
        }).encode("utf-8"),
        "runs/run-0001/spec.json": spec_raw,
        "runs/run-0001/artifacts/snap_best.pt": malicious_pt,
    })
    assert client.post("/api/archive/import", content=zip_pickle).status_code == 400

    # 验证所有被拒归档均未在存储中留下任何脏数据
    assert client.get("/api/questions").json() == []
    assert client.get("/api/runs").json() == []
