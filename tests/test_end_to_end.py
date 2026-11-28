"""Latent Lab 第一版端到端测试：
1. 问题创建、单变量 PyTorch 对照实验（lr=1e-3 vs lr=1e-2）
2. 故障/中断恢复测试（中途崩溃后已落盘数据仍可读、可对照）
3. 链路隔离校验（Ollama 与 PyTorch 绝不混叠）与多变量警告
4. 关闭重开与删库重建测试（目录是唯一事实来源）
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from latentlab.server import create_app
from latentlab.store import RunWriter


def _wait_run(client: TestClient, rid: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/runs/{rid}").json()
        if r["status"]["status"] in {"done", "failed", "cancelled"}:
            return r
        time.sleep(0.25)
    raise TimeoutError(f"运行 {rid} 超时未结束")


def test_pytorch_single_variable_and_reopen(tmp_path: Path):
    data_dir = tmp_path / "lab_data"
    app = create_app(data_dir)
    client = TestClient(app)

    sys_st = client.get("/api/system/status").json()
    assert sys_st["pytorch"]["available"] is True

    web_index = Path(__file__).resolve().parent.parent / "latentlab" / "web" / "index.html"
    if web_index.exists():
        spa = client.get("/")
        assert spa.status_code == 200
        assert "Latent Lab" in spa.text

    # 1. 创建问题
    q = client.post(
        "/api/questions",
        json={
            "title": "学习率 1e-2 与 1e-3 的收敛对照",
            "hypothesis": "1e-2 初期下降更快但梯度峰值更高",
            "variable": "学习率 lr",
        },
    ).json()
    qid = q["id"]

    # 2. 启动两次只改学习率的真实 PyTorch 训练
    common = {
        "dataset_id": "classical_cn",
        "n_layer": 2,
        "n_head": 2,
        "d_model": 64,
        "batch_size": 32,
        "block_size": 64,
        "steps": 40,
        "log_every": 5,
        "val_every": 20,
        "param_every": 20,
        "seed": 42,
        "question_id": qid,
    }
    r1 = client.post("/api/runs/pytorch-train", json={**common, "lr": 1e-3, "label": "lr=1e-3"}).json()
    r2 = client.post("/api/runs/pytorch-train", json={**common, "lr": 1e-2, "label": "lr=1e-2"}).json()

    d1 = _wait_run(client, r1["spec"]["id"])
    d2 = _wait_run(client, r2["spec"]["id"])
    assert d1["status"]["status"] == "done"
    assert d2["status"]["status"] == "done"
    assert d1["summary"]["last_step"] == 40
    assert d2["summary"]["last_step"] == 40
    assert d1["summary"]["snapshots"] >= 2

    # 固定同一种子时，step=0 的初始验证损失完全一致
    v1_0 = next(e for e in d1["events"] if e["type"] == "val" and e["step"] == 0)["val_loss"]
    v2_0 = next(e for e in d2["events"] if e["type"] == "val" and e["step"] == 0)["val_loss"]
    assert v1_0 == v2_0

    # 3. 单变量对照校验
    cmp_res = client.post(
        "/api/runs/compare",
        json={"run_ids": [r1["spec"]["id"], r2["spec"]["id"]]},
    ).json()
    assert cmp_res["comparison"]["same_source"] is True
    assert cmp_res["comparison"]["control_status"] == "single_variable"
    assert cmp_res["comparison"]["changed_keys"] == ["config.lr"]

    # 4. 故障中断弹性测试：中途异常退出后已有步数完整可读
    r_crash = client.post(
        "/api/runs/pytorch-train",
        json={**common, "lr": 3e-2, "fault_inject": "crash_midway", "label": "crash-test"},
    ).json()
    d_crash = _wait_run(client, r_crash["spec"]["id"])
    assert d_crash["status"]["status"] == "failed"
    assert d_crash["summary"]["last_step"] > 0
    assert any(e["type"] == "step" for e in d_crash["events"])

    # 5. 跨数据链路防混校验：写入一条 Ollama 记录，确认与 PyTorch 禁止混叠
    store = app.state.store
    o_spec = store.create_run(
        {
            "source": "ollama",
            "kind": "inference",
            "model": {"name": "qwen3:4b", "digest": "abc123456789"},
            "input": {"prompt": "你好", "prompt_chars": 2},
            "config": {"options": {"temperature": 0.7}},
            "capture": {"method": "POST /api/generate"},
            "environment": {"runtime": "Ollama", "model_loaded_before_run": True},
        },
        {"question_id": None, "label": "ollama-sample", "note": ""},
    )
    w = RunWriter(store.run_dir(o_spec["id"]))
    w.event({"type": "chunk", "t": 0.12, "channel": "response", "text": "你好！"})
    w.event({
        "type": "final",
        "t": 0.45,
        "stats": {
            "total_duration": 450_000_000,
            "load_duration": 20_000_000,
            "prompt_eval_count": 8,
            "prompt_eval_duration": 50_000_000,
            "eval_count": 12,
            "eval_duration": 360_000_000,
        },
    })
    w.status("done")
    w.close()

    cross = client.post(
        "/api/runs/compare",
        json={"run_ids": [r1["spec"]["id"], o_spec["id"]]},
    ).json()
    assert cross["comparison"]["same_source"] is False
    assert cross["comparison"]["can_overlay"] is False
    assert cross["comparison"]["control_status"] == "cross_source"

    # 6. 保存结论，删除 SQLite 数据库并重启新实例，验证 100% 从目录恢复
    client.patch(f"/api/questions/{qid}", json={"conclusion": "supported", "note": "验证通过"})
    store.db.close()
    (data_dir / "latentlab.db").unlink()

    app2 = create_app(data_dir)
    client2 = TestClient(app2)
    q_reloaded = client2.get(f"/api/questions/{qid}").json()
    assert q_reloaded["question"]["conclusion"] == "supported"
    assert len(q_reloaded["runs"]) == 3
    r1_reloaded = client2.get(f"/api/runs/{r1['spec']['id']}").json()
    assert r1_reloaded["summary"]["last_step"] == 40
    app2.state.store.db.close()
