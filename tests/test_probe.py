"""Latent Lab v0.2 推理内部探针（链路 B）离线端到端测试：
1. 自训练 CharTransformer 快照探针采集、全因果注意力矩阵与单 token 下钻、单变量对照与跨链路防混
2. 本机 HuggingFace 目录校验与真实 Qwen2ForCausalLM（含 GQA 分组查询注意力）离线探针采集
3. HuggingFace 镜像源与缓存目录配置持久化校验
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from latentlab.server import create_app
from latentlab.store import RunWriter


def _wait_run(client: TestClient, rid: str, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/runs/{rid}").json()
        if r["status"]["status"] in {"done", "failed", "cancelled"}:
            return r
        time.sleep(0.2)
    raise TimeoutError(f"运行 {rid} 超时未结束")


def _assert_causal_attention_matrix(matrix: list[list[float]], expected_len: int) -> None:
    assert len(matrix) == expected_len
    for q, row in enumerate(matrix):
        assert len(row) == expected_len
        # 上三角（key > query）必须严格为 0.0（因果掩码）
        for k in range(q + 1, expected_len):
            assert row[k] == 0.0, f"非因果泄漏：query={q}, key={k}, val={row[k]}"
        # 每一行有效注意力概率之和应为 1.0
        row_sum = sum(row[: q + 1])
        assert abs(row_sum - 1.0) < 1e-3, f"第 {q} 行概率和偏离 1.0：{row_sum}"


def test_char_snapshot_probe_and_single_variable_compare(tmp_path: Path):
    data_dir = tmp_path / "lab_data"
    app = create_app(data_dir)
    client = TestClient(app)

    sys_st = client.get("/api/system/status").json()
    assert sys_st["pytorch"]["available"] is True
    assert sys_st["transformers"]["available"] is True
    assert sys_st["pytorch"]["transformers"]["available"] is True

    # 1. 先跑一个微型 10 步自训练 CharTransformer（classical_cn, 2L-2H-32D）
    train_resp = client.post(
        "/api/runs/pytorch-train",
        json={
            "dataset_id": "classical_cn",
            "n_layer": 2,
            "n_head": 2,
            "d_model": 32,
            "batch_size": 16,
            "block_size": 32,
            "steps": 10,
            "log_every": 2,
            "val_every": 5,
            "param_every": 5,
            "seed": 42,
            "device": "cpu",
            "label": "tiny-char-2L2H32D",
        },
    )
    assert train_resp.status_code == 200
    train_rid = train_resp.json()["spec"]["id"]
    train_done = _wait_run(client, train_rid)
    assert train_done["status"]["status"] == "done", train_done.get("stdout_tail")

    # 2. 校验快照发现接口列出 init, best, final
    snaps = client.get("/api/probe/char-snapshots").json()
    tags_for_run = {s["snapshot_tag"] for s in snaps if s["run_id"] == train_rid}
    assert {"init", "best", "final"}.issubset(tags_for_run)

    # 3. 基于 snap_final 发起两次只改 prompt 的 PyTorch 推理探针实验
    common_probe = {
        "model_source": "char_snapshot",
        "snapshot_run_id": train_rid,
        "snapshot_tag": "snap_final",
        "max_new_tokens": 4,
        "temperature": 0.0,
        "seed": 42,
        "device": "cpu",
    }
    p1_resp = client.post(
        "/api/runs/pytorch-probe",
        json={**common_probe, "prompt": "春眠不觉晓", "label": "probe-spring"},
    )
    p2_resp = client.post(
        "/api/runs/pytorch-probe",
        json={**common_probe, "prompt": "床前明月光", "label": "probe-moon"},
    )
    assert p1_resp.status_code == 200
    assert p2_resp.status_code == 200

    p1_id = p1_resp.json()["spec"]["id"]
    p2_id = p2_resp.json()["spec"]["id"]

    d1 = _wait_run(client, p1_id)
    d2 = _wait_run(client, p2_id)
    assert d1["status"]["status"] == "done", d1.get("stdout_tail")
    assert d2["status"]["status"] == "done", d2.get("stdout_tail")
    assert d1["spec"]["source"] == "pytorch"
    assert d1["spec"]["kind"] == "inference"
    assert d1["summary"]["n_layer"] == 2
    assert d1["summary"]["n_head"] == 2
    assert d1["summary"]["d_model"] == 32
    assert d1["summary"]["generated_tokens"] == 4
    assert d1["summary"]["error"] is None

    # 验证按 source + kind 过滤运行列表
    inf_runs = client.get("/api/runs?source=pytorch&kind=inference").json()
    assert {r["spec"]["id"] for r in inf_runs} == {p1_id, p2_id}

    # 4. 校验概览、注意力热力图切片与单 token 下钻接口
    ov_resp = client.get(f"/api/runs/{p1_id}/probe/overview")
    assert ov_resp.status_code == 200
    ov = ov_resp.json()
    total_len = ov["total_len"]
    assert ov["generated_len"] == 4
    assert total_len == ov["prompt_len"] + 4
    assert [item["name"] for item in ov["layer_activations"]] == ["embed", "L0", "L1"]
    assert len(ov["layer_activations"]) == 3

    att_resp = client.get(f"/api/runs/{p1_id}/probe/attention?layer=0&head=0")
    assert att_resp.status_code == 200
    att = att_resp.json()
    assert att["seq_len"] == total_len
    _assert_causal_attention_matrix(att["matrix"], total_len)

    tok_resp = client.get(f"/api/runs/{p1_id}/probe/token?pos=2&layer=0")
    assert tok_resp.status_code == 200
    tok = tok_resp.json()
    assert tok["pos"] == 2
    assert tok["selected_layer"] == 0
    assert len(tok["tokens_up_to_pos"]) == 3
    assert len(tok["layer_norms"]) == 3
    assert tok["layer_labels"] == ["embed", "L0", "L1"]
    assert len(tok["head_entropies_at_pos"]) == 2
    assert len(tok["incoming_mass_by_layer"]) == 2
    assert len(tok["heads_weights_at_layer"]) == 2
    for hw in tok["heads_weights_at_layer"]:
        assert len(hw) == 3
        assert abs(sum(hw) - 1.0) < 1e-3
    assert bool(tok["epistemic_notice"])

    # 越界参数返回 400，未知运行返回 404
    assert client.get(f"/api/runs/{p1_id}/probe/attention?layer=9&head=0").status_code == 400
    assert client.get(f"/api/runs/{p1_id}/probe/token?pos=999").status_code == 400
    assert client.get("/api/runs/run-9999/probe/overview").status_code == 404

    # 5. 两次 PyTorch 探针单变量对照（仅改变 input.prompt）
    cmp_probe = client.post("/api/runs/compare", json={"run_ids": [p1_id, p2_id]}).json()
    assert cmp_probe["comparison"]["same_source"] is True
    assert cmp_probe["comparison"]["can_overlay"] is True
    assert cmp_probe["comparison"]["source"] == "pytorch"
    assert cmp_probe["comparison"]["kind"] == "inference"
    assert cmp_probe["comparison"]["control_status"] == "single_variable"
    assert cmp_probe["comparison"]["changed_keys"] == ["input.prompt"]
    assert len(cmp_probe["series"][p1_id]["layer_activations"]) == 3

    # 6. 跨任务类型 / 跨数据链路严格防混校验（训练 vs 探针、Ollama 推理 vs PyTorch 探针）
    cmp_train_vs_probe = client.post("/api/runs/compare", json={"run_ids": [train_rid, p1_id]}).json()
    assert cmp_train_vs_probe["comparison"]["same_source"] is False
    assert cmp_train_vs_probe["comparison"]["can_overlay"] is False
    assert cmp_train_vs_probe["comparison"]["control_status"] == "cross_source"

    store = app.state.store
    o_spec = store.create_run(
        {
            "source": "ollama",
            "kind": "inference",
            "model": {"name": "qwen3:0.6b", "digest": "deadbeef1234"},
            "input": {"prompt": "春眠不觉晓", "prompt_chars": 5},
            "config": {"options": {"temperature": 0.0}},
            "capture": {"method": "POST /api/generate"},
            "environment": {"runtime": "Ollama", "model_loaded_before_run": True},
        },
        {"question_id": None, "label": "ollama-run", "note": ""},
    )
    w = RunWriter(store.run_dir(o_spec["id"]))
    w.event({"type": "chunk", "t": 0.1, "channel": "response", "text": "处处闻啼鸟"})
    w.status("done")
    w.close()

    cmp_ollama_vs_probe = client.post("/api/runs/compare", json={"run_ids": [o_spec["id"], p1_id]}).json()
    assert cmp_ollama_vs_probe["comparison"]["same_source"] is False
    assert cmp_ollama_vs_probe["comparison"]["can_overlay"] is False
    assert cmp_ollama_vs_probe["comparison"]["control_status"] == "cross_source"

    store.db.close()


def test_local_hf_qwen2_gqa_probe_offline(tmp_path: Path):
    tiny_dir = tmp_path / "tiny_qwen2"
    tiny_dir.mkdir(parents=True)

    # 离线构造一个最小 BPE 词表与 PreTrainedTokenizerFast（兼容 transformers v4/v5 Qwen2TokenizerFast）
    vocab: dict[str, int] = {
        "<pad>": 0,
        "<bos>": 1,
        "<unk>": 2,
        "hello": 3,
        "latent": 4,
        "lab": 5,
        "probe": 6,
        "qwen": 7,
    }
    for ch_code in range(32, 127):
        ch = chr(ch_code)
        if ch not in vocab:
            vocab[ch] = len(vocab)
    for idx in range(len(vocab), 255):
        vocab[f"tok_{idx}"] = idx
    vocab["<eos>"] = 255

    tok_backend = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
    )

    # 离线构造 2 层、4 查询头 / 2 KV 头（GQA）的微型 Qwen2ForCausalLM 并保存 safetensors
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=255,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    torch.manual_seed(7)
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(tiny_dir)
    fast_tok.save_pretrained(tiny_dir)

    data_dir = tmp_path / "lab_data"
    app = create_app(data_dir)
    client = TestClient(app)

    # 1. 校验本地模型目录检查接口（含非法空路径拦截）
    bad_val = client.post("/api/probe/validate-local", json={"path": ""})
    assert bad_val.status_code == 400

    val_resp = client.post("/api/probe/validate-local", json={"path": str(tiny_dir)})
    assert val_resp.status_code == 200
    val_info = val_resp.json()
    assert val_info["valid"] is True
    assert val_info["num_hidden_layers"] == 2
    assert val_info["num_attention_heads"] == 4
    assert val_info["hidden_size"] == 32
    assert len(val_info["fingerprint"]) == 16

    # 2. 启动 100% 离线的 local_dir AutoModelForCausalLM 探针采集
    run_resp = client.post(
        "/api/runs/pytorch-probe",
        json={
            "model_source": "local_dir",
            "model_ref": str(tiny_dir),
            "prompt": "hello latent lab probe",
            "max_new_tokens": 3,
            "dtype": "float32",
            "seed": 42,
            "device": "cpu",
        },
    )
    assert run_resp.status_code == 200
    rid = run_resp.json()["spec"]["id"]
    done_run = _wait_run(client, rid)
    assert done_run["status"]["status"] == "done", done_run.get("stdout_tail")

    # 3. 校验 GQA 展开后的 4 个查询头及第 1 层第 3 号头因果概率矩阵
    ov = client.get(f"/api/runs/{rid}/probe/overview").json()
    assert ov["model"]["n_layer"] == 2
    assert ov["model"]["n_head"] == 4
    assert ov["model"]["d_model"] == 32
    assert ov["prompt_len"] >= 4
    assert 1 <= ov["generated_len"] <= 3
    assert [item["name"] for item in ov["layer_activations"]] == ["embed", "L0", "L1"]

    att_resp = client.get(f"/api/runs/{rid}/probe/attention?layer=1&head=3")
    assert att_resp.status_code == 200
    att = att_resp.json()
    assert att["layer"] == 1
    assert att["head"] == 3
    assert att["n_layer"] == 2
    assert att["n_head"] == 4
    _assert_causal_attention_matrix(att["matrix"], ov["total_len"])

    app.state.store.db.close()


def test_probe_hf_mirror_config_persistence(tmp_path: Path):
    data_dir = tmp_path / "lab_data"
    cache_path = str(tmp_path / "hf_cache")

    app1 = create_app(data_dir)
    client1 = TestClient(app1)

    init_cfg = client1.get("/api/probe/config").json()
    assert any(p["repo_id"] == "Qwen/Qwen3-0.6B" for p in init_cfg["presets"])
    assert init_cfg["transformers"]["available"] is True

    # 先写入自定义镜像与缓存目录，再切回 https://hf-mirror.com，验证持久化落盘
    upd1 = client1.post(
        "/api/probe/config",
        json={"hf_endpoint": "https://mirror.example.org/", "cache_dir": cache_path},
    )
    assert upd1.status_code == 200
    assert upd1.json()["hf_endpoint"] == "https://mirror.example.org"
    assert upd1.json()["cache_dir"] == cache_path

    upd2 = client1.post("/api/probe/config", json={"hf_endpoint": "https://hf-mirror.com"})
    assert upd2.status_code == 200
    assert upd2.json()["hf_endpoint"] == "https://hf-mirror.com"
    assert upd2.json()["cache_dir"] == cache_path
    app1.state.store.db.close()

    # 重启新应用实例，确认 settings.json 持久化生效
    app2 = create_app(data_dir)
    client2 = TestClient(app2)
    reloaded_cfg = client2.get("/api/probe/config").json()
    assert reloaded_cfg["hf_endpoint"] == "https://hf-mirror.com"
    assert reloaded_cfg["cache_dir"] == cache_path
    app2.state.store.db.close()
