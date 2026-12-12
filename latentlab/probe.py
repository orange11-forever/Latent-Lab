"""链路 B（推理内部探针）：独立子进程运行的 PyTorch 层激活与注意力采集器。

支持三种权重来源：
1. local_dir     : 本机 HuggingFace 格式权重文件夹（含 config.json 与 .safetensors/.bin/.pt）
2. hf_hub        : 按 HuggingFace 模型名自动拉取/读取缓存（支持自定义 HF 镜像源如 https://hf-mirror.com）
3. char_snapshot : Latent Lab 自训练产出的 CharTransformer 快照（artifacts/snap_*.pt）

严格边界：
- 产出的运行记录固定为 source="pytorch", kind="inference"，绝不挂载或合并到 Ollama 记录上。
- 固定以 eager attention 模式运行以确保返回真实注意力权重矩阵，并在配置与概览中明确记录解释边界。
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .checkpoints import load_weights, training_corpus
from .experiments import supported_probe_dtypes
from .jobs import ProcessManager, exclusive_worker
from .probe_tensors import (
    EPISTEMIC_NOTICE, TENSOR_FILES, estimate_capture, read_attention_slice, read_probe_overview,
    read_token_drilldown, save_tensors,
)
from .replay import archived_snapshot
from .store import RunWriter, read_json, write_json

DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
PRESET_HF_MODELS: list[dict[str, str]] = [
    {
        "repo_id": "Qwen/Qwen3-0.6B",
        "name": "Qwen3-0.6B（约 1.2GB FP16）",
        "description": "通义千问 Qwen3 轻量模型，28 层，适合 8GB 显存做完整层激活与注意力下钻",
    },
    {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "name": "Qwen2.5-0.5B-Instruct（约 1.0GB FP16）",
        "description": "通义千问 0.5B 指令模型，24 层 × 14 查询头，加载迅速",
    },
    {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "name": "Qwen2.5-1.5B-Instruct（约 3.1GB FP16）",
        "description": "通义千问 1.5B 指令模型，28 层，适合较短输入深度观察",
    },
    {
        "repo_id": "gpt2",
        "name": "GPT-2 Small（124M 参数）",
        "description": "经典 12 层 × 12 头因果 Transformer，结构规整",
    },
]


def transformers_status() -> dict[str, Any]:
    try:
        import transformers  # noqa: PLC0415

        return {"available": True, "version": transformers.__version__}
    except Exception as e:  # noqa: BLE001
        return {"available": False, "error": str(e)}


def validate_local_model_dir(path_str: str) -> dict[str, Any]:
    """校验本地 HuggingFace 权重目录并生成可复现指纹。"""
    cleaned = (path_str or "").strip()
    if not cleaned:
        raise ValueError("请提供本地模型文件夹路径")

    p = Path(cleaned).expanduser().resolve()
    if not p.is_dir():
        raise ValueError(f"路径不存在或不是文件夹：{p}")
    cfg_path = p / "config.json"
    if not cfg_path.is_file():
        raise ValueError(f"文件夹中缺少 config.json：{p}")

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"config.json 不是合法的 JSON：{e}") from e

    weight_files = sorted(
        [
            f
            for f in p.iterdir()
            if f.is_file() and f.suffix in {".safetensors", ".bin", ".pt", ".pth"}
        ],
        key=lambda x: x.name,
    )
    if not weight_files:
        raise ValueError(f"文件夹中未找到权重文件（.safetensors / .bin / .pt）：{p}")

    h = hashlib.sha256()
    # A metadata-only identity cannot distinguish two equally sized training results.
    for path in [cfg_path, *weight_files, *sorted(p.glob("*.index.json"))]:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
        h.update(path.name.encode("utf-8") + b"\0" + digest)

    n_layer = cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers")
    n_head = cfg.get("num_attention_heads") or cfg.get("n_head")
    d_model = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
    return {
        "valid": True,
        "path": str(p),
        "name": p.name,
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures") or [],
        "num_hidden_layers": n_layer,
        "num_attention_heads": n_head,
        "hidden_size": d_model,
        "vocab_size": cfg.get("vocab_size"),
        "weight_files": [w.name for w in weight_files],
        "fingerprint": h.hexdigest()[:16],
        "sha256": h.hexdigest(),
        "context_length": cfg.get("max_position_embeddings") or cfg.get("n_positions"),
    }


def list_char_snapshots(runs_dir: Path) -> list[dict[str, Any]]:
    """列出工作台中所有可用的自训练 CharTransformer 快照。"""
    out: list[dict[str, Any]] = []
    for d in sorted(Path(runs_dir).glob("run-*"), reverse=True):
        spec = read_json(d / "spec.json")
        if not spec or spec.get("source") != "pytorch" or spec.get("kind") != "training":
            continue
        meta = read_json(d / "meta.json", {}) or {}
        art = d / "artifacts"
        if not art.is_dir():
            continue
        for sf in sorted(art.glob("snap_*.pt")):
            tag = sf.stem.replace("snap_", "", 1)
            out.append({
                "run_id": spec["id"],
                "run_label": meta.get("label") or spec["model"]["name"],
                "model_name": spec["model"]["name"],
                "dataset_id": spec["input"]["dataset_id"],
                "snapshot_tag": tag,
                "file": f"artifacts/{sf.name}",
                "size_kb": round(sf.stat().st_size / 1024, 1),
            })
    return out


def build_probe_spec(
    req: dict[str, Any],
    runs_dir: Path,
    default_hf_endpoint: str = DEFAULT_HF_ENDPOINT,
) -> dict[str, Any]:
    """在启动 PyTorch 推理探针前校验并冻结全部实验配置。"""
    from .trainer import torch_status  # noqa: PLC0415

    tst = torch_status()
    if not tst.get("available"):
        raise RuntimeError(tst.get("error", "PyTorch 未安装"))

    prompt = (req.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("输入提示词不能为空")

    model_source = req.get("model_source") or "hf_hub"
    max_seq_len = int(req.get("max_seq_len", 384))
    if max_seq_len < 16 or max_seq_len > 1024:
        raise ValueError("为保护显存与全注意力矩阵存储，max_seq_len 需在 16 ~ 1024 之间")

    max_new_tokens = int(req.get("max_new_tokens", 16))
    if max_new_tokens < 0 or max_new_tokens > 128:
        raise ValueError("max_new_tokens 需在 0 ~ 128 之间")
    if max_new_tokens >= max_seq_len:
        raise ValueError("max_new_tokens 必须小于 max_seq_len，至少保留一个输入 token")

    dtype = req.get("dtype") or "auto"
    if dtype not in {"auto", "float32", "float16", "bfloat16"}:
        raise ValueError("不支持的计算精度")
    seed = int(req.get("seed", 42))
    temperature = float(req.get("temperature", 0.0))
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("温度需为非负有限数值")
    apply_chat_template = bool(req.get("apply_chat_template", False))

    requested_device = req.get("device") or ("cuda" if tst.get("cuda_available") else "cpu")
    if requested_device not in {"cpu", "cuda"}:
        raise ValueError("设备只能为 cpu 或 cuda")
    if requested_device == "cuda" and not tst.get("cuda_available"):
        requested_device = "cpu"

    tf_st = transformers_status()

    if model_source == "local_dir":
        if not tf_st.get("available"):
            raise RuntimeError(f"加载 HuggingFace 权重需要安装 transformers：{tf_st.get('error')}")
        local_info = validate_local_model_dir(req.get("model_ref") or "")
        if req.get("model_sha256") and req["model_sha256"] != local_info["sha256"]:
            raise ValueError("本地权重与基准运行的 SHA-256 指纹不符")
        model_info: dict[str, Any] = {
            "source_type": "local_dir",
            "name": local_info["name"],
            "model_ref": local_info["path"],
            "fingerprint": local_info["fingerprint"],
            "sha256": local_info["sha256"],
            "context_length": local_info["context_length"],
            "model_type": local_info["model_type"],
            "architectures": local_info["architectures"],
            "n_layer": local_info["num_hidden_layers"],
            "n_head": local_info["num_attention_heads"],
            "d_model": local_info["hidden_size"],
        }
    elif model_source == "hf_hub":
        if not tf_st.get("available"):
            raise RuntimeError(f"加载 HuggingFace 权重需要安装 transformers：{tf_st.get('error')}")
        repo_id = (req.get("model_ref") or "").strip()
        if not repo_id:
            raise ValueError("请填写 HuggingFace 模型名（如 Qwen/Qwen2.5-0.5B-Instruct）")
        hf_endpoint = req.get("hf_endpoint")
        if hf_endpoint is None:
            hf_endpoint = default_hf_endpoint
        hf_endpoint = hf_endpoint.strip().rstrip("/")
        model_info = {
            "source_type": "hf_hub",
            "name": repo_id,
            "model_ref": repo_id,
            "revision": (req.get("revision") or "main").strip(),
            "hf_endpoint": hf_endpoint or "https://huggingface.co",
            "cache_dir": (req.get("cache_dir") or "").strip() or None,
        }
    elif model_source == "char_snapshot":
        snap_run_id = (req.get("snapshot_run_id") or "").strip()
        snap_tag = (req.get("snapshot_tag") or "best").strip()
        if snap_tag.startswith("snap_"):
            snap_tag = snap_tag[len("snap_") :]
        if snap_tag.endswith(".pt"):
            snap_tag = snap_tag[:-3]
        if not re.fullmatch(r"run-\d+", snap_run_id) or not re.fullmatch(r"[\w-]+", snap_tag):
            raise ValueError("训练运行编号或快照标记无效")
        parent_dir = Path(runs_dir) / snap_run_id
        parent_spec = read_json(parent_dir / "spec.json")
        if (not parent_spec or parent_spec.get("id") != snap_run_id or
                (parent_spec.get("source"), parent_spec.get("kind")) != ("pytorch", "training")):
            raise ValueError(f"找不到训练运行 {snap_run_id}")
        step = req.get("snapshot_step")
        if step is not None and (type(step) is not int or step < 0):
            raise ValueError("快照步数必须是非负整数")
        modern = "replay" in parent_spec.get("capture", {})
        if step is None or not modern:
            snap_file = parent_dir / "artifacts" / f"snap_{snap_tag}.pt"
            if not snap_file.is_file() or not snap_file.resolve().is_relative_to(parent_dir.resolve()):
                raise ValueError(f"运行 {snap_run_id} 中不存在快照 snap_{snap_tag}.pt")
            saved = load_weights(snap_file, parent_spec, metadata=True)
            if saved.get("tag") != snap_tag or (step is not None and saved["step"] != step):
                raise ValueError("标签文件中的快照已与所选标记或步数不符")
            step = saved["step"]
        recorded_digest = None
        if modern:
            # Resolve a frozen step even after the best alias has advanced.
            snap_file, recorded_digest = archived_snapshot(parent_dir, step, snap_tag)
        try:
            with snap_file.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            raise ValueError("所选权重文件已不可读，请刷新快照列表") from exc
        expected_digest = req.get("snapshot_fingerprint")
        if (recorded_digest is not None and digest != recorded_digest
                or expected_digest is not None and expected_digest not in (digest, digest[:16])):
            raise ValueError("权重 SHA-256 指纹与冻结记录不符，无法复现所选快照")
        model_info = {
            "source_type": "char_snapshot",
            "name": f"{parent_spec['model']['name']}@{snap_run_id}:{snap_tag}",
            "snapshot_run_id": snap_run_id,
            "snapshot_tag": snap_tag,
            "snapshot_step": step,
            "snapshot_path": str(snap_file.resolve()),
            "fingerprint": digest[:16],
            "sha256": digest,
            "context_length": parent_spec["config"]["block_size"],
            "arch": "CharTransformer",
            "n_layer": parent_spec["model"]["n_layer"],
            "n_head": parent_spec["model"]["n_head"],
            "d_model": parent_spec["model"]["d_model"],
            "dataset_id": parent_spec["input"]["dataset_id"],
            "dataset_sha256": parent_spec["input"]["sha256"],
        }
    else:
        raise ValueError(f"未知的权重来源类型：{model_source}")

    return {
        "experiment_version": 2,
        "source": "pytorch",
        "kind": "inference",
        "model": model_info,
        "input": {
            "prompt": prompt,
            "prompt_chars": len(prompt),
            "apply_chat_template": apply_chat_template,
        },
        "config": {
            "max_new_tokens": max_new_tokens,
            "max_seq_len": max_seq_len,
            "temperature": temperature,
            "dtype": dtype,
            "seed": seed,
        },
        "capture": {
            "method": "PyTorch forward hooks + eager attention",
            "attn_implementation": "eager",
            "artifacts": ["artifacts/probe_overview.json", *(f"artifacts/{name}" for name in TENSOR_FILES)],
            "tensor_format": "npy_v1",
            "epistemic_notice": EPISTEMIC_NOTICE,
        },
        "environment": {
            "runtime": "PyTorch",
            "torch_version": tst.get("torch_version"),
            "transformers_version": tf_st.get("version"),
            "cuda_version": tst.get("cuda_version"),
            "requested_device": req.get("device"),
            "device": requested_device,
            "gpu_name": tst.get("gpu_name") if requested_device == "cuda" else None,
        },
    }


class ProbeManager(ProcessManager):
    module = "latentlab.probe"
    label = "推理探针"


class _ProbeCancelled(Exception):
    pass


# ==================== 子进程内部采集实现 ====================


def _synchronized_time(device) -> float:
    if device.type == "cuda":
        import torch

        torch.cuda.synchronize(device)
    return time.perf_counter()


def _prepare_probe(run_dir: Path, w: RunWriter, t0: float, cfg: dict, model: Any, prompt_ids: list[int],
                   *, context: int, layers: int, heads: int, width: int, template: bool,
                   fingerprint: str | None, commit_hash: str | None = None, dropped_chars: int = 0,
                   template_available: bool = False
                   ) -> tuple[list[int], dict]:
    """Budget a complete sequence, reserve space for the prompt and record what actually ran."""
    if (run_dir / "cancel.flag").exists():
        raise _ProbeCancelled
    if not prompt_ids or context < 1:
        raise ValueError("缺少有效的输入 token 或模型上下文")
    limit = min(int(cfg["max_seq_len"]), context)
    max_new = min(int(cfg["max_new_tokens"]), limit - 1)
    effective = prompt_ids[:limit - max_new]
    parameter = next(model.parameters())
    device = parameter.device
    estimate = estimate_capture(layers, heads, width, len(effective) + max_new, parameter.element_size())
    w.event({"type": "capture_estimate", "t": round(time.perf_counter() - t0, 3), **estimate})
    if estimate["tensor_bytes"] > shutil.disk_usage(run_dir).free:
        raise ValueError("磁盘剩余空间不足以保存本次探针张量，请减小序列上限")
    if device.type == "cuda":
        import torch

        free, _ = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if estimate["device_bytes"] > free + cached:
            raise ValueError("可用显存不足以保存本次注意力与激活张量，请减小序列上限")
    resolved = {
        "dtype": str(parameter.dtype).removeprefix("torch."), "device": device.type,
        "fingerprint": fingerprint, "commit_hash": commit_hash, "apply_chat_template": template,
        "chat_template_available": template_available,
        "original_prompt_tokens": len(prompt_ids), "prompt_tokens": len(effective),
        "dropped_chars": dropped_chars, "truncated": len(effective) < len(prompt_ids),
        "input_sha256": hashlib.sha256(json.dumps(effective, separators=(",", ":")).encode()).hexdigest(),
        "max_seq_len": limit, "max_new_tokens": max_new,
    }
    w.status("running", phase="generating")
    return effective, resolved


def _compute_activation_stats(x_2d: np.ndarray, name: str, idx: int) -> dict[str, Any]:
    """x_2d: shape [seq_len, d_model] float32."""
    tok_l2 = np.linalg.norm(x_2d, axis=-1)
    return {
        "index": idx,
        "name": name,
        "mean": round(float(x_2d.mean()), 5),
        "std": round(float(x_2d.std()), 5),
        "rms": round(float(np.sqrt(np.mean(x_2d * x_2d))), 5),
        "l2_norm": round(float(tok_l2.mean()), 4),
        "max_abs": round(float(np.max(np.abs(x_2d))), 4),
        "sparsity": round(float(np.mean(np.abs(x_2d) < 1e-3)), 4),
    }


def _run_char_snapshot_probe(run_dir: Path, spec: dict[str, Any], w: RunWriter, t0: float) -> None:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from .char_model import CharTransformer

    mdl_info = spec["model"]
    cfg = spec["config"]
    inp = spec["input"]

    parent_dir = run_dir.parent / mdl_info["snapshot_run_id"]
    if not parent_dir.is_dir() and mdl_info.get("snapshot_path"):
        frozen = Path(mdl_info["snapshot_path"])
        parent_dir = frozen.parents[2] if frozen.parent.name == "checkpoints" else frozen.parents[1]
    parent_spec = read_json(parent_dir / "spec.json")
    if not parent_spec:
        raise FileNotFoundError(f"找不到训练运行配置：{parent_dir / 'spec.json'}")

    if (parent_spec.get("id") != mdl_info["snapshot_run_id"]
            or (parent_spec.get("source"), parent_spec.get("kind")) != ("pytorch", "training")
            or parent_spec["input"]["sha256"] != mdl_info["dataset_sha256"]):
        raise ValueError("父训练运行与冻结的快照来源不一致")
    snap_path = parent_dir / "artifacts" / f"snap_{mdl_info['snapshot_tag']}.pt"
    if Path(mdl_info["snapshot_path"]).parent.name == "checkpoints":
        snap_path = parent_dir / "artifacts" / "checkpoints" / f"step-{mdl_info['snapshot_step']}.pt"
    if not snap_path.resolve().is_relative_to(parent_dir.resolve()):
        raise ValueError("权重路径超出所选训练运行目录")

    t_load0 = time.perf_counter()
    identity = mdl_info.get("sha256") or mdl_info["fingerprint"]
    ckpt = load_weights(snap_path, parent_spec, fingerprint=identity)
    if "snapshot_step" in mdl_info and ckpt["step"] != mdl_info["snapshot_step"]:
        raise ValueError("权重步数与冻结的快照来源不一致")
    chars = ckpt.get("chars") or sorted(set(training_corpus(parent_dir, parent_spec)["text"]))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    device_str = spec["environment"].get("device") or "cpu"
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    p_mdl = parent_spec["model"]
    p_cfg = parent_spec["config"]
    block_size = int(p_cfg["block_size"])
    d_model = int(p_mdl["d_model"])
    n_layer = int(p_mdl["n_layer"])
    n_head = int(p_mdl["n_head"])

    model = CharTransformer.from_spec(parent_spec).to(device)
    model.restore_weights(ckpt["state_dict"])
    model.eval()
    load_s = _synchronized_time(device) - t_load0
    params_count = sum(p.numel() for p in model.parameters())

    w.event({
        "type": "loaded",
        "t": round(time.perf_counter() - t0, 3),
        "load_s": round(load_s, 4),
        "n_layer": n_layer,
        "n_head": n_head,
        "d_model": d_model,
        "params": params_count,
        "device": str(device),
    })

    raw_prompt = inp["prompt"]
    prompt_ids = [stoi[c] for c in raw_prompt if c in stoi]
    if not prompt_ids:
        raise ValueError("提示词中的字符均不在该训练快照的词表内，请输入与训练语料同语种的字符")

    prompt_ids, resolved = _prepare_probe(
        run_dir, w, t0, cfg, model, prompt_ids, context=block_size, layers=n_layer, heads=n_head,
        width=d_model, template=False, fingerprint=identity, dropped_chars=len(raw_prompt) - len(prompt_ids),
    )
    max_new = resolved["max_new_tokens"]
    prompt_len = len(prompt_ids)

    torch.manual_seed(int(cfg["seed"]))
    cur_ids = list(prompt_ids)
    step_predictions: list[dict[str, Any]] = []
    t_gen0 = time.perf_counter()

    with torch.no_grad():
        total_iters = max(1, max_new)
        for g_step in range(total_iters):
            if (run_dir / "cancel.flag").exists():
                raise _ProbeCancelled
            x = torch.tensor([cur_ids[-block_size:]], dtype=torch.long, device=device)
            logits, _ = model(x)
            last_logits = logits[0, -1, :].float()
            probs = F.softmax(last_logits, dim=-1)
            top_p, top_i = torch.topk(probs, k=min(8, len(chars)))
            cands = [
                {
                    "token_id": int(tid),
                    "text": itos[int(tid)],
                    "prob": round(float(tp), 5),
                    "logit": round(float(last_logits[int(tid)]), 4),
                }
                for tp, tid in zip(top_p.tolist(), top_i.tolist())
            ]
            if max_new == 0:
                step_predictions.append({"step": 0, "chosen_id": None, "chosen_text": None, "candidates": cands})
                break

            temp = float(cfg.get("temperature") or 0.0)
            if temp > 1e-5:
                scaled = F.softmax(last_logits / temp, dim=-1)
                nxt_id = int(torch.multinomial(scaled, num_samples=1).item())
            else:
                nxt_id = int(top_i[0].item())

            cur_ids.append(nxt_id)
            nxt_txt = itos[nxt_id]
            step_predictions.append({
                "step": g_step + 1,
                "chosen_id": nxt_id,
                "chosen_text": nxt_txt,
                "candidates": cands,
            })
            w.event({"type": "chunk", "t": round(time.perf_counter() - t0, 3), "channel": "response", "text": nxt_txt})

        gen_s = _synchronized_time(device) - t_gen0

        # 对完整序列做一次干净的前向采集，拿到全序列层激活与注意力矩阵
        w.status("running", phase="capturing")
        full_x = torch.tensor([cur_ids], dtype=torch.long, device=device)
        t_pf0 = _synchronized_time(device)
        _, states, atts = model.forward_with_states(full_x)
        t_capture = _synchronized_time(device)
        prefill_s = t_capture - t_pf0

    tokens_meta = [
        {
            "index": idx,
            "id": tid,
            "text": itos[tid],
            "raw_token": itos[tid],
            "is_generated": idx >= prompt_len,
        }
        for idx, tid in enumerate(cur_ids)
    ]
    _write_probe_outputs(
        run_dir=run_dir,
        spec=spec,
        w=w,
        t0=t0,
        resolved=resolved,
        t_capture=t_capture,
        model_resolved={
            "name": mdl_info["name"],
            "arch": "CharTransformer",
            "fingerprint": identity,
            "snapshot_step": ckpt.get("step"),
            "n_layer": n_layer,
            "n_head": n_head,
            "d_model": d_model,
            "params": params_count,
            "dtype": resolved["dtype"],
            "device": str(device),
        },
        tokens_meta=tokens_meta,
        prompt_len=prompt_len,
        generated_text="".join(itos[i] for i in cur_ids[prompt_len:]),
        states=[s[0] for s in states],
        attentions=atts,
        step_predictions=step_predictions,
        timing={
            "load_s": round(load_s, 4),
            "probe_forward_s": round(prefill_s, 6),
            "generate_s": round(gen_s, 4),
        },
    )


def _safe_decode(tokenizer: Any, ids: list[int], skip_special_tokens: bool = False) -> str:
    try:
        return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False)
    except TypeError:
        return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def _decode_tokens_cleanly(tokenizer: Any, token_ids: list[int], prompt_len: int) -> list[dict[str, Any]]:
    """逐位置解码 token 显示标签，兼容多字节 UTF-8 BPE 分词。"""
    out: list[dict[str, Any]] = []
    for idx, tid in enumerate(token_ids):
        raw_tok = str(tokenizer.convert_ids_to_tokens(int(tid)))
        decoded = _safe_decode(tokenizer, [int(tid)], skip_special_tokens=False)
        if not decoded or "\ufffd" in decoded:
            label = raw_tok
        else:
            label = decoded
        out.append({
            "index": idx,
            "id": int(tid),
            "text": label,
            "raw_token": raw_tok,
            "is_generated": idx >= prompt_len,
        })
    return out


def _find_transformer_layers(model: Any) -> list[Any]:
    """定位常见因果语言模型架构中的 Transformer 层列表。"""
    for attr_chain in (
        ("model", "layers"),             # Qwen2 / Qwen3 / Llama / Mistral / Gemma
        ("transformer", "h"),            # GPT-2 / Falcon
        ("gpt_neox", "layers"),          # GPT-NeoX / Pythia
        ("model", "decoder", "layers"),  # OPT
        ("transformer", "blocks"),       # MPT / Phi-1
    ):
        cur = model
        ok = True
        for part in attr_chain:
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    raise RuntimeError(f"暂未识别模型 {type(model).__name__} 的层容器属性")


def _run_hf_probe(run_dir: Path, spec: dict[str, Any], w: RunWriter, t0: float) -> None:
    mdl_info = spec["model"]
    cfg = spec["config"]
    inp = spec["input"]

    # 必须在 import transformers / huggingface_hub 之前设置 HF_ENDPOINT 环境变量才生效
    if mdl_info.get("source_type") == "hf_hub" and mdl_info.get("hf_endpoint"):
        os.environ["HF_ENDPOINT"] = mdl_info["hf_endpoint"]
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel  # noqa: PLC0415

    device_str = spec["environment"].get("device") or "cpu"
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    req_dtype = cfg.get("dtype") or "auto"
    choices = supported_probe_dtypes(spec)
    selected_dtype = req_dtype if req_dtype in choices else ("float16" if "float16" in choices else "float32")
    torch_dtype = getattr(torch, selected_dtype)

    model_ref = mdl_info["model_ref"]
    sig_params = inspect.signature(PreTrainedModel.from_pretrained).parameters
    dtype_key = "torch_dtype" if "torch_dtype" in sig_params else "dtype"

    load_kwargs: dict[str, Any] = {
        "attn_implementation": "eager",
        dtype_key: torch_dtype,
        "trust_remote_code": False,
    }
    tok_kwargs: dict[str, Any] = {"trust_remote_code": False}

    t_load0 = time.perf_counter()
    local = mdl_info["source_type"] == "local_dir"
    identity = None
    commit_hash = None
    if local:
        identity = validate_local_model_dir(model_ref)["sha256"]
        if mdl_info.get("sha256") and identity != mdl_info["sha256"]:
            raise ValueError("本地权重已变更，与冻结的 SHA-256 指纹不符")
        load_kwargs["local_files_only"] = True
        tok_kwargs["local_files_only"] = True
    else:
        # Transformers may drop _commit_hash when constructing the model. Resolve the
        # branch once via the Hub snapshot, before either weights or tokenizer are read.
        from huggingface_hub import hf_hub_download

        offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"true", "1", "on", "yes"}
        revision = mdl_info.get("revision") or "main"
        path = Path(hf_hub_download(
            repo_id=model_ref, filename="config.json", revision=revision, cache_dir=mdl_info.get("cache_dir"),
            endpoint=mdl_info.get("hf_endpoint"), local_files_only=offline,
        ))
        # Do not resolve symlinks. The blob filename identifies the config, not the model.
        snapshot = path.parent.name if path.parent.parent.name == "snapshots" else revision
        if re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", snapshot):
            commit_hash = identity = snapshot.lower()
        load_kwargs.update(revision=commit_hash or revision, local_files_only=offline)
        tok_kwargs.update(revision=commit_hash or revision, local_files_only=offline)
        if mdl_info.get("cache_dir"):
            load_kwargs["cache_dir"] = mdl_info["cache_dir"]
            tok_kwargs["cache_dir"] = mdl_info["cache_dir"]

    try:
        model = AutoModelForCausalLM.from_pretrained(model_ref, **load_kwargs)
    except TypeError:
        alt_key = "torch_dtype" if dtype_key == "dtype" else "dtype"
        load_kwargs.pop(dtype_key, None)
        load_kwargs[alt_key] = torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_ref, **load_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(model_ref, **tok_kwargs)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        eos_val = tokenizer.eos_token_id
        tokenizer.pad_token_id = eos_val[0] if isinstance(eos_val, (list, tuple)) else eos_val

    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception:  # noqa: BLE001
            pass

    model.to(device)
    model.eval()
    load_s = _synchronized_time(device) - t_load0

    layers = _find_transformer_layers(model)
    n_layer = len(layers)
    d_model = int(getattr(model.config, "hidden_size", None) or getattr(model.config, "n_embd", 0))
    n_head_cfg = int(getattr(model.config, "num_attention_heads", None) or getattr(model.config, "n_head", 0))
    params_count = sum(p.numel() for p in model.parameters())

    w.event({
        "type": "loaded",
        "t": round(time.perf_counter() - t0, 3),
        "load_s": round(load_s, 4),
        "n_layer": n_layer,
        "n_head": n_head_cfg,
        "d_model": d_model,
        "params": params_count,
        "commit_hash": commit_hash,
        "device": str(device),
    })

    prompt_text = inp["prompt"]
    template_available = bool(getattr(tokenizer, "chat_template", None))
    template_applied = bool(inp.get("apply_chat_template") and template_available)
    if template_applied:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if hasattr(encoded, "get") or isinstance(encoded, dict):
            encoded = encoded["input_ids"]
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        prompt_ids = [int(x) for x in encoded]
    else:
        prompt_ids = [int(x) for x in tokenizer.encode(prompt_text, add_special_tokens=True)]

    if not prompt_ids:
        raise ValueError("分词后 token 序列为空")

    context = int(getattr(model.config, "max_position_embeddings", None)
                  or getattr(model.config, "n_positions", None) or cfg["max_seq_len"])
    prompt_ids, resolved = _prepare_probe(
        run_dir, w, t0, cfg, model, prompt_ids, context=context, layers=n_layer, heads=n_head_cfg,
        width=d_model, template=template_applied, fingerprint=identity, commit_hash=commit_hash,
        template_available=template_available,
    )
    max_new = resolved["max_new_tokens"]
    prompt_len = len(prompt_ids)

    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids = {raw_eos}
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_ids = {int(x) for x in raw_eos if x is not None}
    else:
        eos_ids = set()

    torch.manual_seed(int(cfg["seed"]))
    cur_ids = list(prompt_ids)
    step_predictions: list[dict[str, Any]] = []
    t_gen0 = time.perf_counter()

    with torch.no_grad():
        total_iters = max(1, max_new)
        for g_step in range(total_iters):
            if (run_dir / "cancel.flag").exists():
                raise _ProbeCancelled
            inp_tensor = torch.tensor([cur_ids], dtype=torch.long, device=device)
            attn_mask = torch.ones_like(inp_tensor)
            out = model(
                input_ids=inp_tensor,
                attention_mask=attn_mask,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
            )
            last_logits = out.logits[0, -1, :].float()
            probs = F.softmax(last_logits, dim=-1)
            top_p, top_i = torch.topk(probs, k=min(8, probs.numel()))
            cands = [
                {
                    "token_id": int(tid),
                    "text": _safe_decode(tokenizer, [int(tid)]) or str(tokenizer.convert_ids_to_tokens(int(tid))),
                    "prob": round(float(tp), 5),
                    "logit": round(float(last_logits[int(tid)]), 4),
                }
                for tp, tid in zip(top_p.tolist(), top_i.tolist())
            ]
            if max_new == 0:
                step_predictions.append({"step": 0, "chosen_id": None, "chosen_text": None, "candidates": cands})
                break

            temp = float(cfg.get("temperature") or 0.0)
            if temp > 1e-5:
                scaled = F.softmax(last_logits / temp, dim=-1)
                nxt_id = int(torch.multinomial(scaled, num_samples=1).item())
            else:
                nxt_id = int(top_i[0].item())

            cur_ids.append(nxt_id)
            nxt_txt = _safe_decode(tokenizer, [nxt_id])
            step_predictions.append({
                "step": g_step + 1,
                "chosen_id": nxt_id,
                "chosen_text": nxt_txt,
                "candidates": cands,
            })
            if nxt_txt:
                w.event({"type": "chunk", "t": round(time.perf_counter() - t0, 3), "channel": "response", "text": nxt_txt})
            if nxt_id in eos_ids:
                break

        gen_s = _synchronized_time(device) - t_gen0

        # 对完整序列执行一次挂载 forward hook + output_attentions=True 的精确采集
        w.status("running", phase="capturing")
        hook_states: list[torch.Tensor] = []
        handles = []

        def make_hook():
            def _fn(_mod: Any, _inp: Any, output: Any) -> None:
                if isinstance(output, tuple):
                    h = output[0]
                elif hasattr(output, "last_hidden_state"):
                    h = output.last_hidden_state
                else:
                    h = output
                arr = h[0] if h.ndim == 3 else h
                # Keep device references until the synchronized forward timer has stopped.
                hook_states.append(arr.detach())
            return _fn

        for layer_mod in layers:
            handles.append(layer_mod.register_forward_hook(make_hook()))

        full_inp = torch.tensor([cur_ids], dtype=torch.long, device=device)
        full_mask = torch.ones_like(full_inp)
        try:
            t_pf0 = _synchronized_time(device)
            probe_out = model(
                input_ids=full_inp,
                attention_mask=full_mask,
                use_cache=False,
                output_attentions=True,
                output_hidden_states=True,
            )
            t_capture = _synchronized_time(device)
            prefill_s = t_capture - t_pf0
        finally:
            for h in handles:
                h.remove()

    if not probe_out.attentions:
        raise RuntimeError("模型未返回注意力张量（请确认架构支持 eager attention）")

    actual_n_layer = len(probe_out.attentions)
    actual_n_head = int(probe_out.attentions[0].shape[1])

    # hidden_states[0] 为词向量+位置输入表征，其后与每层 forward hook 输出对齐
    embedding = probe_out.hidden_states[0][0]
    if len(hook_states) == actual_n_layer:
        states = [embedding] + hook_states
    else:
        states = [hs[0] for hs in probe_out.hidden_states[: actual_n_layer + 1]]

    tokens_meta = _decode_tokens_cleanly(tokenizer, cur_ids, prompt_len)
    gen_text = _safe_decode(tokenizer, cur_ids[prompt_len:], skip_special_tokens=False) if len(cur_ids) > prompt_len else ""

    _write_probe_outputs(
        run_dir=run_dir,
        spec=spec,
        w=w,
        t0=t0,
        resolved=resolved,
        t_capture=t_capture,
        model_resolved={
            "name": mdl_info["name"],
            "arch": (getattr(model.config, "architectures", None) or [type(model).__name__])[0],
            "commit_hash": commit_hash,
            "fingerprint": identity,
            "n_layer": actual_n_layer,
            "n_head": actual_n_head,
            "d_model": int(embedding.shape[-1]),
            "params": params_count,
            "dtype": resolved["dtype"],
            "device": str(device),
        },
        tokens_meta=tokens_meta,
        prompt_len=prompt_len,
        generated_text=gen_text,
        states=states,
        attentions=probe_out.attentions,
        step_predictions=step_predictions,
        timing={
            "load_s": round(load_s, 4),
            "probe_forward_s": round(prefill_s, 6),
            "generate_s": round(gen_s, 4),
        },
    )


def _write_probe_outputs(
    *,
    run_dir: Path,
    spec: dict[str, Any],
    w: RunWriter,
    t0: float,
    t_capture: float,
    resolved: dict[str, Any],
    model_resolved: dict[str, Any],
    tokens_meta: list[dict[str, Any]],
    prompt_len: int,
    generated_text: str,
    states: list,
    attentions: Any,
    step_predictions: list[dict[str, Any]],
    timing: dict[str, float],
) -> None:
    layer_activations: list[dict[str, Any]] = []
    token_norms_list: list[np.ndarray] = []

    for idx, state in enumerate(states):
        st_arr = state.detach().cpu().float().numpy()
        if not np.isfinite(st_arr).all():
            raise ValueError(f"第 {idx} 层激活含有无效数值")
        lname = "embed" if idx == 0 else f"L{idx - 1}"
        layer_activations.append(_compute_activation_stats(st_arr, lname, idx))
        token_norms_list.append(np.linalg.norm(st_arr, axis=-1))

    token_norms_np = np.stack(token_norms_list, axis=0).astype(np.float32)  # [L+1, S]

    art_dir = run_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    def cpu_layers():
        for attention in attentions:
            if (run_dir / "cancel.flag").exists():
                raise _ProbeCancelled
            yield attention[0].detach().cpu().float().numpy()

    shape = (model_resolved["n_layer"], model_resolved["n_head"], len(tokens_meta))
    head_summary, tensor_bytes = save_tensors(art_dir, cpu_layers(), shape, token_norms_np)
    end = time.perf_counter()
    timing.update(capture_s=round(end - t_capture, 6), total_s=round(end - t0, 6))

    overview = {
        "run_id": spec["id"],
        "source": "pytorch",
        "kind": "inference",
        "model": model_resolved,
        "resolved": resolved, "tensor_bytes": tensor_bytes, "tensor_format": "npy_v1",
        "timing_method": "cuda_synchronized" if resolved["device"] == "cuda" else "perf_counter",
        "prompt_len": prompt_len,
        "total_len": len(tokens_meta),
        "generated_len": len(tokens_meta) - prompt_len,
        "generated_text": generated_text,
        "tokens": tokens_meta,
        "timing": timing,
        "layer_activations": layer_activations,
        "head_summary": head_summary,
        "step_predictions": step_predictions,
        "epistemic_notice": EPISTEMIC_NOTICE,
    }
    write_json(art_dir / "probe_overview.json", overview)

    peak_layer = max(layer_activations, key=lambda x: x["l2_norm"])
    w.event({
        "type": "final",
        "t": round(time.perf_counter() - t0, 3),
        "stats": {
            "resolved": resolved, "capture_s": timing["capture_s"], "tensor_bytes": tensor_bytes,
            "n_layer": model_resolved["n_layer"],
            "n_head": model_resolved["n_head"],
            "d_model": model_resolved["d_model"],
            "params": model_resolved["params"],
            "prompt_tokens": prompt_len,
            "generated_tokens": len(tokens_meta) - prompt_len,
            "total_tokens": len(tokens_meta),
            "load_s": timing["load_s"],
            "probe_forward_s": timing["probe_forward_s"],
            "generate_s": timing["generate_s"],
            "total_s": timing["total_s"],
            "peak_activation_layer": peak_layer["name"],
            "peak_activation_l2": peak_layer["l2_norm"],
        },
    })
    w.status("done")


@exclusive_worker
def _run_subprocess(run_dir: Path) -> int:
    w = RunWriter(run_dir)
    spec = read_json(run_dir / "spec.json")
    if not spec:
        w.status("failed", error="缺少 spec.json")
        w.close()
        return 1

    t0 = time.perf_counter()
    try:
        w.status("running", phase="loading")
        w.event({"type": "start", "t": 0.0, "wall": time.time()})
        src_type = (spec.get("model") or {}).get("source_type")
        if src_type == "char_snapshot":
            _run_char_snapshot_probe(run_dir, spec, w, t0)
        else:
            _run_hf_probe(run_dir, spec, w, t0)
        w.close()
        return 0
    except _ProbeCancelled:
        w.event({"type": "error", "status": "cancelled", "message": "用户取消",
                 "t": round(time.perf_counter() - t0, 3)})
        w.status("cancelled")
        w.close()
        return 0
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        w.event({"type": "error", "t": round(time.perf_counter() - t0, 3), "message": msg})
        w.status("failed", error=msg)
        w.close()
        return 1


if __name__ == "__main__":
    sys.exit(_run_subprocess(Path(sys.argv[1])))
