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
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .corpus import load_corpus
from .store import TERMINAL, RunWriter, read_json, write_json

DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
EPISTEMIC_NOTICE = (
    "注意力热力图与层激活仅展示本次 PyTorch 运行的内部数值分布："
    "既不代表 Ollama 同名模型的内部状态，也不能单凭权重高低断言模型给出某答案的因果原因。"
)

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
    h.update(cfg_path.read_bytes())
    for wf in weight_files:
        st = wf.stat()
        h.update(f"{wf.name}:{st.st_size};".encode("utf-8"))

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

    dtype = req.get("dtype") or "auto"
    seed = int(req.get("seed", 42))
    temperature = float(req.get("temperature", 0.0))
    apply_chat_template = bool(req.get("apply_chat_template", False))

    requested_device = req.get("device") or ("cuda" if tst.get("cuda_available") else "cpu")
    if requested_device == "cuda" and not tst.get("cuda_available"):
        requested_device = "cpu"

    tf_st = transformers_status()

    if model_source == "local_dir":
        if not tf_st.get("available"):
            raise RuntimeError(f"加载 HuggingFace 权重需要安装 transformers：{tf_st.get('error')}")
        local_info = validate_local_model_dir(req.get("model_ref") or "")
        model_info: dict[str, Any] = {
            "source_type": "local_dir",
            "name": local_info["name"],
            "model_ref": local_info["path"],
            "fingerprint": local_info["fingerprint"],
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
        parent_dir = Path(runs_dir) / snap_run_id
        parent_spec = read_json(parent_dir / "spec.json")
        if not parent_spec or parent_spec.get("kind") != "training":
            raise ValueError(f"找不到训练运行 {snap_run_id}")
        snap_file = parent_dir / "artifacts" / f"snap_{snap_tag}.pt"
        if not snap_file.is_file():
            raise ValueError(f"运行 {snap_run_id} 中不存在快照 snap_{snap_tag}.pt")
        snap_sha = hashlib.sha256(snap_file.read_bytes()).hexdigest()[:16]
        model_info = {
            "source_type": "char_snapshot",
            "name": f"{parent_spec['model']['name']}@{snap_run_id}:{snap_tag}",
            "snapshot_run_id": snap_run_id,
            "snapshot_tag": snap_tag,
            "snapshot_path": str(snap_file.resolve()),
            "fingerprint": snap_sha,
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
            "artifacts": ["artifacts/probe_overview.json", "artifacts/probe_tensors.npz"],
            "epistemic_notice": EPISTEMIC_NOTICE,
        },
        "environment": {
            "runtime": "PyTorch",
            "torch_version": tst.get("torch_version"),
            "transformers_version": tf_st.get("version"),
            "cuda_version": tst.get("cuda_version"),
            "device": requested_device,
            "gpu_name": tst.get("gpu_name") if requested_device == "cuda" else None,
        },
    }


class ProbeManager:
    """管理独立 PyTorch 推理探针子进程的生命周期与异常退出巡检。"""

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)
        self._procs: dict[str, tuple[subprocess.Popen, Path, Any]] = {}
        self._lock = threading.Lock()
        threading.Thread(target=self._reaper, daemon=True).start()

    def start(self, run_dir: Path, spec: dict[str, Any]) -> None:
        run_dir = Path(run_dir)
        log_fp = open(run_dir / "stdout.log", "a", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-m", "latentlab.probe", str(run_dir)],
            cwd=str(self.project_root),
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
        with self._lock:
            self._procs[spec["id"]] = (proc, run_dir, log_fp)

    def cancel(self, rid: str, run_dir: Path) -> bool:
        (Path(run_dir) / "cancel.flag").write_text("1", encoding="utf-8")
        with self._lock:
            entry = self._procs.get(rid)
        if entry:
            proc, _, _ = entry
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
            return True
        st = read_json(Path(run_dir) / "status.json", {}) or {}
        if st.get("status") not in TERMINAL:
            st["status"] = "cancelled"
            write_json(Path(run_dir) / "status.json", st)
            return True
        return False

    def _reaper(self) -> None:
        while True:
            time.sleep(0.5)
            with self._lock:
                items = list(self._procs.items())
            for rid, (proc, run_dir, log_fp) in items:
                rc = proc.poll()
                if rc is None:
                    continue
                log_fp.close()
                with self._lock:
                    self._procs.pop(rid, None)
                st = read_json(run_dir / "status.json", {}) or {}
                if st.get("status") not in TERMINAL:
                    tail = ""
                    log_path = run_dir / "stdout.log"
                    if log_path.exists():
                        tail = log_path.read_text(encoding="utf-8", errors="replace")[-300:].strip()
                    msg = f"推理探针子进程异常退出（退出码 {rc}）" + (f"：{tail}" if tail else "")
                    w = RunWriter(run_dir)
                    w.event({"type": "error", "t": 0.0, "message": msg})
                    w.status("failed", error=msg, exit_code=rc)
                    w.close()


# ==================== 按需读取探针产物的切片查询函数 ====================


def read_probe_overview(run_dir: Path) -> dict[str, Any]:
    ov = read_json(Path(run_dir) / "artifacts" / "probe_overview.json")
    if not ov:
        raise FileNotFoundError("该运行尚未生成推理探针概览数据（可能仍在加载/采集中，或已失败）")
    return ov


def read_attention_slice(run_dir: Path, layer: int, head: int) -> dict[str, Any]:
    ov = read_probe_overview(run_dir)
    npz_path = Path(run_dir) / "artifacts" / "probe_tensors.npz"
    if not npz_path.is_file():
        raise FileNotFoundError("找不到注意力张量文件 probe_tensors.npz")

    with np.load(npz_path) as data:
        att = data["attention"]  # [n_layer, n_head, seq_len, seq_len]
        n_layer, n_head, seq_len, _ = att.shape
        if not (0 <= layer < n_layer):
            raise ValueError(f"layer 越界：应在 0 ~ {n_layer - 1} 之间")
        if not (0 <= head < n_head):
            raise ValueError(f"head 越界：应在 0 ~ {n_head - 1} 之间")
        mat = np.round(att[layer, head].astype(np.float32), 6).tolist()

    return {
        "layer": layer,
        "head": head,
        "n_layer": n_layer,
        "n_head": n_head,
        "seq_len": seq_len,
        "tokens": ov["tokens"],
        "head_stats": ov["head_summary"][layer][head],
        "matrix": mat,
        "epistemic_notice": EPISTEMIC_NOTICE,
    }


def read_token_drilldown(run_dir: Path, pos: int, layer: int | None = None) -> dict[str, Any]:
    ov = read_probe_overview(run_dir)
    npz_path = Path(run_dir) / "artifacts" / "probe_tensors.npz"
    if not npz_path.is_file():
        raise FileNotFoundError("找不到注意力张量文件 probe_tensors.npz")

    tokens = ov["tokens"]
    total_len = len(tokens)
    if not (0 <= pos < total_len):
        raise ValueError(f"token 位置越界：应在 0 ~ {total_len - 1} 之间")

    with np.load(npz_path) as data:
        att = data["attention"].astype(np.float32)  # [L, H, S, S]
        tnorms = data["token_norms"].astype(np.float32)  # [L+1, S]

    n_layer, n_head, _, _ = att.shape
    sel_layer = n_layer - 1 if layer is None else layer
    if not (0 <= sel_layer < n_layer):
        raise ValueError(f"layer 越界：应在 0 ~ {n_layer - 1} 之间")

    # 计算在查询位置 pos 上，每一层每个头的归一化注意力熵
    denom = math.log(pos + 1) if pos > 0 else 1.0
    pos_head_entropies: list[list[float]] = []
    for li in range(n_layer):
        row_h: list[float] = []
        for hi in range(n_head):
            p = np.clip(att[li, hi, pos, : pos + 1], 1e-12, 1.0)
            ent = float(-np.sum(p * np.log(p)))
            row_h.append(round(ent / denom if pos > 0 else 0.0, 4))
        pos_head_entropies.append(row_h)

    # 后续位置 q > pos 回看当前 token pos 的平均权重（按层）
    incoming_by_layer: list[float] = []
    for li in range(n_layer):
        if pos < total_len - 1:
            inc = float(att[li, :, pos + 1 :, pos].mean())
        else:
            inc = 0.0
        incoming_by_layer.append(round(inc, 5))

    # 选定层各注意力头从 pos 分配给 0..pos 的权重
    heads_at_layer = np.round(att[sel_layer, :, pos, : pos + 1], 6).tolist()

    return {
        "pos": pos,
        "token": tokens[pos],
        "tokens_up_to_pos": tokens[: pos + 1],
        "layer_norms": np.round(tnorms[:, pos], 4).tolist(),
        "layer_labels": [item["name"] for item in ov["layer_activations"]],
        "head_entropies_at_pos": pos_head_entropies,
        "incoming_mass_by_layer": incoming_by_layer,
        "selected_layer": sel_layer,
        "heads_weights_at_layer": heads_at_layer,
        "epistemic_notice": EPISTEMIC_NOTICE,
    }


# ==================== 子进程内部采集实现 ====================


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


def _compute_head_summary(att_4d: np.ndarray) -> list[list[dict[str, float]]]:
    """att_4d: [n_layer, n_head, seq_len, seq_len] float32."""
    n_layer, n_head, seq_len, _ = att_4d.shape
    summary: list[list[dict[str, float]]] = []
    for li in range(n_layer):
        l_list: list[dict[str, float]] = []
        for hi in range(n_head):
            mat = att_4d[li, hi]
            ents = []
            norm_ents = []
            for q in range(1, seq_len):
                p = np.clip(mat[q, : q + 1], 1e-12, 1.0)
                ent = float(-np.sum(p * np.log(p)))
                ents.append(ent)
                norm_ents.append(ent / math.log(q + 1))
            bos_mass = float(mat[:, 0].mean())
            prev_mass = float(np.mean([mat[q, q - 1] for q in range(1, seq_len)])) if seq_len > 1 else 0.0
            self_mass = float(np.mean(np.diag(mat)))
            l_list.append({
                "entropy": round(float(np.mean(ents)) if ents else 0.0, 4),
                "norm_entropy": round(float(np.mean(norm_ents)) if norm_ents else 0.0, 4),
                "bos_mass": round(bos_mass, 4),
                "prev_mass": round(prev_mass, 4),
                "self_mass": round(self_mass, 4),
            })
        summary.append(l_list)
    return summary


def _run_char_snapshot_probe(run_dir: Path, spec: dict[str, Any], w: RunWriter, t0: float) -> None:
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    mdl_info = spec["model"]
    cfg = spec["config"]
    inp = spec["input"]

    parent_dir = run_dir.parent / mdl_info["snapshot_run_id"]
    if not parent_dir.is_dir() and mdl_info.get("snapshot_path"):
        parent_dir = Path(mdl_info["snapshot_path"]).parent.parent
    parent_spec = read_json(parent_dir / "spec.json")
    if not parent_spec:
        raise FileNotFoundError(f"找不到训练运行配置：{parent_dir / 'spec.json'}")

    if parent_spec["input"]["dataset_id"] == "custom" and (parent_dir / "corpus.txt").exists():
        corpus = load_corpus("custom", file_path=str(parent_dir / "corpus.txt"))
    else:
        corpus = load_corpus(parent_spec["input"]["dataset_id"])

    snap_path = parent_dir / "artifacts" / f"snap_{mdl_info['snapshot_tag']}.pt"
    if not snap_path.is_file():
        snap_path = Path(mdl_info["snapshot_path"])

    t_load0 = time.perf_counter()
    ckpt = torch.load(snap_path, map_location="cpu", weights_only=False)
    chars = list(ckpt.get("chars") or sorted(set(corpus["text"])))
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

    class ProbeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = d_model // n_head
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.register_buffer(
                "mask",
                torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
            )
            self.last_att: torch.Tensor | None = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            qkv = self.qkv(x).view(B, T, 3, n_head, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            self.last_att = att.detach()
            y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
            return self.proj(y)

    class ProbeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = ProbeAttn()
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
                nn.Dropout(0.0),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x

    class ProbeCharTF(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok_emb = nn.Embedding(len(chars), d_model)
            self.pos_emb = nn.Embedding(block_size, d_model)
            self.blocks = nn.ModuleList([ProbeBlock() for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, len(chars), bias=False)

        def forward_with_states(self, idx: torch.Tensor):
            B, T = idx.shape
            pos = torch.arange(0, T, device=idx.device)
            h = self.tok_emb(idx) + self.pos_emb(pos)
            states = [h.detach()]
            for blk in self.blocks:
                h = blk(h)
                states.append(h.detach())
            logits = self.head(self.ln_f(h))
            atts = [blk.attn.last_att for blk in self.blocks]
            return logits, states, atts

    model = ProbeCharTF().to(device)
    state_float = {k: v.float() for k, v in ckpt["state_dict"].items()}
    for i in range(n_layer):
        mk = f"blocks.{i}.attn.mask"
        if mk not in state_float:
            state_float[mk] = model.blocks[i].attn.mask
    model.load_state_dict(state_float, strict=True)
    model.eval()
    load_s = time.perf_counter() - t_load0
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

    max_limit = min(block_size, int(cfg["max_seq_len"]))
    max_new = min(int(cfg["max_new_tokens"]), max(0, max_limit - 1))
    prompt_ids = prompt_ids[: max_limit - max_new]
    prompt_len = len(prompt_ids)

    torch.manual_seed(int(cfg["seed"]))
    cur_ids = list(prompt_ids)
    step_predictions: list[dict[str, Any]] = []
    t_gen0 = time.perf_counter()

    with torch.no_grad():
        total_iters = max(1, max_new)
        for g_step in range(total_iters):
            if (run_dir / "cancel.flag").exists():
                raise RuntimeError("用户已取消推理探针运行")
            x = torch.tensor([cur_ids[-block_size:]], dtype=torch.long, device=device)
            logits, _, _ = model.forward_with_states(x)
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

        gen_s = time.perf_counter() - t_gen0

        # 对完整序列做一次干净的前向采集，拿到全序列层激活与注意力矩阵
        t_pf0 = time.perf_counter()
        full_x = torch.tensor([cur_ids], dtype=torch.long, device=device)
        _, states, atts = model.forward_with_states(full_x)
        prefill_s = time.perf_counter() - t_pf0

    att_np = np.stack([a[0].cpu().float().numpy() for a in atts], axis=0)  # [L, H, S, S]
    states_np = [s[0].cpu().float().numpy() for s in states]  # (L+1) x [S, D]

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
        model_resolved={
            "name": mdl_info["name"],
            "arch": "CharTransformer",
            "fingerprint": mdl_info["fingerprint"],
            "snapshot_step": ckpt.get("step"),
            "n_layer": n_layer,
            "n_head": n_head,
            "d_model": d_model,
            "params": params_count,
            "dtype": "float32",
            "device": str(device),
        },
        tokens_meta=tokens_meta,
        prompt_len=prompt_len,
        generated_text="".join(itos[i] for i in cur_ids[prompt_len:]),
        states_np=states_np,
        att_np=att_np,
        step_predictions=step_predictions,
        timing={
            "load_s": round(load_s, 4),
            "probe_forward_s": round(prefill_s, 4),
            "generate_s": round(gen_s, 4),
            "total_s": round(time.perf_counter() - t0, 4),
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
    if req_dtype == "float32" or device.type == "cpu":
        torch_dtype = torch.float32
    elif req_dtype == "bfloat16":
        if device.type == "cuda" and hasattr(torch.cuda, "is_bf16_supported") and not torch.cuda.is_bf16_supported():
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float16

    model_ref = mdl_info["model_ref"]
    sig_params = inspect.signature(PreTrainedModel.from_pretrained).parameters
    dtype_key = "dtype" if "dtype" in sig_params else "torch_dtype"

    load_kwargs: dict[str, Any] = {
        "attn_implementation": "eager",
        dtype_key: torch_dtype,
        "trust_remote_code": False,
    }
    tok_kwargs: dict[str, Any] = {"trust_remote_code": False}

    if mdl_info["source_type"] == "local_dir":
        load_kwargs["local_files_only"] = True
        tok_kwargs["local_files_only"] = True
    else:
        if mdl_info.get("revision"):
            load_kwargs["revision"] = mdl_info["revision"]
            tok_kwargs["revision"] = mdl_info["revision"]
        if mdl_info.get("cache_dir"):
            load_kwargs["cache_dir"] = mdl_info["cache_dir"]
            tok_kwargs["cache_dir"] = mdl_info["cache_dir"]

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_ref, **tok_kwargs)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        eos_val = tokenizer.eos_token_id
        tokenizer.pad_token_id = eos_val[0] if isinstance(eos_val, (list, tuple)) else eos_val

    try:
        model = AutoModelForCausalLM.from_pretrained(model_ref, **load_kwargs)
    except TypeError:
        alt_key = "torch_dtype" if dtype_key == "dtype" else "dtype"
        load_kwargs.pop(dtype_key, None)
        load_kwargs[alt_key] = torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_ref, **load_kwargs)

    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception:  # noqa: BLE001
            pass

    model.to(device)
    model.eval()
    load_s = time.perf_counter() - t_load0

    layers = _find_transformer_layers(model)
    n_layer = len(layers)
    d_model = int(getattr(model.config, "hidden_size", None) or getattr(model.config, "n_embd", 0))
    n_head_cfg = int(getattr(model.config, "num_attention_heads", None) or getattr(model.config, "n_head", 0))
    params_count = sum(p.numel() for p in model.parameters())
    commit_hash = getattr(model.config, "_commit_hash", None) or mdl_info.get("fingerprint")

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
    if inp.get("apply_chat_template") and getattr(tokenizer, "chat_template", None):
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

    max_limit = int(cfg["max_seq_len"])
    max_new = int(cfg["max_new_tokens"])
    if len(prompt_ids) + max_new > max_limit:
        prompt_ids = prompt_ids[: max(1, max_limit - max_new)]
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
                raise RuntimeError("用户已取消推理探针运行")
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

        gen_s = time.perf_counter() - t_gen0

        # 对完整序列执行一次挂载 forward hook + output_attentions=True 的精确采集
        hook_states: list[np.ndarray] = []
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
                hook_states.append(arr.detach().float().cpu().numpy())
            return _fn

        for layer_mod in layers:
            handles.append(layer_mod.register_forward_hook(make_hook()))

        t_pf0 = time.perf_counter()
        full_inp = torch.tensor([cur_ids], dtype=torch.long, device=device)
        full_mask = torch.ones_like(full_inp)
        probe_out = model(
            input_ids=full_inp,
            attention_mask=full_mask,
            use_cache=False,
            output_attentions=True,
            output_hidden_states=True,
        )
        prefill_s = time.perf_counter() - t_pf0

        for h in handles:
            h.remove()

    if not probe_out.attentions:
        raise RuntimeError("模型未返回注意力张量（请确认架构支持 eager attention）")

    att_list = [a[0].detach().float().cpu().numpy() for a in probe_out.attentions]
    att_np = np.nan_to_num(np.stack(att_list, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
    actual_n_layer = int(att_np.shape[0])
    actual_n_head = int(att_np.shape[1])

    # hidden_states[0] 为词向量+位置输入表征，其后与每层 forward hook 输出对齐
    emb_np = probe_out.hidden_states[0][0].detach().float().cpu().numpy()
    if len(hook_states) == actual_n_layer:
        states_np = [emb_np] + hook_states
    else:
        states_np = [hs[0].detach().float().cpu().numpy() for hs in probe_out.hidden_states[: actual_n_layer + 1]]

    tokens_meta = _decode_tokens_cleanly(tokenizer, cur_ids, prompt_len)
    gen_text = _safe_decode(tokenizer, cur_ids[prompt_len:], skip_special_tokens=False) if len(cur_ids) > prompt_len else ""

    _write_probe_outputs(
        run_dir=run_dir,
        spec=spec,
        w=w,
        t0=t0,
        model_resolved={
            "name": mdl_info["name"],
            "arch": (getattr(model.config, "architectures", None) or [type(model).__name__])[0],
            "commit_hash": commit_hash,
            "fingerprint": mdl_info.get("fingerprint") or commit_hash,
            "n_layer": actual_n_layer,
            "n_head": actual_n_head,
            "d_model": int(emb_np.shape[-1]),
            "params": params_count,
            "dtype": str(torch_dtype).replace("torch.", ""),
            "device": str(device),
        },
        tokens_meta=tokens_meta,
        prompt_len=prompt_len,
        generated_text=gen_text,
        states_np=states_np,
        att_np=att_np,
        step_predictions=step_predictions,
        timing={
            "load_s": round(load_s, 4),
            "probe_forward_s": round(prefill_s, 4),
            "generate_s": round(gen_s, 4),
            "total_s": round(time.perf_counter() - t0, 4),
        },
    )


def _write_probe_outputs(
    *,
    run_dir: Path,
    spec: dict[str, Any],
    w: RunWriter,
    t0: float,
    model_resolved: dict[str, Any],
    tokens_meta: list[dict[str, Any]],
    prompt_len: int,
    generated_text: str,
    states_np: list[np.ndarray],
    att_np: np.ndarray,
    step_predictions: list[dict[str, Any]],
    timing: dict[str, float],
) -> None:
    layer_activations: list[dict[str, Any]] = []
    token_norms_list: list[np.ndarray] = []

    for idx, st_arr in enumerate(states_np):
        lname = "embed" if idx == 0 else f"L{idx - 1}"
        layer_activations.append(_compute_activation_stats(st_arr, lname, idx))
        token_norms_list.append(np.linalg.norm(st_arr, axis=-1))

    token_norms_np = np.stack(token_norms_list, axis=0).astype(np.float32)  # [L+1, S]
    head_summary = _compute_head_summary(att_np)

    art_dir = run_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        art_dir / "probe_tensors.npz",
        attention=att_np.astype(np.float16),
        token_norms=token_norms_np,
    )

    overview = {
        "run_id": spec["id"],
        "source": "pytorch",
        "kind": "inference",
        "model": model_resolved,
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


def _run_subprocess(run_dir: Path) -> int:
    w = RunWriter(run_dir)
    spec = read_json(run_dir / "spec.json")
    if not spec:
        w.status("failed", error="缺少 spec.json")
        w.close()
        return 1

    t0 = time.perf_counter()
    try:
        w.status("running")
        w.event({"type": "start", "t": 0.0, "wall": time.time()})
        src_type = (spec.get("model") or {}).get("source_type")
        if src_type == "char_snapshot":
            _run_char_snapshot_probe(run_dir, spec, w, t0)
        else:
            _run_hf_probe(run_dir, spec, w, t0)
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
