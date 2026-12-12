"""Stream attention in [layer, head, query, key] order and read only the requested slice."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .store import read_json

EPISTEMIC_NOTICE = (
    "注意力热力图与层激活仅展示本次 PyTorch 运行的内部数值分布："
    "既不代表 Ollama 同名模型的内部状态，也不能单凭权重高低断言模型给出某答案的因果原因。"
)
ATTENTION = "probe_attention.npy"
NORMS = "probe_token_norms.npy"
METRICS = "probe_token_metrics.npy"
TENSOR_FILES = (ATTENTION, NORMS, METRICS)


def estimate_capture(layers: int, heads: int, width: int, length: int, element_size: int) -> dict:
    """Additional dense tensors only. Model weights and transient kernels aren't included."""
    attention = layers * heads * length * length
    states = (layers + 1) * length * width
    metrics = (layers + 1) * length + layers * length * (heads + 1)
    return {
        "tensor_bytes": 2 * attention + 4 * metrics + 512 * len(TENSOR_FILES),
        "device_bytes": element_size * (attention + states),
    }


def _statistics(matrix: np.ndarray) -> tuple[dict, np.ndarray]:
    length = matrix.shape[0]
    probs = np.clip(matrix, 1.e-12, 1.)
    entropy = -np.tril(probs * np.log(probs)).sum(axis=1)
    norm = np.zeros(length, dtype=np.float32)
    if length > 1:
        norm[1:] = entropy[1:] / np.log(np.arange(2, length + 1))
    return {
        "entropy": round(float(entropy[1:].mean()), 4) if length > 1 else 0.,
        "norm_entropy": round(float(norm[1:].mean()), 4) if length > 1 else 0.,
        "bos_mass": round(float(matrix[:, 0].mean()), 4),
        "prev_mass": round(float(matrix.diagonal(-1).mean()), 4) if length > 1 else 0.,
        "self_mass": round(float(matrix.diagonal().mean()), 4),
    }, norm


def save_tensors(folder: Path, layers: Iterable[np.ndarray], shape: tuple[int, int, int],
                 token_norms: np.ndarray) -> tuple[list[list[dict]], int]:
    """Stream one layer at a time. Cache per-token aggregates to avoid strided column scans."""
    n_layer, n_head, length = shape
    if tuple(token_norms.shape) != (n_layer + 1, length):
        raise ValueError("层激活长度与注意力不一致")
    summary = []
    metrics = np.empty((length, n_layer, n_head + 1), dtype=np.float32)
    pending = [folder / (name + ".tmp") for name in TENSOR_FILES]
    try:
        with pending[0].open("wb") as stream:
            np.lib.format.write_array_header_1_0(stream, {
                "descr": np.dtype(np.float16).str, "fortran_order": False,
                "shape": (n_layer, n_head, length, length),
            })
            for li, layer in enumerate(layers):
                if li >= n_layer or layer.shape != (n_head, length, length):
                    raise ValueError("各层注意力张量形状不一致")
                heads = []
                incoming = np.zeros(length, dtype=np.float64)
                for hi, raw in enumerate(layer):
                    if not np.isfinite(raw).all():
                        raise ValueError(f"第 {li} 层 H{hi} 注意力含有无效数值")
                    stored = np.ascontiguousarray(raw, dtype=np.float16)
                    stream.write(memoryview(stored).cast("B"))
                    matrix = stored.astype(np.float32)
                    stats, metrics[:, li, hi] = _statistics(matrix)
                    heads.append(stats)
                    incoming += np.tril(matrix, -1).sum(axis=0, dtype=np.float64)
                incoming[:-1] /= n_head * np.arange(length - 1, 0, -1)
                metrics[:, li, -1] = incoming
                summary.append(heads)
            if len(summary) != n_layer:
                raise ValueError("采集的注意力层数与模型不一致")
        for path, array in zip(pending[1:], (token_norms, metrics)):
            with path.open("wb") as f:
                np.save(f, array, allow_pickle=False)
        for path, name in zip(pending, TENSOR_FILES):
            path.replace(folder / name)
    finally:
        for path in pending:
            path.unlink(missing_ok=True)
    return summary, sum((folder / name).stat().st_size for name in TENSOR_FILES)


def read_probe_overview(run_dir: Path) -> dict:
    ov = read_json(Path(run_dir) / "artifacts" / "probe_overview.json")
    if not ov:
        raise FileNotFoundError("该运行尚未生成推理探针概览数据（可能仍在加载/采集中，或已失败）")
    return {**ov, "run_id": Path(run_dir).name}


def _array(folder: Path, name: str, legacy_key: str, shape: tuple) -> np.ndarray:
    if (folder / ATTENTION).is_file():
        array = np.load(folder / name, mmap_mode="r", allow_pickle=False)
    else:
        path = folder / "probe_tensors.npz"
        if not path.is_file():
            raise FileNotFoundError("找不到探针张量文件")
        # Legacy archives require inflating this member. Cast only after slicing.
        with np.load(path, allow_pickle=False) as old:
            array = old[legacy_key]
    if not isinstance(array, np.ndarray) or array.shape != shape or array.dtype.kind != "f":
        raise ValueError("探针张量与概览记录不一致")
    return array


def _dimensions(ov: dict) -> tuple[int, int, int]:
    length = len(ov["tokens"])
    layers = len(ov["head_summary"])
    heads = len(ov["head_summary"][0]) if layers else 0
    if not (length and layers and heads and all(len(row) == heads for row in ov["head_summary"])):
        raise ValueError("无效的探针形状")
    return layers, heads, length


def read_attention_slice(run_dir: Path, layer: int, head: int) -> dict:
    ov = read_probe_overview(run_dir)
    n_layer, n_head, length = _dimensions(ov)
    if not 0 <= layer < n_layer:
        raise ValueError(f"layer 越界，应在 0 ~ {n_layer - 1} 之间")
    if not 0 <= head < n_head:
        raise ValueError(f"head 越界，应在 0 ~ {n_head - 1} 之间")
    att = _array(Path(run_dir) / "artifacts", ATTENTION, "attention", (n_layer, n_head, length, length))
    return {
        "run_id": ov["run_id"], "layer": layer, "head": head,
        "n_layer": n_layer, "n_head": n_head, "seq_len": length,
        "tokens": ov["tokens"], "head_stats": ov["head_summary"][layer][head],
        "matrix": np.round(att[layer, head].astype(np.float32), 6).tolist(),
        "epistemic_notice": EPISTEMIC_NOTICE,
    }


def _legacy_metrics(att: np.ndarray, pos: int) -> np.ndarray:
    layers, heads, length, _ = att.shape
    metrics = np.zeros((layers, heads + 1), dtype=np.float32)
    for li in range(layers):
        if pos:
            p = np.clip(att[li, :, pos, :pos + 1].astype(np.float32), 1.e-12, 1.)
            metrics[li, :-1] = -(p * np.log(p)).sum(axis=1) / math.log(pos + 1)
        if pos + 1 < length:
            metrics[li, -1] = att[li, :, pos + 1:, pos].mean(dtype=np.float64)
    return metrics


def read_token_drilldown(run_dir: Path, pos: int, layer: int | None = None) -> dict:
    ov = read_probe_overview(run_dir)
    folder = Path(run_dir) / "artifacts"
    n_layer, n_head, length = _dimensions(ov)
    if not 0 <= pos < length:
        raise ValueError(f"token 位置越界，应在 0 ~ {length - 1} 之间")
    selected = n_layer - 1 if layer is None else layer
    if not 0 <= selected < n_layer:
        raise ValueError(f"layer 越界，应在 0 ~ {n_layer - 1} 之间")
    att = _array(folder, ATTENTION, "attention", (n_layer, n_head, length, length))
    norms = _array(folder, NORMS, "token_norms", (n_layer + 1, length))
    if (folder / ATTENTION).is_file():
        metrics = _array(folder, METRICS, "", (length, n_layer, n_head + 1))[pos]
    else:
        metrics = _legacy_metrics(att, pos)
    heads = att[selected, :, pos, :pos + 1].astype(np.float32)
    return {
        "run_id": ov["run_id"], "pos": pos, "selected_layer": selected,
        "token": ov["tokens"][pos], "tokens_up_to_pos": ov["tokens"][:pos + 1],
        "layer_norms": np.round(norms[:, pos].astype(np.float32), 4).tolist(),
        "layer_labels": [item["name"] for item in ov["layer_activations"]],
        "head_entropies_at_pos": [[round(float(p), 4) for p in row[:-1]] for row in metrics],
        "incoming_mass_by_layer": [round(float(p), 5) for p in metrics[:, -1]],
        "heads_weights_at_layer": np.round(heads, 6).tolist(), "epistemic_notice": EPISTEMIC_NOTICE,
    }
