"""Frozen request migration and measured results shared by training, probes and sweeps."""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any


def training_request(spec: dict) -> dict:
    """Recreate an existing experiment without applying defaults for a *new* experiment."""
    config, model = spec.get("config") or {}, spec.get("model") or {}
    source, capture = spec.get("input") or {}, spec.get("capture") or {}
    options = {
        "lr": .001, "lr_schedule": "constant", "batch_sampler": "legacy_v02",
        "batch_size": 64, "block_size": 128, "steps": 600, "weight_decay": .01,
        "grad_clip": 0., "seed": 42, "fault_inject": None, "validation_mode": "legacy_v1",
    }
    result = {
        "dataset_id": source.get("dataset_id", "classical_cn"),
        "data_split": source.get("data_split", "legacy_v1"),
        "device": (spec.get("environment") or {}).get("device"),
        **{key: model.get(key, default) for key, default in
           {"n_layer": 4, "n_head": 4, "d_model": 128, "dropout": .1}.items()},
        **{key: config.get(key, default) for key, default in options.items()},
        **{key: capture[key] for key in ("log_every", "val_every", "param_every") if capture.get(key) is not None},
    }
    if result["validation_mode"] == "fixed_v1":
        result.update(val_seed=config["val_seed"], val_samples=config["val_samples"])
    return result


def probe_request(spec: dict, resolved: dict | None = None) -> dict:
    """Prefer the observed commit and the immutable snapshot step over mutable aliases."""
    model, source, config = spec["model"], spec["input"], spec["config"]
    kind = model.get("source_type", "hf_hub")
    result = {
        "model_source": kind, "prompt": source["prompt"],
        "apply_chat_template": bool(source.get("apply_chat_template")),
        "device": (spec.get("environment") or {}).get("device"),
        **{key: config[key] for key in ("max_new_tokens", "max_seq_len", "temperature", "dtype", "seed")
           if key in config},
    }
    if kind == "char_snapshot":
        result.update(snapshot_run_id=model.get("snapshot_run_id"), snapshot_tag=model.get("snapshot_tag"),
                      snapshot_step=model.get("snapshot_step"),
                      snapshot_fingerprint=model.get("sha256") or model.get("fingerprint"))
    else:
        result["model_ref"] = model.get("model_ref") or model["name"]
        if kind == "hf_hub":
            result.update(revision=(resolved or {}).get("commit_hash") or model.get("revision") or "main",
                          hf_endpoint=model.get("hf_endpoint"), cache_dir=model.get("cache_dir"))
        elif kind == "local_dir":
            result["model_sha256"] = model.get("sha256")
    return result


def supported_probe_dtypes(spec: dict) -> list[str]:
    """Concrete executable choices only. 'auto' may alias either CPU or CUDA precision."""
    if (spec.get("model") or {}).get("source_type") == "char_snapshot":
        return ["float32"]
    if (spec.get("environment") or {}).get("device") != "cuda":
        return ["float32"]
    import torch

    if not torch.cuda.is_available() or not torch.cuda.device_count():
        return ["float32"]
    result = ["float32", "float16"]
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        result.append("bfloat16")
    return result


def validation_plan(spec: dict, frozen: dict | None = None) -> dict:
    """Freeze distinct, validation-relative window starts and verify them before execution."""
    source, config = spec["input"], spec["config"]
    length = source["chars"] - source["train_chars"]
    window = min(config["block_size"], length - 1)
    count = min(config["val_samples"], length - window)
    seed = config["val_seed"]
    if frozen is None:
        indices = random.Random(seed).sample(range(length - window), count)
    else:
        indices = frozen.get("indices")
        if (not isinstance(indices, list) or len(indices) != count
                or any(type(i) is not int or not 0 <= i < length - window for i in indices)
                or len(set(indices)) != count):
            raise ValueError("冻结的验证窗口索引无效")
    payload = [source["sha256"], source["train_chars"], window, seed, indices]
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    plan = {"indices": indices, "window_size": window, "sha256": digest}
    if frozen is not None and plan != frozen:
        raise ValueError("验证窗口与冻结指纹不符")
    return plan


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


class TrainingExtrema:
    """Pair values with their first observed step, including points omitted from plots."""

    def __init__(self):
        self.min_loss = self.min_loss_step = None
        self.max_grad_norm = self.max_grad_norm_step = None

    def record(self, step, loss, grad_norm) -> None:
        if _finite(loss) and (self.min_loss is None or loss < self.min_loss):
            self.min_loss, self.min_loss_step = loss, step
        if _finite(grad_norm) and (self.max_grad_norm is None or grad_norm > self.max_grad_norm):
            self.max_grad_norm, self.max_grad_norm_step = grad_norm, step


def summarize_training(events: list[dict], spec: dict | None = None) -> dict:
    """Recompute from the journal, retaining only observed values on sparse old histories."""
    capture = (spec or {}).get("capture") or {}
    extrema = TrainingExtrema()
    start, last_step, last_loss = {}, 0, None
    last_val = best_val = best_val_step = error = None
    val_count = snapshots = 0
    complete = True
    for event in events:
        kind, step = event.get("type"), event.get("step")
        if kind == "start":
            start = event
        elif kind in {"step", "lr"} and type(step) is int:
            loss, grad = event.get("loss"), event.get("grad_norm")
            complete = complete and step == last_step + 1 and _finite(loss) and _finite(grad)
            extrema.record(step, loss, grad)
            last_step = step
            if "loss" in event:
                last_loss = loss if _finite(loss) else None
        elif kind == "val":
            if not _finite(event.get("val_loss")):
                last_val = None
                continue
            val_count += 1
            last_val = event["val_loss"]
            if best_val is None or last_val < best_val:
                best_val, best_val_step = last_val, step
        elif kind == "snapshot":
            snapshots += 1
        elif kind == "error":
            error = event.get("message")
    resolved = start.get("resolved") or {}
    all_steps = complete and last_step and start.get("extrema_scope") == "all_steps"
    return {
        "total_steps": start.get("total_steps"), "params": start.get("params"),
        "last_step": last_step, "last_loss": last_loss, **vars(extrema),
        "extrema_scope": "all_steps" if all_steps else "recorded_points",
        "last_val_loss": last_val, "min_val_loss": best_val, "min_val_loss_step": best_val_step,
        "val_count": val_count, "val_every": resolved.get("val_every", capture.get("val_every")),
        "val_samples": resolved.get("val_samples"), "resolved": resolved or None,
        "snapshots": snapshots, "error": error,
    }
