"""单次字符 Transformer 训练的权重与注意力演化回放。"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .checkpoints import MAX_REPLAY_TOKENS, SNAPSHOT_TAGS, load_weights, replay_input, training_corpus
from .store import read_json


def _training_spec(run_dir: Path) -> dict:
    spec = read_json(run_dir / "spec.json")
    if spec is None:
        raise FileNotFoundError("找不到训练运行配置")
    if (spec.get("source"), spec.get("kind")) != ("pytorch", "training"):
        raise ValueError("演化回放仅适用于 PyTorch 训练运行")
    if spec.get("id") != run_dir.name:
        raise ValueError("运行目录与训练配置中的运行编号不符")
    return spec


def _tokens(run_dir: Path, spec: dict) -> tuple[str, list[dict]]:
    saved = spec.get("capture", {}).get("replay")
    if saved is None:
        saved = replay_input(training_corpus(run_dir, spec)["text"], spec["config"]["block_size"])
    text = saved.get("text")
    ids = saved.get("token_ids")
    limit = min(MAX_REPLAY_TOKENS, spec["config"]["block_size"])
    if (not isinstance(text, str) or not 0 < len(text) <= limit or not isinstance(ids, list)
            or len(ids) != len(text) or any(type(i) is not int or not 0 <= i < spec["input"]["vocab_size"] for i in ids)):
        raise ValueError("冻结的回放输入缺少有效字符或词表编号")
    return text, [{"id": i, "text": char} for i, char in zip(ids, text)]


def _finite(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _timeline(run_dir: Path, spec: dict) -> tuple[list[dict], dict[str, tuple[Path, str | None]]]:
    try:
        import torch
        from .char_model import CharTransformer
    except ImportError as exc:
        raise ValueError("训练回放需要本机安装 PyTorch") from exc

    rows: dict[int, dict] = {}
    archives: dict[str, tuple[Path, str | None]] = {}
    observed_val: dict[int, float | None] = {}
    digests: dict[int, str] = {}
    modern = "replay" in spec.get("capture", {})
    with torch.device("meta"):
        shape_model = CharTransformer.from_spec(spec)

    def row_for(step):
        if step not in rows:
            rows[step] = {
                "id": f"step-{step}", "step": step, "tags": [], "loss": None, "val_loss": None,
                "available": False, "reason": "未找到该步保留的权重文件",
            }
        return rows[step]

    def add_details(row, tag, record):
        if tag in SNAPSHOT_TAGS and tag not in row["tags"]:
            row["tags"].append(tag)
        # v0.2 copied initial validation loss into the training-loss field.
        if (modern or row["step"] != 0) and _finite(record.get("loss")) is not None:
            row["loss"] = record["loss"]
        # v0.2 final stored the best loss reached anywhere in training.
        if (modern or tag != "final") and _finite(record.get("val_loss")) is not None:
            row["val_loss"] = record["val_loss"]

    event_path = run_dir / "events.jsonl"
    if event_path.is_file():
        with event_path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(event, dict) or type(event.get("step")) is not int or event["step"] < 0:
                    continue
                step = event["step"]
                if event.get("type") == "val":
                    observed_val[step] = _finite(event.get("val_loss"))
                elif event.get("type") == "snapshot" and event.get("tag") in SNAPSHOT_TAGS:
                    add_details(row_for(step), event["tag"], event)
                    if "sha256" in event:
                        digests[step] = event["sha256"]

    def locate(path: Path, *, step: int | None = None, tag: str | None = None):
        try:
            if not path.resolve().is_relative_to(run_dir.resolve()):
                raise ValueError("权重路径超出当前运行目录")
            saved = load_weights(path, spec, metadata=True)
            allowed_run_ids = {spec["id"]}
            if spec.get("origin_id"):
                allowed_run_ids.add(spec["origin_id"])
            if step is not None:
                if saved["step"] != step or saved.get("run_id") not in allowed_run_ids:
                    raise ValueError("检查点文件名与其中的训练步数或运行编号不一致")
            elif saved.get("tag") != tag:
                raise ValueError("快照标记与文件名不一致")
            shape_model.restore_weights(saved["state_dict"])
        except (ValueError, RuntimeError, OSError) as exc:
            affected = [row_for(step)] if step is not None else [r for r in rows.values() if tag in r["tags"]]
            for row in affected:
                if not row["available"]:
                    row["reason"] = str(exc)
            return
        row = row_for(saved["step"])
        add_details(row, tag or saved.get("tag"), saved)
        row.update(available=True, reason=None)
        archives.setdefault(row["id"], (path, digests.get(step)))

    artifacts = run_dir / "artifacts"
    for path in (artifacts / "checkpoints").glob("step-*.pt"):
        match = re.fullmatch(r"step-(0|[1-9]\d*)", path.stem)
        if match:
            locate(path, step=int(match.group(1)))
    if not modern:
        for tag in ("init", "best", "diverged", "final"):
            path = artifacts / f"snap_{tag}.pt"
            if path.is_file():
                locate(path, tag=tag)
    last_best = max((r["step"] for r in rows.values() if "best" in r["tags"]), default=-1)
    for step, row in rows.items():
        if step in observed_val:
            row["val_loss"] = observed_val[step]
        if (step < last_best and not row["available"] and row["tags"] == ["best"]
                and row["reason"] == "未找到该步保留的权重文件"):
            row["reason"] = "此历史最佳权重已被后续最佳步替代，未保留独立文件"
    return [rows[k] for k in sorted(rows)], archives


def read_replay(run_dir: Path) -> dict:
    spec = _training_spec(run_dir)
    text, tokens = _tokens(run_dir, spec)
    rows, _ = _timeline(run_dir, spec)
    return {
        "run_id": spec["id"], "n_layer": spec["model"]["n_layer"], "n_head": spec["model"]["n_head"],
        "checkpoints": rows, "input_text": text, "tokens": tokens,
    }


def archived_snapshot(run_dir: Path, step: int, tag: str) -> tuple[Path, str | None]:
    rows, archives = _timeline(run_dir, _training_spec(run_dir))
    for row in rows:
        if row["step"] == step and tag in row["tags"] and row["available"]:
            return archives[row["id"]]
    raise ValueError(f"运行中未保留第 {step} 步的 {tag} 权重")


def compare_replay(run_dir: Path, before: str, after: str, layer: int = 0, head: int = 0) -> dict:
    spec = _training_spec(run_dir)
    if not 0 <= layer < spec["model"]["n_layer"] or not 0 <= head < spec["model"]["n_head"]:
        raise ValueError("注意力层号或头号超出本次训练的范围")
    text, tokens = _tokens(run_dir, spec)
    rows, archives = _timeline(run_dir, spec)
    points = {r["id"]: r for r in rows}
    for key in (before, after):
        if key not in points:
            raise ValueError("所选检查点不在本次训练的快照时间线上")
        if not points[key]["available"]:
            raise ValueError(f"步骤 {points[key]['step']} 无法回放：{points[key]['reason']}")
    if points[before]["step"] >= points[after]["step"]:
        raise ValueError("起点步数必须早于终点步数")

    import torch
    from .char_model import CharTransformer

    def restore(key):
        path, digest = archives[key]
        saved = load_weights(path, spec, fingerprint=digest)
        if saved["step"] != points[key]["step"]:
            raise ValueError("权重已被后续检查点替代，请刷新时间线")
        chars = saved.get("chars")
        if chars is not None and any(chars[t["id"]] != t["text"] for t in tokens):
            raise ValueError("检查点词表与冻结的回放输入不一致")
        model = CharTransformer.from_spec(spec)
        try:
            model.restore_weights(saved["state_dict"])
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"第 {saved['step']} 步的权重与模型结构不符：{exc}") from exc
        return model.eval()

    with torch.inference_mode():
        start, end = restore(before), restore(after)
        weight_deltas = []
        for (name, a), (_, b) in zip(start.layer_groups(), end.layer_groups()):
            square_sum = sum((y.double() - x.double()).square().sum().item() for x, y in zip(a, b))
            if not math.isfinite(square_sum):
                raise ValueError(f"参数组 {name} 的权重含 NaN 或无穷值")
            weight_deltas.append({"name": name, "l2": math.sqrt(square_sum)})
        idx = torch.tensor([[t["id"] for t in tokens]], dtype=torch.long)
        matrices = [m.forward_with_states(idx)[2][layer][0, head] for m in (start, end)]
        a, b = matrices
        if not all(torch.isfinite(matrix).all().item() for matrix in matrices):
            raise ValueError("所选检查点的注意力概率含 NaN 或无穷值")
    return {
        "run_id": spec["id"], "before": points[before], "after": points[after],
        "layer": layer, "head": head, "input_text": text, "tokens": tokens, "weight_deltas": weight_deltas,
        "attention": {"before": a.tolist(), "after": b.tolist(), "delta": (b - a).tolist()},
    }
