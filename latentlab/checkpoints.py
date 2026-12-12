"""落盘权重、验证时刻和固定回放输入的约定。"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable
from pathlib import Path

from .corpus import load_corpus

MAX_INTERMEDIATE = 12
MAX_REPLAY_TOKENS = 24
SNAPSHOT_TAGS = ("init", "checkpoint", "best", "diverged", "final")


def replay_steps(steps: int, val_every: int) -> set[int]:
    count = (steps - 1) // val_every
    if count <= MAX_INTERMEDIATE:
        indices = range(1, count + 1)
    else:
        indices = [1 + i * (count - 1) // (MAX_INTERMEDIATE - 1) for i in range(MAX_INTERMEDIATE)]
    return {0, steps, *(i * val_every for i in indices)}


def replay_input(text: str, block_size: int) -> dict:
    prefix = text[:min(MAX_REPLAY_TOKENS, block_size)]
    ids = {char: i for i, char in enumerate(sorted(set(text)))}
    return {"text": prefix, "token_ids": [ids[char] for char in prefix]}


def training_corpus(run_dir: Path, spec: dict) -> dict:
    source = spec["input"]
    corpus = load_corpus(
        source["dataset_id"],
        file_path=str(run_dir / "corpus.txt") if source["dataset_id"] == "custom" else None,
        data_split=source.get("data_split", "legacy_v1"),
    )
    if corpus["sha256"] != source["sha256"]:
        raise ValueError("训练语料与运行冻结的 SHA-256 不符，无法确认字符词表和输入。")
    if any(source[key] != corpus[key] for key in ("train_chars", "chars") if key in source):
        raise ValueError("训练集和验证集的划分与冻结记录不符。")
    return corpus


def _after_readers(operation: Callable[[], None]) -> None:
    # Windows readers can briefly hold a sharing lock while hashing or loading an archive.
    deadline = time.monotonic() + 2
    while True:
        try:
            operation()
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(.025)


def retire_weights(path: Path) -> None:
    _after_readers(lambda: path.unlink(missing_ok=True))


def save_weights(path: Path, payload: dict) -> None:
    import torch

    # A single training process owns its run directory; readers only see complete archives.
    tmp = path.with_suffix(".pt.tmp")
    try:
        torch.save(payload, tmp)
        _after_readers(lambda: os.replace(tmp, path))
    finally:
        tmp.unlink(missing_ok=True)


def load_weights(path: Path, spec: dict, *, metadata: bool = False, fingerprint: str | None = None) -> dict:
    import torch

    try:
        if fingerprint is not None:
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if len(fingerprint) not in (16, 64) or actual[:len(fingerprint)] != fingerprint:
                    raise ValueError("权重文件已变更，SHA-256 指纹与冻结记录不符")
                stream.seek(0)
                ckpt = torch.load(stream, weights_only=True, map_location="cpu")
        else:
            ckpt = torch.load(path, weights_only=True, map_location="meta" if metadata else "cpu", mmap=metadata)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get("state_dict"), dict) or not ckpt["state_dict"]:
            raise ValueError("缺少模型权重")
        if type(ckpt.get("step")) is not int or ckpt["step"] < 0:
            raise ValueError("检查点步数无效")
        allowed_run_ids = {spec["id"]}
        if spec.get("origin_id"):
            allowed_run_ids.add(spec["origin_id"])
        if "run_id" in ckpt and ckpt["run_id"] not in allowed_run_ids:
            raise ValueError("权重所属运行与当前训练记录不符")
        if "dataset_sha256" in ckpt and ckpt["dataset_sha256"] != spec["input"]["sha256"]:
            raise ValueError("权重的语料指纹与当前训练记录不符")
        if "chars" in ckpt:
            chars = ckpt["chars"]
            if (not isinstance(chars, (list, tuple)) or len(chars) != spec["input"]["vocab_size"]
                    or any(not isinstance(c, str) or len(c) != 1 for c in chars) or len(set(chars)) != len(chars)):
                raise ValueError("检查点中保存的字符词表无效")
        return ckpt
    except Exception as exc:
        raise ValueError(f"无法读取权重 {path.name}（{exc}）") from exc
