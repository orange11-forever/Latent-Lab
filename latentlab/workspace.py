"""Serialize workspace metadata changes. Worker event logs have their own single writer."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from uuid import uuid4

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class WorkspaceLock:
    """Reentrant within an operation, exclusive across service processes."""

    def __init__(self, root: Path):
        self._thread = threading.RLock()
        self._path = root / ".workspace.lock"
        self._depth = 0

    def __enter__(self):
        self._thread.acquire()
        try:
            if self._depth == 0:
                handle = self._path.open("a+b", buffering=0)
                try:
                    if os.name == "nt":
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                    else:
                        fcntl.flock(handle, fcntl.LOCK_EX)
                except BaseException:
                    handle.close()
                    raise
                self._file = handle
            self._depth += 1
            return self
        except BaseException:
            self._thread.release()
            raise

    def __exit__(self, *args):
        try:
            self._depth -= 1
            if self._depth == 0:
                self._file.close()
        finally:
            self._thread.release()


# Only these new, previously absent top-level objects may be moved by recovery.
_ENTRY = re.compile(r"(?:questions/q-[0-9]+\.json|runs/run-[0-9]+|sweeps/sweep-[0-9]+\.json)")


def reserve_ids(folder: Path, prefix: str, originals: list[str]) -> dict[str, str]:
    """Keep free IDs first so that a remap cannot consume a later item's ID."""
    pattern = re.compile(rf"{prefix}-([0-9]+)" + (r"\.json" if prefix != "run" else ""))
    existing = {int(m[1]) for p in folder.glob(f"{prefix}-*") if (m := pattern.fullmatch(p.name))}
    if len(originals) != len(set(originals)):
        raise ValueError("归档内存在重复编号")
    result = {}
    for key in originals:
        if not re.fullmatch(rf"{prefix}-[0-9]{{1,16}}", key):
            raise ValueError("归档编号格式错误")
        n = int(key.split("-")[1])
        if n not in existing:
            result[key] = key
            existing.add(n)
    seq = max(existing, default=0)
    for key in originals:
        if key not in result:
            seq += 1
            result[key] = f"{prefix}-{seq:04d}"
    return result


def _discard(stage: Path) -> None:
    # spec.json is read-only on Windows. Only remove this private staging tree.
    if stage.is_symlink() or stage.resolve().parent != stage.parent.resolve():
        raise ValueError("导入临时目录异常")
    for spec in stage.glob("runs/run-*/spec.json"):
        if spec.is_file() and not spec.is_symlink():
            spec.chmod(stat.S_IREAD | stat.S_IWRITE)
    shutil.rmtree(stage)


def rollback_import(root: Path, stage: Path) -> None:
    marker = stage / "pending.json"
    if marker.is_file():
        entries = json.loads(marker.read_text(encoding="utf-8"))
        for name in reversed(entries):
            if not isinstance(name, str) or not _ENTRY.fullmatch(name):
                raise ValueError("导入日志损坏，无法安全恢复")
            staged, target = stage / name, root / name
            if not staged.exists() and target.exists():
                target.rename(staged)
        marker.unlink()
    _discard(stage)


def recover_imports(root: Path) -> None:
    """Called under the workspace lock before rebuilding the SQLite index."""
    for stage in (root / ".imports").glob("*"):
        if re.fullmatch("[0-9a-f]{32}", stage.name) and stage.is_dir() and not stage.is_symlink():
            rollback_import(root, stage)


@contextmanager
def staged_import(root: Path, rebuild, write_json) -> Iterator[Path]:
    """A pending journal means 'roll back'. A committed batch survives cleanup failure."""
    stage = root / ".imports" / uuid4().hex
    for folder in ("runs", "sweeps", "questions"):
        (stage / folder).mkdir(parents=True)
    indexed = False
    try:
        yield stage
        entries = sorted(p.relative_to(stage).as_posix() for p in stage.glob("*/*"))
        for entry in entries:
            if not _ENTRY.fullmatch(entry) or (root / entry).exists():
                raise ValueError(f"导入目标冲突：{entry}")
        marker = stage / "pending.json"
        write_json(marker, entries)
        for entry in entries:
            target = root / entry
            target.parent.mkdir(exist_ok=True)
            (stage / entry).rename(target)
        rebuild()
        indexed = True
        marker.rename(stage / "committed.json")
    except BaseException:
        rollback_import(root, stage)
        if indexed:
            rebuild()
        raise
    else:
        # On Windows a reader may briefly hold a handle. Startup can finish cleanup.
        try:
            _discard(stage)
        except OSError:
            pass
