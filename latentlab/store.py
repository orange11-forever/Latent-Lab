"""数据存储。

设计原则：
- 每次运行一个目录，目录是事实来源：
    spec.json     创建时冻结的配置（来源、模型、输入、配置、采集方式、环境），之后只读
    meta.json     可修改的元信息（所属问题、名称、备注）
    status.json   运行状态，由执行者写入
    events.jsonl  追加写入的事件流，崩溃时最多丢最后一行
    heartbeat     执行者在有进展时刷新，用来判断是否卡住
    artifacts/    快照等大文件
- 问题保存在 questions/<id>.json。
- SQLite 只是索引，启动时从目录重建，损坏了删掉即可。
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import statistics
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from .experiments import summarize_training
from .workspace import WorkspaceLock, recover_imports, staged_import

STALL_SECONDS = 60
TERMINAL = {"done", "failed", "cancelled"}
SUMMARY_VERSION = 2


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, data: Any) -> None:
    """原子写入：先写临时文件再替换，避免读到半个文件（兼容 Windows 并发读取锁重试）。"""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    try:
        tmp.write_text(payload, encoding="utf-8")
        deadline = time.monotonic() + 1.5
        while True:
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: Path, default: Any = None) -> Any:
    deadline = time.monotonic() + 1.5
    while True:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return default
        except PermissionError as exc:
            # A concurrent ReplaceFile/MoveFileEx may momentarily deny a new reader.
            if (os.name != "nt" or getattr(exc, "winerror", None) not in (None, 5, 32, 33)
                    or time.monotonic() >= deadline):
                raise
            time.sleep(0.02)


def read_event_file(path: Path, offset: int = 0) -> tuple[list[dict], int]:
    with path.open("rb") as journal:
        journal.seek(offset)
        data = journal.read()
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    events = []
    for line in data[:end + 1].splitlines():
        try:
            # Legacy nonfinite metrics are exposed as null. A crash can also split a UTF-8 character.
            event = json.loads(line, parse_constant=lambda _: None)
            if isinstance(event, dict):
                events.append(event)
        except (ValueError, UnicodeError):
            continue
    return events, offset + end + 1


class RunWriter:
    """执行者（Ollama 线程或训练子进程）用来写运行目录的小工具。"""

    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self._last_beat = 0.0
        self._lock = threading.Lock()

    def event(self, ev: dict) -> None:
        with self._lock:
            self._events.write(json.dumps(ev, ensure_ascii=False) + "\n")
            self._events.flush()
        self.beat()

    def beat(self, force: bool = False) -> None:
        t = time.time()
        if force or t - self._last_beat > 1.0:
            (self.dir / "heartbeat").write_text(str(t), encoding="utf-8")
            self._last_beat = t

    def status(self, status: str, **extra: Any) -> None:
        cur = read_json(self.dir / "status.json", {}) or {}
        cur.update(extra)
        cur["status"] = status
        if status == "running" and "started_at" not in cur:
            cur["started_at"] = now_iso()
        if status in TERMINAL:
            cur["ended_at"] = now_iso()
        write_json(self.dir / "status.json", cur)
        self.beat(force=True)

    def close(self) -> None:
        self._events.close()


class Store:
    def __init__(self, data_dir: Path):
        self.root = Path(data_dir).resolve()
        self.runs_dir = self.root / "runs"
        self.q_dir = self.root / "questions"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.q_dir.mkdir(parents=True, exist_ok=True)
        self._lock = self.workspace_lock = WorkspaceLock(self.root)
        with self._lock:
            recover_imports(self.root)
            self.db = sqlite3.connect(self.root / "latentlab.db", check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self._init_db()
            self.rebuild_index()

    def close(self) -> None:
        with self._lock:
            self.db.close()

    @contextmanager
    def import_batch(self):
        with self._lock, staged_import(self.root, self.rebuild_index, write_json) as stage:
            yield stage

    # ---------- index ----------
    def _init_db(self) -> None:
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS questions(
              id TEXT PRIMARY KEY, title TEXT, hypothesis TEXT, variable TEXT,
              conclusion TEXT, note TEXT, created_at TEXT, updated_at TEXT);
            CREATE TABLE IF NOT EXISTS runs(
              id TEXT PRIMARY KEY, seq INTEGER, question_id TEXT, source TEXT, kind TEXT,
              label TEXT, model TEXT, created_at TEXT);
            CREATE INDEX IF NOT EXISTS runs_by_question ON runs(question_id, seq DESC);
            CREATE INDEX IF NOT EXISTS runs_by_sequence ON runs(seq DESC);
            CREATE TABLE IF NOT EXISTS summaries(
              id TEXT PRIMARY KEY, stamp TEXT NOT NULL, payload TEXT NOT NULL);
            """
        )

    def rebuild_index(self) -> None:
        with self._lock, self.db:
            self.db.execute("DELETE FROM questions")
            self.db.execute("DELETE FROM runs")
            for f in self.q_dir.glob("q-*.json"):
                q = read_json(f)
                if q:
                    self._index_question(q)
            for d in self.runs_dir.glob("run-*"):
                spec = read_json(d / "spec.json")
                if spec:
                    self._index_run(spec, read_json(d / "meta.json", {}) or {})
            self.db.execute("DELETE FROM summaries WHERE id NOT IN (SELECT id FROM runs)")

    def _index_question(self, q: dict) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO questions VALUES(?,?,?,?,?,?,?,?)",
            (q["id"], q.get("title"), q.get("hypothesis"), q.get("variable"),
             q.get("conclusion"), q.get("note"), q.get("created_at"), q.get("updated_at")),
        )

    def _index_run(self, spec: dict, meta: dict) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?,?,?,?)",
            (spec["id"], spec.get("seq", 0), meta.get("question_id"), spec["source"], spec["kind"],
             meta.get("label"), (spec.get("model") or {}).get("name"), spec.get("created_at")),
        )

    # ---------- questions ----------
    def _next_id(self, prefix: str, folder: Path, pattern: str) -> tuple[str, int]:
        nums = [int(m.group(1)) for p in folder.glob(pattern) if (m := re.search(r"-(\d+)", p.name))]
        n = max(nums, default=0) + 1
        return f"{prefix}-{n:04d}", n

    def create_question(self, title: str, hypothesis: str = "", variable: str = "") -> dict:
        with self._lock:
            qid, _ = self._next_id("q", self.q_dir, "q-*.json")
            q = {"id": qid, "title": title, "hypothesis": hypothesis, "variable": variable,
                 "conclusion": "pending", "note": "", "created_at": now_iso(), "updated_at": now_iso()}
            write_json(self.q_dir / f"{qid}.json", q)
            self._index_question(q)
            self.db.commit()
        return q

    def update_question(self, qid: str, fields: dict) -> dict:
        if not re.fullmatch(r"q-[0-9]+", qid):
            raise KeyError(qid)
        with self._lock:
            path = self.q_dir / f"{qid}.json"
            q = read_json(path)
            if not q:
                raise KeyError(qid)
            for k in ("title", "hypothesis", "variable", "conclusion", "note"):
                if k in fields and fields[k] is not None:
                    q[k] = fields[k]
            q["updated_at"] = now_iso()
            write_json(path, q)
            self._index_question(q)
            self.db.commit()
        return q

    def get_question(self, qid: str) -> dict | None:
        if not re.fullmatch(r"q-[0-9]+", qid):
            return None
        with self._lock:
            return read_json(self.q_dir / f"{qid}.json")

    def list_questions(self) -> list[dict]:
        with self._lock:
            rows = self.db.execute(
                """SELECT q.*, COUNT(r.id) AS run_count, GROUP_CONCAT(DISTINCT r.source) AS sources
                   FROM questions q LEFT JOIN runs r ON r.question_id = q.id
                   GROUP BY q.id ORDER BY q.updated_at DESC"""
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------- runs ----------
    def create_run(self, spec: dict, meta: dict) -> dict:
        with self._lock:
            rid, seq = self._next_id("run", self.runs_dir, "run-*")
            d = self.runs_dir / rid
            (d / "artifacts").mkdir(parents=True)
            spec = {**spec, "id": rid, "seq": seq, "created_at": now_iso()}
            write_json(d / "spec.json", spec)
            os.chmod(d / "spec.json", 0o444)  # 冻结：配置创建后只读
            write_json(d / "meta.json", meta)
            write_json(d / "status.json", {"status": "queued"})
            (d / "events.jsonl").touch()
            self._index_run(spec, meta)
            self.db.commit()
        return spec

    def run_dir(self, rid: str) -> Path:
        if not re.fullmatch(r"run-\d+", rid):
            raise KeyError(rid)
        d = self.runs_dir / rid
        with self._lock:
            if not d.is_dir():
                raise KeyError(rid)
        return d

    def update_meta(self, rid: str, fields: dict) -> dict:
        with self._lock:
            d = self.run_dir(rid)
            meta = read_json(d / "meta.json", {}) or {}
            for k in ("question_id", "label", "note"):
                if k in fields:
                    meta[k] = fields[k]
            write_json(d / "meta.json", meta)
            self._index_run(read_json(d / "spec.json"), meta)
            self.db.commit()
        return meta

    def status(self, rid: str) -> dict:
        """读取状态并判断是否卡住。"""
        d = self.run_dir(rid)
        st = read_json(d / "status.json", {"status": "unknown"}) or {"status": "unknown"}
        if st.get("status") == "running":
            try:
                last = float((d / "heartbeat").read_text())
            except (FileNotFoundError, ValueError):
                last = (d / "status.json").stat().st_mtime
            idle = time.time() - last
            st["idle_seconds"] = round(idle, 1)
            if idle > STALL_SECONDS:
                from .jobs import worker_alive
                if worker_alive(d):
                    st.update(worker_alive=True, progress_delayed=True)
                    return st
                st["status"] = "stalled"
                st["stall_reason"] = f"已经 {int(idle)} 秒没有新进展"
        return st

    def read_events(self, rid: str, offset: int = 0) -> tuple[list[dict], int]:
        return read_event_file(self.run_dir(rid) / "events.jsonl", offset)

    def all_events(self, rid: str) -> list[dict]:
        return self.read_events(rid, 0)[0]

    def get_run(self, rid: str, with_summary: bool = True) -> dict:
        with self._lock, self.db:
            return self._read_run(rid, with_summary)

    def _read_run(self, rid: str, with_summary: bool) -> dict:
        d = self.run_dir(rid)
        spec = read_json(d / "spec.json")
        if not spec:
            raise KeyError(rid)
        out = {"spec": spec, "meta": read_json(d / "meta.json", {}) or {}, "status": self.status(rid)}
        if not with_summary:
            return out
        if out["status"].get("status") not in TERMINAL:
            out["summary"] = summarize(spec, self.all_events(rid))
            return out
        # Terminal journals are immutable in normal use. Invalidate on repair,
        # replacement, schema change, or a late final event.
        stamp = str(SUMMARY_VERSION)
        for name in ("spec.json", "events.jsonl", "status.json"):
            st = (d / name).stat()
            stamp += f":{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}"
        cached = self.db.execute("SELECT payload FROM summaries WHERE id=? AND stamp=?", (rid, stamp)).fetchone()
        if cached:
            try:
                out["summary"] = json.loads(cached[0])
                return out
            except json.JSONDecodeError:
                pass
        out["summary"] = summarize(spec, self.all_events(rid))
        self.db.execute("INSERT OR REPLACE INTO summaries VALUES(?,?,?)",
                        (rid, stamp, json.dumps(out["summary"], ensure_ascii=False)))
        return out

    def list_runs(self, question_id: str | None = None, *, source: str | None = None,
                  kind: str | None = None, limit: int | None = None, offset: int = 0) -> list[dict]:
        filters = {"question_id": question_id, "source": source, "kind": kind}
        where = " AND ".join(f"{key}=?" for key, value in filters.items() if value) or "1"
        args = [value for value in filters.values() if value]
        with self._lock, self.db:
            ids = self.db.execute(f"SELECT id FROM runs WHERE {where} ORDER BY seq DESC LIMIT ? OFFSET ?",
                                  (*args, limit if limit is not None else -1, offset)).fetchall()
            out = []
            for row in ids:
                try:
                    out.append(self._read_run(row["id"], True))
                except KeyError:
                    continue
            return out


# ---------- summaries ----------
def summarize(spec: dict, events: list[dict]) -> dict:
    if spec["source"] == "ollama" or (spec.get("kind") == "inference" and spec["source"] != "pytorch"):
        return summarize_inference(spec["source"], events)
    if spec.get("kind") == "inference":
        return summarize_probe(events)
    return summarize_training(events, spec)


def summarize_probe(events: list[dict]) -> dict:
    loaded = next((e for e in events if e.get("type") == "loaded"), None) or {}
    chunks = [e for e in events if e.get("type") == "chunk"]
    final = next((e for e in reversed(events) if e.get("type") == "final"), None)
    st = (final or {}).get("stats") or {}
    err = next((e for e in reversed(events) if e.get("type") == "error"), None)
    return {
        "resolved": st.get("resolved"),
        "capture_s": st.get("capture_s"),
        "tensor_bytes": st.get("tensor_bytes"),
        "n_layer": st.get("n_layer", loaded.get("n_layer")),
        "n_head": st.get("n_head", loaded.get("n_head")),
        "d_model": st.get("d_model", loaded.get("d_model")),
        "params": st.get("params", loaded.get("params")),
        "prompt_tokens": st.get("prompt_tokens"),
        "generated_tokens": st.get("generated_tokens"),
        "total_tokens": st.get("total_tokens"),
        "load_s": st.get("load_s", loaded.get("load_s")),
        "probe_forward_s": st.get("probe_forward_s"),
        "generate_s": st.get("generate_s"),
        "total_s": st.get("total_s"),
        "peak_activation_layer": st.get("peak_activation_layer"),
        "peak_activation_l2": st.get("peak_activation_l2"),
        "response_chunks": sum(1 for c in chunks if c.get("channel") == "response"),
        "error": err.get("message") if err else None,
    }


def _finite_metric(value: Any) -> int | float | None:
    if type(value) is int and 0 <= value < 2**63:
        return value
    if type(value) is float and value >= 0 and math.isfinite(value):
        return value
    return None


def inference_arrivals(chunks: list[dict]) -> list[dict]:
    """每个上游消息只保留第一个有内容的通道，旧日志按原来的 chunk 逐条读取。"""
    seen = set()
    arrivals = []
    for chunk in chunks:
        if type(chunk.get("arrival_id")) is int:
            key = (chunk.get("trial", 1), chunk["arrival_id"])
            if key in seen:
                continue
            seen.add(key)
        arrivals.append(chunk)
    return arrivals


def _trial_summary(source: str, events: list[dict]) -> dict:
    chunks = [e for e in events if e.get("type") == "chunk"]
    final = next((e for e in reversed(events) if e.get("type") == "final"), None)
    err = next((e for e in reversed(events) if e.get("type") == "error"), None)
    end = final or err or (chunks[-1] if chunks else {})
    name = "Ollama" if source == "ollama" else "外部推理接口"
    s: dict[str, Any] = {
        "client": {
            "ttft_s": _finite_metric(chunks[0].get("t")) if chunks else None,
            "chunks": len(inference_arrivals(chunks)),
            "response_chunks": sum(1 for c in chunks if c.get("channel") == "response"),
            "thinking_chunks": sum(1 for c in chunks if c.get("channel") == "thinking"),
            "wall_s": None if end.get("interrupted") else _finite_metric(end.get("t")),
        },
        "server": None,
        "derived": {"eval_tok_per_s": None, "prompt_tok_per_s": None, "other_s": None},
        "unavailable": {"internals": f"{name}未提供注意力、激活等模型内部数据"},
    }
    if final:
        st = final.get("stats") or {}

        def seconds(key: str) -> float | None:
            ns = _finite_metric(st.get(key))
            return ns / 1e9 if ns is not None else None

        s["server"] = {
            "total_s": seconds("total_duration"),
            "load_s": seconds("load_duration"),
            "prompt_eval_count": _finite_metric(st.get("prompt_eval_count")),
            "prompt_eval_s": seconds("prompt_eval_duration"),
            "eval_count": _finite_metric(st.get("eval_count")),
            "eval_s": seconds("eval_duration"),
            "done_reason": st.get("done_reason"),
        }
        sv = s["server"]
        if sv["prompt_eval_count"] is not None and sv["prompt_eval_s"]:
            s["derived"]["prompt_tok_per_s"] = sv["prompt_eval_count"] / sv["prompt_eval_s"]
        if sv["prompt_eval_count"] is None:
            s["unavailable"]["prompt_eval"] = f"{name}未返回输入 token 数"
        if sv["eval_count"] is not None and sv["eval_s"]:
            s["derived"]["eval_tok_per_s"] = sv["eval_count"] / sv["eval_s"]
        phases = (sv["load_s"], sv["prompt_eval_s"], sv["eval_s"])
        if sv["total_s"] is not None and None not in phases:
            s["derived"]["other_s"] = max(0.0, sv["total_s"] - sum(phases))
    if err:
        s["error"] = err.get("message")
    return s


def _distribution(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "stddev": statistics.pstdev(values) if values else None,
        "min": min(values, default=None),
        "max": max(values, default=None),
    }


def summarize_inference(source: str, events: list[dict]) -> dict:
    """旧日志没有 trial，按第一轮读取。预热或轮次之间的事件单独保留。"""
    grouped: dict[int, list[dict]] = {}
    last_error = None
    for event in events:
        kind = event.get("type")
        if kind == "error":
            last_error = event.get("message")
        if kind in {"start", "chunk", "final", "error"} and not event.get("phase"):
            grouped.setdefault(event.get("trial", 1), []).append(event)

    trials = []
    latest = _trial_summary(source, [])
    for trial, batch in grouped.items():
        latest = _trial_summary(source, batch)
        error = next((e for e in reversed(batch) if e.get("type") == "error"), None)
        status = "done" if latest["server"] is not None else "running"
        if error:
            status = "cancelled" if error.get("status") == "cancelled" or error.get("message") == "用户取消" else "failed"
        trials.append({"trial": trial, "status": status, **latest})

    complete = [trial for trial in trials if trial["status"] == "done"]
    aggregate = {}
    for section, key in (("client", "ttft_s"), ("client", "wall_s"), ("derived", "eval_tok_per_s")):
        values = [trial[section][key] for trial in complete if trial[section][key] is not None]
        aggregate[key] = _distribution(values)
    summary = {**latest, "trials": trials, "aggregate": aggregate}
    if last_error:
        summary["error"] = last_error
    return summary


def summarize_ollama(events: list[dict]) -> dict:
    return summarize_inference("ollama", events)
