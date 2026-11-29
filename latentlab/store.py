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
import os
import re
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

STALL_SECONDS = 60
TERMINAL = {"done", "failed", "cancelled"}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, data: Any) -> None:
    """原子写入：先写临时文件再替换，避免读到半个文件。"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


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
        self.root = Path(data_dir)
        self.runs_dir = self.root / "runs"
        self.q_dir = self.root / "questions"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.q_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.root / "latentlab.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self._init_db()
        self.rebuild_index()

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
            """
        )

    def rebuild_index(self) -> None:
        with self._lock:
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
            self.db.commit()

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
        return read_json(self.q_dir / f"{qid}.json")

    def list_questions(self) -> list[dict]:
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
            spec = {"id": rid, "seq": seq, "created_at": now_iso(), **spec}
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
                st["status"] = "stalled"
                st["stall_reason"] = f"已经 {int(idle)} 秒没有新进展"
        return st

    def read_events(self, rid: str, offset: int = 0) -> tuple[list[dict], int]:
        path = self.run_dir(rid) / "events.jsonl"
        events: list[dict] = []
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
        # 只消费完整的行，半行留到下一次
        end = data.rfind(b"\n")
        if end < 0:
            return [], offset
        for line in data[: end + 1].splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events, offset + end + 1

    def all_events(self, rid: str) -> list[dict]:
        return self.read_events(rid, 0)[0]

    def get_run(self, rid: str, with_summary: bool = True) -> dict:
        d = self.run_dir(rid)
        out = {
            "spec": read_json(d / "spec.json"),
            "meta": read_json(d / "meta.json", {}) or {},
            "status": self.status(rid),
        }
        if with_summary:
            out["summary"] = summarize(out["spec"], self.all_events(rid))
        return out

    def list_runs(self, question_id: str | None = None) -> list[dict]:
        if question_id:
            rows = self.db.execute("SELECT id FROM runs WHERE question_id=? ORDER BY seq DESC", (question_id,))
        else:
            rows = self.db.execute("SELECT id FROM runs ORDER BY seq DESC")
        out = []
        for r in rows.fetchall():
            try:
                out.append(self.get_run(r["id"]))
            except KeyError:
                continue
        return out


# ---------- summaries ----------
def summarize(spec: dict, events: list[dict]) -> dict:
    if spec["source"] == "ollama":
        return summarize_ollama(events)
    if spec.get("kind") == "inference":
        return summarize_probe(events)
    return summarize_training(events)


def summarize_probe(events: list[dict]) -> dict:
    loaded = next((e for e in events if e.get("type") == "loaded"), None) or {}
    chunks = [e for e in events if e.get("type") == "chunk"]
    final = next((e for e in reversed(events) if e.get("type") == "final"), None)
    st = (final or {}).get("stats") or {}
    err = next((e for e in reversed(events) if e.get("type") == "error"), None)
    return {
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


def summarize_ollama(events: list[dict]) -> dict:
    chunks = [e for e in events if e.get("type") == "chunk"]
    final = next((e for e in reversed(events) if e.get("type") == "final"), None)
    s: dict[str, Any] = {
        "client": {
            "ttft_s": chunks[0]["t"] if chunks else None,
            "chunks": len(chunks),
            "response_chunks": sum(1 for c in chunks if c.get("channel") == "response"),
            "thinking_chunks": sum(1 for c in chunks if c.get("channel") == "thinking"),
            "wall_s": final["t"] if final else (chunks[-1]["t"] if chunks else None),
        },
        "server": None,
        "derived": {},
        "unavailable": {},
    }
    if final:
        st = final.get("stats", {})
        ns = lambda k: (st[k] / 1e9) if isinstance(st.get(k), (int, float)) else None  # noqa: E731
        s["server"] = {
            "total_s": ns("total_duration"),
            "load_s": ns("load_duration"),
            "prompt_eval_count": st.get("prompt_eval_count"),
            "prompt_eval_s": ns("prompt_eval_duration"),
            "eval_count": st.get("eval_count"),
            "eval_s": ns("eval_duration"),
            "done_reason": st.get("done_reason"),
        }
        sv = s["server"]
        if sv["prompt_eval_count"] and sv["prompt_eval_s"]:
            s["derived"]["prompt_tok_per_s"] = sv["prompt_eval_count"] / sv["prompt_eval_s"]
        elif sv["prompt_eval_count"] is None:
            s["unavailable"]["prompt_eval"] = "Ollama 没有返回输入处理统计（可能命中了提示词缓存）"
        if sv["eval_count"] and sv["eval_s"]:
            s["derived"]["eval_tok_per_s"] = sv["eval_count"] / sv["eval_s"]
        if sv["total_s"] is not None:
            known = sum(v or 0 for v in (sv["load_s"], sv["prompt_eval_s"], sv["eval_s"]))
            s["derived"]["other_s"] = max(0.0, sv["total_s"] - known)
    s["unavailable"]["internals"] = "Ollama 接口不提供注意力、激活等模型内部数据"
    err = next((e for e in reversed(events) if e.get("type") == "error"), None)
    if err:
        s["error"] = err.get("message")
    return s


def summarize_training(events: list[dict]) -> dict:
    steps = [e for e in events if e.get("type") == "step"]
    vals = [e for e in events if e.get("type") == "val"]
    snaps = [e for e in events if e.get("type") == "snapshot"]
    start = next((e for e in events if e.get("type") == "start"), None)
    finite = [e["loss"] for e in steps if isinstance(e.get("loss"), (int, float))]
    grads = [e["grad_norm"] for e in steps if isinstance(e.get("grad_norm"), (int, float))]
    err = next((e for e in reversed(events) if e.get("type") == "error"), None)
    return {
        "total_steps": start.get("total_steps") if start else None,
        "params": start.get("params") if start else None,
        "last_step": steps[-1]["step"] if steps else 0,
        "last_loss": steps[-1].get("loss") if steps else None,
        "min_loss": min(finite) if finite else None,
        "max_grad_norm": max(grads) if grads else None,
        "last_val_loss": vals[-1]["val_loss"] if vals else None,
        "min_val_loss": min(v["val_loss"] for v in vals) if vals else None,
        "snapshots": len(snaps),
        "error": err.get("message") if err else None,
    }
