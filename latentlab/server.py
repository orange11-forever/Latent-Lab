"""FastAPI 本地服务：连接存储、Ollama 推理链路与 PyTorch 训练子进程。"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .compare import compare_runs
from .ollama import DEFAULT_URL, OllamaClient, OllamaRunner, build_spec as build_ollama_spec
from .store import TERMINAL, Store, summarize
from .trainer import TrainingManager, build_training_spec, torch_status

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent / "web"


class QuestionCreate(BaseModel):
    title: str
    hypothesis: str = ""
    variable: str = ""


class QuestionPatch(BaseModel):
    title: str | None = None
    hypothesis: str | None = None
    variable: str | None = None
    conclusion: str | None = None
    note: str | None = None


class RunMetaPatch(BaseModel):
    question_id: str | None = None
    label: str | None = None
    note: str | None = None


class OllamaRunRequest(BaseModel):
    model: str
    prompt: str
    system: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    think: bool | None = None
    keep_alive: str | None = None
    question_id: str | None = None
    label: str | None = None


class TrainRunRequest(BaseModel):
    dataset_id: str = "classical_cn"
    custom_text: str | None = None
    file_path: str | None = None
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.1
    lr: float = 1e-3
    batch_size: int = 64
    block_size: int = 128
    steps: int = 600
    weight_decay: float = 0.01
    grad_clip: float = 0.0
    seed: int = 42
    device: str | None = None
    log_every: int | None = None
    val_every: int | None = None
    param_every: int | None = None
    fault_inject: str | None = None
    question_id: str | None = None
    label: str | None = None


class CompareRequest(BaseModel):
    run_ids: list[str]


class OllamaUrlRequest(BaseModel):
    url: str


def create_app(data_dir: Path | None = None) -> FastAPI:
    root_data = Path(data_dir or os.environ.get("LATENTLAB_DATA") or (PROJECT_ROOT / "data"))
    store = Store(root_data)
    ollama_client = OllamaClient(os.environ.get("OLLAMA_HOST_URL", DEFAULT_URL))
    ollama_runner = OllamaRunner(ollama_client)
    train_mgr = TrainingManager(PROJECT_ROOT)

    app = FastAPI(title="Latent Lab API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.store = store
    app.state.ollama_client = ollama_client
    app.state.ollama_runner = ollama_runner
    app.state.train_mgr = train_mgr

    # ---------- 系统状态 ----------
    @app.get("/api/system/status")
    def api_system_status() -> dict[str, Any]:
        return {
            "ollama": ollama_client.status(),
            "pytorch": torch_status(),
            "data_dir": str(store.root),
        }

    @app.post("/api/system/ollama-url")
    def api_set_ollama_url(body: OllamaUrlRequest) -> dict[str, Any]:
        ollama_client.base_url = body.url.rstrip("/")
        return ollama_client.status()

    @app.post("/api/system/start-ollama")
    def api_start_ollama() -> dict[str, Any]:
        cur = ollama_client.status()
        if cur.get("connected"):
            return cur
        exe = shutil.which("ollama")
        if not exe:
            raise HTTPException(400, "未在系统 PATH 中找到 ollama 命令，请手动启动 Ollama。")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        subprocess.Popen(
            [exe, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        for _ in range(12):
            time.sleep(0.5)
            st = ollama_client.status()
            if st.get("connected"):
                return st
        return ollama_client.status()

    @app.post("/api/index/rebuild")
    def api_rebuild_index() -> dict[str, Any]:
        store.rebuild_index()
        return {"ok": True, "questions": len(store.list_questions()), "runs": len(store.list_runs())}

    # ---------- 问题 / 实验 ----------
    @app.get("/api/questions")
    def api_list_questions() -> list[dict[str, Any]]:
        return store.list_questions()

    @app.post("/api/questions")
    def api_create_question(body: QuestionCreate) -> dict[str, Any]:
        if not body.title.strip():
            raise HTTPException(400, "问题标题不能为空")
        return store.create_question(body.title.strip(), body.hypothesis.strip(), body.variable.strip())

    @app.get("/api/questions/{qid}")
    def api_get_question(qid: str) -> dict[str, Any]:
        q = store.get_question(qid)
        if not q:
            raise HTTPException(404, f"找不到问题 {qid}")
        return {"question": q, "runs": store.list_runs(question_id=qid)}

    @app.patch("/api/questions/{qid}")
    def api_patch_question(qid: str, body: QuestionPatch) -> dict[str, Any]:
        try:
            return store.update_question(qid, body.model_dump(exclude_none=True))
        except KeyError as e:
            raise HTTPException(404, f"找不到问题 {qid}") from e

    # ---------- 运行记录 ----------
    @app.get("/api/runs")
    def api_list_runs(question_id: str | None = None, source: str | None = None) -> list[dict[str, Any]]:
        runs = store.list_runs(question_id=question_id)
        if source:
            runs = [r for r in runs if r["spec"]["source"] == source]
        return runs

    @app.get("/api/runs/{rid}")
    def api_get_run(rid: str) -> dict[str, Any]:
        try:
            run = store.get_run(rid, with_summary=False)
            events, next_offset = store.read_events(rid, 0)
            run["summary"] = summarize(run["spec"], events)
            run["events"] = events
            run["next_offset"] = next_offset
            log_file = store.run_dir(rid) / "stdout.log"
            run["stdout_tail"] = log_file.read_text(encoding="utf-8", errors="replace")[-3000:] if log_file.exists() else ""
            return run
        except KeyError as e:
            raise HTTPException(404, f"找不到运行 {rid}") from e

    @app.get("/api/runs/{rid}/events")
    def api_poll_events(rid: str, offset: int = 0) -> dict[str, Any]:
        try:
            new_events, next_offset = store.read_events(rid, offset)
            st = store.status(rid)
            out: dict[str, Any] = {
                "events": new_events,
                "next_offset": next_offset,
                "status": st,
            }
            if st.get("status") in TERMINAL:
                spec = store.get_run(rid, with_summary=False)["spec"]
                out["summary"] = summarize(spec, store.all_events(rid))
            return out
        except KeyError as e:
            raise HTTPException(404, f"找不到运行 {rid}") from e

    @app.get("/api/runs/{rid}/stream")
    async def api_stream_events(rid: str, offset: int = 0) -> StreamingResponse:
        try:
            store.run_dir(rid)
        except KeyError as e:
            raise HTTPException(404, f"找不到运行 {rid}") from e

        async def gen():
            cur = offset
            while True:
                evs, cur = store.read_events(rid, cur)
                st = store.status(rid)
                if evs:
                    payload = json.dumps({"events": evs, "next_offset": cur, "status": st}, ensure_ascii=False)
                    yield f"data: {payload}\n\n"
                if st.get("status") in TERMINAL:
                    evs2, cur = store.read_events(rid, cur)
                    spec = store.get_run(rid, with_summary=False)["spec"]
                    done_payload = json.dumps({
                        "events": evs2,
                        "next_offset": cur,
                        "status": st,
                        "summary": summarize(spec, store.all_events(rid)),
                        "done": True,
                    }, ensure_ascii=False)
                    yield f"data: {done_payload}\n\n"
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.patch("/api/runs/{rid}")
    def api_patch_run(rid: str, body: RunMetaPatch) -> dict[str, Any]:
        try:
            meta = store.update_meta(rid, body.model_dump(exclude_unset=True))
            return {"meta": meta, "run": store.get_run(rid)}
        except KeyError as e:
            raise HTTPException(404, f"找不到运行 {rid}") from e

    @app.post("/api/runs/ollama")
    def api_start_ollama_run(body: OllamaRunRequest) -> dict[str, Any]:
        if not body.prompt.strip():
            raise HTTPException(400, "提示词不能为空")
        try:
            spec_body = build_ollama_spec(ollama_client, body.model_dump())
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, str(e)) from e

        label = body.label or f"{body.model} · {len(body.prompt)} 字"
        meta = {"question_id": body.question_id or None, "label": label, "note": ""}
        spec = store.create_run(spec_body, meta)
        ollama_runner.start(store.run_dir(spec["id"]), spec)
        if body.question_id:
            try:
                store.update_question(body.question_id, {})
            except KeyError:
                pass
        return store.get_run(spec["id"])

    @app.post("/api/runs/pytorch-train")
    def api_start_train_run(body: TrainRunRequest) -> dict[str, Any]:
        req = {k: v for k, v in body.model_dump().items() if v is not None}
        try:
            spec_body, custom_text = build_training_spec(req)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, str(e)) from e

        label = body.label or f"lr={body.lr:g} · {body.steps}步"
        meta = {"question_id": body.question_id or None, "label": label, "note": ""}
        spec = store.create_run(spec_body, meta)
        train_mgr.start(store.run_dir(spec["id"]), spec, custom_text=custom_text)
        if body.question_id:
            try:
                store.update_question(body.question_id, {})
            except KeyError:
                pass
        return store.get_run(spec["id"])

    @app.post("/api/runs/{rid}/cancel")
    def api_cancel_run(rid: str) -> dict[str, Any]:
        try:
            run = store.get_run(rid, with_summary=False)
        except KeyError as e:
            raise HTTPException(404, f"找不到运行 {rid}") from e
        if run["spec"]["source"] == "ollama":
            ollama_runner.cancel(rid)
        else:
            train_mgr.cancel(rid, store.run_dir(rid))
        return store.get_run(rid)

    @app.post("/api/runs/compare")
    def api_compare(body: CompareRequest) -> dict[str, Any]:
        if len(body.run_ids) < 2:
            raise HTTPException(400, "请至少选择两次运行进行对照")
        runs: list[dict[str, Any]] = []
        series_by_run: dict[str, dict[str, Any]] = {}
        for rid in body.run_ids:
            try:
                r = store.get_run(rid, with_summary=False)
                evs = store.all_events(rid)
                r["summary"] = summarize(r["spec"], evs)
                runs.append(r)
                if r["spec"]["source"] == "pytorch":
                    series_by_run[rid] = {
                        "steps": [
                            {"step": e["step"], "t": e["t"], "loss": e.get("loss"), "grad_norm": e.get("grad_norm"), "layers": e.get("layers")}
                            for e in evs if e.get("type") == "step"
                        ],
                        "vals": [e for e in evs if e.get("type") == "val"],
                        "params": [e for e in evs if e.get("type") == "param"],
                        "snapshots": [e for e in evs if e.get("type") == "snapshot"],
                    }
                else:
                    chunks = [e for e in evs if e.get("type") == "chunk"]
                    series_by_run[rid] = {
                        "text": "".join(c["text"] for c in chunks if c.get("channel") == "response"),
                        "thinking": "".join(c["text"] for c in chunks if c.get("channel") == "thinking"),
                        "chunk_times": [round(c["t"], 4) for c in chunks],
                    }
            except KeyError as e:
                raise HTTPException(404, f"找不到运行 {rid}") from e

        diff = compare_runs(runs)
        return {"comparison": diff, "runs": runs, "series": series_by_run}

    # ---------- 静态前端挂载 ----------
    if WEB_DIR.is_dir() and (WEB_DIR / "index.html").exists():
        assets_dir = WEB_DIR / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            candidate = (WEB_DIR / full_path).resolve()
            if full_path and candidate.is_file() and WEB_DIR.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
