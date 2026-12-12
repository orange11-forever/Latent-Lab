"""FastAPI 本地服务，连接实验存储、推理后端、训练与探针子进程。"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import SpooledTemporaryFile
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.formparsers import MultiPartException, MultiPartParser

from . import __version__
from . import archive
from .archive import export_question_zip, export_run_zip, generate_question_report_md, import_bundle_zip
from .compare import compare_runs
from .inference import EndpointChanged, InferenceRegistry, InferenceRunner, RunOwnedElsewhere
from .probe import (
    DEFAULT_HF_ENDPOINT,
    PRESET_HF_MODELS,
    ProbeManager,
    build_probe_spec,
    list_char_snapshots,
    read_attention_slice,
    read_probe_overview,
    read_token_drilldown,
    transformers_status,
    validate_local_model_dir,
)
from .replay import compare_replay, read_replay
from .store import TERMINAL, Store, inference_arrivals, read_json, summarize, write_json
from .sweep import SweepManager, available_sweep_variables
from .trainer import TrainingManager, build_training_spec, torch_status

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_web_dir() -> Path:
    direct = Path(__file__).resolve().parent / "web"
    if getattr(sys, "frozen", False):
        meipass_web = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT)) / "latentlab" / "web"
        if meipass_web.is_dir():
            return meipass_web
        exe_web = Path(sys.executable).resolve().parent / "latentlab" / "web"
        if exe_web.is_dir():
            return exe_web
    return direct


def _default_data_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "data"
    return PROJECT_ROOT / "data"


WEB_DIR = _resolve_web_dir()
LOCAL_BROWSER_ORIGIN = r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?"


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
    base_url: str | None = None
    warmup: bool = False
    repetitions: int = Field(default=1, ge=1, le=20, strict=True)
    question_id: str | None = None
    label: str | None = None


class InferenceRunRequest(OllamaRunRequest):
    backend: str


class TrainRunRequest(BaseModel):
    dataset_id: str = "classical_cn"
    custom_text: str | None = None
    file_path: str | None = None
    corpus_run_id: str | None = None
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.1
    lr: float = 1e-3
    lr_schedule: Literal["constant", "linear", "cosine"] = "constant"
    batch_sampler: Literal["all_windows", "legacy_v02"] = "all_windows"
    data_split: Literal["grouped_v1", "legacy_v1"] | None = None
    validation_mode: Literal["fixed_v1", "legacy_v1"] | None = None
    val_seed: int | None = None
    val_samples: int | None = Field(default=None, ge=1, le=4096)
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


class ProbeRunRequest(BaseModel):
    model_source: str = "hf_hub"
    model_ref: str | None = None
    model_sha256: str | None = None
    revision: str | None = None
    hf_endpoint: str | None = None
    cache_dir: str | None = None
    snapshot_run_id: str | None = None
    snapshot_tag: str | None = None
    snapshot_step: int | None = Field(default=None, ge=0)
    snapshot_fingerprint: str | None = None
    prompt: str
    apply_chat_template: bool = False
    max_new_tokens: int = 16
    max_seq_len: int = 384
    temperature: float = 0.0
    dtype: str = "auto"
    seed: int = 42
    device: str | None = None
    question_id: str | None = None
    label: str | None = None


class ProbeConfigUpdate(BaseModel):
    hf_endpoint: str
    cache_dir: str | None = None


class LocalModelValidateRequest(BaseModel):
    path: str


class CompareRequest(BaseModel):
    run_ids: list[str]


class BackendUrlRequest(BaseModel):
    url: str


class SweepCreateRequest(BaseModel):
    baseline_run_id: str
    variable_key: str
    values: list[Any]
    question_id: str | None = None
    auto_create_question: bool = True
    title: str | None = None


def create_app(data_dir: Path | None = None) -> FastAPI:
    web_dir = _resolve_web_dir()
    root_data = Path(data_dir or os.environ.get("LATENTLAB_DATA") or _default_data_dir())
    store = Store(root_data)
    train_mgr = TrainingManager(PROJECT_ROOT)
    probe_mgr = ProbeManager(PROJECT_ROOT)

    settings_path = store.root / "settings.json"
    settings_lock = threading.Lock()

    def _load_settings() -> dict[str, Any]:
        saved = read_json(settings_path, {}) or {}
        default_ep = os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT
        hf_ep = (saved.get("hf_endpoint") or default_ep).strip().rstrip("/") or DEFAULT_HF_ENDPOINT
        cache_dir = (saved.get("cache_dir") or "").strip() or None
        return {**saved, "hf_endpoint": hf_ep, "cache_dir": cache_dir}

    saved_urls = _load_settings().get("backend_urls", {})
    backends = InferenceRegistry(ollama_url=saved_urls.get("ollama"), openai_url=saved_urls.get("openai_compatible"))
    inference_runner = InferenceRunner(backends)
    sweep_mgr = SweepManager(
        store=store,
        backends=backends,
        inference_runner=inference_runner,
        train_mgr=train_mgr,
        probe_mgr=probe_mgr,
        default_hf_endpoint_fn=lambda: _load_settings()["hf_endpoint"],
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await run_in_threadpool(sweep_mgr.close)
            store.close()

    app = FastAPI(title="Latent Lab API", version=__version__, lifespan=lifespan)
    dev_origins = {v.strip().rstrip("/") for v in os.environ.get("LATENTLAB_DEV_ORIGINS", "").split(",")}
    dev_origins = {v for v in dev_origins if re.fullmatch(LOCAL_BROWSER_ORIGIN, v)}
    session_token = secrets.token_urlsafe(32)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(dev_origins),
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "X-LatentLab-Session"],
    )

    @app.middleware("http")
    async def check_browser_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        site = request.headers.get("sec-fetch-site")
        local = f"{request.url.scheme}://{request.headers.get('host', '')}"
        bound_host = (request.scope.get("server") or (None,))[0]
        if not re.fullmatch(LOCAL_BROWSER_ORIGIN, local) and request.url.hostname != bound_host:
            return JSONResponse({"detail": "仅支持本机工作台地址"}, status_code=403)
        if request.url.path.startswith("/api/"):
            if (origin and origin != local and origin not in dev_origins) or (
                not origin and site in {"cross-site", "same-site"}
            ):
                return JSONResponse({"detail": "请从本机工作台访问"}, status_code=403)
            if (origin or site) and request.method not in {"GET", "HEAD", "OPTIONS"}:
                value = request.headers.get("x-latentlab-session", "")
                if not secrets.compare_digest(value.encode(), session_token.encode()):
                    return JSONResponse({"detail": "请刷新工作台会话", "code": "session_expired"}, status_code=403)
        return await call_next(request)

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__}

    @app.get("/api/session")
    def browser_session():
        return JSONResponse({"token": session_token}, headers={"Cache-Control": "no-store"})

    @app.exception_handler(RunOwnedElsewhere)
    async def owned_elsewhere(request: Request, exc: RunOwnedElsewhere):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    app.state.store = store
    app.state.inference_backends = backends
    app.state.inference_runner = inference_runner
    app.state.ollama_client = backends.get("ollama")
    app.state.ollama_runner = inference_runner
    app.state.train_mgr = train_mgr
    app.state.probe_mgr = probe_mgr
    app.state.sweep_mgr = sweep_mgr

    # ---------- 系统状态 ----------
    @app.get("/api/system/status")
    def api_system_status() -> dict[str, Any]:
        tf_st = transformers_status()
        statuses = backends.statuses()
        return {
            "ollama": statuses["ollama"],
            "inference_backends": statuses,
            "pytorch": {**torch_status(), "transformers": tf_st},
            "transformers": tf_st,
            "data_dir": str(store.root),
        }

    @app.get("/api/inference/backends")
    def api_backends() -> dict[str, Any]:
        return backends.statuses()

    @app.post("/api/inference/backends/{backend}/url")
    def api_set_backend_url(backend: str, body: BackendUrlRequest) -> dict[str, Any]:
        try:
            with settings_lock:
                status = backends.set_url(backend, body.url)
                current = _load_settings()
                urls = current.setdefault("backend_urls", {})
                urls[backend] = backends.get(backend).base_url
                write_json(settings_path, current)
                if backend == "ollama":
                    app.state.ollama_client = backends.get(backend)
            return status
        except KeyError as e:
            raise HTTPException(404, "未知推理后端") from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/system/ollama-url")
    def api_set_ollama_url(body: BackendUrlRequest) -> dict[str, Any]:
        return api_set_backend_url("ollama", body)

    @app.post("/api/system/start-ollama")
    def api_start_ollama() -> dict[str, Any]:
        ollama_client = backends.get("ollama")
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

    # ---------- 推理探针配置与资源发现 ----------
    @app.get("/api/probe/config")
    def api_get_probe_config() -> dict[str, Any]:
        s = _load_settings()
        return {
            "hf_endpoint": s["hf_endpoint"],
            "cache_dir": s["cache_dir"],
            "presets": PRESET_HF_MODELS,
            "transformers": transformers_status(),
        }

    @app.post("/api/probe/config")
    def api_set_probe_config(body: ProbeConfigUpdate) -> dict[str, Any]:
        with settings_lock:
            cur = _load_settings()
            cur["hf_endpoint"] = body.hf_endpoint.strip().rstrip("/") or DEFAULT_HF_ENDPOINT
            if "cache_dir" in body.model_fields_set:
                cur["cache_dir"] = (body.cache_dir or "").strip() or None
            write_json(settings_path, cur)
        return {
            "hf_endpoint": cur["hf_endpoint"],
            "cache_dir": cur["cache_dir"],
            "presets": PRESET_HF_MODELS,
            "transformers": transformers_status(),
        }

    @app.post("/api/probe/validate-local")
    def api_validate_local_model(body: LocalModelValidateRequest) -> dict[str, Any]:
        try:
            return validate_local_model_dir(body.path)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/probe/char-snapshots")
    def api_list_char_snapshots() -> list[dict[str, Any]]:
        return list_char_snapshots(store.runs_dir)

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
    def api_list_runs(
        question_id: str | None = None,
        source: str | None = None,
        kind: str | None = None,
        limit: int | None = Query(default=None, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> list[dict[str, Any]]:
        sweep_mgr.recover_if_idle()
        return store.list_runs(question_id, source=source, kind=kind, limit=limit, offset=offset)

    @app.get("/api/runs/{rid}")
    def api_get_run(rid: str) -> dict[str, Any]:
        sweep_mgr.recover_if_idle()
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
        sweep_mgr.recover_if_idle()
        try:
            new_events, next_offset = store.read_events(rid, offset)
            st = store.status(rid)
            if st.get("status") in TERMINAL:
                # The writer may finish between the initial read and the status check.
                final_events, next_offset = store.read_events(rid, next_offset)
                new_events.extend(final_events)
            out: dict[str, Any] = {
                "events": new_events,
                "next_offset": next_offset,
                "status": st,
            }
            if st.get("status") in TERMINAL or any(
                e.get("trial") is not None and e.get("type") in {"final", "error"} for e in new_events
            ):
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

    def start_external_run(backend: str, body: OllamaRunRequest) -> dict[str, Any]:
        if not body.prompt.strip():
            raise HTTPException(400, "提示词不能为空")
        try:
            spec_body = backends.build_spec(backend, body.model_dump())
        except KeyError as e:
            raise HTTPException(404, "未知推理后端") from e
        except EndpointChanged as e:
            raise HTTPException(409, str(e)) from e
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e)) from e

        label = body.label or f"{body.model} · {len(body.prompt)} 字"
        meta = {"question_id": body.question_id or None, "label": label, "note": ""}
        spec = sweep_mgr.submit(spec_body, meta)
        if body.question_id:
            try:
                store.update_question(body.question_id, {})
            except KeyError:
                pass
        return store.get_run(spec["id"])

    @app.post("/api/runs/inference")
    def api_start_inference_run(body: InferenceRunRequest) -> dict[str, Any]:
        return start_external_run(body.backend, body)

    @app.post("/api/runs/ollama")
    def api_start_ollama_run(body: OllamaRunRequest) -> dict[str, Any]:
        return start_external_run("ollama", body)

    @app.post("/api/runs/pytorch-train")
    def api_start_train_run(body: TrainRunRequest) -> dict[str, Any]:
        req = {k: v for k, v in body.model_dump().items() if v is not None}
        try:
            source_input = None
            if body.corpus_run_id and body.dataset_id == "custom" and not body.custom_text:
                source_dir = store.run_dir(body.corpus_run_id)
                source_spec = read_json(source_dir / "spec.json") or {}
                source_input = source_spec.get("input", {})
                if source_spec.get("kind") != "training" or source_input.get("dataset_id") != "custom":
                    raise ValueError("来源运行没有自定义训练语料")
                req["file_path"] = str(source_dir / "corpus.txt")
            spec_body, custom_text = build_training_spec(req)
            if source_input:
                if spec_body["input"]["sha256"] != source_input.get("sha256"):
                    raise ValueError("来源语料与冻结的 SHA-256 不一致")
                spec_body["input"]["name"] = source_input["name"]
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, str(e)) from e

        label = body.label or f"lr={body.lr:g} · {body.steps}步"
        meta = {"question_id": body.question_id or None, "label": label, "note": ""}
        spec = sweep_mgr.submit(spec_body, meta, custom_text=custom_text)
        if body.question_id:
            try:
                store.update_question(body.question_id, {})
            except KeyError:
                pass
        return store.get_run(spec["id"])

    @app.post("/api/runs/pytorch-probe")
    def api_start_probe_run(body: ProbeRunRequest) -> dict[str, Any]:
        cfg_settings = _load_settings()
        req = {k: v for k, v in body.model_dump().items() if v is not None}
        if "cache_dir" not in req and cfg_settings.get("cache_dir"):
            req["cache_dir"] = cfg_settings["cache_dir"]
        try:
            spec_body = build_probe_spec(
                req,
                runs_dir=store.runs_dir,
                default_hf_endpoint=cfg_settings["hf_endpoint"],
            )
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, str(e)) from e

        label = body.label or f"探针 · {spec_body['model']['name']} · {len(body.prompt.strip())} 字"
        meta = {"question_id": body.question_id or None, "label": label, "note": ""}
        spec = sweep_mgr.submit(spec_body, meta)
        if body.question_id:
            try:
                store.update_question(body.question_id, {})
            except KeyError:
                pass
        return store.get_run(spec["id"])

    @app.post("/api/runs/{rid}/cancel")
    def api_cancel_run(rid: str) -> dict[str, Any]:
        try:
            sweep_mgr.cancel_run(rid)
            return store.get_run(rid)
        except KeyError as e:
            raise HTTPException(404, f"找不到运行 {rid}") from e

    @app.get("/api/runs/{rid}/replay")
    def api_replay(rid: str) -> dict[str, Any]:
        try:
            return read_replay(store.run_dir(rid))
        except (KeyError, FileNotFoundError) as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/runs/{rid}/replay/compare")
    def api_replay_frame(rid: str, before: str, after: str, layer: int = 0, head: int = 0) -> dict[str, Any]:
        try:
            return compare_replay(store.run_dir(rid), before, after, layer=layer, head=head)
        except (KeyError, FileNotFoundError) as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/runs/{rid}/probe/overview")
    def api_probe_overview(rid: str) -> dict[str, Any]:
        try:
            rdir = store.run_dir(rid)
            # Pre-fix imports may still contain the original run ID in this derived file.
            return archive.local_probe_overview(read_probe_overview(rdir), read_json(rdir / "spec.json"))
        except (KeyError, FileNotFoundError) as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/runs/{rid}/probe/attention")
    def api_probe_attention(rid: str, layer: int = 0, head: int = 0) -> dict[str, Any]:
        try:
            rdir = store.run_dir(rid)
            return read_attention_slice(rdir, layer=layer, head=head)
        except (KeyError, FileNotFoundError) as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/runs/{rid}/probe/token")
    def api_probe_token(rid: str, pos: int = 0, layer: int | None = None) -> dict[str, Any]:
        try:
            rdir = store.run_dir(rid)
            return read_token_drilldown(rdir, pos=pos, layer=layer)
        except (KeyError, FileNotFoundError) as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/runs/compare")
    def api_compare(body: CompareRequest) -> dict[str, Any]:
        if len(body.run_ids) < 2 or len(set(body.run_ids)) != len(body.run_ids):
            raise HTTPException(400, "请至少选择两次独立运行，运行编号不能重复")
        runs: list[dict[str, Any]] = []
        series_by_run: dict[str, dict[str, Any]] = {}
        for rid in body.run_ids:
            try:
                r = store.get_run(rid, with_summary=False)
                evs = store.all_events(rid)
                r["summary"] = summarize(r["spec"], evs)
                runs.append(r)
                if r["spec"]["source"] == "pytorch" and r["spec"].get("kind") == "inference":
                    ov = read_json(store.run_dir(rid) / "artifacts" / "probe_overview.json")
                    if ov:
                        series_by_run[rid] = {
                            "layer_activations": ov["layer_activations"],
                            "timing": ov["timing"],
                            "generated_text": ov["generated_text"],
                            "prompt_len": ov["prompt_len"],
                            "total_len": ov["total_len"],
                        }
                    else:
                        chunks = [e for e in evs if e.get("type") == "chunk"]
                        series_by_run[rid] = {
                            "layer_activations": [],
                            "timing": {},
                            "generated_text": "".join(c["text"] for c in chunks if c.get("channel") == "response"),
                            "prompt_len": 0,
                            "total_len": 0,
                        }
                elif r["spec"]["source"] == "pytorch":
                    series_by_run[rid] = {
                        "steps": [
                            {"step": e["step"], "t": e["t"], "loss": e.get("loss"), "lr": e.get("lr"),
                             "grad_norm": e.get("grad_norm"), "layers": e.get("layers")}
                            for e in evs if e.get("type") == "step"
                        ],
                        "vals": [e for e in evs if e.get("type") == "val"],
                        "params": [e for e in evs if e.get("type") == "param"],
                        "snapshots": [e for e in evs if e.get("type") == "snapshot"],
                    }
                else:
                    trials = r["summary"]["trials"]
                    latest = trials[-1]["trial"] if trials else None
                    chunks = [e for e in evs if e.get("type") == "chunk" and e.get("trial", 1) == latest]
                    series_by_run[rid] = {
                        "trial": latest,
                        "text": "".join(c["text"] for c in chunks if c.get("channel") == "response"),
                        "thinking": "".join(c["text"] for c in chunks if c.get("channel") == "thinking"),
                        "chunk_times": [round(c["t"], 4) for c in inference_arrivals(chunks)],
                    }
            except KeyError as e:
                raise HTTPException(404, f"找不到运行 {rid}") from e

        diff = compare_runs(runs)
        return {"comparison": diff, "runs": runs, "series": series_by_run}

    # ---------- 单变量批量扫参 ----------
    @app.get("/api/sweeps/variables/{rid}")
    def api_sweep_variables(rid: str) -> dict[str, Any]:
        try:
            run = store.get_run(rid, with_summary=True)
        except KeyError as e:
            raise HTTPException(404, f"找不到运行 {rid}") from e
        return available_sweep_variables(run)

    @app.get("/api/sweeps")
    def api_list_sweeps(
        question_id: str | None = None,
        limit: int | None = Query(default=None, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> list[dict[str, Any]]:
        return sweep_mgr.list_sweeps(question_id=question_id, limit=limit, offset=offset)

    @app.post("/api/sweeps")
    def api_create_sweep(body: SweepCreateRequest) -> dict[str, Any]:
        try:
            return sweep_mgr.create_sweep(
                baseline_run_id=body.baseline_run_id,
                variable_key=body.variable_key,
                values=body.values,
                question_id=body.question_id,
                auto_create_question=body.auto_create_question,
                title=body.title,
            )
        except KeyError as e:
            raise HTTPException(404, f"找不到关联记录：{e}") from e
        except RunOwnedElsewhere:
            raise
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/sweeps/{sid}")
    def api_get_sweep(sid: str) -> dict[str, Any]:
        try:
            return sweep_mgr.get_sweep(sid)
        except KeyError as e:
            raise HTTPException(404, f"找不到扫参任务 {sid}") from e

    @app.post("/api/sweeps/{sid}/cancel")
    def api_cancel_sweep(sid: str) -> dict[str, Any]:
        try:
            return sweep_mgr.cancel(sid)
        except KeyError as e:
            raise HTTPException(404, f"找不到扫参任务 {sid}") from e

    # ---------- 离线报告与归档导出/导入 ----------
    @app.get("/api/questions/{qid}/report.md")
    def api_question_report_md(qid: str, download: bool = False, share: bool = False):
        try:
            md = generate_question_report_md(store, qid, share=share)
        except KeyError as e:
            raise HTTPException(404, f"找不到问题 {qid}") from e
        filename = f"latentlab_{qid}_report.md"
        if download:
            return Response(
                content=md,
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        return {"question_id": qid, "filename": filename, "markdown": md}

    @app.exception_handler(archive.BundleTooLarge)
    async def oversized_bundle(request: Request, exc: archive.BundleTooLarge):
        return JSONResponse({"detail": str(exc)}, status_code=413)

    @app.get("/api/questions/{qid}/export.zip")
    def api_export_question_zip(qid: str, include_artifacts: bool = True) -> Response:
        try:
            zip_bytes = export_question_zip(store, qid, include_artifacts=include_artifacts)
        except KeyError as e:
            raise HTTPException(404, f"找不到问题 {qid}") from e
        filename = f"latentlab_{qid}_bundle.zip"
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/runs/{rid}/export.zip")
    def api_export_run_zip(rid: str, include_artifacts: bool = True) -> Response:
        try:
            zip_bytes = export_run_zip(store, rid, include_artifacts=include_artifacts)
        except KeyError as e:
            raise HTTPException(404, f"找不到运行 {rid}") from e
        filename = f"latentlab_{rid}_bundle.zip"
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/archive/import")
    async def api_import_archive(request: Request) -> dict[str, Any]:
        # Count the incoming bytes before ZIP parsing, including chunked uploads.
        multipart = request.headers.get("content-type", "").lower().startswith("multipart/form-data")
        size_limit = archive.MAX_ZIP_BYTES + (64 * 1024 if multipart else 0)
        message = "实验包超过导入上限，请按运行分别导出或去掉权重"
        declared = request.headers.get("content-length")
        if declared and declared.isdecimal() and int(declared) > size_limit:
            raise archive.BundleTooLarge(message)

        async def chunks():
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > size_limit:
                    raise MultiPartException(message)
                yield chunk

        try:
            if multipart:
                form = await MultiPartParser(request.headers, chunks(), max_files=1, max_fields=8).parse()
                try:
                    upload = next((v for v in form.values() if hasattr(v, "file")), None)
                    if not upload:
                        raise ValueError("缺少实验包文件")
                    if upload.size and upload.size > archive.MAX_ZIP_BYTES:
                        raise archive.BundleTooLarge(message)
                    return await run_in_threadpool(import_bundle_zip, store, upload.file)
                finally:
                    await form.close()
            with SpooledTemporaryFile(max_size=4 * 1024 * 1024) as raw:
                async for chunk in chunks():
                    await run_in_threadpool(raw.write, chunk)
                return await run_in_threadpool(import_bundle_zip, store, raw)
        except archive.BundleTooLarge:
            raise
        except MultiPartException as e:
            raise HTTPException(413 if e.message == message else 400, e.message) from e
        except (ValueError, zipfile.BadZipFile, UnicodeDecodeError) as e:
            raise HTTPException(400, str(e)) from e
        except OSError as e:
            raise HTTPException(507, "导入失败，请检查可用磁盘空间和写入权限") from e

    # ---------- 静态前端挂载 ----------
    if web_dir.is_dir() and (web_dir / "index.html").exists():
        assets_dir = web_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            candidate = (web_dir / full_path).resolve()
            if full_path and candidate.is_file() and web_dir.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(web_dir / "index.html")

    return app


_default_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
