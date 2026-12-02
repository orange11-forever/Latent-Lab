"""单变量批量扫参（Parameter Sweep）引擎。

设计原则：
- 严格遵循单变量控制原则：基于一次已有运行（baseline）克隆全部受控条件，仅覆盖一个指定参数。
- 严格串行调度：后台独立工作线程按顺序逐个启动候选运行，避免并发争抢本地 GPU / CPU / 推理服务导致耗时失真。
- 容错继续：单个极端参数值（如过大学习率导致 Loss NaN 发散）失败后，记录失败原因并继续后续候选值。
"""

from __future__ import annotations

import copy
import math
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any

from .compare import compare_runs
from .inference import InferenceRegistry, InferenceRunner, RunOwnedElsewhere
from .probe import DEFAULT_HF_ENDPOINT, ProbeManager, build_probe_spec
from .store import TERMINAL, Store, now_iso, read_json, write_json
from .trainer import TrainingManager, build_training_spec


def _extract_spec_and_meta(run_or_spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if "spec" in run_or_spec and isinstance(run_or_spec["spec"], dict):
        return run_or_spec["spec"], run_or_spec.get("meta") or {}
    return run_or_spec, {}


def available_sweep_variables(run: dict[str, Any]) -> dict[str, Any]:
    """返回指定基准运行支持单变量扫参的参数列表与推荐候选值。"""
    spec, meta = _extract_spec_and_meta(run)
    rid = spec.get("id", "")
    source = spec.get("source", "")
    kind = spec.get("kind", "")
    mdl = spec.get("model") or {}
    inp = spec.get("input") or {}
    cfg = spec.get("config") or {}
    baseline_label = meta.get("label") or mdl.get("name") or rid

    variables: list[dict[str, Any]] = []

    if source == "pytorch" and kind == "training":
        variables = [
            {
                "key": "config.lr",
                "label": "学习率 (lr)",
                "type": "float",
                "current": cfg.get("lr", 1e-3),
                "suggested": [0.0003, 0.001, 0.003, 0.01, 0.03],
            },
            {
                "key": "config.lr_schedule",
                "label": "学习率调度 (lr_schedule)",
                "type": "enum",
                "current": cfg.get("lr_schedule", "constant"),
                "choices": ["constant", "linear", "cosine"],
                "suggested": ["constant", "linear", "cosine"],
            },
            {
                "key": "config.batch_size",
                "label": "批大小 (batch_size)",
                "type": "int",
                "current": cfg.get("batch_size", 64),
                "suggested": [16, 32, 64, 128],
            },
            {
                "key": "config.block_size",
                "label": "序列长度 (block_size)",
                "type": "int",
                "current": cfg.get("block_size", 128),
                "suggested": [32, 64, 128],
            },
            {
                "key": "config.grad_clip",
                "label": "梯度裁剪 (grad_clip)",
                "type": "float",
                "current": cfg.get("grad_clip", 0.0),
                "suggested": [0.0, 0.5, 1.0, 5.0],
            },
            {
                "key": "config.weight_decay",
                "label": "权重衰减 (weight_decay)",
                "type": "float",
                "current": cfg.get("weight_decay", 0.01),
                "suggested": [0.0, 0.01, 0.1],
            },
            {
                "key": "model.dropout",
                "label": "Dropout",
                "type": "float",
                "current": mdl.get("dropout", 0.1),
                "suggested": [0.0, 0.1, 0.2, 0.3],
            },
            {
                "key": "model.n_layer",
                "label": "层数 (n_layer)",
                "type": "int",
                "current": mdl.get("n_layer", 4),
                "suggested": [2, 4, 6],
            },
            {
                "key": "config.seed",
                "label": "随机种子 (seed)",
                "type": "int",
                "current": cfg.get("seed", 42),
                "suggested": [42, 43, 44],
            },
        ]
    elif source in ("ollama", "openai_compatible"):
        opts = cfg.get("options") or {}
        variables = [
            {
                "key": "options.temperature",
                "label": "温度 (temperature)",
                "type": "float",
                "current": opts.get("temperature"),
                "suggested": [0.0, 0.3, 0.7, 1.0],
            },
            {
                "key": "options.top_p",
                "label": "核采样 (top_p)",
                "type": "float",
                "current": opts.get("top_p"),
                "suggested": [0.5, 0.8, 0.95, 1.0],
            },
        ]
        if source == "ollama":
            variables.extend([
                {
                    "key": "options.num_ctx",
                    "label": "上下文窗口 (num_ctx)",
                    "type": "int",
                    "current": opts.get("num_ctx"),
                    "suggested": [2048, 4096, 8192],
                },
                {
                    "key": "options.num_predict",
                    "label": "最大输出 (num_predict)",
                    "type": "int",
                    "current": opts.get("num_predict"),
                    "suggested": [64, 128, 256],
                },
                {
                    "key": "config.think",
                    "label": "思考模式 (think)",
                    "type": "bool",
                    "current": cfg.get("think"),
                    "choices": [False, True],
                    "suggested": [False, True],
                },
            ])
        elif source == "openai_compatible":
            variables.append({
                "key": "options.max_tokens",
                "label": "最大输出 (max_tokens)",
                "type": "int",
                "current": opts.get("max_tokens"),
                "suggested": [64, 128, 256],
            })
    elif source == "pytorch" and kind == "inference":
        variables = [
            {
                "key": "config.dtype",
                "label": "计算精度 (dtype)",
                "type": "enum",
                "current": cfg.get("dtype", "auto"),
                "choices": ["float32", "float16", "bfloat16"],
                "suggested": ["float32", "float16"],
            },
            {
                "key": "config.temperature",
                "label": "温度 (temperature)",
                "type": "float",
                "current": cfg.get("temperature", 0.0),
                "suggested": [0.0, 0.5, 1.0],
            },
            {
                "key": "config.max_new_tokens",
                "label": "生成步数 (max_new_tokens)",
                "type": "int",
                "current": cfg.get("max_new_tokens", 16),
                "suggested": [8, 16, 32],
            },
        ]
        if mdl.get("source_type") != "char_snapshot":
            variables.append({
                "key": "input.apply_chat_template",
                "label": "对话模板 (chat_template)",
                "type": "bool",
                "current": bool(inp.get("apply_chat_template", False)),
                "choices": [False, True],
                "suggested": [False, True],
            })

    return {
        "run_id": rid,
        "source": source,
        "kind": kind,
        "baseline_label": baseline_label,
        "variables": variables,
    }


def _metrics_meta_for(source: str, kind: str) -> dict[str, str]:
    if source == "pytorch" and kind == "training":
        return {
            "primary_key": "min_val_loss",
            "primary_label": "最低验证 Loss",
            "secondary_key": "max_grad_norm",
            "secondary_label": "梯度范数峰值",
        }
    if source == "pytorch" and kind == "inference":
        return {
            "primary_key": "peak_activation_l2",
            "primary_label": "峰值层激活 L2",
            "secondary_key": "probe_forward_s",
            "secondary_label": "探针前向耗时 (s)",
        }
    return {
        "primary_key": "wall_s_median",
        "primary_label": "整轮耗时中位数 (s)",
        "secondary_key": "ttft_s_median",
        "secondary_label": "首分块延迟中位数 (s)",
    }


def _extract_item_metrics(source: str, kind: str, summary: dict[str, Any]) -> tuple[Any, Any]:
    if source == "pytorch" and kind == "training":
        primary = summary.get("min_val_loss")
        if primary is None:
            primary = summary.get("min_loss")
        secondary = summary.get("max_grad_norm")
        return primary, secondary
    if source == "pytorch" and kind == "inference":
        return summary.get("peak_activation_l2"), summary.get("probe_forward_s")
    agg = summary.get("aggregate") or {}
    return (agg.get("wall_s") or {}).get("median"), (agg.get("ttft_s") or {}).get("median")


def _normalize_single_value(var_meta: dict[str, Any], raw: Any) -> Any:
    key = var_meta["key"]
    vtype = var_meta["type"]
    if raw is None:
        raise ValueError(f"参数 {key} 的候选值不能为空")

    if vtype == "bool":
        if type(raw) is not bool:
            raise ValueError(f"参数 {key} 需要布尔值（true / false）")
        return raw

    if vtype == "enum":
        choices = var_meta.get("choices") or []
        if not isinstance(raw, str) or raw not in choices:
            raise ValueError(f"参数 {key} 取值无效：{raw!r}，可选值为 {choices}")
        return raw

    if vtype == "int":
        if isinstance(raw, bool) or not isinstance(raw, int):
            if isinstance(raw, float) and raw.is_integer() and math.isfinite(raw):
                val = int(raw)
            else:
                raise ValueError(f"参数 {key} 需要整数值，收到 {raw!r}")
        else:
            val = int(raw)
        if key in ("config.batch_size", "config.block_size", "model.n_layer",
                   "options.num_ctx", "options.num_predict", "options.max_tokens") and val < 1:
            raise ValueError(f"参数 {key} 必须为正整数（>= 1）")
        if key == "config.max_new_tokens" and not (0 <= val <= 128):
            raise ValueError("max_new_tokens 需在 0 ~ 128 之间")
        if key == "config.seed" and val < 0:
            raise ValueError("随机种子需为非负整数")
        return val

    if vtype == "float":
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"参数 {key} 需要数值，收到 {raw!r}")
        fval = float(raw)
        if not math.isfinite(fval):
            raise ValueError(f"参数 {key} 必须为有限数值")
        if key == "config.lr" and fval <= 0:
            raise ValueError("学习率 (lr) 必须大于 0")
        if key in ("config.grad_clip", "config.weight_decay") and fval < 0:
            raise ValueError(f"参数 {key} 不能为负数")
        if key == "model.dropout" and not (0.0 <= fval < 1.0):
            raise ValueError("Dropout 需在 [0.0, 1.0) 范围内")
        if key in ("options.temperature", "config.temperature") and fval < 0.0:
            raise ValueError("温度 (temperature) 不能小于 0")
        if key == "options.top_p" and not (0.0 < fval <= 1.0):
            raise ValueError("核采样 (top_p) 需在 (0.0, 1.0] 范围内")
        return fval

    raise ValueError(f"未知参数类型：{vtype}")


def _format_value_label(variable_key: str, val: Any) -> str:
    short = variable_key.split(".")[-1]
    if isinstance(val, float):
        return f"{short}={val:g}"
    return f"{short}={val}"


class SweepManager:
    """串行管理单变量扫参队列与持久化记录。"""

    def __init__(
        self,
        store: Store,
        backends: InferenceRegistry,
        inference_runner: InferenceRunner,
        train_mgr: TrainingManager,
        probe_mgr: ProbeManager,
        default_hf_endpoint_fn: Any = None,
    ):
        self.store = store
        self.backends = backends
        self.inference_runner = inference_runner
        self.train_mgr = train_mgr
        self.probe_mgr = probe_mgr
        self._default_hf_endpoint_fn = default_hf_endpoint_fn or (lambda: DEFAULT_HF_ENDPOINT)
        self.sweeps_dir = self.store.root / "sweeps"
        self.sweeps_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        self._cancel_flags: dict[str, threading.Event] = {}
        self._recover_interrupted()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _recover_interrupted(self) -> None:
        with self._lock:
            for p in self.sweeps_dir.glob("sweep-*.json"):
                sw = read_json(p)
                if not sw or sw.get("status") not in {"queued", "running"}:
                    continue
                for item in sw.get("items") or []:
                    if item.get("status") in {"pending", "queued", "running"}:
                        item["status"] = "cancelled"
                sw["status"] = "cancelled"
                sw["ended_at"] = now_iso()
                write_json(p, sw)

    def _next_sweep_id(self) -> tuple[str, int]:
        nums = [
            int(m.group(1))
            for p in self.sweeps_dir.glob("sweep-*.json")
            if (m := re.search(r"-(\d+)", p.name))
        ]
        n = max(nums, default=0) + 1
        return f"sweep-{n:04d}", n

    def _sweep_path(self, sid: str) -> Path:
        if not re.fullmatch(r"sweep-\d+", sid):
            raise KeyError(sid)
        p = self.sweeps_dir / f"{sid}.json"
        if not p.is_file():
            raise KeyError(sid)
        return p

    def _build_training_candidate(
        self, baseline_dir: Path, baseline_spec: dict[str, Any], variable_key: str, val: Any
    ) -> tuple[dict[str, Any], str | None]:
        mdl = baseline_spec.get("model") or {}
        inp = baseline_spec.get("input") or {}
        cfg = baseline_spec.get("config") or {}
        cap = baseline_spec.get("capture") or {}
        env = baseline_spec.get("environment") or {}

        dataset_id = inp.get("dataset_id") or "classical_cn"
        req: dict[str, Any] = {
            "dataset_id": dataset_id,
            "n_layer": mdl.get("n_layer", 4),
            "n_head": mdl.get("n_head", 4),
            "d_model": mdl.get("d_model", 128),
            "dropout": mdl.get("dropout", 0.1),
            "lr": cfg.get("lr", 1e-3),
            "lr_schedule": cfg.get("lr_schedule", "constant"),
            "batch_sampler": cfg.get("batch_sampler", "all_windows"),
            "batch_size": cfg.get("batch_size", 64),
            "block_size": cfg.get("block_size", 128),
            "steps": cfg.get("steps", 600),
            "weight_decay": cfg.get("weight_decay", 0.01),
            "grad_clip": cfg.get("grad_clip", 0.0),
            "seed": cfg.get("seed", 42),
            "device": env.get("device"),
            "log_every": cap.get("log_every"),
            "val_every": cap.get("val_every"),
            "param_every": cap.get("param_every"),
            "fault_inject": cfg.get("fault_inject"),
        }
        if dataset_id == "custom":
            corpus_path = baseline_dir / "corpus.txt"
            if not corpus_path.is_file():
                raise ValueError(f"基准运行 {baseline_spec.get('id')} 缺少自定义语料文件 corpus.txt")
            req["file_path"] = str(corpus_path)

        field_map = {
            "config.lr": "lr",
            "config.lr_schedule": "lr_schedule",
            "config.batch_size": "batch_size",
            "config.block_size": "block_size",
            "config.grad_clip": "grad_clip",
            "config.weight_decay": "weight_decay",
            "model.dropout": "dropout",
            "model.n_layer": "n_layer",
            "config.seed": "seed",
        }
        req[field_map[variable_key]] = val

        spec_body, custom_text = build_training_spec(req)
        if dataset_id == "custom":
            if spec_body["input"]["sha256"] != inp.get("sha256"):
                raise ValueError("基准语料文件与冻结的 SHA-256 指纹不一致")
            if inp.get("name"):
                spec_body["input"]["name"] = inp["name"]
        return spec_body, custom_text

    def _build_probe_candidate(
        self, baseline_spec: dict[str, Any], variable_key: str, val: Any
    ) -> dict[str, Any]:
        mdl = baseline_spec.get("model") or {}
        inp = baseline_spec.get("input") or {}
        cfg = baseline_spec.get("config") or {}
        env = baseline_spec.get("environment") or {}
        src_type = mdl.get("source_type") or "hf_hub"

        req: dict[str, Any] = {
            "model_source": src_type,
            "prompt": inp.get("prompt", ""),
            "apply_chat_template": bool(inp.get("apply_chat_template", False)),
            "max_new_tokens": cfg.get("max_new_tokens", 16),
            "max_seq_len": cfg.get("max_seq_len", 384),
            "temperature": cfg.get("temperature", 0.0),
            "dtype": cfg.get("dtype", "auto"),
            "seed": cfg.get("seed", 42),
            "device": env.get("device"),
        }
        if src_type == "local_dir":
            req["model_ref"] = mdl.get("model_ref")
        elif src_type == "hf_hub":
            req["model_ref"] = mdl.get("model_ref") or mdl.get("name")
            req["revision"] = mdl.get("revision") or "main"
            req["hf_endpoint"] = mdl.get("hf_endpoint")
            if mdl.get("cache_dir"):
                req["cache_dir"] = mdl.get("cache_dir")
        elif src_type == "char_snapshot":
            req["snapshot_run_id"] = mdl.get("snapshot_run_id")
            req["snapshot_tag"] = mdl.get("snapshot_tag")
            req["snapshot_step"] = mdl.get("snapshot_step")
            req["snapshot_fingerprint"] = mdl.get("fingerprint")

        field_map = {
            "config.dtype": "dtype",
            "config.temperature": "temperature",
            "config.max_new_tokens": "max_new_tokens",
            "input.apply_chat_template": "apply_chat_template",
        }
        req[field_map[variable_key]] = val
        return build_probe_spec(
            req,
            runs_dir=self.store.runs_dir,
            default_hf_endpoint=self._default_hf_endpoint_fn(),
        )

    def _build_external_candidate(
        self, baseline_spec: dict[str, Any], variable_key: str, val: Any
    ) -> dict[str, Any]:
        source = baseline_spec["source"]
        mdl = baseline_spec.get("model") or {}
        inp = baseline_spec.get("input") or {}
        cfg = baseline_spec.get("config") or {}
        env = baseline_spec.get("environment") or {}
        frozen_url = env.get("base_url") or env.get("ollama_url")

        options = copy.deepcopy(cfg.get("options") or {})
        req: dict[str, Any] = {
            "model": mdl.get("name"),
            "prompt": inp.get("prompt", ""),
            "system": inp.get("system"),
            "options": options,
            "think": cfg.get("think"),
            "keep_alive": cfg.get("keep_alive"),
            "base_url": frozen_url,
            "warmup": bool(cfg.get("warmup", False)),
            "repetitions": int(cfg.get("repetitions", 1)),
        }
        if variable_key.startswith("options."):
            opt_key = variable_key.split(".", 1)[1]
            req["options"][opt_key] = val
        elif variable_key == "config.think":
            req["think"] = val
        else:
            raise ValueError(f"不支持的外部推理扫参变量：{variable_key}")

        adapter = self.backends.get(source)
        target_url = frozen_url or adapter.base_url
        if target_url:
            adapter = adapter.at_url(target_url)
        return adapter.build_spec(req)

    def create_sweep(
        self,
        *,
        baseline_run_id: str,
        variable_key: str,
        values: list[Any],
        question_id: str | None = None,
        auto_create_question: bool = True,
        title: str | None = None,
    ) -> dict[str, Any]:
        baseline = self.store.get_run(baseline_run_id, with_summary=False)
        baseline_dir = self.store.run_dir(baseline_run_id)
        baseline_spec = baseline["spec"]
        baseline_meta = baseline.get("meta") or {}
        source = baseline_spec["source"]
        kind = baseline_spec.get("kind", "")

        avail = available_sweep_variables(baseline)
        var_lookup = {v["key"]: v for v in avail["variables"]}
        if variable_key not in var_lookup:
            raise ValueError(f"运行 {baseline_run_id} 不支持对参数 {variable_key!r} 进行单变量扫参")
        var_meta = var_lookup[variable_key]

        if not isinstance(values, list) or not (2 <= len(values) <= 12):
            raise ValueError("单变量扫参需提供 2 ~ 12 个候选取值")

        normalized: list[Any] = []
        seen: set[tuple[type, Any]] = set()
        for raw in values:
            nv = _normalize_single_value(var_meta, raw)
            token = (type(nv), nv)
            if token in seen:
                raise ValueError(f"扫参候选值存在重复项：{raw!r}")
            seen.add(token)
            normalized.append(nv)

        # 启动前对全部候选值做干跑配置校验，确保不会执行到中途才因静态配置非法而中断
        for nv in normalized:
            if source == "pytorch" and kind == "training":
                self._build_training_candidate(baseline_dir, baseline_spec, variable_key, nv)
            elif source == "pytorch" and kind == "inference":
                self._build_probe_candidate(baseline_spec, variable_key, nv)
            else:
                env = baseline_spec.get("environment") or {}
                frozen_url = env.get("base_url") or env.get("ollama_url")
                adapter = self.backends.get(source)
                target_url = frozen_url or adapter.base_url
                if not target_url:
                    raise ValueError("外部推理服务地址未配置，无法创建扫参")
                adapter.at_url(target_url)

        qid = (question_id or "").strip() or None
        if qid is not None and not self.store.get_question(qid):
            raise KeyError(f"找不到问题 {qid}")

        var_label = var_meta["label"]
        clean_title = (title or "").strip() or f"{var_label} 单变量批量扫参"
        if qid is None and auto_create_question:
            q = self.store.create_question(
                title=clean_title,
                hypothesis=f"固定 {baseline_run_id} 的其余条件，观察 {var_label} 变化对核心指标的影响。",
                variable=var_label,
            )
            qid = q["id"]

        items = [
            {
                "index": idx,
                "value": nv,
                "label": _format_value_label(variable_key, nv),
                "run_id": None,
                "status": "pending",
                "error": None,
                "primary_metric": None,
                "secondary_metric": None,
            }
            for idx, nv in enumerate(normalized)
        ]

        with self._lock:
            sid, seq = self._next_sweep_id()
            cancel_ev = threading.Event()
            self._cancel_flags[sid] = cancel_ev
            sweep_doc = {
                "id": sid,
                "seq": seq,
                "title": clean_title,
                "baseline_run_id": baseline_run_id,
                "baseline_label": avail["baseline_label"] or baseline_meta.get("label") or baseline_run_id,
                "question_id": qid,
                "source": source,
                "kind": kind,
                "variable_key": variable_key,
                "variable_label": var_label,
                "variable_type": var_meta["type"],
                "values": normalized,
                "status": "queued",
                "created_at": now_iso(),
                "started_at": None,
                "ended_at": None,
                "items": items,
            }
            write_json(self.sweeps_dir / f"{sid}.json", sweep_doc)
            self._queue.put(sid)

        return self.enrich_sweep(sweep_doc)

    def _cancel_underlying_run(self, source: str, kind: str, rid: str) -> None:
        try:
            rdir = self.store.run_dir(rid)
        except KeyError:
            return
        try:
            if source != "pytorch":
                self.inference_runner.cancel(rid, rdir)
            elif kind == "inference":
                self.probe_mgr.cancel(rid, rdir)
            else:
                self.train_mgr.cancel(rid, rdir)
        except RunOwnedElsewhere:
            pass

    def cancel(self, sid: str) -> dict[str, Any]:
        with self._lock:
            path = self._sweep_path(sid)
            sw = read_json(path)
            if not sw:
                raise KeyError(sid)
            ev = self._cancel_flags.setdefault(sid, threading.Event())
            ev.set()
            active_rids: list[str] = []
            if sw.get("status") not in TERMINAL:
                for item in sw.get("items") or []:
                    if item.get("status") == "pending":
                        item["status"] = "cancelled"
                    elif item.get("status") in {"queued", "running"} and item.get("run_id"):
                        active_rids.append(item["run_id"])
                        item["status"] = "cancelled"
                sw["status"] = "cancelled"
                sw["ended_at"] = now_iso()
                write_json(path, sw)
            source = sw["source"]
            kind = sw["kind"]

        for rid in active_rids:
            self._cancel_underlying_run(source, kind, rid)

        return self.get_sweep(sid)

    def _worker_loop(self) -> None:
        while True:
            sid = self._queue.get()
            try:
                self._execute_sweep(sid)
            except Exception:  # noqa: BLE001
                with self._lock:
                    p = self.sweeps_dir / f"{sid}.json"
                    sw = read_json(p)
                    if sw and sw.get("status") not in TERMINAL:
                        sw["status"] = "failed"
                        sw["ended_at"] = now_iso()
                        write_json(p, sw)
            finally:
                self._queue.task_done()

    def _execute_sweep(self, sid: str) -> None:
        with self._lock:
            path = self.sweeps_dir / f"{sid}.json"
            sw = read_json(path)
            if not sw:
                return
            cancel_ev = self._cancel_flags.setdefault(sid, threading.Event())
            if cancel_ev.is_set() or sw.get("status") == "cancelled":
                for item in sw.get("items") or []:
                    if item.get("status") == "pending":
                        item["status"] = "cancelled"
                sw["status"] = "cancelled"
                sw["ended_at"] = sw.get("ended_at") or now_iso()
                write_json(path, sw)
                return
            sw["status"] = "running"
            sw["started_at"] = now_iso()
            write_json(path, sw)

        baseline_id = sw["baseline_run_id"]
        baseline = self.store.get_run(baseline_id, with_summary=False)
        baseline_dir = self.store.run_dir(baseline_id)
        baseline_spec = baseline["spec"]
        source = sw["source"]
        kind = sw["kind"]
        variable_key = sw["variable_key"]
        qid = sw.get("question_id")
        num_items = len(sw.get("items") or [])

        for idx in range(num_items):
            if cancel_ev.is_set():
                break

            with self._lock:
                sw = read_json(path) or sw
                item = sw["items"][idx]
                if item.get("status") == "cancelled":
                    continue
                val = item["value"]
                label = item["label"]

            # 构建单次克隆规格并启动运行
            try:
                custom_text = None
                if source == "pytorch" and kind == "training":
                    spec_body, custom_text = self._build_training_candidate(
                        baseline_dir, baseline_spec, variable_key, val
                    )
                elif source == "pytorch" and kind == "inference":
                    spec_body = self._build_probe_candidate(baseline_spec, variable_key, val)
                else:
                    spec_body = self._build_external_candidate(baseline_spec, variable_key, val)

                meta = {
                    "question_id": qid,
                    "label": label,
                    "note": f"来自单变量扫参 {sid}（基准 {baseline_id}）",
                }
                created_spec = self.store.create_run(spec_body, meta)
                rid = created_spec["id"]
                if qid:
                    try:
                        self.store.update_question(qid, {})
                    except KeyError:
                        pass
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    sw = read_json(path) or sw
                    sw["items"][idx]["status"] = "failed"
                    sw["items"][idx]["error"] = str(exc)
                    write_json(path, sw)
                continue

            with self._lock:
                sw = read_json(path) or sw
                sw["items"][idx]["run_id"] = rid
                sw["items"][idx]["status"] = "running"
                write_json(path, sw)

            rdir = self.store.run_dir(rid)
            if source == "pytorch" and kind == "training":
                self.train_mgr.start(rdir, created_spec, custom_text=custom_text)
            elif source == "pytorch" and kind == "inference":
                self.probe_mgr.start(rdir, created_spec)
            else:
                self.inference_runner.start(rdir, created_spec)

            # 轮询直至当前候选运行进入终态（保证严格串行）
            while True:
                if cancel_ev.is_set():
                    self._cancel_underlying_run(source, kind, rid)
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        if self.store.status(rid).get("status") in TERMINAL:
                            break
                        time.sleep(0.05)
                    break

                st = self.store.status(rid)
                cur_status = st.get("status")
                if cur_status in TERMINAL:
                    break
                if cur_status == "stalled":
                    self._cancel_underlying_run(source, kind, rid)
                    break
                time.sleep(0.15)

            run_record = self.store.get_run(rid, with_summary=True)
            final_st = (run_record.get("status") or {}).get("status") or "failed"
            final_err = (run_record.get("status") or {}).get("error") or (run_record.get("summary") or {}).get("error")
            p_metric, s_metric = _extract_item_metrics(source, kind, run_record.get("summary") or {})

            with self._lock:
                sw = read_json(path) or sw
                if cancel_ev.is_set() and final_st not in {"done", "failed"}:
                    final_st = "cancelled"
                sw["items"][idx]["status"] = final_st
                sw["items"][idx]["error"] = final_err
                sw["items"][idx]["primary_metric"] = p_metric
                sw["items"][idx]["secondary_metric"] = s_metric
                write_json(path, sw)

        with self._lock:
            sw = read_json(path)
            if not sw:
                return
            if cancel_ev.is_set() or sw.get("status") == "cancelled":
                for item in sw.get("items") or []:
                    if item.get("status") in {"pending", "queued", "running"}:
                        item["status"] = "cancelled"
                sw["status"] = "cancelled"
            else:
                sw["status"] = "done"
            sw["ended_at"] = sw.get("ended_at") or now_iso()
            write_json(path, sw)

    def enrich_sweep(self, sweep_dict: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(sweep_dict)
        source = out.get("source", "")
        kind = out.get("kind", "")
        out["metrics_meta"] = _metrics_meta_for(source, kind)

        loaded_runs: list[dict[str, Any]] = []
        for item in out.get("items") or []:
            rid = item.get("run_id")
            if not rid:
                continue
            try:
                run = self.store.get_run(rid, with_summary=True)
            except KeyError:
                continue
            loaded_runs.append(run)
            r_st = (run.get("status") or {}).get("status")
            if r_st:
                item["status"] = r_st
            r_err = (run.get("status") or {}).get("error") or (run.get("summary") or {}).get("error")
            if r_err:
                item["error"] = r_err
            p_metric, s_metric = _extract_item_metrics(source, kind, run.get("summary") or {})
            item["primary_metric"] = p_metric
            item["secondary_metric"] = s_metric

        items = out.get("items") or []
        out["total_count"] = len(items)
        out["completed_count"] = sum(1 for it in items if it.get("status") in TERMINAL)
        out["run_ids"] = [it["run_id"] for it in items if it.get("run_id")]

        if len(loaded_runs) >= 2:
            diff = compare_runs(loaded_runs)
            out["comparison"] = {
                "control_status": diff["control_status"],
                "control_message": diff["control_message"],
                "changed_keys": diff["changed_keys"],
            }
        else:
            out["comparison"] = None

        return out

    def get_sweep(self, sid: str) -> dict[str, Any]:
        with self._lock:
            path = self._sweep_path(sid)
            sw = read_json(path)
        if not sw:
            raise KeyError(sid)
        return self.enrich_sweep(sw)

    def list_sweeps(self, question_id: str | None = None) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        with self._lock:
            paths = list(self.sweeps_dir.glob("sweep-*.json"))
            for p in paths:
                sw = read_json(p)
                if not sw:
                    continue
                if question_id and sw.get("question_id") != question_id:
                    continue
                docs.append(sw)
        docs.sort(key=lambda d: d.get("seq", 0), reverse=True)
        return [self.enrich_sweep(d) for d in docs]
