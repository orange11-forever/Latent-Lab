"""单变量批量扫参（Parameter Sweep）引擎。

设计原则：
- 严格遵循单变量控制原则：基于一次已有运行（baseline）克隆全部受控条件，仅覆盖一个指定参数。
- 严格串行调度：后台独立工作线程按顺序逐个启动候选运行，避免并发争抢本地 GPU / CPU / 推理服务导致耗时失真。
- 容错继续：单个极端参数值（如过大学习率导致 Loss NaN 发散）失败后，记录失败原因并继续后续候选值。
"""

from __future__ import annotations

import copy
import math
import re
import threading
from pathlib import Path
from typing import Any

from .compare import compare_sweep, sweep_baseline
from .experiments import probe_request, supported_probe_dtypes, training_request
from .inference import InferenceRegistry, InferenceRunner, RunOwnedElsewhere
from .probe import DEFAULT_HF_ENDPOINT, ProbeManager, build_probe_spec
from .scheduler import WorkspaceScheduler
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
        resolved = (run.get("summary") or {}).get("resolved") or {}
        dtypes = supported_probe_dtypes(spec)
        limit = int(cfg.get("max_seq_len", 384))
        length = int(cfg.get("max_new_tokens", 16))
        context = min(int(mdl.get("context_length") or 1024), 1024)
        if resolved.get("max_seq_len") and resolved["max_seq_len"] < limit:
            context = min(context, resolved["max_seq_len"])
        max_effective = min(context, limit)
        steps = [n for n in (0, 1, 4, 8, 16, 32) if n < max_effective]
        lengths = sorted({n for n in (16, 32, 64, 128, 256, 384, context)
                          if max(16, length + 1) <= n <= context})
        variables = [
            {
                "key": "config.temperature",
                "label": "温度 (temperature)",
                "type": "float",
                "current": cfg.get("temperature", 0.0),
                "suggested": [0.0, 0.5, 1.0] if resolved.get("max_new_tokens", length) else [],
            },
            {
                "key": "config.max_new_tokens",
                "label": "生成步数 (max_new_tokens)",
                "type": "int",
                "current": cfg.get("max_new_tokens", 16),
                "suggested": steps,
            },
            {
                "key": "config.max_seq_len",
                "label": "序列上限 (max_seq_len)",
                "type": "int",
                "current": limit,
                "suggested": lengths,
            },
        ]
        variables = [v for v in variables if len(v["suggested"]) >= 2]
        if len(dtypes) >= 2:
            variables.append({
                "key": "config.dtype", "label": "计算精度 (dtype)", "type": "enum",
                "current": resolved.get("dtype") or cfg.get("dtype", "auto"),
                "choices": dtypes, "suggested": dtypes,
            })
        if mdl.get("source_type") != "char_snapshot" and resolved.get("chat_template_available") is not False:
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
        return summary.get("min_val_loss"), summary.get("max_grad_norm")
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
        self._lock = store.workspace_lock
        self._cancel_flags: dict[str, threading.Event] = {}
        self._scheduler = WorkspaceScheduler(store, train_mgr, probe_mgr, inference_runner, self._recover_interrupted)

    def submit(self, spec_body: dict, meta: dict, custom_text: str | None = None) -> dict:
        return self._scheduler.submit(spec_body, meta, custom_text)

    def cancel_run(self, rid: str) -> None:
        self._scheduler.cancel_run(rid)

    def recover_if_idle(self) -> None:
        self._scheduler.recover_if_idle()

    def close(self) -> None:
        with self._lock:
            for flag in self._cancel_flags.values():
                flag.set()
        self._scheduler.close()

    def _recover_interrupted(self) -> None:
        """Only called under the scheduler lease, after child and HTTP worker recovery."""
        for path in self.sweeps_dir.glob("sweep-*.json"):
            sw = read_json(path)
            if not sw or sw.get("status") not in {"queued", "running"}:
                continue
            for item in sw.get("items") or []:
                if item.get("status") in TERMINAL:
                    continue
                item["status"] = "cancelled"
                rid = item.get("run_id")
                if rid:
                    try:
                        state = self.store.status(rid)
                    except KeyError:
                        continue
                    if state.get("status") in TERMINAL:
                        item.update(status=state["status"], error=state.get("error"))
            sw.update(status="cancelled", ended_at=now_iso(), interrupted=True)
            write_json(path, sw)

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
        inp = baseline_spec.get("input") or {}
        req = training_request(baseline_spec)
        dataset_id = req["dataset_id"]
        if dataset_id == "custom":
            corpus_path = baseline_dir / "corpus.txt"
            if not corpus_path.is_file():
                raise ValueError(f"基准运行 {baseline_spec.get('id')} 缺少自定义语料文件 corpus.txt")
            req["file_path"] = str(corpus_path)

        req[variable_key.split(".", 1)[1]] = val
        spec_body, custom_text = build_training_spec(req)
        if dataset_id == "custom":
            if spec_body["input"]["sha256"] != inp.get("sha256"):
                raise ValueError("基准语料文件与冻结的 SHA-256 指纹不一致")
            if inp.get("name"):
                spec_body["input"]["name"] = inp["name"]
        return spec_body, custom_text

    def _build_probe_candidate(
        self, baseline_spec: dict[str, Any], variable_key: str, val: Any, resolved: dict | None = None
    ) -> dict[str, Any]:
        req = probe_request(baseline_spec, resolved)
        req[variable_key.split(".", 1)[1]] = val
        candidate = build_probe_spec(
            req,
            runs_dir=self.store.runs_dir,
            default_hf_endpoint=self._default_hf_endpoint_fn(),
        )
        context = candidate["model"].get("context_length")
        if context and ((variable_key == "config.max_new_tokens" and val >= context)
                        or (variable_key == "config.max_seq_len" and val > context)):
            raise ValueError(f"候选值超出模型的有效上下文长度（{context}）")
        if variable_key == "config.dtype" and val not in supported_probe_dtypes(candidate):
            raise ValueError("该设备或模型无法以指定精度执行探针")
        return candidate

    @staticmethod
    def _external_request(baseline_spec: dict[str, Any], variable_key: str, val: Any) -> dict[str, Any]:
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

        return req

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
        baseline = self.store.get_run(baseline_run_id)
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
                self._build_probe_candidate(baseline_spec, variable_key, nv, baseline["summary"].get("resolved"))
            else:
                req = self._external_request(baseline_spec, variable_key, nv)
                adapter = self.backends.for_request(source, req)
                if not adapter.base_url:
                    raise ValueError("外部推理服务地址未配置，无法创建扫参")
                adapter.validate_options(req["options"])

        qid = (question_id or "").strip() or None
        if qid is not None and not self.store.get_question(qid):
            raise KeyError(f"找不到问题 {qid}")

        var_label = var_meta["label"]
        clean_title = (title or "").strip() or f"{var_label} 单变量批量扫参"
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

        with self._scheduler.admit():
            if qid is None and auto_create_question:
                q = self.store.create_question(
                    title=clean_title,
                    hypothesis=f"固定 {baseline_run_id} 的其余条件，观察 {var_label} 变化对核心指标的影响。",
                    variable=var_label,
                )
                qid = q["id"]
            sid, seq = self._next_sweep_id()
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
            self._cancel_flags[sid] = threading.Event()
            self._scheduler.enqueue(lambda: self._execute_sweep(sid), lambda message: self._fail_sweep(sid, message))

        return self.get_sweep(sid)

    def cancel(self, sid: str) -> dict[str, Any]:
        active = None
        with self._lock:
            path = self._sweep_path(sid)
            sw = read_json(path)
            if not sw:
                raise KeyError(sid)
            if sw.get("status") not in TERMINAL:
                event = self._cancel_flags.get(sid)
                if event is None:
                    raise RunOwnedElsewhere("当前实例没有这个扫参任务的调度权，请在发起任务的窗口取消。")
                event.set()
                sw["cancel_requested"] = True
                for item in sw.get("items") or []:
                    if item.get("status") == "pending":
                        item["status"] = "cancelled"
                    elif item.get("status") in {"queued", "running"}:
                        active = item.get("run_id")
                if not active:
                    sw.update(status="cancelled", ended_at=now_iso())
                write_json(path, sw)
        if active:
            self.cancel_run(active)
        return self.get_sweep(sid)

    def _fail_sweep(self, sid: str, message: str) -> None:
        with self._lock:
            self._cancel_flags.pop(sid, None)
            path = self._sweep_path(sid)
            sw = read_json(path)
            if not sw or sw.get("status") in TERMINAL:
                return
            for item in sw["items"]:
                if item.get("status") not in TERMINAL:
                    item.update(status="cancelled", error="调度失败，未继续执行。")
            sw.update(status="failed", ended_at=now_iso(), error=message)
            write_json(path, sw)

    def _execute_sweep(self, sid: str) -> None:
        with self._lock:
            path = self._sweep_path(sid)
            sw = read_json(path)
            stop = self._cancel_flags[sid]
            if sw["status"] in TERMINAL:
                self._cancel_flags.pop(sid, None)
                return
            sw.update(status="running", started_at=now_iso())
            write_json(path, sw)

        bid, key = sw["baseline_run_id"], sw["variable_key"]
        baseline = self.store.get_run(bid)
        spec, folder = baseline["spec"], self.store.run_dir(bid)
        source, kind, qid = sw["source"], sw["kind"], sw.get("question_id")
        for item in sw["items"]:
            if stop.is_set():
                break
            try:
                custom = None
                if source == "pytorch" and kind == "training":
                    body, custom = self._build_training_candidate(folder, spec, key, item["value"])
                elif source == "pytorch":
                    body = self._build_probe_candidate(spec, key, item["value"], baseline["summary"].get("resolved"))
                else:
                    body = self.backends.build_spec(source, self._external_request(spec, key, item["value"]))
                meta = {"question_id": qid, "label": item["label"], "note": f"来自单变量扫参 {sid}（基准 {bid}）"}
                with self._lock:
                    if stop.is_set():
                        break
                    if qid:
                        self.store.update_question(qid, {})
                    created = self._scheduler.create_run(body, meta, custom)
                    rid = created["id"]
                    item.update(run_id=rid, status="running")
                    write_json(path, sw)
                self._scheduler.execute(created, stop)
                record = self.store.get_run(rid)
                status, summary = record["status"], record["summary"]
                primary, secondary = _extract_item_metrics(source, kind, summary)
                item.update(status=status["status"], error=status.get("error") or summary.get("error"),
                            primary_metric=primary, secondary_metric=secondary)
            except Exception as exc:
                item.update(status="failed", error=str(exc))
            with self._lock:
                if not stop.is_set():
                    write_json(path, sw)

        with self._lock:
            if stop.is_set():
                sw["cancel_requested"] = True
                for item in sw["items"]:
                    if item["status"] not in TERMINAL:
                        item["status"] = "cancelled"
                sw["status"] = "cancelled"
            elif all(it["status"] == "failed" for it in sw["items"]):
                sw["status"] = "failed"
                sw["error"] = "所有候选运行均失败，请查看各项错误。"
            else:
                sw["status"] = "done"
            sw["ended_at"] = now_iso()
            write_json(path, sw)
            self._cancel_flags.pop(sid, None)

    def enrich_sweep(self, sweep_dict: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(sweep_dict)
        source, kind = out.get("source", ""), out.get("kind", "")
        out["metrics_meta"] = _metrics_meta_for(source, kind)
        baseline = sweep_baseline(self.store, out)
        variable = out.get("variable_key", "")
        items = out.get("items") or []
        successful = []
        for item in items:
            rid = item.get("run_id")
            item.update(primary_metric=None, secondary_metric=None, sample_count=None, comparison=None)
            if not rid:
                continue
            try:
                run = self.store.get_run(rid)
            except KeyError:
                item.update(status="failed", error="缺少对应的运行记录")
                continue
            status, summary = run["status"], run["summary"]
            item.update(status=status["status"], error=status.get("error") or summary.get("error") or item.get("error"))
            if item["status"] != "done":
                continue
            successful.append(run)
            item["comparison"] = compare_sweep(baseline, [run], variable)
            item["primary_metric"], item["secondary_metric"] = _extract_item_metrics(source, kind, summary)
            if kind == "training":
                item.update(sample_count=summary.get("val_samples"), val_count=summary.get("val_count"),
                            val_every=summary.get("val_every"), extrema_scope=summary.get("extrema_scope"))
            elif source == "pytorch":
                item["sample_count"] = summary.get("total_tokens")
            else:
                item["sample_count"] = ((summary.get("aggregate") or {}).get("wall_s") or {}).get("n")

        out["total_count"] = len(items)
        out["completed_count"] = sum(it.get("status") in TERMINAL for it in items)
        out["success_count"] = len(successful)
        out["failed_count"] = sum(it.get("status") == "failed" for it in items)
        out["cancelled_count"] = sum(it.get("status") == "cancelled" for it in items)
        out["run_ids"] = [it["run_id"] for it in items if it.get("run_id")]
        out["comparison"] = compare_sweep(baseline, successful, variable)
        return out

    def get_sweep(self, sid: str) -> dict[str, Any]:
        self._scheduler.recover_if_idle()
        with self._lock:
            path = self._sweep_path(sid)
            sw = read_json(path)
        if not sw:
            raise KeyError(sid)
        return self.enrich_sweep(sw)

    def list_sweeps(self, question_id: str | None = None, *, limit: int | None = None,
                    offset: int = 0) -> list[dict[str, Any]]:
        self._scheduler.recover_if_idle()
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
        page = docs[offset:] if limit is None else docs[offset:offset + limit]
        return [self.enrich_sweep(d) for d in page]
