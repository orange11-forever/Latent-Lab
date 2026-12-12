"""对照分析与数据出处防混校验。

规则：
1. 叠图要求后端和任务一致，并核对外部服务地址。
2. 对照训练配置和探针实测条件，缺少执行证据时明确标为无法核实：
   - 仅 1 处业务变量不同 → 单变量对照（✓）
   - 0 处不同 → 重复实验
   - 多于 1 处不同 → 多变量警告（⚠）
3. 设备变化会影响实际计算，另列环境差异提醒。
"""

from __future__ import annotations

from typing import Any


EXTERNAL_FIELDS: list[tuple[str, str, Any]] = [
    ("model.name", "模型名称", lambda s: (s.get("model") or {}).get("name")),
    ("input.prompt", "提示词", lambda s: _short_prompt((s.get("input") or {}).get("prompt", ""))),
    ("input.system", "系统提示词", lambda s: (s.get("input") or {}).get("system") or "（无）"),
    ("config.warmup", "自动预热", lambda s: (s.get("config") or {}).get("warmup", False)),
    ("config.repetitions", "测量轮数", lambda s: (s.get("config") or {}).get("repetitions", 1)),
]

OLLAMA_FIELDS = [
    ("model.digest", "模型摘要 (digest)", lambda s: (s.get("model") or {}).get("digest") or "未知"),
    ("config.think", "思考模式 (think)", lambda s: (s.get("config") or {}).get("think")),
    ("config.keep_alive", "模型驻留时间 (keep_alive)", lambda s: (s.get("config") or {}).get("keep_alive")),
]

OPTION_LABELS = {
    "temperature": "温度 (temperature)", "seed": "随机种子 (seed)", "num_ctx": "上下文窗口 (num_ctx)",
    "num_predict": "最大输出 (num_predict)", "max_tokens": "最大输出 (max_tokens)",
}

PYTORCH_TRAIN_FIELDS: list[tuple[str, str, Any]] = [
    ("model.arch", "模型结构", lambda s: (s.get("model") or {}).get("arch")),
    ("model.n_layer", "层数 (n_layer)", lambda s: (s.get("model") or {}).get("n_layer")),
    ("model.n_head", "注意力头数 (n_head)", lambda s: (s.get("model") or {}).get("n_head")),
    ("model.d_model", "隐藏维度 (d_model)", lambda s: (s.get("model") or {}).get("d_model")),
    ("model.dropout", "Dropout", lambda s: (s.get("model") or {}).get("dropout")),
    ("input.dataset", "训练语料", lambda s: f"{(s.get('input') or {}).get('name')} ({((s.get('input') or {}).get('sha256') or '')[:8]})"),
    ("config.lr", "学习率 (lr)", lambda s: (s.get("config") or {}).get("lr")),
    ("config.lr_schedule", "学习率调度", lambda s: (s.get("config") or {}).get("lr_schedule", "constant")),
    ("config.batch_sampler", "训练窗口采样", lambda s: (s.get("config") or {}).get("batch_sampler", "legacy_v02")),
    ("config.batch_size", "批大小 (batch_size)", lambda s: (s.get("config") or {}).get("batch_size")),
    ("config.block_size", "序列长度 (block_size)", lambda s: (s.get("config") or {}).get("block_size")),
    ("config.steps", "训练总步数 (steps)", lambda s: (s.get("config") or {}).get("steps")),
    ("config.weight_decay", "权重衰减 (weight_decay)", lambda s: (s.get("config") or {}).get("weight_decay")),
    ("config.grad_clip", "梯度裁剪 (grad_clip)", lambda s: (s.get("config") or {}).get("grad_clip")),
    ("config.seed", "随机种子 (seed)", lambda s: (s.get("config") or {}).get("seed")),
    ("input.data_split", "语料划分", lambda s: s["input"].get("data_split", "legacy_v1")),
    ("config.validation_mode", "验证窗口采样", lambda s: s["config"].get("validation_mode", "legacy_v1")),
    ("config.val_seed", "验证种子", lambda s: s["config"].get("val_seed")),
    ("config.val_samples", "每次验证样本数", lambda s: s["config"].get("val_samples")),
    ("capture.val_every", "验证间隔（步）", lambda s: (s.get("capture") or {}).get("val_every")),
]

PYTORCH_PROBE_FIELDS: list[tuple[str, str, Any]] = [
    ("model.name", "模型名称", lambda s: (s.get("model") or {}).get("name")),
    ("model.source_type", "权重来源类型", lambda s: (s.get("model") or {}).get("source_type")),
    ("model.fingerprint", "实际权重指纹", lambda s: s["resolved"].get("fingerprint")),
    ("input.prompt", "提示词", lambda s: _short_prompt((s.get("input") or {}).get("prompt", ""))),
    ("input.apply_chat_template", "实际应用对话模板", lambda s: s["resolved"].get("apply_chat_template")),
    ("config.max_seq_len", "有效序列上限 (max_seq_len)", lambda s: s["resolved"].get("max_seq_len")),
    ("config.max_new_tokens", "有效生成上限 (max_new_tokens)", lambda s: s["resolved"].get("max_new_tokens")),
    ("config.temperature", "温度 (temperature)", lambda s: (s.get("config") or {}).get("temperature")),
    ("config.dtype", "实际计算精度 (dtype)", lambda s: s["resolved"].get("dtype")),
    ("config.seed", "随机种子 (seed)", lambda s: (s.get("config") or {}).get("seed")),
    ("resolved.input_sha256", "有效输入 SHA-256", lambda s: s["resolved"].get("input_sha256")),
]


def _short_prompt(p: str) -> str:
    clean = " ".join(p.split())
    if len(clean) <= 28:
        return f"{clean}（{len(p)} 字）"
    return f"{clean[:24]}…（{len(p)} 字）"


def _raw_prompt(s: dict) -> str:
    return (s.get("input") or {}).get("prompt", "")


def _conditions(run: dict) -> dict:
    """Construct a comparison view without modifying either the request or the summary."""
    spec = run["spec"]
    resolved = (run.get("summary") or {}).get("resolved") or {}
    if spec["kind"] == "training":
        config = dict(spec.get("config") or {})
        if config.get("validation_mode", "legacy_v1") == "legacy_v1":
            # Earlier workers drew eight validation batches with a training-dependent seed.
            if type(config.get("seed")) is int:
                config["val_seed"] = config["seed"] + 20011
            if type(config.get("batch_size")) is int:
                config["val_samples"] = config["batch_size"] * 8
        for key in ("val_seed", "val_samples", "validation_mode", "batch_sampler"):
            if key in resolved:
                config[key] = resolved[key]
        return {**spec, "config": config, "input": spec.get("input") or {}, "resolved": resolved}
    config = dict(spec.get("config") or {})
    if resolved.get("max_new_tokens") == 0:
        config["temperature"] = None
    if not config.get("temperature") or config["temperature"] <= 1.e-5:
        # Greedy decoding and a logits-only probe never sample from a seeded distribution.
        config["seed"] = None
    return {**spec, "config": config, "resolved": resolved}


def compare_runs(runs: list[dict]) -> dict[str, Any]:
    if len(runs) < 2:
        raise ValueError("至少需要选择两次运行进行对照")

    sources = {r["spec"]["source"] for r in runs}
    kinds = {r["spec"]["kind"] for r in runs}
    same_source = len(sources) == 1 and len(kinds) == 1
    endpoints = {}
    for run in runs:
        spec = run["spec"]
        if spec["source"] != "pytorch":
            env = spec.get("environment") or {}
            endpoints[spec["id"]] = env.get("base_url") or env.get("ollama_url")
    different_endpoints = len({url for url in endpoints.values() if url}) > 1
    if not same_source or different_endpoints:
        return {
            "same_source": False,
            "can_overlay": False,
            "control_status": "cross_source",
            "control_message": "所选运行来自不同后端、服务地址或任务类型，请分别查看各自的实测记录。",
            "rows": [],
            "changed_keys": [],
            "env_warnings": [],
        }

    source = next(iter(sources))
    kind = next(iter(kinds))
    probe = source == "pytorch" and kind == "inference"
    if source == "pytorch":
        runs = [{**run, "spec": _conditions(run)} for run in runs]
    if source != "pytorch":
        fields = EXTERNAL_FIELDS + (OLLAMA_FIELDS if source == "ollama" else [])
        options = {key for run in runs for key in (run["spec"]["config"].get("options") or {})}
        for option in sorted(options):
            fields.append((f"config.{option}", OPTION_LABELS.get(option, option),
                           lambda s, k=option: ((s.get("config") or {}).get("options") or {}).get(k, "默认")))
    elif kind == "inference":
        fields = PYTORCH_PROBE_FIELDS
    else:
        fields = PYTORCH_TRAIN_FIELDS

    rows: list[dict[str, Any]] = []
    changed_labels: list[str] = []
    changed_keys: list[str] = []
    env_warnings: list[str] = []
    unverified = False
    precision_unchanged = False
    if probe:
        required = ("device", "dtype", "fingerprint", "input_sha256", "apply_chat_template",
                    "prompt_tokens", "truncated", "max_seq_len", "max_new_tokens")
        unverified = any(r["spec"]["resolved"].get(k) is None for r in runs for k in required)

    for key, label, getter in fields:
        vals = {r["spec"]["id"]: getter(r["spec"]) for r in runs}
        if key == "model.name" and probe:
            # Imported character snapshots can be renumbered without changing the weights.
            weights = {r["spec"]["resolved"].get("fingerprint") for r in runs}
            diff = len(set(vals.values())) > 1 and (None in weights or len(weights) > 1)
        elif key == "input.prompt":
            raw_vals = {_raw_prompt(r["spec"]) for r in runs}
            diff = len(raw_vals) > 1
            if diff and probe and not unverified and len({r["spec"]["resolved"]["input_sha256"] for r in runs}) == 1:
                diff = False
                env_warnings.append("提示词原文有差异，但实际送入模型的 token 序列相同。")
        elif key == "input.dataset":
            inputs = [r["spec"].get("input") or {} for r in runs]
            diff = len({inp.get("sha256") or inp.get("dataset_id") or inp.get("name") for inp in inputs}) > 1
        elif key in {"model.digest", "model.fingerprint"}:
            # 如果模型名称本身已经不同，不把 digest / fingerprint 重复算作第二个改动变量
            raw_vals = {v for v in vals.values()}
            model_names = {(r["spec"].get("model") or {}).get("name") for r in runs}
            diff = len(raw_vals) > 1 and len(model_names) == 1
        elif key == "resolved.input_sha256":
            # A different prompt or length limit normally entails a different input digest.
            # Only count it independently when the change has no recorded explanation.
            causes = {"input.prompt", "input.apply_chat_template", "config.max_seq_len", "config.max_new_tokens",
                      "model.name", "model.source_type", "model.fingerprint"}
            diff = len(set(vals.values())) > 1 and causes.isdisjoint(changed_keys)
        else:
            first = next(iter(vals.values()))
            diff = any(value != first for value in vals.values())
        if probe and None in vals.values():
            diff = False

        rows.append({"key": key, "label": label, "values": vals, "changed": diff})
        if diff:
            changed_keys.append(key)
            changed_labels.append(label)

    def context(key: str, label: str, values: dict) -> bool:
        changed = len(set(values.values())) > 1
        rows.append({"key": key, "label": label, "values": values, "changed": changed, "is_env": True})
        return changed

    if probe:
        specs = {run["spec"]["id"]: run["spec"] for run in runs}
        for key, label in (("prompt_tokens", "实际输入 token 数"), ("truncated", "输入被截断")):
            context(f"resolved.{key}", label, {rid: s["resolved"].get(key) for rid, s in specs.items()})
        for section, key, label in (
            ("config", "dtype", "请求精度"), ("input", "apply_chat_template", "请求应用对话模板"),
            ("config", "max_seq_len", "请求序列上限"), ("config", "max_new_tokens", "请求生成上限"),
        ):
            requested = {rid: (s.get(section) or {}).get(key) for rid, s in specs.items()}
            if any(requested[rid] != s["resolved"].get(key) for rid, s in specs.items()):
                differs = context(f"requested.{key}", label, requested)
                if differs and f"{section}.{key}" not in changed_keys and not unverified:
                    if key == "dtype":
                        precision_unchanged = True
                    env_warnings.append(f"{label}不同，实际生效值相同。")
    elif source == "pytorch":
        for key, label in (("log_every", "曲线记录间隔"), ("param_every", "参数统计间隔")):
            values = {r["spec"]["id"]: (r["spec"].get("capture") or {}).get(key) for r in runs}
            if context(f"capture.{key}", label, values):
                env_warnings.append(f"{label}不同，请按相同步数核对采样点。")
        hashes = {r["spec"]["id"]: r["spec"]["resolved"].get("validation_sha256")
                  or ((r["spec"].get("capture") or {}).get("validation") or {}).get("sha256") for r in runs}
        if context("resolved.validation_sha256", "验证窗口 SHA-256", hashes):
            env_warnings.append("验证窗口或可核验的样本记录不同，验证损失需结合各自的样本解释。")
            causes = {"config.block_size", "input.dataset", "input.data_split", "config.validation_mode",
                      "config.val_seed", "config.val_samples"}
            if causes.isdisjoint(changed_keys):
                unverified = True
    if endpoints:
        rows.append({"key": "env.base_url", "label": "服务地址", "values": endpoints,
                     "changed": len(set(endpoints.values())) > 1, "is_env": True})
        if not all(endpoints.values()):
            env_warnings.append("有运行缺少服务地址记录，无法核实是否使用同一服务实例。")
    if source == "ollama":
        loaded_flags = {
            r["spec"]["id"]: (r["spec"].get("environment") or {}).get("model_loaded_before_run")
            for r in runs
        }
        rows.append({
            "key": "env.loaded",
            "label": "实验开始前模型已加载",
            "values": {k: ("未知" if v is None else "是" if v else "否") for k, v in loaded_flags.items()},
            "changed": len(set(loaded_flags.values())) > 1,
            "is_env": True,
        })
        if len(set(loaded_flags.values())) > 1:
            env_warnings.append("实验开始前的模型驻留状态有差异。对照首轮耗时时，请结合自动预热设置和实际加载耗时。")
    elif source == "pytorch":
        devs = {r["spec"]["id"]: r["spec"]["resolved"].get("device")
                or (r["spec"].get("environment") or {}).get("device", "未知") for r in runs}
        rows.append({
            "key": "env.device",
            "label": "计算设备",
            "values": devs,
            "changed": len(set(devs.values())) > 1,
            "is_env": True,
        })
        if len(set(devs.values())) > 1:
            if all(r["spec"]["resolved"].get("device") for r in runs):
                changed_keys.append("env.device")
                changed_labels.append("计算设备")
            if kind == "inference":
                env_warnings.append("不同运行使用了不同的计算设备，加载与前向耗时不可直接比较，但同精度下层激活与注意力分布仍可对照。")
            else:
                env_warnings.append("不同运行使用了不同的计算设备，耗时速度不可直接比较，但步级损失与梯度曲线仍可对照。")

    if unverified:
        status = "unverified"
        msg = "无法核实单变量条件。部分运行缺少实际执行证据，或验证样本与记录不一致。"
    elif len(changed_keys) == 1:
        status = "single_variable"
        msg = f"单变量对照：仅改变了「{changed_labels[0]}」，其余条件保持一致。"
    elif len(changed_keys) == 0:
        status = "identical"
        msg = "重复实验，未发现生效条件的差异。"
    else:
        status = "multi_variable"
        msg = f"注意：同时改动了 {len(changed_keys)} 项条件（{'、'.join(changed_labels)}），这不是严格的单变量对照。"
    if precision_unchanged:
        msg = "请求的精度不同，实际计算精度未变化。" + msg

    return {
        "same_source": True,
        "can_overlay": True,
        "source": source,
        "kind": kind,
        "control_status": status,
        "control_message": msg,
        "changed_keys": changed_keys,
        "changed_labels": changed_labels,
        "rows": rows,
        "env_warnings": env_warnings,
    }


def sweep_baseline(store, sweep: dict) -> dict | None:
    if sweep.get("baseline_run_id"):
        try:
            return store.get_run(sweep["baseline_run_id"])
        except KeyError:
            pass
    frozen = sweep.get("baseline_spec")
    if isinstance(frozen, dict) and frozen.get("source") and frozen.get("kind"):
        # A foreign baseline ID can collide with one of the local candidate IDs.
        return {"spec": {**frozen, "id": "origin-baseline"}, "summary": sweep.get("baseline_summary") or {},
                "status": sweep.get("baseline_status") or {"status": "done"}}
    return None


def compare_sweep(baseline: dict | None, runs: list[dict], variable: str) -> dict:
    if not baseline or not runs or (baseline.get("status") or {}).get("status", "done") != "done":
        return {"control_status": "unverified", "changed_keys": [],
                "control_message": "缺少基准记录或成功候选，无法核实单变量条件。"}
    diff = compare_runs([baseline, *runs])
    expected = variable.replace("options.", "config.", 1)
    if diff["control_status"] == "single_variable" and diff["changed_keys"] != [expected]:
        diff.update(control_status="unverified", control_message="实测差异与指定变量不符，无法核实单变量条件。")
    return {k: diff[k] for k in ("control_status", "control_message", "changed_keys")}
