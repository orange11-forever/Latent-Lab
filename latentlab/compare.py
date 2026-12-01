"""对照分析与数据出处防混校验。

规则：
1. 叠图要求后端和任务一致，并核对外部服务地址。
2. 自动提取两次或多次运行的配置差异：
   - 仅 1 处业务变量不同 → 单变量对照（✓）
   - 0 处不同 → 重复实验
   - 多于 1 处不同 → 多变量警告（⚠）
3. 环境条件差异（如 Ollama 冷启动 vs 热启动、计算设备不同）单独列出提醒。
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
]

PYTORCH_PROBE_FIELDS: list[tuple[str, str, Any]] = [
    ("model.name", "模型名称", lambda s: (s.get("model") or {}).get("name")),
    ("model.source_type", "权重来源类型", lambda s: (s.get("model") or {}).get("source_type")),
    (
        "model.fingerprint",
        "权重版本指纹",
        lambda s: (s.get("model") or {}).get("fingerprint") or (s.get("model") or {}).get("revision") or "未知",
    ),
    ("input.prompt", "提示词", lambda s: _short_prompt((s.get("input") or {}).get("prompt", ""))),
    ("input.apply_chat_template", "对话模板 (chat_template)", lambda s: bool((s.get("input") or {}).get("apply_chat_template"))),
    ("config.max_new_tokens", "生成步数 (max_new_tokens)", lambda s: (s.get("config") or {}).get("max_new_tokens")),
    ("config.temperature", "温度 (temperature)", lambda s: (s.get("config") or {}).get("temperature")),
    ("config.dtype", "计算精度 (dtype)", lambda s: (s.get("config") or {}).get("dtype")),
    ("config.seed", "随机种子 (seed)", lambda s: (s.get("config") or {}).get("seed")),
]


def _short_prompt(p: str) -> str:
    clean = " ".join(p.split())
    if len(clean) <= 28:
        return f"{clean}（{len(p)} 字）"
    return f"{clean[:24]}…（{len(p)} 字）"


def _raw_prompt(s: dict) -> str:
    return (s.get("input") or {}).get("prompt", "")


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

    for key, label, getter in fields:
        vals = {r["spec"]["id"]: getter(r["spec"]) for r in runs}
        if key == "input.prompt":
            raw_vals = {_raw_prompt(r["spec"]) for r in runs}
            diff = len(raw_vals) > 1
        elif key == "input.dataset":
            inputs = [r["spec"].get("input") or {} for r in runs]
            diff = len({inp.get("sha256") or inp.get("dataset_id") or inp.get("name") for inp in inputs}) > 1
        elif key in {"model.digest", "model.fingerprint"}:
            # 如果模型名称本身已经不同，不把 digest / fingerprint 重复算作第二个改动变量
            raw_vals = {v for v in vals.values()}
            model_names = {(r["spec"].get("model") or {}).get("name") for r in runs}
            diff = len(raw_vals) > 1 and len(model_names) == 1
        else:
            first = next(iter(vals.values()))
            diff = any(value != first for value in vals.values())

        rows.append({"key": key, "label": label, "values": vals, "changed": diff})
        if diff:
            changed_keys.append(key)
            changed_labels.append(label)

    env_warnings: list[str] = []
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
        devs = {r["spec"]["id"]: (r["spec"].get("environment") or {}).get("device", "未知") for r in runs}
        rows.append({
            "key": "env.device",
            "label": "计算设备",
            "values": devs,
            "changed": len(set(devs.values())) > 1,
            "is_env": True,
        })
        if len(set(devs.values())) > 1:
            if kind == "inference":
                env_warnings.append("不同运行使用了不同的计算设备，加载与前向耗时不可直接比较，但同精度下层激活与注意力分布仍可对照。")
            else:
                env_warnings.append("不同运行使用了不同的计算设备，耗时速度不可直接比较，但步级损失与梯度曲线仍可对照。")

    if len(changed_keys) == 1:
        status = "single_variable"
        msg = f"单变量对照：仅改变了「{changed_labels[0]}」，其余条件保持一致。"
    elif len(changed_keys) == 0:
        status = "identical"
        msg = "重复实验：所有受控配置完全一致，可用于检验结果稳定性。"
    else:
        status = "multi_variable"
        msg = f"注意：同时改动了 {len(changed_keys)} 项条件（{'、'.join(changed_labels)}），这不是严格的单变量对照。"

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
