"""Generate complete local reports and allowlisted summaries for sharing."""

from __future__ import annotations

import json
from typing import Any

from . import __version__
from .compare import compare_runs, compare_sweep, sweep_baseline
from .store import TERMINAL, Store, now_iso, read_json

CONCLUSION_LABELS = {
    "pending": "待验证 (pending)",
    "supported": "数据支持猜想 (supported)",
    "unsupported": "数据不支持猜想 (unsupported)",
    "refuted": "数据不支持猜想 (refuted)",
    "inconclusive": "尚难定论 (inconclusive)",
}


def _md_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        text = f"{value:.5g}"
    else:
        text = str(value)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _fmt_num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _render_diff_section(runs: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    if len(runs) < 2:
        lines.append("> 当前仅包含少于 2 次运行，暂无跨运行单变量对照表。")
        lines.append("")
        return lines

    overall = compare_runs(runs)
    if overall.get("same_source"):
        groups = [runs]
    else:
        lines.append(f"> ⚠ **跨来源说明**：{overall['control_message']}")
        lines.append("")
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for r in runs:
            sp = r["spec"]
            env = sp.get("environment") or {}
            ep = (env.get("base_url") or env.get("ollama_url") or "") if sp["source"] != "pytorch" else ""
            grouped.setdefault((sp["source"], sp.get("kind", ""), ep), []).append(r)
        groups = [g for g in grouped.values() if len(g) >= 2]

    for g_idx, group in enumerate(groups):
        diff = compare_runs(group)
        status_badge = {
            "single_variable": "✓ 单变量对照",
            "identical": "＝ 重复实验",
            "unverified": "证据不足",
            "multi_variable": "⚠ 多变量同时变化",
        }.get(diff["control_status"], diff["control_status"])

        if len(groups) > 1:
            lines.append(f"### 同源对照分组 {g_idx + 1}（{diff.get('source')} / {diff.get('kind')}）")
            lines.append("")

        lines.append(f"- **控制变量核验**：**{status_badge}** — {diff['control_message']}")
        for warn in diff.get("env_warnings") or []:
            lines.append(f"- **环境提醒**：{warn}")
        lines.append("")

        headers = ["配置项"] + [
            f"{r['spec']['id']} ({_md_cell((r.get('meta') or {}).get('label') or r['spec']['id'])})"
            for r in group
        ]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in diff.get("rows") or []:
            prefix = "⚡ " if row.get("changed") else ""
            tag = " *(环境)*" if row.get("is_env") else ""
            label_cell = _md_cell(f"{prefix}{row['label']}{tag}")
            val_cells = [_md_cell(row["values"].get(r["spec"]["id"])) for r in group]
            lines.append("| " + " | ".join([label_cell, *val_cells]) + " |")
        lines.append("")

    return lines


def _render_metrics_tables(runs: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    if not runs:
        lines.append("_暂无关联的运行记录。_")
        lines.append("")
        return lines

    train_runs = [r for r in runs if r["spec"]["source"] == "pytorch" and r["spec"].get("kind") == "training"]
    probe_runs = [r for r in runs if r["spec"]["source"] == "pytorch" and r["spec"].get("kind") == "inference"]
    ext_runs = [r for r in runs if r["spec"]["source"] != "pytorch"]

    if train_runs:
        lines.append("### PyTorch 小模型训练实测指标")
        lines.append("")
        lines.append("> **数据出处**：本机 PyTorch 训练子进程前向/反向钩子、梯度范数与验证集周期评估实测。")
        lines.append("")
        headers = [
            "运行编号", "标签", "状态", "模型", "完成步数",
            "最低训练 Loss", "最低验证 Loss", "梯度范数峰值", "峰值步数", "统计范围", "验证间隔 / 每次样本数 / 验证次数", "快照数",
        ]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for r in train_runs:
            sp = r["spec"]
            mt = r.get("meta") or {}
            st = (r.get("status") or {}).get("status", "unknown")
            sm = r.get("summary") or {}
            step_str = f"{sm.get('last_step', 0)}/{sm.get('total_steps') or sp.get('config', {}).get('steps', '—')}"
            row = [
                sp["id"],
                _md_cell(mt.get("label") or "—"),
                _md_cell(st),
                _md_cell((sp.get("model") or {}).get("name")),
                _md_cell(step_str),
                _fmt_num(sm.get("min_loss"), 5),
                _fmt_num(sm.get("min_val_loss"), 5),
                _fmt_num(sm.get("max_grad_norm"), 4),
                _md_cell(sm.get("max_grad_norm_step")),
                "全程" if sm.get("extrema_scope") == "all_steps" else "已记录点",
                " / ".join(_md_cell(sm.get(k)) for k in ("val_every", "val_samples", "val_count")),
                _md_cell(sm.get("snapshots", 0)),
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    if probe_runs:
        lines.append("### PyTorch 推理探针实测指标")
        lines.append("")
        lines.append("> **数据出处**：本机 PyTorch 前向钩子与 eager 注意力矩阵实测。注意：注意力权重与层激活范数反映数值分布相关性，不等同于因果推理机制。")
        lines.append("")
        headers = [
            "运行编号", "标签", "状态", "模型", "请求精度 / 实际精度",
            "输入/生成 Token", "探针前向耗时 (s)", "峰值激活层", "峰值层激活 L2",
        ]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for r in probe_runs:
            sp = r["spec"]
            mt = r.get("meta") or {}
            st = (r.get("status") or {}).get("status", "unknown")
            sm = r.get("summary") or {}
            tok_str = f"{sm.get('prompt_tokens', '—')} / {sm.get('generated_tokens', '—')}"
            row = [
                sp["id"],
                _md_cell(mt.get("label") or "—"),
                _md_cell(st),
                _md_cell((sp.get("model") or {}).get("name")),
                _md_cell((sp.get("config") or {}).get("dtype")) + " / " + _md_cell((sm.get("resolved") or {}).get("dtype")),
                _md_cell(tok_str),
                _fmt_num(sm.get("probe_forward_s"), 4),
                _md_cell(sm.get("peak_activation_layer")),
                _fmt_num(sm.get("peak_activation_l2"), 4),
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    if ext_runs:
        lines.append("### 外部推理服务流式计时指标")
        lines.append("")
        lines.append(
            "> **数据出处与不可得声明**：客户端流式分块到达计时（TTFT / 整轮墙钟耗时）与服务端完成报文统计；"
            "外部推理接口（Ollama / OpenAI 兼容服务）不暴露注意力矩阵、隐藏层激活或梯度等模型内部状态。"
        )
        lines.append("")
        headers = [
            "运行编号", "标签", "后端", "状态", "模型", "测量轮数",
            "首分块延迟中位数 (s)", "整轮耗时中位数 (s)", "生成吞吐中位数 (tok/s)",
        ]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for r in ext_runs:
            sp = r["spec"]
            mt = r.get("meta") or {}
            st = (r.get("status") or {}).get("status", "unknown")
            sm = r.get("summary") or {}
            agg = sm.get("aggregate") or {}
            row = [
                sp["id"],
                _md_cell(mt.get("label") or "—"),
                _md_cell(sp["source"]),
                _md_cell(st),
                _md_cell((sp.get("model") or {}).get("name")),
                _md_cell((sp.get("config") or {}).get("repetitions", 1)),
                _fmt_num((agg.get("ttft_s") or {}).get("median"), 4),
                _fmt_num((agg.get("wall_s") or {}).get("median"), 4),
                _fmt_num((agg.get("eval_tok_per_s") or {}).get("median"), 2),
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    return lines


def _render_frozen_specs_section(runs: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = ["## 冻结的完整运行配置 (spec.json)", ""]
    if not runs:
        lines.append("_无运行配置记录。_")
        lines.append("")
        return lines

    lines.append("<details>")
    lines.append(f"<summary>冻结的完整运行配置 (spec.json)（共 {len(runs)} 次运行）</summary>")
    lines.append("")
    for r in runs:
        sp = r["spec"]
        label = (r.get("meta") or {}).get("label") or sp["id"]
        lines.append(f"### {sp['id']} · {_md_cell(label)}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(sp, ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")
    lines.append("</details>")
    lines.append("")
    return lines


def _share_summary(q: dict, runs: list[dict]) -> str:
    """Build from a strict allowlist. Never interpolate prompts, labels, paths or notes."""
    safe = []
    for run in runs:
        spec = run["spec"]
        source = spec["source"] if spec["source"] in {"pytorch", "ollama", "openai_compatible"} else "unknown"
        cfg, sm = spec.get("config") or {}, run["summary"]
        def number(value):
            return value if type(value) in (float, int) else None

        def dtype(value):
            return value if value in ("float16", "bfloat16", "float32", "auto") else None

        metrics = {k: number(v) for k, v in sm.items()}
        metrics["aggregate"] = {
            k: {"median": number(((sm.get("aggregate") or {}).get(k) or {}).get("median"))}
            for k in ("ttft_s", "wall_s", "eval_tok_per_s")
        }
        metrics["resolved"] = {"dtype": dtype((sm.get("resolved") or {}).get("dtype"))}
        metrics["extrema_scope"] = "all_steps" if sm.get("extrema_scope") == "all_steps" else "recorded_points"
        status = run["status"].get("status")
        safe.append({
            "spec": {"source": source, "id": spec["id"], "kind": spec["kind"],
                     "config": {"dtype": dtype(cfg.get("dtype")), "steps": number(cfg.get("steps")),
                                "repetitions": number(cfg.get("repetitions", 1))}},
            "status": {"status": status if status in TERMINAL else "未结束"}, "summary": metrics,
        })
    conclusion = CONCLUSION_LABELS.get(q.get("conclusion"), "待验证")
    lines = ["# Latent Lab 实验指标摘要", "", f"研究者结论为 **{conclusion}**。", "",
             "此分享版仅保留运行编号、任务来源、状态和汇总指标。原始输入、模型名、路径、备注与完整配置已省略，无法用于重跑。", ""]
    return "\n".join(lines + _render_metrics_tables(safe))


def _sweep_sections(store: Store, qid: str, runs: list[dict]) -> list[str]:
    by_id = {r["spec"]["id"]: r for r in runs}
    lines = []
    for path in sorted((store.root / "sweeps").glob("sweep-*.json")):
        sweep = read_json(path) or {}
        if sweep.get("question_id") != qid:
            continue
        baseline = sweep_baseline(store, sweep)
        candidates = [by_id[item["run_id"]] for item in sweep.get("items", []) if item.get("run_id") in by_id]
        done = [r for r in candidates if r["status"]["status"] == "done"]
        diff = compare_sweep(baseline, done, sweep.get("variable_key", ""))
        label = sweep.get("baseline_run_id") or sweep.get("origin_baseline_run_id") or "未记录"
        lines.extend([f"### {path.stem} 与基准 {label} 的核验", "",
                      f"共 {len(sweep.get('items', []))} 个候选，本次核验使用 {len(done)} 个已完成候选。",
                      "", diff["control_message"], ""])
    return lines


def generate_question_report_md(store: Store, qid: str, *, share: bool = False) -> str:
    """将单个实验问题及其下属全部运行渲染为完整自包含的 GitHub-Flavored Markdown 报告。"""
    q = store.get_question(qid)
    if not q:
        raise KeyError(qid)

    runs = store.list_runs(question_id=qid)
    runs.sort(key=lambda r: r["spec"].get("seq", 0))

    if share:
        return _share_summary(q, runs)

    conclusion_raw = q.get("conclusion") or "pending"
    conclusion_text = CONCLUSION_LABELS.get(conclusion_raw, conclusion_raw)

    lines: list[str] = [
        f"# {q.get('title') or qid}",
        "",
        f"- **实验问题编号**：`{q['id']}`",
        f"- **创建时间**：`{q.get('created_at', '—')}`",
        f"- **最后更新**：`{q.get('updated_at', '—')}`",
        f"- **报告生成时间**：`{now_iso()}`（Latent Lab v{__version__}）",
        f"- **关联运行数**：{len(runs)}",
        "",
        "## 实验设计与研究结论",
        "",
        f"- **实验假设 (Hypothesis)**：{q.get('hypothesis') or '（未填写）'}",
        f"- **受控自变量 (Controlled Variable)**：{q.get('variable') or '（未填写）'}",
        f"- **实验结论 (Conclusion)**：**{conclusion_text}**",
        f"- **研究者笔记 (Note)**：{q.get('note') or '（未填写）'}",
        "",
        "## 控制变量核验与配置差异表",
        "",
    ]
    sweeps = _sweep_sections(store, qid, runs)
    if sweeps:
        lines.extend(sweeps)
        lines.extend(["### 问题下各次运行之间的差异", "", "下表仅比较归属本问题的运行。扫参与原始基准的核验见上方。", ""])
    lines.extend(_render_diff_section(runs))
    lines.append("## 实测汇总指标")
    lines.append("")
    lines.extend(_render_metrics_tables(runs))
    lines.extend(_render_frozen_specs_section(runs))
    return "\n".join(lines)


def generate_run_report_md(store: Store, rid: str) -> str:
    """为单次运行导出生成简要离线说明报告。"""
    run = store.get_run(rid, with_summary=True)
    sp = run["spec"]
    mt = run.get("meta") or {}
    st = run.get("status") or {}
    lines: list[str] = [
        f"# 单次运行实验归档 · {sp['id']}",
        "",
        f"- **运行编号**：`{sp['id']}`",
        f"- **标签**：{mt.get('label') or '（无）'}",
        f"- **所属问题**：`{mt.get('question_id') or '（未归属）'}`",
        f"- **来源 / 类型**：`{sp['source']}` / `{sp.get('kind')}`",
        f"- **运行状态**：`{st.get('status', 'unknown')}`",
        f"- **创建时间**：`{sp.get('created_at', '—')}`",
        f"- **归档导出时间**：`{now_iso()}`（Latent Lab v{__version__}）",
        f"- **备注**：{mt.get('note') or '（无）'}",
        "",
        "## 实测汇总指标",
        "",
    ]
    lines.extend(_render_metrics_tables([run]))
    lines.extend(_render_frozen_specs_section([run]))
    return "\n".join(lines)
