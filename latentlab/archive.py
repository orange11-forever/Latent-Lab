"""离线实验报告生成（Markdown）与可移植实验归档包（.zip）导出/导入。"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from . import __version__
from .compare import compare_runs
from .inference_adapter import WORKER_LOCK
from .store import TERMINAL, Store, now_iso, read_json, write_json

BUNDLE_FORMAT = "latentlab-bundle-v1"
MAX_ZIP_BYTES = 512 * 1024 * 1024          # 512 MB
MAX_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024  # 1 GB
MAX_ARCHIVE_MEMBERS = 500

CONCLUSION_LABELS = {
    "pending": "待验证 (pending)",
    "supported": "假设成立 (supported)",
    "refuted": "假设被推翻 (refuted)",
    "inconclusive": "尚难定论 (inconclusive)",
}

TRANSIENT_RUN_FILES = {WORKER_LOCK, "inference.lock", "cancel.flag", "heartbeat"}
ALLOWED_RUN_ROOT_FILES = {"spec.json", "meta.json", "status.json", "events.jsonl", "corpus.txt", "stdout.log"}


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
            "最低训练 Loss", "最低验证 Loss", "梯度范数峰值", "快照数",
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
            "运行编号", "标签", "状态", "模型", "精度 (dtype)",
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
                _md_cell((sp.get("config") or {}).get("dtype")),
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


def generate_question_report_md(store: Store, qid: str) -> str:
    """将单个实验问题及其下属全部运行渲染为完整自包含的 GitHub-Flavored Markdown 报告。"""
    q = store.get_question(qid)
    if not q:
        raise KeyError(qid)

    runs = store.list_runs(question_id=qid)
    runs.sort(key=lambda r: r["spec"].get("seq", 0))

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


def _collect_run_files(run_dir: Path, rid: str, include_artifacts: bool) -> dict[str, bytes]:
    collected: dict[str, bytes] = {}
    for fname in ("spec.json", "meta.json", "status.json", "events.jsonl", "corpus.txt", "stdout.log"):
        fpath = run_dir / fname
        if fpath.is_file() and not fpath.is_symlink():
            collected[f"runs/{rid}/{fname}"] = fpath.read_bytes()

    if include_artifacts:
        art_dir = run_dir / "artifacts"
        if art_dir.is_dir() and not art_dir.is_symlink():
            for child in sorted(art_dir.rglob("*")):
                if child.is_symlink() or not child.is_file():
                    continue
                if child.name.endswith(".tmp") or child.name in TRANSIENT_RUN_FILES:
                    continue
                rel = child.relative_to(run_dir).as_posix()
                collected[f"runs/{rid}/{rel}"] = child.read_bytes()
    return collected


def _build_bundle_zip(
    *,
    question: dict[str, Any] | None,
    run_ids: list[str],
    report_md: str,
    run_files: dict[str, bytes],
    include_artifacts: bool,
) -> bytes:
    payload_files: dict[str, bytes] = {}
    payload_files["REPORT.md"] = report_md.encode("utf-8")
    if question is not None:
        payload_files["question.json"] = json.dumps(question, ensure_ascii=False, indent=2).encode("utf-8")
    payload_files.update(run_files)

    manifest_files: dict[str, dict[str, Any]] = {}
    for rel_path in sorted(payload_files):
        raw = payload_files[rel_path]
        manifest_files[rel_path] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size": len(raw),
        }

    manifest = {
        "format": BUNDLE_FORMAT,
        "version": __version__,
        "exported_at": now_iso(),
        "question_id": question["id"] if question else None,
        "run_ids": run_ids,
        "include_artifacts": bool(include_artifacts),
        "files": manifest_files,
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        for rel_path in sorted(payload_files):
            zf.writestr(rel_path, payload_files[rel_path])
    return buf.getvalue()


def export_question_zip(store: Store, qid: str, include_artifacts: bool = True) -> bytes:
    """导出整个实验问题及其下属全部运行记录为可移植 .zip 归档包。"""
    q = store.get_question(qid)
    if not q:
        raise KeyError(qid)

    runs = store.list_runs(question_id=qid)
    runs.sort(key=lambda r: r["spec"].get("seq", 0))
    run_ids = [r["spec"]["id"] for r in runs]
    report_md = generate_question_report_md(store, qid)

    all_run_files: dict[str, bytes] = {}
    for rid in run_ids:
        rdir = store.run_dir(rid)
        all_run_files.update(_collect_run_files(rdir, rid, include_artifacts=include_artifacts))

    return _build_bundle_zip(
        question=q,
        run_ids=run_ids,
        report_md=report_md,
        run_files=all_run_files,
        include_artifacts=include_artifacts,
    )


def export_run_zip(store: Store, rid: str, include_artifacts: bool = True) -> bytes:
    """导出单次运行记录为可移植 .zip 归档包。"""
    rdir = store.run_dir(rid)
    report_md = generate_run_report_md(store, rid)
    run_files = _collect_run_files(rdir, rid, include_artifacts=include_artifacts)
    return _build_bundle_zip(
        question=None,
        run_ids=[rid],
        report_md=report_md,
        run_files=run_files,
        include_artifacts=include_artifacts,
    )


def _validate_zip_member_path(name: str) -> str:
    if not name or "\x00" in name or "\\" in name or ":" in name or name.startswith("/"):
        raise ValueError(f"拒绝包含非法路径字符或绝对路径的归档条目：{name!r}")
    pure = PurePosixPath(name)
    if pure.is_absolute():
        raise ValueError(f"拒绝绝对路径归档条目：{name!r}")
    parts = [p for p in name.split("/") if p != ""]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"检测到路径穿越或非法路径片段：{name!r}")
    return "/".join(parts)


def _is_allowed_bundle_path(rel_path: str) -> bool:
    if rel_path in {"manifest.json", "REPORT.md", "question.json"}:
        return True
    parts = rel_path.split("/")
    if len(parts) < 3 or parts[0] != "runs" or not re.fullmatch(r"run-\d+", parts[1]):
        return False
    if len(parts) == 3:
        return parts[2] in ALLOWED_RUN_ROOT_FILES
    if parts[2] == "artifacts" and len(parts) >= 4:
        leaf = parts[-1]
        if leaf.endswith(".tmp") or leaf in TRANSIENT_RUN_FILES:
            return False
        return True
    return False


def _validate_pt_bytes(rel_path: str, raw_bytes: bytes) -> None:
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise ValueError("导入包含 .pt 权重的归档包需要本机安装 PyTorch") from exc

    try:
        ckpt = torch.load(io.BytesIO(raw_bytes), weights_only=True, map_location="meta")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"权重文件安全校验未通过（{rel_path}）：{exc}") from exc
    if not isinstance(ckpt, dict):
        raise ValueError(f"权重文件顶层结构无效（{rel_path}）")


def import_bundle_zip(store: Store, zip_bytes: bytes) -> dict[str, Any]:
    """经过路径、哈希、体积上限与 weights_only 安全校验后，将 .zip 实验归档包无冲突导入本地工作区。"""
    if not zip_bytes:
        raise ValueError("上传的归档包为空")
    if len(zip_bytes) > MAX_ZIP_BYTES:
        raise ValueError("归档包体积超过 512MB 安全上限")

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("无效或已损坏的 ZIP 归档文件") from exc

    extracted: dict[str, bytes] = {}
    total_uncompressed = 0
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ARCHIVE_MEMBERS:
            raise ValueError(f"归档包内条目数量超过 {MAX_ARCHIVE_MEMBERS} 项安全上限")

        for info in infos:
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ValueError(f"拒绝包含符号链接的归档条目：{info.filename!r}")

            clean_path = _validate_zip_member_path(info.filename)
            if info.is_dir() or info.filename.endswith("/"):
                continue

            if not _is_allowed_bundle_path(clean_path):
                raise ValueError(f"归档包包含未授权的文件路径：{clean_path}")
            if clean_path in extracted:
                raise ValueError(f"归档包中存在重复文件条目：{clean_path}")
            if info.file_size > MAX_UNCOMPRESSED_BYTES:
                raise ValueError("归档包内单文件解压体积超过 1GB 安全上限")

            remaining = MAX_UNCOMPRESSED_BYTES - total_uncompressed
            with zf.open(info, "r") as member_fp:
                data = member_fp.read(remaining + 1)
            if len(data) > remaining:
                raise ValueError("归档包总解压体积超过 1GB 安全上限")
            total_uncompressed += len(data)
            extracted[clean_path] = data

    if "manifest.json" not in extracted:
        raise ValueError("归档包缺少 manifest.json 清单文件")

    try:
        manifest = json.loads(extracted["manifest.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest.json 不是有效的 UTF-8 JSON") from exc

    if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"不支持的归档格式：{manifest.get('format') if isinstance(manifest, dict) else None!r}")

    manifest_files = manifest.get("files")
    if not isinstance(manifest_files, dict):
        raise ValueError("manifest.json 缺少有效的 files 哈希表")

    # 严格核对清单与实际归档成员的双向一致性及 SHA-256 指纹
    for m_path, m_meta in manifest_files.items():
        if not isinstance(m_path, str) or not isinstance(m_meta, dict):
            raise ValueError("manifest.json 中的文件记录格式无效")
        clean_m_path = _validate_zip_member_path(m_path)
        if clean_m_path != m_path or not _is_allowed_bundle_path(clean_m_path) or clean_m_path == "manifest.json":
            raise ValueError(f"manifest.json 包含非法文件路径：{m_path!r}")
        if clean_m_path not in extracted:
            raise ValueError(f"归档包缺失清单中声明的文件：{clean_m_path}")
        raw = extracted[clean_m_path]
        expected_size = m_meta.get("size")
        expected_sha = m_meta.get("sha256")
        if type(expected_size) is not int or len(raw) != expected_size:
            raise ValueError(f"文件大小与清单不符：{clean_m_path}")
        actual_sha = hashlib.sha256(raw).hexdigest()
        if not isinstance(expected_sha, str) or actual_sha != expected_sha.lower():
            raise ValueError(f"文件 SHA-256 校验失败，内容可能已被篡改：{clean_m_path}")

    for rel_path in extracted:
        if rel_path == "manifest.json":
            continue
        if rel_path not in manifest_files and rel_path != "REPORT.md":
            raise ValueError(f"归档包包含未在 manifest.json 中登记的额外文件：{rel_path}")

    # 对所有 .pt 文件执行纯权重安全反序列化校验（阻断恶意 pickle 载荷）
    for rel_path, raw in extracted.items():
        if rel_path.endswith(".pt"):
            _validate_pt_bytes(rel_path, raw)

    # 解析并校验 question.json（若存在）
    question_obj: dict[str, Any] | None = None
    orig_qid: str | None = None
    if "question.json" in extracted:
        try:
            question_obj = json.loads(extracted["question.json"].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("question.json 不是有效的 JSON") from exc
        if not isinstance(question_obj, dict) or not re.fullmatch(r"q-\d+", str(question_obj.get("id", ""))):
            raise ValueError("question.json 缺少合法的问题编号")
        orig_qid = question_obj["id"]

    # 收集并校验所有 runs/<rid>/ 记录（全部在内存中完成，确保任何异常均零磁盘副作用）
    discovered_rids = sorted(
        {rel.split("/")[1] for rel in extracted if rel.startswith("runs/")},
        key=lambda r: int(r.split("-")[1]),
    )
    declared_rids = manifest.get("run_ids")
    if isinstance(declared_rids, list) and all(isinstance(x, str) for x in declared_rids):
        if set(declared_rids) != set(discovered_rids):
            raise ValueError("manifest.json 中的 run_ids 与实际运行目录不一致")
        ordered_orig_rids = [r for r in declared_rids if r in set(discovered_rids)]
    else:
        ordered_orig_rids = discovered_rids

    parsed_runs: dict[str, dict[str, Any]] = {}
    for orig_rid in ordered_orig_rids:
        spec_key = f"runs/{orig_rid}/spec.json"
        if spec_key not in extracted:
            raise ValueError(f"运行 {orig_rid} 缺少 spec.json")
        try:
            spec = json.loads(extracted[spec_key].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"运行 {orig_rid} 的 spec.json 无效") from exc
        if not isinstance(spec, dict) or spec.get("id") != orig_rid or not spec.get("source") or not spec.get("kind"):
            raise ValueError(f"运行 {orig_rid} 的 spec.json 字段不完整或编号不匹配")

        meta_key = f"runs/{orig_rid}/meta.json"
        meta: dict[str, Any] = {}
        if meta_key in extracted:
            try:
                parsed_meta = json.loads(extracted[meta_key].decode("utf-8"))
                if not isinstance(parsed_meta, dict):
                    raise ValueError("meta.json 必须为 JSON 对象")
                meta = parsed_meta
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"运行 {orig_rid} 的 meta.json 无效") from exc

        status_key = f"runs/{orig_rid}/status.json"
        status_obj: dict[str, Any] = {"status": "done"}
        if status_key in extracted:
            try:
                parsed_st = json.loads(extracted[status_key].decode("utf-8"))
                if not isinstance(parsed_st, dict):
                    raise ValueError("status.json 必须为 JSON 对象")
                status_obj = parsed_st
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"运行 {orig_rid} 的 status.json 无效") from exc

        if status_obj.get("status") not in TERMINAL:
            status_obj = {
                **status_obj,
                "status": "cancelled",
                "interrupted": True,
                "error": status_obj.get("error") or "归档导出时运行处于非终态，导入后已安全标记为中止",
                "ended_at": status_obj.get("ended_at") or now_iso(),
            }

        extra_files = {
            rel[len(f"runs/{orig_rid}/"):]: raw
            for rel, raw in extracted.items()
            if rel.startswith(f"runs/{orig_rid}/")
            and rel not in {spec_key, meta_key, status_key}
        }
        parsed_runs[orig_rid] = {
            "spec": spec,
            "meta": meta,
            "status": status_obj,
            "extra_files": extra_files,
        }

    # 所有安全校验已通过，进入无冲突编号分配与原子落盘
    id_map: dict[str, str] = {}
    final_qid: str | None = None
    imported_run_ids: list[str] = []

    with store._lock:
        if question_obj is not None and orig_qid is not None:
            q_copy = copy.deepcopy(question_obj)
            if not (store.q_dir / f"{orig_qid}.json").exists():
                final_qid = orig_qid
            else:
                final_qid, _ = store._next_id("q", store.q_dir, "q-*.json")
                q_copy["imported_from"] = q_copy.get("imported_from") or orig_qid
            q_copy["id"] = final_qid
            id_map[orig_qid] = final_qid
        else:
            q_copy = None

        existing_run_nums = {
            int(m.group(1))
            for p in store.runs_dir.glob("run-*")
            if (m := re.search(r"-(\d+)", p.name))
        }
        reserved_nums = set(existing_run_nums)
        run_id_plan: dict[str, str] = {}

        # 第一遍：保留所有在本地尚不存在的原始 run_id，并占用其序号
        for orig_rid in ordered_orig_rids:
            if not (store.runs_dir / orig_rid).exists():
                run_id_plan[orig_rid] = orig_rid
                reserved_nums.add(int(orig_rid.split("-")[1]))

        # 第二遍：为发生冲突的 run_id 分配全新的递增编号
        for orig_rid in ordered_orig_rids:
            if orig_rid not in run_id_plan:
                next_num = max(reserved_nums, default=0) + 1
                reserved_nums.add(next_num)
                run_id_plan[orig_rid] = f"run-{next_num:04d}"

        for orig_rid in ordered_orig_rids:
            id_map[orig_rid] = run_id_plan[orig_rid]

        if q_copy is not None and final_qid is not None:
            write_json(store.q_dir / f"{final_qid}.json", q_copy)

        for orig_rid in ordered_orig_rids:
            final_rid = run_id_plan[orig_rid]
            imported_run_ids.append(final_rid)
            bundle_run = parsed_runs[orig_rid]
            spec = copy.deepcopy(bundle_run["spec"])
            meta = copy.deepcopy(bundle_run["meta"])
            status_obj = copy.deepcopy(bundle_run["status"])

            if final_rid != orig_rid:
                spec["origin_id"] = spec.get("origin_id") or orig_rid
                spec["id"] = final_rid
                spec["seq"] = int(final_rid.split("-")[1])
            else:
                spec["id"] = final_rid
                spec["seq"] = spec.get("seq") or int(final_rid.split("-")[1])

            # 若同包导入了字符快照探针且其父训练运行编号被重映射，同步更新引用
            mdl = spec.get("model")
            if isinstance(mdl, dict) and mdl.get("source_type") == "char_snapshot":
                old_snap_rid = mdl.get("snapshot_run_id")
                if isinstance(old_snap_rid, str) and old_snap_rid in run_id_plan:
                    new_snap_rid = run_id_plan[old_snap_rid]
                    mdl["snapshot_run_id"] = new_snap_rid
                    if isinstance(mdl.get("name"), str) and f"@{old_snap_rid}:" in mdl["name"]:
                        mdl["name"] = mdl["name"].replace(f"@{old_snap_rid}:", f"@{new_snap_rid}:")
                    if isinstance(mdl.get("snapshot_path"), str):
                        norm_p = mdl["snapshot_path"].replace("\\", "/")
                        idx_art = norm_p.rfind("/artifacts/")
                        if idx_art >= 0:
                            rel_art = norm_p[idx_art + 1:]
                            mdl["snapshot_path"] = str((store.runs_dir / new_snap_rid / rel_art).resolve())

            if final_qid is not None:
                meta["question_id"] = final_qid
            elif meta.get("question_id") and not (store.q_dir / f"{meta['question_id']}.json").exists():
                meta["question_id"] = None

            target_dir = store.runs_dir / final_rid
            (target_dir / "artifacts").mkdir(parents=True, exist_ok=True)
            resolved_target = target_dir.resolve()

            for sub_rel, raw_bytes in bundle_run["extra_files"].items():
                dest = (target_dir / sub_rel).resolve()
                if not dest.is_relative_to(resolved_target):
                    raise ValueError(f"目标路径越界：{sub_rel}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw_bytes)

            if not (target_dir / "events.jsonl").exists():
                (target_dir / "events.jsonl").touch()

            write_json(target_dir / "meta.json", meta)
            write_json(target_dir / "status.json", status_obj)
            spec_path = target_dir / "spec.json"
            write_json(spec_path, spec)
            os.chmod(spec_path, 0o444)

    store.rebuild_index()
    return {
        "ok": True,
        "question_id": final_qid,
        "run_ids": imported_run_ids,
        "id_map": id_map,
    }
