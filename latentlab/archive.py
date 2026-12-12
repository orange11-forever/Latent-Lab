"""离线实验报告生成（Markdown）与可移植实验归档包（.zip）导出/导入。"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import zipfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from typing import Any, BinaryIO

from . import __version__
from .inference_adapter import WORKER_LOCK
from .reports import generate_question_report_md, generate_run_report_md
from .workspace import reserve_ids
from .store import TERMINAL, Store, now_iso, read_json, write_json

BUNDLE_FORMAT = "latentlab-bundle-v1"
MAX_ZIP_BYTES = 512 * 1024 * 1024          # 512 MB
MAX_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024  # 1 GB
MAX_ARCHIVE_MEMBERS = 500
MAX_JSON_BYTES = 16 * 1024 * 1024

TRANSIENT_RUN_FILES = {WORKER_LOCK, "inference.lock", "cancel.flag", "heartbeat"}
ALLOWED_RUN_ROOT_FILES = {"spec.json", "meta.json", "status.json", "events.jsonl", "corpus.txt", "stdout.log"}


class BundleTooLarge(ValueError):
    """An exported bundle must fit the same limits on import."""


def _collect_run_files(run_dir: Path, rid: str, include_artifacts: bool) -> dict[str, Path]:
    collected: dict[str, Path] = {}
    for fname in ("spec.json", "meta.json", "status.json", "events.jsonl", "corpus.txt", "stdout.log"):
        fpath = run_dir / fname
        if fpath.is_file() and not fpath.is_symlink():
            collected[f"runs/{rid}/{fname}"] = fpath

    if include_artifacts:
        art_dir = run_dir / "artifacts"
        if art_dir.is_dir() and not art_dir.is_symlink():
            for child in sorted(art_dir.rglob("*")):
                if child.is_symlink() or not child.is_file():
                    continue
                if child.name.endswith(".tmp") or child.name in TRANSIENT_RUN_FILES:
                    continue
                rel = child.relative_to(run_dir).as_posix()
                collected[f"runs/{rid}/{rel}"] = child
    return collected


def _build_bundle_zip(
    *,
    question: dict[str, Any] | None,
    run_ids: list[str],
    report_md: str,
    run_files: dict[str, Path | bytes],
    include_artifacts: bool,
) -> bytes:
    payload_files: dict[str, Path | bytes] = {}
    payload_files["REPORT.md"] = report_md.encode("utf-8")
    if question is not None:
        payload_files["question.json"] = json.dumps(question, ensure_ascii=False, indent=2).encode("utf-8")
    payload_files.update(run_files)

    if len(payload_files) + 1 > MAX_ARCHIVE_MEMBERS:
        raise BundleTooLarge("条目超过导入上限，请按运行分别备份或取消附带权重")
    manifest_files: dict[str, dict[str, Any]] = {}
    total = 0
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, item in sorted(payload_files.items()):
            length = item.stat().st_size if isinstance(item, Path) else len(item)
            if rel.endswith(".json") and length > MAX_JSON_BYTES:
                raise BundleTooLarge("单个 JSON 记录过大")
            if total + length > MAX_UNCOMPRESSED_BYTES:
                raise BundleTooLarge("归档解压大小超过上限，请缩小备份范围")
            digest = hashlib.sha256()
            size = 0
            stream = item.open("rb") if isinstance(item, Path) else io.BytesIO(item)
            with stream, zf.open(rel, "w") as member:
                while chunk := stream.read(1024 * 1024):
                    total += len(chunk)
                    size += len(chunk)
                    if total > MAX_UNCOMPRESSED_BYTES or buf.tell() > MAX_ZIP_BYTES:
                        raise BundleTooLarge("文件超出导入上限，请按运行分别备份或取消附带权重")
                    digest.update(chunk)
                    member.write(chunk)
            manifest_files[rel] = {"sha256": digest.hexdigest(), "size": size}
        manifest = {
            "format": BUNDLE_FORMAT, "version": __version__, "exported_at": now_iso(),
            "question_id": question["id"] if question else None,
            "run_ids": run_ids, "include_artifacts": include_artifacts, "files": manifest_files,
        }
        encoded = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        if total + len(encoded) > MAX_UNCOMPRESSED_BYTES:
            raise BundleTooLarge("归档解压大小超过上限，请缩小备份范围")
        zf.writestr("manifest.json", encoded)
    if buf.tell() > MAX_ZIP_BYTES:
        raise BundleTooLarge("压缩包超过导入上限，请按运行分别备份或取消附带权重")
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

    all_run_files: dict[str, Path | bytes] = {}
    for rid in run_ids:
        rdir = store.run_dir(rid)
        all_run_files.update(_collect_run_files(rdir, rid, include_artifacts=include_artifacts))

    for path in (store.root / "sweeps").glob("sweep-*.json"):
        sw = read_json(path)
        if not sw or sw.get("question_id") != qid or not re.fullmatch(r"sweep-[0-9]+", path.stem):
            continue
        baseline = sw.get("baseline_run_id")
        if baseline and baseline not in run_ids:
            try:
                original = store.get_run(baseline)
                sw["baseline_spec"] = original["spec"]
                sw["baseline_status"] = original["status"]
                sw["baseline_summary"] = {"resolved": original["summary"].get("resolved")}
            except KeyError:
                pass
        all_run_files[f"sweeps/{path.name}"] = json.dumps(sw, ensure_ascii=False).encode("utf-8")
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
    if re.fullmatch(r"sweeps/sweep-[0-9]+\.json", rel_path):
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


def _validate_pt_bytes(rel_path: str, raw_bytes: bytes | BinaryIO) -> None:
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise ValueError("导入包含 .pt 权重的归档包需要本机安装 PyTorch") from exc

    try:
        fp = io.BytesIO(raw_bytes) if isinstance(raw_bytes, bytes) else raw_bytes
        fp.seek(0)
        ckpt = torch.load(fp, weights_only=True, map_location="meta")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"权重文件安全校验未通过（{rel_path}）：{exc}") from exc
    if not isinstance(ckpt, dict):
        raise ValueError(f"权重文件顶层结构无效（{rel_path}）")


def import_bundle_zip(store: Store, zip_bytes: bytes | BinaryIO) -> dict[str, Any]:
    """经过路径、哈希、体积上限与 weights_only 安全校验后，将 .zip 实验归档包无冲突导入本地工作区。"""
    with ExitStack() as files:
        return _import_bundle(store, zip_bytes, files)


def _import_bundle(store: Store, zip_bytes: bytes | BinaryIO, files: ExitStack) -> dict[str, Any]:
    stream = io.BytesIO(zip_bytes) if isinstance(zip_bytes, bytes) else zip_bytes
    stream.seek(0, os.SEEK_END)
    if stream.tell() > MAX_ZIP_BYTES:
        raise ValueError("归档包体积超过 512MB 安全上限")

    try:
        zf = zipfile.ZipFile(stream, "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("无效或已损坏的 ZIP 归档文件") from exc

    extracted: dict[str, bytes | BinaryIO] = {}
    measurements: dict[str, tuple[int, str]] = {}
    memory_budget = 4 * 1024 * 1024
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

            if total_uncompressed + info.file_size > MAX_UNCOMPRESSED_BYTES:
                raise BundleTooLarge("归档包总解压体积超过上限")
            # Only the JSON records used for planning have to be in memory. Larger
            # tensor and event files are checked in chunks and spooled until commit.
            metadata = clean_path.endswith(".json")
            if metadata and info.file_size > MAX_JSON_BYTES:
                raise BundleTooLarge("单个 JSON 记录过大")
            inline = metadata or info.file_size <= memory_budget
            out = io.BytesIO() if inline else files.enter_context(TemporaryFile())
            digest = hashlib.sha256()
            with zf.open(info) as src:
                while chunk := src.read(1024 * 1024):
                    total_uncompressed += len(chunk)
                    if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
                        raise BundleTooLarge("归档包总解压体积超过上限")
                    digest.update(chunk)
                    out.write(chunk)
            size = out.tell()
            measurements[clean_path] = size, digest.hexdigest()
            if inline:
                memory_budget = max(0, memory_budget - size)
                extracted[clean_path] = out.getvalue()
            else:
                extracted[clean_path] = out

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
        actual_size, actual_sha = measurements[clean_m_path]
        expected_size = m_meta.get("size")
        expected_sha = m_meta.get("sha256")
        if type(expected_size) is not int or actual_size != expected_size:
            raise ValueError(f"文件大小与清单不符：{clean_m_path}")
        if not isinstance(expected_sha, str) or actual_sha != expected_sha.lower():
            raise ValueError(f"文件 SHA-256 校验失败，内容可能已被篡改：{clean_m_path}")

    for rel_path in extracted:
        if rel_path == "manifest.json":
            continue
        if rel_path not in manifest_files:
            raise ValueError(f"归档包包含未在 manifest.json 中登记的额外文件：{rel_path}")

    # 对所有 .pt 文件执行纯权重安全反序列化校验（阻断恶意 pickle 载荷）
    for rel_path, raw in extracted.items():
        if rel_path.lower().endswith(".pt"):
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

    if question_obj and not all(isinstance(question_obj.get(key, ""), str) for key in
                                ("title", "hypothesis", "note", "variable", "conclusion")):
        raise ValueError("问题文本字段格式无效")

    # 完成所有清单和编号检查后才预留工作区目录。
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

        if (not isinstance(spec["source"], str) or not isinstance(spec["kind"], str)
                or any(not isinstance(spec.get(field, {}), dict) for field in
                       ("model", "input", "config", "capture", "environment"))):
            raise ValueError(f"运行 {orig_rid} 的配置结构无效")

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

        if not isinstance(status_obj.get("status"), str):
            raise ValueError(f"运行 {orig_rid} 的状态无效")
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

    sweeps = {}
    for rel, raw in extracted.items():
        if not rel.startswith("sweeps/"):
            continue
        sid = Path(rel).stem
        sw = json.loads(raw.decode("utf-8"))
        if (not orig_qid or not isinstance(sw, dict) or sw.get("id") != sid
                or sw.get("question_id") != orig_qid or not isinstance(sw.get("items"), list)
                or not isinstance(sw.get("variable_key"), str) or not isinstance(sw.get("status"), str)
                or not isinstance(sw.get("baseline_run_id"), (str, type(None)))
                or not all(isinstance(item, dict) and isinstance(item.get("run_id"), (str, type(None)))
                           and isinstance(item.get("status"), str) for item in sw["items"])):
            raise ValueError("归档扫参关联关系无效")
        sweeps[sid] = sw

    if manifest.get("question_id") != orig_qid:
        raise ValueError("问题编号与清单不一致")
    warnings: list[str] = []
    with store.import_batch() as stage:
        qmap = reserve_ids(store.q_dir, "q", [orig_qid] if orig_qid else [])
        run_map = reserve_ids(store.runs_dir, "run", ordered_orig_rids)
        sweep_map = reserve_ids(store.root / "sweeps", "sweep", list(sweeps))
        qid = qmap.get(orig_qid)
        if question_obj:
            if qid != orig_qid:
                question_obj.setdefault("imported_from", orig_qid)
            question_obj["id"] = qid
            write_json(stage / "questions" / f"{qid}.json", question_obj)

        for old, run in parsed_runs.items():
            rid = run_map[old]
            spec, meta = run["spec"], run["meta"]
            if rid != old:
                spec.setdefault("origin_id", old)
            spec.update(id=rid, seq=int(rid.split("-")[1]))
            if meta.get("question_id") and meta["question_id"] != qid:
                meta.setdefault("origin_question_id", meta["question_id"])
            meta["question_id"] = qid

            model = spec.get("model") or {}
            if model.get("source_type") == "char_snapshot":
                parent = model.get("snapshot_run_id")
                if parent and not re.fullmatch(r"run-[0-9]+", str(parent)):
                    raise ValueError("探针父运行编号无效")
                mapped = run_map.get(parent)
                if mapped != parent:
                    model.setdefault("origin_snapshot_run_id", parent)
                model.update(snapshot_run_id=mapped)
                path = str(model.get("snapshot_path") or "").replace("\\", "/")
                model["snapshot_path"] = None
                if mapped:
                    model["name"] = str(model.get("name", "")).replace(f"@{parent}:", f"@{mapped}:")
                    rel = path.rsplit("/artifacts/", 1)[-1]
                    if re.fullmatch(r"(?:checkpoints/step-[0-9]+|snap_[\w-]+)\.pt", rel):
                        model["snapshot_path"] = str(store.runs_dir / mapped / "artifacts" / rel)
                        if f"artifacts/{rel}" not in parsed_runs[parent]["extra_files"]:
                            warnings.append(f"{rid} 的训练权重未随包导入，不能直接重跑。")
                else:
                    warnings.append(f"{rid} 缺少父训练，保留实测记录，不能直接重跑。")

            target = stage / "runs" / rid
            (target / "artifacts").mkdir(parents=True)
            for sub, raw in run["extra_files"].items():
                dest = target / sub
                if not dest.resolve().is_relative_to(target.resolve()):
                    raise ValueError("目标路径越界")
                dest.parent.mkdir(parents=True, exist_ok=True)
                if sub == "artifacts/probe_overview.json":
                    overview = json.loads(raw.decode("utf-8"))
                    write_json(dest, local_probe_overview(overview, spec))
                elif isinstance(raw, bytes):
                    dest.write_bytes(raw)
                else:
                    raw.seek(0)
                    with dest.open("wb") as output:
                        shutil.copyfileobj(raw, output, length=1024 * 1024)
            (target / "events.jsonl").touch(exist_ok=True)
            write_json(target / "meta.json", meta)
            write_json(target / "status.json", run["status"])
            write_json(target / "spec.json", spec)
            os.chmod(target / "spec.json", 0o444)

        for original, sw in sweeps.items():
            sid = sweep_map[original]
            if original != sid:
                sw.setdefault("origin_id", original)
            baseline = sw.get("baseline_run_id")
            if baseline and baseline not in run_map:
                sw.setdefault("origin_baseline_run_id", baseline)
                warnings.append(f"{sid} 未包含原始基准运行，仅保留基准信息。")
            sw.update(id=sid, seq=int(sid.split("-")[1]), question_id=qid,
                      baseline_run_id=run_map.get(baseline))
            if sw.get("status") not in TERMINAL:
                sw.update(status="cancelled", ended_at=now_iso(), interrupted=True)
            for item in sw["items"]:
                ref = item.get("run_id")
                if ref and ref not in run_map:
                    item.setdefault("origin_run_id", ref)
                item["run_id"] = run_map.get(ref)
                if item.get("status") not in TERMINAL:
                    item["status"] = "cancelled"
            write_json(stage / "sweeps" / f"{sid}.json", sw)

    return {"ok": True, "question_id": qid,
            "run_ids": [run_map[r] for r in ordered_orig_rids],
            "sweep_ids": [sweep_map[k] for k in sweeps],
            "id_map": {**qmap, **run_map, **sweep_map}, "warnings": warnings}


def local_probe_overview(overview: dict, spec: dict) -> dict:
    """Use local IDs for navigation and keep the original measurement's provenance."""
    if not isinstance(overview, dict) or not isinstance(overview.get("model"), dict):
        raise ValueError("探针概览无效")
    if overview.get("run_id") != spec["id"]:
        overview.setdefault("origin_run_id", overview.get("run_id"))
    overview["run_id"] = spec["id"]
    model = spec.get("model") or {}
    if model.get("source_type") == "char_snapshot" and model.get("name"):
        overview["model"]["name"] = model["name"]
    return overview
