import { useRef, useState } from "react";
import { api } from "../api";
import type { ArchiveImportResponse } from "../types";
import { useQuery } from "../hooks/useQuery";

function BackupOptions({ id, kind }: { id: string; kind: "question" | "run" }) {
  const [includeArtifacts, setIncludeArtifacts] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function downloadBackup() {
    setBusy(true);
    setError("");
    try {
      const blob = await api.exportBackup(kind, id, includeArtifacts);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `latentlab_${id}_bundle.zip`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30_000);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="backup">
      <h3>本地备份 · ZIP</h3>
      <div className="note warn">
        <strong>备份含敏感数据。</strong>即使不附带产物，仍可能含原始语料、提示词、生成内容、笔记、配置、日志和本机路径。
        请勿公开分享。
      </div>
      <div className="backup-options">
        <label>
          <input type="checkbox" checked={includeArtifacts} disabled={busy}
            onChange={(e) => setIncludeArtifacts(e.target.checked)} /> 包含权重快照和探针张量
        </label>
        <button type="button" className="btn" onClick={downloadBackup} disabled={busy}>
          {busy ? "正在生成备份…" : includeArtifacts ? "↓ 下载完整备份 (.zip)" : "↓ 下载不含产物的备份 (.zip)"}
        </button>
      </div>
      {error && <div className="note bad" role="alert">未能备份。{error}</div>}
      <div className="mini">
        {!includeArtifacts && "缺少产物时无法回放或下钻。"}
        {kind === "run" && "单次运行导入后待归类，不会一并备份所属问题或父训练。"}
        重跑还需匹配的模型权重、语料、父训练快照或外部服务。
      </div>
    </section>
  );
}

export function RunBackupModal({ id, onClose }: { id: string; onClose: () => void }) {
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" role="dialog" aria-label="备份运行" onClick={e => e.stopPropagation()}>
        <h3>备份运行 {id}</h3>
        <BackupOptions id={id} kind="run" />
        <button className="btn" onClick={onClose}>关闭</button>
      </div>
    </div>
  );
}

export function QuestionReportModal({
  questionId,
  questionTitle,
  onClose,
}: {
  questionId: string;
  questionTitle?: string;
  onClose: () => void;
}) {
  const [share, setShare] = useState(true);
  const [copied, setCopied] = useState(false);
  const { data: report, error: err, retry } = useQuery(
    `${questionId}/${share}`, () => api.getQuestionReportMd(questionId, share),
  );

  async function handleCopy() {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(report.markdown);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = report.markdown;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" style={{ width: 820 }} onClick={(e) => e.stopPropagation()}>
        <h3 style={{ fontSize: 15, marginBottom: 4 }}>
          导出研究报告与本地备份
        </h3>
        <div className="sub">
          {questionId}
          {questionTitle ? ` · ${questionTitle}` : ""}
          {report?.filename ? ` (${report.filename})` : ""}
        </div>

        <label>
          <input type="checkbox" checked={share} onChange={e => { setShare(e.target.checked); setCopied(false); }} /> 分享模式
        </label>
        <div className={`note ${share ? "info" : "warn"}`} style={{ margin: "8px 0 12px" }}>
          {share
            ? "分享报告保留编号、任务来源、状态、数值指标和结论，隐藏标题、猜想、变量说明、笔记、标签、模型名、输入原文、生成内容、配置、日志和路径。无法据此完整重跑。"
            : "完整报告可能包含研究笔记、输入原文、生成内容、模型名和本机路径。请检查后再复制或下载。"}
          报告和备份仅包含已保存的记录。
        </div>
        {!report && !err && (
          <div className="note info" style={{ marginBottom: 12 }}>
            正在生成结构化 Markdown 实验报告…
          </div>
        )}
        {err && (
          <div className="note bad" style={{ marginBottom: 12 }}>
            加载报告失败。{err} <button className="btn sm" onClick={retry}>重试</button>
          </div>
        )}

        {report && (
          <>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                marginBottom: 8,
                flexWrap: "wrap",
              }}
            >
              <span className="mini">Markdown 报告预览</span>
              <div style={{ display: "flex", gap: 8 }}>
                <button type="button" className="btn sm" onClick={handleCopy}>
                  {copied ? "✓ 已复制 Markdown" : "复制 Markdown"}
                </button>
                <a
                  className="btn sm"
                  href={api.getQuestionReportDownloadUrl(questionId, share)}
                  download={report.filename || `${questionId}-report.md`}
                >
                  ↓ 下载 .md 报告
                </a>
              </div>
            </div>

            <pre className="md-preview">{report.markdown}</pre>
          </>
        )}

        <BackupOptions id={questionId} kind="question" />

        <div style={{ display: "flex", justifyContent: "flex-end" }}>
          <button type="button" className="btn" onClick={onClose}>
            关闭
          </button>
        </div>
      </div>
    </div>
  );
}

export function ImportBundleModal({
  onClose,
  onImported,
  onOpenQuestion,
  onOpenSweep,
  onOpenRun,
}: {
  onClose: () => void;
  onImported: () => void;
  onOpenQuestion: (qid: string) => void;
  onOpenSweep: (sid: string) => void;
  onOpenRun: (rid: string) => void;
}) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState<boolean>(false);
  const [importing, setImporting] = useState<boolean>(false);
  const [err, setErr] = useState<string>("");
  const [result, setResult] = useState<ArchiveImportResponse | null>(null);

  function pickFile(file: File | undefined | null) {
    if (!file || importing) return;
    setSelectedFile(file);
    setErr("");
    setResult(null);
  }

  async function handleImport() {
    if (!selectedFile || importing) return;
    setImporting(true);
    setErr("");
    try {
      const res = await api.importBundleZip(selectedFile);
      setResult(res);
      onImported();
    } catch (e: any) {
      setErr(e.message || String(e));
    } finally {
      setImporting(false);
    }
  }

  const mapEntries = result ? Object.entries(result.id_map || {}) : [];
  const remappedEntries = mapEntries.filter(([origId, newId]) => origId !== newId);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" style={{ width: 640 }} onClick={(e) => e.stopPropagation()}>
        <h3 style={{ fontSize: 15, marginBottom: 4 }}>
          ↑ 导入实验包 (.zip)
        </h3>
        <div className="sub">
          选择或拖入 Latent Lab 导出的问题包或单次运行包。单次运行导入后待归类，回放和重跑能力取决于备份内容。
        </div>

        <div className="note info" style={{ marginBottom: 12 }}>
          导入时将自动校验 SHA-256 清单与安全张量格式；若编号与本地已有记录冲突，将自动分配新编号并保留原始出处映射。
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".zip,application/zip"
          style={{ display: "none" }}
          onChange={(e) => pickFile(e.target.files?.[0])}
        />

        <div
          className={`dropzone ${dragging ? "dragover" : ""}`}
          role="button" tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInputRef.current?.click(); }
          }}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            pickFile(e.dataTransfer.files?.[0]);
          }}
        >
          {selectedFile ? (
            <div>
              <div style={{ fontWeight: 600, color: "var(--text)", marginBottom: 4 }}>
                📦 {selectedFile.name}
              </div>
              <div className="mini">
                文件大小：{(selectedFile.size / 1024).toFixed(1)} KB · 点击可重新选择文件
              </div>
            </div>
          ) : (
            <div>
              <div style={{ fontWeight: 600, marginBottom: 4 }}>
                点击选择 `.zip` 实验包，或将文件拖拽到此处
              </div>
              <div className="mini">支持研究问题实验包与单次运行导出包</div>
            </div>
          )}
        </div>

        {err && (
          <div className="note bad" style={{ marginTop: 12 }}>
            导入校验未通过：{err}
          </div>
        )}

        {result && (
          <div className="note ok" style={{ marginTop: 12 }}>
            <div style={{ fontWeight: 600, marginBottom: 6 }}>
              ✓ 实验包校验通过并已成功导入本地数据目录！
            </div>
            <div style={{ fontSize: 12, marginBottom: 8 }}>
              {result.question_id && (
                <div>
                  研究问题：<strong>{result.question_id}</strong>
                </div>
              )}
              <div>
                导入运行（共 {result.run_ids.length} 次）：{" "}
                {result.run_ids.length > 0 ? result.run_ids.join(", ") : "无"}
              </div>
            </div>

            {result.warnings?.map((warning, index) => <div key={index} role="alert" className="note warn">{warning}</div>)}
            {remappedEntries.length > 0 && (
              <div className="mini" style={{ marginBottom: 8, color: "var(--text)" }}>
                <div>编号防冲突重映射记录：</div>
                {remappedEntries.map(([origId, newId]) => (
                  <span key={origId} className="tag" style={{ marginRight: 6, marginTop: 4, display: "inline-block" }}>
                    {origId} → {newId}
                  </span>
                ))}
              </div>
            )}

            <div className="chip-list" style={{ marginTop: 8 }}>
              {result.question_id && (
                <button
                  type="button"
                  className="btn sm primary"
                  onClick={() => {
                    onClose();
                    onOpenQuestion(result.question_id!);
                  }}
                >
                  打开研究问题 {result.question_id} →
                </button>
              )}
              {result.sweep_ids?.map(sid => (
                <button key={sid} type="button" className="btn sm" onClick={() => { onClose(); onOpenSweep(sid); }}>
                  查看扫参 {sid} →
                </button>
              ))}
              {result.run_ids.map((rid) => (
                <button
                  key={rid}
                  type="button"
                  className="btn sm"
                  onClick={() => {
                    onClose();
                    onOpenRun(rid);
                  }}
                >
                  查看运行 {rid} →
                </button>
              ))}
            </div>
          </div>
        )}

        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 14 }}>
          <button type="button" className="btn" onClick={onClose}>
            {result ? "完成" : "取消"}
          </button>
          {!result && (
            <button
              type="button"
              className="btn primary"
              disabled={!selectedFile || importing}
              onClick={handleImport}
            >
              {importing ? "正在校验 SHA-256 并导入…" : "↑ 校验并导入实验包"}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
