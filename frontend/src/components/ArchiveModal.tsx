import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { ArchiveImportResponse, QuestionReportMdResponse } from "../types";

export function QuestionReportModal({
  questionId,
  questionTitle,
  onClose,
}: {
  questionId: string;
  questionTitle?: string;
  onClose: () => void;
}) {
  const [report, setReport] = useState<QuestionReportMdResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [err, setErr] = useState<string>("");
  const [copied, setCopied] = useState<boolean>(false);
  const [includeArtifacts, setIncludeArtifacts] = useState<boolean>(true);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setErr("");
    api
      .getQuestionReportMd(questionId)
      .then((res) => {
        if (alive) setReport(res);
      })
      .catch((e: any) => {
        if (alive) setErr(e.message || String(e));
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [questionId]);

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
          ↓ 导出研究报告与自包含实验包
        </h3>
        <div className="sub">
          {questionId}
          {questionTitle ? ` · ${questionTitle}` : ""}
          {report?.filename ? ` (${report.filename})` : ""}
        </div>

        {loading && (
          <div className="note info" style={{ marginBottom: 12 }}>
            正在生成结构化 Markdown 实验报告…
          </div>
        )}
        {err && (
          <div className="note bad" style={{ marginBottom: 12 }}>
            加载报告失败：{err}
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
              <span className="mini">Markdown 报告预览（可直接粘贴至论文笔记、GitHub 或文档）：</span>
              <div style={{ display: "flex", gap: 8 }}>
                <button type="button" className="btn sm" onClick={handleCopy}>
                  {copied ? "✓ 已复制 Markdown" : "复制 Markdown"}
                </button>
                <a
                  className="btn sm"
                  href={api.getQuestionReportDownloadUrl(questionId)}
                  download={report.filename || `${questionId}-report.md`}
                >
                  ↓ 下载 .md 报告
                </a>
              </div>
            </div>

            <pre className="md-preview">{report.markdown}</pre>
          </>
        )}

        <div
          className="card"
          style={{
            background: "var(--panel2)",
            marginTop: 12,
            marginBottom: 14,
            padding: "12px 14px",
          }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              flexWrap: "wrap",
            }}
          >
            <label
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 8,
                cursor: "pointer",
                fontSize: 12,
              }}
            >
              <input
                type="checkbox"
                checked={includeArtifacts}
                onChange={(e) => setIncludeArtifacts(e.target.checked)}
              />
              <span>包含权重快照与探针张量文件 (artifacts/)</span>
            </label>

            <a
              className="btn primary"
              href={api.getQuestionExportZipUrl(questionId, includeArtifacts)}
              download
            >
              ↓ 下载自包含实验包 (.zip)
            </a>
          </div>
          <div className="mini" style={{ marginTop: 6 }}>
            实验包封装了该问题及关联运行的冻结配置 (spec.json)、事件流 (events.jsonl) 与 SHA-256 校验清单，可在其他离线设备上直接导入复现。
          </div>
        </div>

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
  onOpenRun,
}: {
  onClose: () => void;
  onImported: () => void;
  onOpenQuestion: (qid: string) => void;
  onOpenRun: (rid: string) => void;
}) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState<boolean>(false);
  const [importing, setImporting] = useState<boolean>(false);
  const [err, setErr] = useState<string>("");
  const [result, setResult] = useState<ArchiveImportResponse | null>(null);

  function pickFile(file: File | undefined | null) {
    if (!file) return;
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
          ↑ 导入离线自包含实验包 (.zip)
        </h3>
        <div className="sub">
          选择或拖入由 Latent Lab 导出的问题包或单次运行包，恢复完整实验配置、指标曲线与出处记录。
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
