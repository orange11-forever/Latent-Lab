import type { RunRecord } from "../types";

export function fmtSec(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (v < 0.01) return `${(v * 1000).toFixed(1)} ms`;
  return `${v.toFixed(2)} s`;
}

export function fmtNum(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (Math.abs(v) >= 100) return v.toFixed(1);
  return v.toFixed(digits);
}

export function SourceBadge({
  source,
  kind,
}: {
  source: "ollama" | "pytorch" | string;
  kind?: "inference" | "training" | string;
}) {
  if (source === "ollama") {
    return <span className="src o">Ollama</span>;
  }
  if (kind === "inference") {
    return <span className="src p">PyTorch · 探针</span>;
  }
  if (kind === "training") {
    return <span className="src p">PyTorch · 训练</span>;
  }
  return <span className="src p">PyTorch</span>;
}

export function StatusBadge({ status, detail }: { status: string; detail?: string }) {
  const labels: Record<string, string> = {
    queued: "排队中",
    running: "运行中",
    done: "已完成",
    failed: "失败",
    cancelled: "已取消",
    stalled: "疑似卡住",
  };
  const txt = labels[status] || status;
  return (
    <span className={`status s-${status}`}>
      ● {txt}
      {detail ? ` · ${detail}` : ""}
    </span>
  );
}

export function ConclusionBadge({ conclusion }: { conclusion: string }) {
  if (conclusion === "supported") {
    return <span style={{ color: "var(--ok)", fontWeight: 600 }}>✓ 支持猜想</span>;
  }
  if (conclusion === "unsupported") {
    return <span style={{ color: "var(--bad)", fontWeight: 600 }}>✕ 不支持猜想</span>;
  }
  if (conclusion === "inconclusive") {
    return <span style={{ color: "var(--warn)", fontWeight: 600 }}>？ 尚难判断</span>;
  }
  return <span style={{ color: "var(--muted)" }}>● 待验证</span>;
}

export function ProvenanceBar({ run }: { run: RunRecord }) {
  const s = run.spec;
  if (s.source === "ollama") {
    const dig = s.model?.digest ? String(s.model.digest).slice(0, 12) : "未知摘要";
    return (
      <div className="prov">
        <span>
          <b>来源</b> Ollama {s.environment?.ollama_version || ""}
        </span>
        <span>
          <b>模型</b> {s.model?.name} ({dig})
        </span>
        <span>
          <b>运行编号</b> {s.id}
        </span>
        <span>
          <b>采集</b> {s.capture?.method || "/api/generate 流式"}
        </span>
        <span>
          <b>启动前已驻留显存</b>{" "}
          {s.environment?.model_loaded_before_run ? "是（热启动）" : "否（冷启动）"}
        </span>
      </div>
    );
  }

  if (s.kind === "inference") {
    const modelRef =
      s.model?.model_ref || s.model?.name || run.summary?.model?.name || "未知模型";
    const hashRaw =
      s.model?.commit_hash ||
      s.model?.fingerprint ||
      run.summary?.model?.commit_hash ||
      run.summary?.model?.fingerprint ||
      "";
    const hashShort = hashRaw ? String(hashRaw).slice(0, 10) : "";
    const snapStep =
      s.model?.snapshot_step ?? run.summary?.model?.snapshot_step ?? null;
    const attnImpl =
      s.capture?.attn_implementation ||
      s.model?.attn_implementation ||
      "eager";
    const dtype =
      run.summary?.model?.dtype || s.model?.dtype || s.config?.dtype || "auto";
    const device =
      run.summary?.model?.device || s.environment?.device || "cpu";
    const srcKind =
      s.model?.model_source === "local_dir"
        ? "本机目录"
        : s.model?.model_source === "char_snapshot"
        ? `自训练快照 ${s.model?.snapshot_run_id || ""}${
            s.model?.snapshot_tag ? `/${s.model.snapshot_tag}` : ""
          }${snapStep !== null ? ` @步${snapStep}` : ""}`
        : "HF Hub / 缓存";

    return (
      <div className="prov">
        <span>
          <b>来源</b> PyTorch {s.environment?.torch_version || ""}
          {s.environment?.transformers_version
            ? ` + transformers ${s.environment.transformers_version}`
            : ""}{" "}
          · {device}
          {s.environment?.gpu_name ? ` (${s.environment.gpu_name})` : ""}
        </span>
        <span>
          <b>模型引用</b> {modelRef}
          {hashShort ? ` @ ${hashShort}` : ""} ({srcKind})
        </span>
        <span>
          <b>采集</b> attn_implementation: {attnImpl} · {dtype}
        </span>
        <span>
          <b>运行编号</b> {s.id}
        </span>
        <span>
          <b>种子</b> {s.config?.seed ?? "—"}
        </span>
      </div>
    );
  }

  const sha = s.input?.sha256 ? String(s.input.sha256).slice(0, 8) : "";
  return (
    <div className="prov">
      <span>
        <b>来源</b> PyTorch {s.environment?.torch_version || ""} · {s.environment?.device}
        {s.environment?.gpu_name ? ` (${s.environment.gpu_name})` : ""}
      </span>
      <span>
        <b>模型</b> {s.model?.name}
      </span>
      <span>
        <b>语料</b> {s.input?.name} (sha {sha})
      </span>
      <span>
        <b>运行编号</b> {s.id}
      </span>
      <span>
        <b>种子</b> {s.config?.seed}
      </span>
    </div>
  );
}
