import type { RunEvent, RunRecord } from "../types";

export function gradientPeakLabel(summary: RunRecord["summary"]) {
  const scope = summary.extrema_scope === "all_steps" ? "全程峰值" : "已记录点峰值";
  return `梯度范数${scope}${summary.max_grad_norm_step == null ? "" : " · 第 " + summary.max_grad_norm_step + " 步"}`;
}

export function validationInfo({ spec, summary }: RunRecord) {
  const every = summary.val_every ?? spec.capture.val_every;
  const samples = summary.val_samples ?? spec.config.val_samples;
  const mode = spec.config.validation_mode === "fixed_v1" ? "固定验证窗口" : "旧版验证";
  return `${mode} · 每 ${every ?? "—"} 步 · 每次样本数 ${samples ?? "未知"} · 已验证 ${summary.val_count ?? "—"} 次`;
}

export function snapshotMeasurements(run: RunRecord, snapshots: RunEvent[], validations: RunEvent[]): RunEvent[] {
  if (run.spec.capture?.replay) return snapshots;
  // v0.2 copied initial validation loss into loss and best-ever validation loss into final.
  return snapshots.map((s) => {
    if (s.step === 0) return { ...s, loss: undefined };
    if (s.tag === "final") return { ...s, val_loss: validations.find((v) => v.step === s.step)?.val_loss };
    return s;
  });
}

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
  if (source === "ollama") return <span className="src o">Ollama</span>;
  if (source === "openai_compatible") return <span className="src compat">OpenAI 兼容</span>;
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
    pending: "等待中",
    queued: "排队中",
    running: "运行中",
    done: "已完成",
    failed: "失败",
    cancelled: "已取消",
    skipped: "已跳过",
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
  if (s.source !== "pytorch") {
    const dig = s.model?.digest ? String(s.model.digest).slice(0, 12) : null;
    const loaded = s.environment?.model_loaded_before_run;
    return (
      <div className="prov">
        <span>
          <b>来源</b> {s.environment?.runtime || s.source} {s.environment?.ollama_version || ""}
        </span>
        <span>
          <b>模型</b> {s.model?.name} {dig && `(${dig})`}
        </span>
        <span>
          <b>运行编号</b> {s.id}
        </span>
        <span>
          <b>采集</b> {s.capture?.method || "—"}
        </span>
        <span><b>服务地址</b> {s.environment?.base_url || s.environment?.ollama_url || "未知"}</span>
        {s.source === "ollama" && (
          <span><b>实验前模型已加载</b> {loaded == null ? "未知" : loaded ? "是" : "否"}</span>
        )}
      </div>
    );
  }

  if (s.kind === "inference") {
    const modelRef =
      s.model?.model_ref || s.model?.name || run.summary?.model?.name || "未知模型";
    const hashRaw =
      run.summary?.resolved?.commit_hash ||
      run.summary?.resolved?.fingerprint ||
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
    const dtype = run.summary?.resolved?.dtype ?? run.summary?.model?.dtype ?? "未知";
    const device = run.summary?.resolved?.device ?? run.summary?.model?.device ?? "未知";
    const sourceType = s.model?.source_type ?? s.model?.model_source;
    const srcKind =
      sourceType === "local_dir"
        ? "本机目录"
        : sourceType === "char_snapshot"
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
          <b>采集</b> {attnImpl} · 请求精度 {s.config?.dtype ?? "未知"} · 实际精度 {dtype}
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
        <b>来源</b> PyTorch {s.environment?.torch_version || ""} · {run.summary.resolved?.device ?? s.environment?.device}
        {s.environment?.gpu_name ? ` (${s.environment.gpu_name})` : ""}
      </span>
      <span>
        <b>模型</b> {s.model?.name}
      </span>
      <span>
        <b>语料</b> {s.input?.name} (sha {sha})
      </span>
      <span>
        <b>拆分</b> {s.input?.data_split ?? "旧版"} · <b>采样</b> {s.config.batch_sampler ?? "legacy_v02"}
      </span>
      {run.summary.resolved?.validation_sha256 && (
        <span title={run.summary.resolved.validation_sha256}><b>验证窗口 SHA-256</b> {run.summary.resolved.validation_sha256.slice(0, 12)}</span>
      )}
      <span>
        <b>运行编号</b> {s.id}
      </span>
      <span>
        <b>种子</b> {s.config?.seed}
      </span>
    </div>
  );
}
