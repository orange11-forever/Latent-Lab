import { useEffect, useState } from "react";
import { api } from "../api";
import { useQuery } from "../hooks/useQuery";
import { fmtNum, SourceBadge, StatusBadge } from "../components/Formatters";
import { formatCandidate, SweepChart } from "../components/SweepChart";
import type { ExperimentMode, RunSource, SweepItem, SweepRecord } from "../types";

function counts(sweep: SweepRecord) {
  const count = (status: string) => sweep.items.filter(item => item.status === status).length;
  const done = count("done"), failed = count("failed"), cancelled = count("cancelled");
  return { done, failed, cancelled, finished: done + failed + cancelled + count("skipped") };
}

function metric(value?: number | null) {
  if (value && Math.abs(value) < 0.001) return value.toExponential(2);
  return fmtNum(value, 4);
}

function sampleDetails(sweep: SweepRecord, item: SweepItem) {
  if (item.status !== "done") return null;
  const unit = sweep.kind === "training" ? "验证窗口" : sweep.source === "pytorch" ? "token" : "完成轮次";
  return (
    <div className="mini">
      样本数 {item.sample_count ?? "未知"}（{unit}）
      {sweep.kind === "training" && <div>
        每 {item.val_every ?? "—"} 步验证 · {item.val_count ?? "—"} 次 ·
        {item.extrema_scope === "all_steps" ? "全程峰值" : "已记录点峰值"}
      </div>}
    </div>
  );
}

export function SweepsView({
  sweeps,
  selectedSweepId,
  onSelectSweep,
  onOpenNewSweep,
  onOpenRun,
  onOpenQuestion,
  onOpenCompare,
  onRefreshGlobal,
}: {
  sweeps: SweepRecord[];
  selectedSweepId: string | null;
  onSelectSweep: (sid: string) => void;
  onOpenNewSweep: (baselineRunId?: string | null) => void;
  onOpenRun: (rid: string) => void;
  onOpenQuestion: (qid: string) => void;
  onOpenCompare: (source: RunSource | ExperimentMode, runIds: string[]) => void;
  onRefreshGlobal: () => void;
}) {
  const activeId = selectedSweepId || sweeps[0]?.id || null;
  useEffect(() => {
    if (!selectedSweepId && activeId) onSelectSweep(activeId);
  }, [activeId, selectedSweepId, onSelectSweep]);
  // The list already contains enriched records, including per-item comparisons.
  // Only a just-created or imported sweep may not yet appear in this poll.
  const listed = sweeps.find(s => s.id === activeId);
  const extra = useQuery(!listed ? activeId : null, () => api.getSweep(activeId!));
  const remote = listed ?? extra.data;
  const [cancelling, setCancelling] = useState<string>();
  const [cancelled, setCancelled] = useState<SweepRecord>();
  const [failure, setFailure] = useState<{ id: string; error: string }>();
  const active = remote && ["running", "queued"].includes(remote.status);
  const current = active && !remote.cancel_requested && cancelled?.id === activeId ? cancelled : remote;
  const error = failure?.id === activeId ? failure?.error : extra.error;
  const eligible = (current?.items ?? []).flatMap(item =>
    item.status === "done" && item.run_id ? [item.run_id] : []);
  const summary = current && counts(current);

  async function handleCancelSweep() {
    if (!current || cancelling) return;
    const id = current.id;
    setCancelling(id);
    setFailure(undefined);
    try {
      setCancelled(await api.cancelSweep(id));
      onRefreshGlobal();
    } catch (error) {
      setFailure({ id, error: error instanceof Error ? error.message : String(error) });
    } finally {
      setCancelling(undefined);
    }
  }

  function openCompleted() {
    if (!current || eligible.length < 2) return;
    const mode = current.source === "pytorch"
      ? current.kind === "training" ? "pytorch-train" : "pytorch-probe"
      : current.source as RunSource;
    onOpenCompare(mode, eligible);
  }

  return (
    <div>
      <h1>
        <span>⇄ 批量单变量扫参</span>
        <button className="btn sm primary" onClick={() => onOpenNewSweep()}>＋ 新建单变量扫参</button>
      </h1>
      <div className="sub">按顺序运行各个候选，依据实际执行条件与基准逐一核对。</div>
      {error && <div className="note bad" role="alert">{error}{" "}
        {extra.error && <button className="btn sm" onClick={extra.retry}>重试</button>}
      </div>}
      {!activeId && <div className="note info">还没有扫参记录。创建扫参时可任选一次推理、探针或训练运行作为基准。</div>}
      {activeId && <div className="grid master-detail">
        <div className="card" style={{ alignSelf: "start" }}>
          <h3>全部扫参 ({sweeps.length})</h3>
          {sweeps.map(s => {
            const { finished, failed } = counts(s);
            return (
              <button key={s.id} className={`q-item ${s.id === activeId ? "on" : ""}`}
                aria-pressed={s.id === activeId} onClick={() => onSelectSweep(s.id)}>
                <span className="t">{s.title}</span>
                <span className="meta">
                  <SourceBadge source={s.source} kind={s.kind} />
                  <span>{finished}/{s.items.length}</span>
                  <StatusBadge status={s.status} />
                </span>
                <span className="progress-bar-track">
                  <span className="progress-bar-fill" style={{
                    width: `${100 * finished / (s.items.length || 1)}%`,
                    background: failed ? "var(--bad)" : s.status === "done" ? "var(--ok)" : "var(--ollama)",
                  }} />
                </span>
              </button>
            );
          })}
        </div>
        {current && summary && <div className="card sweep-detail">
          <h3>
            <SourceBadge source={current.source} kind={current.kind} />
            <span>{current.id} · {current.title}</span>
            <StatusBadge status={current.status} />
          </h3>
          <div className="chip-list">
            {current.baseline_run_id ? <button className="btn sm" onClick={() => onOpenRun(current.baseline_run_id!)}>
              查看基准 {current.baseline_run_id}
            </button> : <span className="mini">外部基准 {current.origin_baseline_run_id}（未导入）</span>}
            {current.question_id && <button className="btn sm" onClick={() => onOpenQuestion(current.question_id!)}>打开所属问题</button>}
            <button className="btn sm" disabled={eligible.length < 2} onClick={openCompleted}>
              对照成功运行 ({eligible.length}) →
            </button>
            {["queued", "running"].includes(current.status) && (current.cancel_requested || cancelling === current.id
              ? <span role="status">等待当前任务停止…</span>
              : <button className="btn sm danger" disabled={!!cancelling} onClick={handleCancelSweep}>终止扫参</button>)}
          </div>
          <div className="sub" style={{ marginTop: 10 }}>
            {current.variable_label} ({current.variable_key}) · {current.created_at}
            <div>候选 {current.items.length} · 成功 {summary.done} · 失败 {summary.failed} · 取消 {summary.cancelled} · 未结束 {current.items.length - summary.finished}</div>
          </div>
          {current.error && <div className="note bad" role="alert">{current.error}</div>}
          {current.comparison?.control_message && (
            <div className={`note ${current.comparison.control_status === "single_variable" ? "ok" : "warn"}`}>
              <b>单变量核验　</b>{current.comparison.control_message}
            </div>
          )}

          <SweepChart sweep={current} key={current.id} />

          <h3>候选运行明细 ({current.items.length})</h3>
          <div style={{ overflowX: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>{current.variable_label}</th>
                  <th>运行与状态</th>
                  <th className="num">{current.metrics_meta.primary_label}</th>
                  {current.metrics_meta.secondary_key && <th className="num">{current.metrics_meta.secondary_label}</th>}
                  <th>与基准核对 / 备注</th>
                </tr>
              </thead>
              <tbody>
                {current.items.map(item => <tr key={item.index}
                  className={item.status === "failed" ? "sweep-row-failed" : ""}>
                  <td><code>{formatCandidate(item.value)}</code></td>
                  <td>
                    {item.run_id && <button className="btn sm" onClick={() => onOpenRun(item.run_id!)}>{item.run_id}</button>}
                    <div><StatusBadge status={item.status} /></div>
                  </td>
                  <td className="num">{item.status === "done" ? metric(item.primary_metric) : "—"}</td>
                  {current.metrics_meta.secondary_key && (
                    <td className="num">{item.status === "done" ? metric(item.secondary_metric) : "—"}</td>
                  )}
                  <td>
                    {item.error || item.comparison?.control_message ||
                      (item.status === "done" ? "无法核实" : !item.run_id && item.status === "cancelled" ? "未执行" : "—")}
                    {sampleDetails(current, item)}
                  </td>
                </tr>)}
              </tbody>
            </table>
          </div>
        </div>}
      </div>}
    </div>
  );
}
