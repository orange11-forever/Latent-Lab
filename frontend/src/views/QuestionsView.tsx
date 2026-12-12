import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { useQuery } from "../hooks/useQuery";
import { api } from "../api";
import { EChart, RUN_COLORS } from "../components/EChart";
import {
  ConclusionBadge,
  fmtNum,
  fmtSec,
  gradientPeakLabel,
  SourceBadge,
  StatusBadge,
} from "../components/Formatters";
import type { CompareResult, ExperimentMode, Question, RunRecord, RunSource } from "../types";

type Draft = Pick<Question, "note" | "conclusion"> & {
  saving?: boolean;
  error?: string;
  savedAt?: string;
};
export type QuestionDrafts = Record<string, Draft>;

function groupForComparison(runs: RunRecord[]): RunRecord[][] {
  const groups = new Map<string, RunRecord[]>();
  for (const run of runs) {
    const { source, kind, environment } = run.spec;
    const key = JSON.stringify([source, kind, environment.base_url || environment.ollama_url]);
    const group = groups.get(key);
    if (group) group.push(run);
    else groups.set(key, [run]);
  }
  return [...groups.values()].filter((group) => group.length >= 2);
}

export function QuestionsView({
  questions,
  drafts,
  setDrafts,
  selectedId,
  onSelectQuestion,
  onNewQuestion,
  onNewRunForQuestion,
  onCloneRun,
  onStartSweepForQuestion,
  onExportQuestion,
  onOpenRun,
  onOpenCompare,
  onRefreshGlobal,
}: {
  questions: Question[];
  drafts: QuestionDrafts;
  setDrafts: Dispatch<SetStateAction<QuestionDrafts>>;
  selectedId: string | null;
  onSelectQuestion: (qid: string) => void;
  onNewQuestion: () => void;
  onNewRunForQuestion: (qid: string, source?: ExperimentMode | "ollama" | "pytorch") => void;
  onCloneRun: (run: RunRecord) => void;
  onStartSweepForQuestion: (baselineRun: RunRecord, qid: string) => void;
  onExportQuestion: (question: Question) => void;
  onOpenRun: (rid: string) => void;
  onOpenCompare: (source: RunSource, runIds: string[]) => void;
  onRefreshGlobal: () => void;
}) {
  const activeId = selectedId || questions[0]?.id || null;
  useEffect(() => {
    if (!selectedId && activeId) onSelectQuestion(activeId);
  }, [activeId, selectedId, onSelectQuestion]);
  const { data: detail, error, retry } = useQuery(activeId, () => api.getQuestion(activeId!), questions);
  const [groupId, setGroupId] = useState("");
  const local = activeId ? drafts[activeId] : undefined;
  const newer = local?.savedAt && detail && detail.question.updated_at > local.savedAt;
  const draft = newer ? undefined : local;
  const note = draft?.note ?? detail?.question.note ?? "";
  const conclusion = draft?.conclusion ?? detail?.question.conclusion ?? "pending";
  const saving = draft?.saving;

  function edit(update: Partial<Draft>) {
    if (!activeId) return;
    setDrafts(prev => ({ ...prev, [activeId]: { note, conclusion, ...update } }));
  }

  const groups = groupForComparison(detail?.runs || []);
  const group = groups.find((g) => g.some((r) => r.spec.id === groupId)) || groups[0];
  const groupKey = (group || []).map((r) => r.spec.id + "/" + r.status.status).join(",");
  const comparison = useQuery(groupKey || null, () => api.compareRuns(group.map(r => r.spec.id)));
  const cmp = comparison.data;

  async function saveConclusion() {
    if (!detail || saving) return;
    edit({ saving: true });
    try {
      const saved = await api.patchQuestion(detail.question.id, { conclusion, note });
      edit({ note: saved.note, conclusion: saved.conclusion, savedAt: saved.updated_at });
      onRefreshGlobal();
    } catch (error) {
      edit({ error: error instanceof Error ? error.message : String(error) });
    }
  }

  return (
    <div>
      <h1>
        <span>问题与实验</span>
        <button className="btn sm primary" onClick={onNewQuestion}>
          ＋ 新问题
        </button>
      </h1>
      <div className="sub">
        提出问题 → 写下猜想 → 只改一个条件各跑一次 → 查看证据并记下结论
      </div>

      {questions.length === 0 ? (
        <div className="card">
          <div className="note info">
            还没有任何研究问题。点击上方「＋ 新问题」开始你的第一组对照实验。
          </div>
        </div>
      ) : (
        <div className="grid master-detail">
          <div className="card" style={{ alignSelf: "start" }}>
            <h3>全部问题 ({questions.length})</h3>
            {questions.map((q) => (
              <button
                key={q.id}
                className={`q-item ${q.id === activeId ? "on" : ""}`}
                onClick={() => onSelectQuestion(q.id)}
              >
                <span className="t">{q.title}</span>
                <span className="meta">
                  <span>{q.id}</span>
                  {drafts[q.id] && !drafts[q.id].savedAt && <span>草稿</span>}
                  <span>{q.run_count || 0} 次运行</span>
                  <span style={{ marginLeft: "auto" }}>
                    <ConclusionBadge conclusion={q.conclusion} />
                  </span>
                </span>
              </button>
            ))}
          </div>

          {error && <div role="alert" className="note bad">{error} <button className="btn sm" onClick={retry}>重试</button></div>}
          {detail && (
            <div>
              <div className="card">
                <h3>
                  <span>
                    {detail.question.id} · {detail.question.title}
                  </span>
                  <span className="r" style={{ flexWrap: "wrap" }}>
                    <button
                      className="btn sm"
                      onClick={() => onExportQuestion(detail.question)}
                      title="预览分享报告或下载本地备份 (.zip)"
                    >
                      ↓ 导出报告 / 实验包
                    </button>
                    {detail.runs.length > 0 && (
                      <button
                        className="btn sm"
                        onClick={() => {
                          const latestRun = [...detail.runs].sort(
                            (a, b) => (b.spec.seq ?? 0) - (a.spec.seq ?? 0)
                          )[0];
                          onStartSweepForQuestion(latestRun, detail.question.id);
                        }}
                        title="以该问题下最新一次运行为基准发起批量单变量扫参"
                      >
                        ⇄ 批量扫参
                      </button>
                    )}
                    <button
                      className="btn sm"
                      onClick={() => onNewRunForQuestion(detail.question.id)}
                    >
                      ＋ 推理运行
                    </button>
                    <button
                      className="btn sm"
                      onClick={() => onNewRunForQuestion(detail.question.id, "pytorch-probe")}
                    >
                      ＋ 内部探针
                    </button>
                    <button
                      className="btn sm"
                      onClick={() => onNewRunForQuestion(detail.question.id, "pytorch-train")}
                    >
                      ＋ PyTorch 训练
                    </button>
                  </span>
                </h3>

                <div
                  className="kv"
                  style={{
                    gridTemplateColumns: "100px 1fr",
                    marginBottom: 12,
                  }}
                >
                  <span className="k">我的猜想</span>
                  <span>{detail.question.hypothesis || "（未填写）"}</span>
                  <span className="k">要改变的条件</span>
                  <span style={{ color: "var(--warn)", fontWeight: 600 }}>
                    {detail.question.variable || "（未指定）"}
                  </span>
                </div>

                <h3>
                  <span>这个问题下的运行 ({detail.runs.length})</span>
                  {group && (
                    <span className="r">
                      {groups.length > 1 && <select aria-label="对照组" value={group[0].spec.id}
                        onChange={(e) => setGroupId(e.target.value)}>
                        {groups.map(([r]) => <option key={r.spec.id} value={r.spec.id}>
                          {r.spec.environment.runtime || r.spec.source} · {r.spec.kind} · {r.spec.environment.base_url || r.spec.id}
                        </option>)}
                      </select>}
                      <button
                        className="btn sm primary"
                        onClick={() =>
                          onOpenCompare(
                            group[0].spec.source,
                            group.map((r) => r.spec.id)
                          )
                        }
                      >
                        打开完整对照视图 →
                      </button>
                    </span>
                  )}
                </h3>

                {detail.runs.length === 0 ? (
                  <div className="note info" style={{ marginBottom: 12 }}>
                    还没有运行记录。先跑一次基准实验，再点「改一个条件重跑」跑对照组。
                  </div>
                ) : (
                  <table>
                    <thead>
                      <tr>
                        <th>运行</th>
                        <th>来源</th>
                        <th>标签</th>
                        <th>状态</th>
                        <th className="num">关键结果</th>
                        <th className="num">操作</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.runs.map((r, idx) => (
                        <tr key={r.spec.id}>
                          <td
                            style={{ cursor: "pointer" }}
                            onClick={() => onOpenRun(r.spec.id)}
                          >
                            <span
                              style={{
                                color: RUN_COLORS[idx % RUN_COLORS.length],
                                marginRight: 6,
                              }}
                            >
                              ■
                            </span>
                            {r.spec.id}
                          </td>
                          <td>
                            <SourceBadge source={r.spec.source} kind={r.spec.kind} />
                          </td>
                          <td>{r.meta.label || r.spec.model?.name}</td>
                          <td>
                            <StatusBadge status={r.status.status} />
                          </td>
                          <td className="num">
                            {r.spec.source !== "pytorch"
                              ? `整轮中位数 ${fmtSec(r.summary?.aggregate?.wall_s?.median)} · n=${r.summary?.aggregate?.wall_s?.n ?? "—"}`
                              : r.spec.kind === "inference" ? `探针前向 ${fmtSec(r.summary?.probe_forward_s)}`
                              : `最低验证 Loss ${fmtNum(r.summary?.min_val_loss)} · ${gradientPeakLabel(r.summary)} ${fmtNum(r.summary?.max_grad_norm)}`}
                          </td>
                          <td className="num">
                            <button
                              className="btn sm"
                              onClick={() => onCloneRun(r)}
                              title="复制全部配置，只修改一个变量再跑一次"
                            >
                              改一个条件重跑
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}

                {cmp && (
                  <div style={{ marginTop: 14 }}>
                    <div
                      className={`note ${
                        cmp.comparison.control_status === "single_variable"
                          ? "ok"
                          : "warn"
                      }`}
                      style={{ marginBottom: 10 }}
                    >
                      {cmp.comparison.control_message}
                    </div>
                    {cmp.comparison.can_overlay && <QuestionQuickChart cmp={cmp} />}
                  </div>
                )}

                {comparison.error && <div className="note warn" role="alert">{comparison.error} <button className="btn sm" onClick={comparison.retry}>重试</button></div>}
                <h3 style={{ marginTop: 16 }}>实验结论与笔记</h3>
                <div className="grid question-editor">
                  <select
                    aria-label="实验结论" disabled={saving}
                    value={conclusion}
                    onChange={(e) => edit({ conclusion: e.target.value })}
                  >
                    <option value="pending">● 待验证</option>
                    <option value="supported">✓ 数据支持猜想</option>
                    <option value="unsupported">✕ 数据不支持猜想</option>
                    <option value="inconclusive">？ 尚难判断 / 需补充实验</option>
                  </select>
                  <textarea
                    aria-label="实验笔记" disabled={saving}
                    rows={2}
                    value={note}
                    onChange={(e) => edit({ note: e.target.value })}
                    placeholder="记录观察到的现象、具体的数值证据与下一步想法…"
                  />
                  <button
                    className="btn primary"
                    disabled={saving}
                    onClick={saveConclusion}
                  >
                    {saving ? "保存中…" : "保存结论"}
                  </button>
                </div>
                {draft?.error && <div role="alert" className="note bad">保存失败，草稿已保留。{draft.error}</div>}
                {draft && !saving && !draft.error && <div role="status" className="mini" style={{ marginTop: 4 }}>
                  {draft.savedAt ? "已保存结论" : "草稿仅保存在当前窗口。关闭或重新载入前请保存。"}
                </div>}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function QuestionQuickChart({ cmp }: { cmp: CompareResult }) {
  if (cmp.comparison.source === "pytorch" && cmp.comparison.kind === "inference") return null;
  if (cmp.comparison.source === "pytorch") {
    const option = {
      grid: { left: 46, right: 16, top: 26, bottom: 28 },
      tooltip: { trigger: "axis" as const },
      legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
      xAxis: {
        type: "value" as const,
        name: "训练步",
        splitLine: { lineStyle: { color: "#1f2733" } },
      },
      yAxis: {
        type: "value" as const,
        name: "Loss",
        scale: true,
        splitLine: { lineStyle: { color: "#1f2733" } },
      },
      series: cmp.runs.map((r, idx) => ({
        name: `${r.spec.id} (${r.meta.label || `lr=${r.spec.config?.lr}`})`,
        type: "line" as const,
        showSymbol: false,
        data: (cmp.series[r.spec.id]?.steps || []).map((s: any) => [s.step, s.loss]),
        lineStyle: { width: 1.8, color: RUN_COLORS[idx % RUN_COLORS.length] },
        itemStyle: { color: RUN_COLORS[idx % RUN_COLORS.length] },
      })),
    };
    return <EChart option={option} height={220} />;
  }

  const labels = cmp.runs.map(
    (r) => `${r.spec.id} · ${r.meta.label || r.spec.model?.name}`
  );
  const compareMedians = cmp.comparison.source !== "ollama" ||
    cmp.runs.some((r) => (r.spec.config.repetitions ?? 1) > 1);
  const option = {
    grid: { left: 160, right: 24, top: 28, bottom: 26 },
    tooltip: { trigger: "axis" as const, axisPointer: { type: "shadow" as const } },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "value" as const,
      name: "秒 (s)",
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    yAxis: { type: "category" as const, data: labels },
    series: compareMedians ? [
      { name: "整轮耗时中位数", type: "bar" as const,
        data: cmp.runs.map((r) => r.summary.aggregate?.wall_s?.median ?? null),
        itemStyle: { color: "#36c5a0" } },
    ] : [
      {
        name: "模型加载",
        type: "bar" as const,
        stack: "total",
        data: cmp.runs.map((r) => r.summary?.server?.load_s ?? null),
        itemStyle: { color: "#6b7a90" },
      },
      {
        name: "处理输入",
        type: "bar" as const,
        stack: "total",
        data: cmp.runs.map((r) => r.summary?.server?.prompt_eval_s ?? null),
        itemStyle: { color: "#4c9aff" },
      },
      {
        name: "生成输出",
        type: "bar" as const,
        stack: "total",
        data: cmp.runs.map((r) => r.summary?.server?.eval_s ?? null),
        itemStyle: { color: "#9b7bff" },
      },
    ],
  };
  return <EChart option={option} height={160} />;
}
