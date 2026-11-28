import { useEffect, useState } from "react";
import { api } from "../api";
import { EChart, RUN_COLORS } from "../components/EChart";
import {
  ConclusionBadge,
  fmtNum,
  fmtSec,
  SourceBadge,
  StatusBadge,
} from "../components/Formatters";
import type { CompareResult, Question, RunRecord } from "../types";

export function QuestionsView({
  questions,
  selectedId,
  onSelectQuestion,
  onNewQuestion,
  onNewRunForQuestion,
  onCloneRun,
  onOpenRun,
  onOpenCompare,
  onRefreshGlobal,
}: {
  questions: Question[];
  selectedId: string | null;
  onSelectQuestion: (qid: string) => void;
  onNewQuestion: () => void;
  onNewRunForQuestion: (qid: string, source?: "ollama" | "pytorch") => void;
  onCloneRun: (run: RunRecord) => void;
  onOpenRun: (rid: string) => void;
  onOpenCompare: (source: "ollama" | "pytorch", runIds: string[]) => void;
  onRefreshGlobal: () => void;
}) {
  const activeId = selectedId || questions[0]?.id || null;
  const [detail, setDetail] = useState<{ question: Question; runs: RunRecord[] } | null>(null);
  const [cmp, setCmp] = useState<CompareResult | null>(null);
  const [conclusion, setConclusion] = useState("pending");
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [savedHint, setSavedHint] = useState("");

  useEffect(() => {
    if (!activeId) {
      setDetail(null);
      setCmp(null);
      return;
    }
    let alive = true;
    const load = async () => {
      const d = await api.getQuestion(activeId);
      if (!alive) return;
      setDetail(d);
      setConclusion(d.question.conclusion || "pending");
      setNote(d.question.note || "");
      const sameSourceRuns = d.runs.filter(
        (r) => r.spec.source === d.runs[0]?.spec.source
      );
      if (sameSourceRuns.length >= 2) {
        const c = await api.compareRuns(sameSourceRuns.map((r) => r.spec.id));
        if (alive) setCmp(c);
      } else {
        setCmp(null);
      }
    };
    load();
    return () => {
      alive = false;
    };
  }, [activeId, questions]);

  async function saveConclusion() {
    if (!detail) return;
    setSaving(true);
    setSavedHint("");
    try {
      await api.patchQuestion(detail.question.id, { conclusion, note });
      setSavedHint("已保存结论");
      onRefreshGlobal();
    } finally {
      setSaving(false);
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
        <div className="grid" style={{ gridTemplateColumns: "310px 1fr" }}>
          <div className="card" style={{ alignSelf: "start" }}>
            <h3>全部问题 ({questions.length})</h3>
            {questions.map((q) => (
              <div
                key={q.id}
                className={`q-item ${q.id === activeId ? "on" : ""}`}
                onClick={() => onSelectQuestion(q.id)}
              >
                <div className="t">{q.title}</div>
                <div className="meta">
                  <span>{q.id}</span>
                  <span>{q.run_count || 0} 次运行</span>
                  <span style={{ marginLeft: "auto" }}>
                    <ConclusionBadge conclusion={q.conclusion} />
                  </span>
                </div>
              </div>
            ))}
          </div>

          {detail && (
            <div>
              <div className="card">
                <h3>
                  <span>
                    {detail.question.id} · {detail.question.title}
                  </span>
                  <span className="r">
                    <button
                      className="btn sm"
                      onClick={() => onNewRunForQuestion(detail.question.id, "ollama")}
                    >
                      ＋ Ollama 运行
                    </button>
                    <button
                      className="btn sm"
                      onClick={() => onNewRunForQuestion(detail.question.id, "pytorch")}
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
                  {detail.runs.length >= 2 && (
                    <span className="r">
                      <button
                        className="btn sm primary"
                        onClick={() =>
                          onOpenCompare(
                            detail.runs[0].spec.source,
                            detail.runs
                              .filter((r) => r.spec.source === detail.runs[0].spec.source)
                              .map((r) => r.spec.id)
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
                            <SourceBadge source={r.spec.source} />
                          </td>
                          <td>{r.meta.label || r.spec.model?.name}</td>
                          <td>
                            <StatusBadge status={r.status.status} />
                          </td>
                          <td className="num">
                            {r.spec.source === "ollama"
                              ? `输入 ${fmtSec(r.summary?.server?.prompt_eval_s)} / 输出 ${fmtSec(
                                  r.summary?.server?.eval_s
                                )}`
                              : `最低 loss ${fmtNum(r.summary?.min_loss)} · 梯度峰值 ${fmtNum(
                                  r.summary?.max_grad_norm,
                                  1
                                )}`}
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

                {cmp && cmp.comparison.same_source && (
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
                    <QuestionQuickChart cmp={cmp} />
                  </div>
                )}

                <h3 style={{ marginTop: 16 }}>实验结论与笔记</h3>
                <div className="grid" style={{ gridTemplateColumns: "200px 1fr auto", alignItems: "start" }}>
                  <select
                    value={conclusion}
                    onChange={(e) => setConclusion(e.target.value)}
                  >
                    <option value="pending">● 待验证</option>
                    <option value="supported">✓ 数据支持猜想</option>
                    <option value="unsupported">✕ 数据不支持猜想</option>
                    <option value="inconclusive">？ 尚难判断 / 需补充实验</option>
                  </select>
                  <textarea
                    rows={2}
                    value={note}
                    onChange={(e) => setNote(e.target.value)}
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
                {savedHint && (
                  <div className="mini" style={{ color: "var(--ok)", marginTop: 4 }}>
                    {savedHint}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function QuestionQuickChart({ cmp }: { cmp: CompareResult }) {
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
    series: [
      {
        name: "模型加载",
        type: "bar" as const,
        stack: "total",
        data: cmp.runs.map((r) => +(r.summary?.server?.load_s || 0).toFixed(3)),
        itemStyle: { color: "#6b7a90" },
      },
      {
        name: "处理输入",
        type: "bar" as const,
        stack: "total",
        data: cmp.runs.map((r) => +(r.summary?.server?.prompt_eval_s || 0).toFixed(3)),
        itemStyle: { color: "#4c9aff" },
      },
      {
        name: "生成输出",
        type: "bar" as const,
        stack: "total",
        data: cmp.runs.map((r) => +(r.summary?.server?.eval_s || 0).toFixed(3)),
        itemStyle: { color: "#9b7bff" },
      },
    ],
  };
  return <EChart option={option} height={160} />;
}
