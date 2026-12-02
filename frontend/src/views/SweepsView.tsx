import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { EChart } from "../components/EChart";
import { fmtNum, SourceBadge, StatusBadge } from "../components/Formatters";
import type { ExperimentMode, RunSource, SweepItem, SweepRecord } from "../types";

function fmtSweepVal(v: unknown, maxLen = 36): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") {
    if (Number.isInteger(v)) return String(v);
    if (Math.abs(v) > 0 && (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e5)) {
      return v.toExponential(2);
    }
    return String(v);
  }
  if (typeof v === "object") return JSON.stringify(v);
  const s = String(v);
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
}

function fmtMetricVal(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (Math.abs(v) > 0 && Math.abs(v) < 0.001) return v.toExponential(2);
  return fmtNum(v, 4);
}

function normalizeStatusForBadge(status: string): string {
  return status === "pending" ? "queued" : status;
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
  const fallbackSweep = sweeps.find((s) => s.id === activeId) || null;
  const [detail, setDetail] = useState<SweepRecord | null>(fallbackSweep);
  const [cancelling, setCancelling] = useState<boolean>(false);
  const [err, setErr] = useState<string>("");
  const prevStatusRef = useRef<string | null>(null);

  useEffect(() => {
    if (!activeId) {
      setDetail(null);
      return;
    }
    let alive = true;
    setErr("");
    api
      .getSweep(activeId)
      .then((res) => {
        if (alive) setDetail(res);
      })
      .catch((e: any) => {
        if (alive) setErr(e.message || String(e));
      });
    return () => {
      alive = false;
    };
  }, [activeId]);

  const current = detail && detail.id === activeId ? detail : fallbackSweep;

  const hasActiveSweep =
    current?.status === "running" ||
    sweeps.some((s) => s.status === "running");

  // 活跃扫参期间每 1.2s 实时轮询扫参进展并同步全局运行列表
  useEffect(() => {
    if (!hasActiveSweep) return;
    let alive = true;
    const iv = setInterval(() => {
      if (activeId) {
        api
          .getSweep(activeId)
          .then((res) => {
            if (!alive) return;
            setDetail(res);
            if (prevStatusRef.current === "running" && res.status !== "running") {
              onRefreshGlobal();
            }
            prevStatusRef.current = res.status;
          })
          .catch(() => {
            // 忽略瞬时网络波动
          });
      }
      onRefreshGlobal();
    }, 1200);
    return () => {
      alive = false;
      clearInterval(iv);
    };
  }, [hasActiveSweep, activeId, onRefreshGlobal]);

  useEffect(() => {
    prevStatusRef.current = current?.status || null;
  }, [current?.id, current?.status]);

  const chartItems: SweepItem[] = useMemo(() => {
    if (!current) return [];
    const items = [...current.items];
    const allFiniteNumbers =
      items.length > 0 &&
      items.every((it) => typeof it.value === "number" && Number.isFinite(it.value));
    if (allFiniteNumbers) {
      items.sort((a, b) => Number(a.value) - Number(b.value));
    } else {
      items.sort((a, b) => a.index - b.index);
    }
    return items;
  }, [current]);

  async function handleCancelSweep() {
    if (!current || cancelling) return;
    setCancelling(true);
    setErr("");
    try {
      const updated = await api.cancelSweep(current.id);
      setDetail(updated);
      onRefreshGlobal();
    } catch (e: any) {
      setErr(e.message || String(e));
    } finally {
      setCancelling(false);
    }
  }

  function handleOverlayAll() {
    if (!current) return;
    const runIds = current.items
      .map((it) => it.run_id)
      .filter((id): id is string => Boolean(id));
    if (runIds.length < 2) return;
    onRefreshGlobal();
    if (current.source === "pytorch") {
      onOpenCompare(
        current.kind === "inference" ? "pytorch-probe" : "pytorch-train",
        runIds
      );
    } else {
      onOpenCompare(current.source as RunSource, runIds);
    }
  }

  const createdRunIds = current
    ? current.items.map((it) => it.run_id).filter((id): id is string => Boolean(id))
    : [];
  const failedItems = current
    ? current.items.filter((it) => it.status === "failed")
    : [];

  const hasSecondary = Boolean(current?.metrics_meta?.secondary_key);
  const xLabels = chartItems.map((it) =>
    it.status === "failed"
      ? `⚠ ${fmtSweepVal(it.value, 18)}`
      : fmtSweepVal(it.value, 18)
  );

  const sensitivityOption = current
    ? {
        grid: { left: 62, right: hasSecondary ? 66 : 24, top: 34, bottom: 34 },
        tooltip: {
          trigger: "axis" as const,
          formatter: (params: any) => {
            const arr = Array.isArray(params) ? params : [params];
            const idx = arr[0]?.dataIndex ?? 0;
            const item = chartItems[idx];
            if (!item) return "";
            const lines = [
              `<b>${current.variable_label} = ${fmtSweepVal(item.value, 64)}</b>`,
              `状态: ${item.status}${item.run_id ? ` (${item.run_id})` : ""}`,
              `${current.metrics_meta.primary_label}: <b>${fmtMetricVal(
                item.primary_metric
              )}</b>`,
            ];
            if (hasSecondary) {
              lines.push(
                `${current.metrics_meta.secondary_label}: <b>${fmtMetricVal(
                  item.secondary_metric
                )}</b>`
              );
            }
            if (item.error) {
              lines.push(`<span style="color:#ff5d6c">异常: ${item.error}</span>`);
            }
            return lines.join("<br/>");
          },
        },
        legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
        xAxis: {
          type: "category" as const,
          name: current.variable_label,
          nameLocation: "middle" as const,
          nameGap: 22,
          data: xLabels,
          axisLabel: { color: "#8a95a5", fontSize: 11 },
        },
        yAxis: hasSecondary
          ? [
              {
                type: "value" as const,
                name: current.metrics_meta.primary_label,
                scale: true,
                splitLine: { lineStyle: { color: "#1f2733" } },
              },
              {
                type: "value" as const,
                name: current.metrics_meta.secondary_label,
                scale: true,
                splitLine: { show: false },
              },
            ]
          : [
              {
                type: "value" as const,
                name: current.metrics_meta.primary_label,
                scale: true,
                splitLine: { lineStyle: { color: "#1f2733" } },
              },
            ],
        series: [
          {
            name: current.metrics_meta.primary_label,
            type: "line" as const,
            yAxisIndex: 0,
            showSymbol: true,
            symbol: "circle",
            symbolSize: 8,
            connectNulls: false,
            data: chartItems.map((it) => it.primary_metric ?? null),
            lineStyle: { width: 2.2, color: "#36c5a0" },
            itemStyle: { color: "#36c5a0" },
          },
          ...(hasSecondary
            ? [
                {
                  name: current.metrics_meta.secondary_label,
                  type: "line" as const,
                  yAxisIndex: 1,
                  showSymbol: true,
                  symbol: "diamond",
                  symbolSize: 8,
                  connectNulls: false,
                  data: chartItems.map((it) => it.secondary_metric ?? null),
                  lineStyle: {
                    width: 1.9,
                    type: "dashed" as const,
                    color: "#ff9f43",
                  },
                  itemStyle: { color: "#ff9f43" },
                },
              ]
            : []),
        ],
      }
    : null;

  return (
    <div>
      <h1>
        <span>⇄ 批量单变量扫参</span>
        <button
          className="btn sm primary"
          onClick={() => onOpenNewSweep()}
        >
          ＋ 新建单变量扫参
        </button>
      </h1>
      <div className="sub">
        严格固定基准实验的其余全部条件，仅让单个目标参数依次取多组候选值串行运行，自动绘制敏感度曲线并标定失稳边界
      </div>

      {err && (
        <div className="note bad" style={{ marginBottom: 12 }}>
          {err}
        </div>
      )}

      {sweeps.length === 0 ? (
        <div className="card">
          <div className="note info" style={{ marginBottom: 12 }}>
            还没有任何单变量扫参记录。点击右上角「＋ 新建单变量扫参」，任选一次推理、探针或训练运行作为基准，即可一键扫过一组候选参数。
          </div>
          <button className="btn primary" onClick={() => onOpenNewSweep()}>
            ＋ 新建第一组单变量扫参
          </button>
        </div>
      ) : (
        <div className="grid" style={{ gridTemplateColumns: "320px 1fr" }}>
          {/* 左侧：全部扫参组列表 */}
          <div className="card" style={{ alignSelf: "start" }}>
            <h3>全部扫参 ({sweeps.length})</h3>
            {sweeps.map((s) => {
              const doneCount = s.items.filter((it) => it.status === "done").length;
              const failCount = s.items.filter((it) => it.status === "failed").length;
              const total = s.items.length || 1;
              const pct = Math.min(
                100,
                Math.round(((doneCount + failCount) / total) * 100)
              );
              return (
                <div
                  key={s.id}
                  className={`q-item ${s.id === activeId ? "on" : ""}`}
                  onClick={() => onSelectSweep(s.id)}
                >
                  <div className="t">{s.title}</div>
                  <div className="meta" style={{ marginBottom: 6 }}>
                    <SourceBadge source={s.source} kind={s.kind} />
                    <span>
                      进度 {doneCount}/{s.items.length}
                      {failCount > 0 ? ` (${failCount} 失败)` : ""}
                    </span>
                    <span style={{ marginLeft: "auto" }}>
                      <StatusBadge status={normalizeStatusForBadge(s.status)} />
                    </span>
                  </div>
                  <div className="progress-bar-track">
                    <div
                      className="progress-bar-fill"
                      style={{
                        width: `${pct}%`,
                        background:
                          failCount > 0 && s.status === "failed"
                            ? "var(--bad)"
                            : s.status === "running"
                            ? "var(--ollama)"
                            : "var(--ok)",
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* 右侧：当前选中扫参详情 */}
          {current && (
            <div>
              <div className="card">
                <h3>
                  <SourceBadge source={current.source} kind={current.kind} />
                  <span>
                    {current.id} · {current.title}
                  </span>
                  <StatusBadge status={normalizeStatusForBadge(current.status)} />

                  <span className="r" style={{ flexWrap: "wrap" }}>
                    <button
                      className="btn sm"
                      onClick={() => onOpenRun(current.baseline_run_id)}
                      title="查看作为扫参模板的原始基准运行"
                    >
                      基准: {current.baseline_run_id}
                    </button>
                    {current.question_id && (
                      <button
                        className="btn sm"
                        onClick={() => onOpenQuestion(current.question_id!)}
                      >
                        打开所属问题
                      </button>
                    )}
                    <button
                      className="btn sm primary"
                      disabled={createdRunIds.length < 2}
                      onClick={handleOverlayAll}
                      title={
                        createdRunIds.length < 2
                          ? "至少生成 2 次运行后可进入对照视图叠放曲线"
                          : "进入对照视图叠放本次扫参产出的全部运行曲线"
                      }
                    >
                      在对照视图中叠放全部曲线 →
                    </button>
                    {current.status === "running" && (
                      <button
                        className="btn sm danger"
                        disabled={cancelling}
                        onClick={handleCancelSweep}
                      >
                        {cancelling ? "终止中…" : "终止扫参"}
                      </button>
                    )}
                  </span>
                </h3>

                <div
                  className="mini"
                  style={{
                    display: "flex",
                    gap: 16,
                    flexWrap: "wrap",
                    marginBottom: 12,
                  }}
                >
                  <span>
                    控制变量：
                    <strong style={{ color: "var(--warn)" }}>
                      {current.variable_label} ({current.variable_key})
                    </strong>
                  </span>
                  <span>
                    候选组数：<strong>{current.items.length}</strong> 组（已完成{" "}
                    {current.items.filter((i) => i.status === "done").length} 组）
                  </span>
                  <span>创建时间：{current.created_at}</span>
                </div>

                {current.comparison?.control_message && (
                  <div
                    className={`note ${
                      current.comparison.control_status === "single_variable"
                        ? "ok"
                        : current.comparison.control_status === "identical"
                        ? "info"
                        : "warn"
                    }`}
                    style={{ marginBottom: 12 }}
                  >
                    <b>单变量核验：</b>
                    {current.comparison.control_message}
                  </div>
                )}

                {failedItems.length > 0 && (
                  <div className="note bad" style={{ marginBottom: 12 }}>
                    <b>⚠ 稳定边界提示：</b>当{" "}
                    <code>{current.variable_label}</code> 取值为{" "}
                    <strong>
                      {failedItems.map((f) => fmtSweepVal(f.value, 28)).join("、")}
                    </strong>{" "}
                    时运行失败或数值发散（已在下方汇总图横轴与表格中标红）。
                  </div>
                )}

                {sensitivityOption && (
                  <div
                    className="card"
                    style={{ background: "var(--panel2)", marginBottom: 14 }}
                  >
                    <h3>
                      <span>
                        参数值 → 核心指标敏感度汇总（{current.variable_label}）
                      </span>
                      <span className="r mini">
                        左轴：{current.metrics_meta.primary_label}
                        {hasSecondary
                          ? ` · 右轴（虚线）：${current.metrics_meta.secondary_label}`
                          : ""}
                      </span>
                    </h3>
                    <EChart option={sensitivityOption} height={265} />
                  </div>
                )}

                <h3>候选运行明细 ({current.items.length})</h3>
                <div style={{ overflowX: "auto" }}>
                  <table>
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>{current.variable_label}</th>
                        <th>运行编号</th>
                        <th>状态</th>
                        <th className="num">
                          {current.metrics_meta.primary_label || "主指标"}
                        </th>
                        {hasSecondary && (
                          <th className="num">
                            {current.metrics_meta.secondary_label}
                          </th>
                        )}
                        <th>异常 / 备注</th>
                      </tr>
                    </thead>
                    <tbody>
                      {current.items.map((item) => {
                        const isFailed = item.status === "failed";
                        return (
                          <tr
                            key={item.index}
                            className={`${isFailed ? "sweep-row-failed" : ""} ${
                              item.run_id ? "clickable" : ""
                            }`}
                            onClick={() => {
                              if (item.run_id) onOpenRun(item.run_id);
                            }}
                          >
                            <td>{item.index + 1}</td>
                            <td>
                              <code style={{ fontWeight: 600 }}>
                                {fmtSweepVal(item.value, 52)}
                              </code>
                            </td>
                            <td>
                              {item.run_id ? (
                                <a
                                  href={`#${item.run_id}`}
                                  style={{ color: "var(--ollama)", fontWeight: 600 }}
                                  onClick={(e) => {
                                    e.preventDefault();
                                    e.stopPropagation();
                                    onOpenRun(item.run_id!);
                                  }}
                                >
                                  {item.run_id}
                                </a>
                              ) : (
                                <span className="na">等待创建</span>
                              )}
                            </td>
                            <td>
                              <StatusBadge
                                status={normalizeStatusForBadge(item.status)}
                              />
                            </td>
                            <td className="num">
                              {fmtMetricVal(item.primary_metric)}
                            </td>
                            {hasSecondary && (
                              <td className="num">
                                {fmtMetricVal(item.secondary_metric)}
                              </td>
                            )}
                            <td>
                              {item.error ? (
                                <span style={{ color: "var(--bad)" }}>
                                  ⚠ {item.error}
                                </span>
                              ) : item.status === "pending" ? (
                                <span className="mini">队列等待串行执行</span>
                              ) : item.status === "running" ? (
                                <span className="mini" style={{ color: "var(--ok)" }}>
                                  正在采集实时事件…
                                </span>
                              ) : (
                                <span className="mini">—</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
