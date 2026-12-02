import { useEffect, useState } from "react";
import { api } from "../api";
import { EChart, RUN_COLORS } from "../components/EChart";
import { fmtNum, fmtSec, snapshotMeasurements, SourceBadge, StatusBadge } from "../components/Formatters";
import type {
  CompareResult,
  ExperimentMode,
  InferenceBackend,
  InferenceSummary,
  ProbeLayerActivation,
  RunRecord,
} from "../types";

export function CompareView({
  mode,
  onChangeBackend,
  allRuns,
  initialRunIds,
  onOpenRun,
  onCloneRun,
  onStartSweep,
}: {
  mode: InferenceBackend | "pytorch" | ExperimentMode;
  onChangeBackend?: (backend: InferenceBackend) => void;
  allRuns: RunRecord[];
  initialRunIds: string[];
  onOpenRun: (rid: string) => void;
  onCloneRun: (run: RunRecord) => void;
  onStartSweep?: (run: RunRecord) => void;
}) {
  const effectiveMode = mode === "pytorch" ? "pytorch-train" : mode;
  const external = effectiveMode === "ollama" || effectiveMode === "openai_compatible";

  const candidates = allRuns.filter((r) => {
    if (external) return r.spec.source === effectiveMode;
    if (effectiveMode === "pytorch-probe") {
      return r.spec.source === "pytorch" && r.spec.kind === "inference";
    }
    return r.spec.source === "pytorch" && r.spec.kind !== "inference";
  });

  const [selectedIds, setSelectedIds] = useState<string[]>(() => {
    const validInit = initialRunIds.filter((id) =>
      candidates.some((c) => c.spec.id === id)
    );
    if (validInit.length >= 2) return validInit;
    return candidates.slice(0, Math.min(3, candidates.length)).map((r) => r.spec.id);
  });
  const [cmp, setCmp] = useState<CompareResult | null>(null);
  const [heatRunId, setHeatRunId] = useState<string>("");
  const [err, setErr] = useState<string>("");
  const measurementState = candidates.filter((r) => selectedIds.includes(r.spec.id)).map((r) =>
    [r.spec.id, r.status.status, r.summary.aggregate?.wall_s?.n, r.summary.last_step].join("/")
  ).join(",");

  useEffect(() => {
    const validInit = initialRunIds.filter((id) =>
      candidates.some((c) => c.spec.id === id)
    );
    if (validInit.length >= 2) {
      setSelectedIds(validInit);
      return;
    }
    setSelectedIds((prev) => {
      const stillValid = prev.filter((id) =>
        candidates.some((c) => c.spec.id === id)
      );
      if (stillValid.length >= 2) return stillValid;
      return candidates
        .slice(0, Math.min(3, candidates.length))
        .map((r) => r.spec.id);
    });
  }, [effectiveMode, initialRunIds.join(","), candidates.length]);

  useEffect(() => {
    const validSelected = selectedIds.filter((id) =>
      candidates.some((c) => c.spec.id === id)
    );
    if (validSelected.length < 2) {
      setCmp(null);
      setErr("");
      return;
    }
    let alive = true;
    setErr("");
    setCmp((previous) => previous?.runs.map((r) => r.spec.id).join(",") === validSelected.join(",") ? previous : null);
    api
      .compareRuns(validSelected)
      .then((res) => {
        if (!alive) return;
        setCmp(res);
        if (!heatRunId || !validSelected.includes(heatRunId)) {
          setHeatRunId(validSelected[0]);
        }
      })
      .catch((e) => {
        if (alive) setErr(e.message || String(e));
      });
    return () => {
      alive = false;
    };
  }, [effectiveMode, selectedIds.join(","), measurementState]);

  function toggleRun(id: string) {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  const titleText =
    external
      ? "推理耗时对照"
      : effectiveMode === "pytorch-probe"
      ? "内部层激活对照（PyTorch 探针链路）"
      : "训练曲线对照（PyTorch 训练链路）";

  const subText =
    external
      ? "选择同一服务的实验，对照采样设置、首分块延迟和各轮耗时。"
      : effectiveMode === "pytorch-probe"
      ? "核对两次 PyTorch 内部探针的单变量条件（如提示词变化、精度、训练前后快照），将逐层 L2 范数、异常尖峰与稀疏度叠放对照"
      : "核对训练实验的单变量条件，将损失、梯度范数和参数移动曲线叠放在同一坐标系中比较";

  const badgeSource = external ? effectiveMode : "pytorch";
  const badgeKind =
    effectiveMode === "pytorch-probe"
      ? "inference"
      : effectiveMode === "pytorch-train"
      ? "training"
      : undefined;

  return (
    <div>
      <h1>
        <SourceBadge source={badgeSource} kind={badgeKind} />
        <span>{titleText}</span>
      </h1>
      <div className="sub">{subText}</div>

      <div className="card" style={{ marginBottom: 14 }}>
        <h3>
          <span>选择参与对照的运行（至少选 2 次，当前已选 {selectedIds.length} 次）</span>
          <span className="r">
            {onStartSweep && candidates.length > 0 && (
              <button
                className="btn sm"
                onClick={() => {
                  const base =
                    candidates.find((c) => c.spec.id === selectedIds[0]) ||
                    candidates[0];
                  if (base) onStartSweep(base);
                }}
                title="基于当前首项运行发起单变量多组扫参"
              >
                ⇄ 批量扫参
              </button>
            )}
            {external && onChangeBackend && (
              <label className="mini" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                推理后端
                <select
                  value={effectiveMode}
                  onChange={(e) => onChangeBackend(e.target.value as InferenceBackend)}
                >
                  <option value="ollama">Ollama</option>
                  <option value="openai_compatible">OpenAI 兼容</option>
                </select>
              </label>
            )}
          </span>
        </h3>
        {candidates.length < 2 ? (
          <div className="note info">
            当前模式下共有 {candidates.length} 次运行，至少完成 2 次运行后即可在此进行单变量并排对照。
          </div>
        ) : (
          <div className="chip-list">
            {candidates.map((r) => {
              const on = selectedIds.includes(r.spec.id);
              const colorIdx = selectedIds.indexOf(r.spec.id);
              return (
                <span
                  key={r.spec.id}
                  className={`chip ${
                    on ? (external ? "on" : "on-p") : ""
                  }`}
                  onClick={() => toggleRun(r.spec.id)}
                >
                  {on && (
                    <span
                      style={{
                        color: RUN_COLORS[colorIdx % RUN_COLORS.length],
                        fontWeight: 700,
                      }}
                    >
                      ■
                    </span>
                  )}
                  <b>{r.spec.id}</b>
                  <span>
                    {r.meta.label || r.spec.model?.name || r.spec.model?.model_ref}
                  </span>
                  <StatusBadge status={r.status.status} />
                </span>
              );
            })}
          </div>
        )}
      </div>

      {err && <div className="note bad">{err}</div>}

      {cmp && (
        <>
          <div
            className={`note ${
              cmp.comparison.control_status === "single_variable"
                ? "ok"
                : cmp.comparison.control_status === "identical"
                ? "info"
                : "warn"
            }`}
            style={{ marginBottom: 12 }}
          >
            <b>控制变量核验：</b>
            {cmp.comparison.control_message}
            {cmp.comparison.env_warnings.map((w, i) => (
              <div key={i} style={{ marginTop: 4 }}>
                ⚠ {w}
              </div>
            ))}
          </div>

          {!cmp.comparison.can_overlay ? (
            <div className="chip-list">{cmp.runs.map((r) => (
              <button key={r.spec.id} className="btn" onClick={() => onOpenRun(r.spec.id)}>
                {r.spec.id} · {r.spec.environment.base_url || r.spec.source} →
              </button>
            ))}</div>
          ) : external ? (
            <ExternalCompareBody
              cmp={cmp}
              onOpenRun={onOpenRun}
              onCloneRun={onCloneRun}
              onStartSweep={onStartSweep}
            />
          ) : effectiveMode === "pytorch-probe" ? (
            <ProbeCompareBody
              cmp={cmp}
              onOpenRun={onOpenRun}
              onCloneRun={onCloneRun}
              onStartSweep={onStartSweep}
            />
          ) : (
            <TorchCompareBody
              cmp={cmp}
              heatRunId={heatRunId || cmp.runs[0]?.spec.id}
              onChangeHeatRun={setHeatRunId}
              onOpenRun={onOpenRun}
              onCloneRun={onCloneRun}
              onStartSweep={onStartSweep}
            />
          )}
        </>
      )}
    </div>
  );
}

function ConfigDiffTable({
  cmp,
  onOpenRun,
  onCloneRun,
  onStartSweep,
}: {
  cmp: CompareResult;
  onOpenRun: (rid: string) => void;
  onCloneRun: (r: RunRecord) => void;
  onStartSweep?: (r: RunRecord) => void;
}) {
  return (
    <table>
      <thead>
        <tr>
          <th>配置项</th>
          {cmp.runs.map((r, idx) => (
            <th key={r.spec.id}>
              <span
                style={{
                  color: RUN_COLORS[idx % RUN_COLORS.length],
                  marginRight: 4,
                }}
              >
                ■
              </span>
              <a
                href={`#${r.spec.id}`}
                style={{ color: "var(--text)" }}
                onClick={(e) => {
                  e.preventDefault();
                  onOpenRun(r.spec.id);
                }}
              >
                {r.spec.id}
              </a>
              <button
                className="btn sm"
                style={{ marginLeft: 6 }}
                onClick={() => onCloneRun(r)}
                title="基于此配置只改一个条件再跑一次"
              >
                克隆
              </button>
              {onStartSweep && (
                <button
                  className="btn sm"
                  style={{ marginLeft: 4 }}
                  onClick={() => onStartSweep(r)}
                  title="以此运行为基准发起单变量批量扫参"
                >
                  扫参
                </button>
              )}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {cmp.comparison.rows.map((row) => (
          <tr key={row.key} className={row.changed ? "diff" : ""}>
            <td>
              {row.label}
              {row.is_env ? "（环境）" : ""}
            </td>
            {cmp.runs.map((r) => (
              <td key={r.spec.id}>{typeof row.values[r.spec.id] === "object" && row.values[r.spec.id] !== null
                ? JSON.stringify(row.values[r.spec.id]) : String(row.values[r.spec.id] ?? "—")}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ProbeCompareBody({
  cmp,
  onOpenRun,
  onCloneRun,
  onStartSweep,
}: {
  cmp: CompareResult;
  onOpenRun: (rid: string) => void;
  onCloneRun: (r: RunRecord) => void;
  onStartSweep?: (r: RunRecord) => void;
}) {
  const [secondaryMetric, setSecondaryMetric] = useState<
    "sparsity" | "std" | "rms"
  >("sparsity");

  // 汇总最长层标签轴，兼容同层数或不同层数对照
  const longestActs: ProbeLayerActivation[] = cmp.runs.reduce(
    (best: ProbeLayerActivation[], r) => {
      const acts: ProbeLayerActivation[] =
        cmp.series[r.spec.id]?.layer_activations ||
        r.summary?.layer_activations ||
        [];
      return acts.length > best.length ? acts : best;
    },
    []
  );

  const xLabels =
    longestActs.length > 0
      ? longestActs.map((a) => a.name)
      : ["embed", "L0", "L1", "L2", "L3"];

  function buildMetricSeries(
    field: "l2_norm" | "max_abs" | "sparsity" | "std" | "rms"
  ) {
    return cmp.runs.map((r, idx) => {
      const color = RUN_COLORS[idx % RUN_COLORS.length];
      const acts: ProbeLayerActivation[] =
        cmp.series[r.spec.id]?.layer_activations ||
        r.summary?.layer_activations ||
        [];
      return {
        name: `${r.spec.id} (${
          r.meta.label || r.spec.model?.name || r.spec.model?.model_ref
        })`,
        type: "line" as const,
        showSymbol: acts.length <= 16,
        symbolSize: 5,
        data: acts.map((a) => +(a[field] ?? 0).toFixed(4)),
        lineStyle: { width: 1.9, color },
        itemStyle: { color },
      };
    });
  }

  const l2Option = {
    grid: { left: 52, right: 18, top: 32, bottom: 30 },
    tooltip: { trigger: "axis" as const },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "category" as const,
      data: xLabels,
      axisLabel: { color: "#8a95a5", fontSize: 10 },
    },
    yAxis: {
      type: "value" as const,
      name: "L2 范数",
      scale: true,
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    series: buildMetricSeries("l2_norm"),
  };

  const maxAbsOption = {
    grid: { left: 52, right: 18, top: 32, bottom: 30 },
    tooltip: { trigger: "axis" as const },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "category" as const,
      data: xLabels,
      axisLabel: { color: "#8a95a5", fontSize: 10 },
    },
    yAxis: {
      type: "value" as const,
      name: "max_abs",
      scale: true,
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    series: buildMetricSeries("max_abs"),
  };

  const secondaryOption = {
    grid: { left: 52, right: 18, top: 32, bottom: 30 },
    tooltip: { trigger: "axis" as const },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "category" as const,
      data: xLabels,
      axisLabel: { color: "#8a95a5", fontSize: 10 },
    },
    yAxis: {
      type: "value" as const,
      name:
        secondaryMetric === "sparsity"
          ? "稀疏度"
          : secondaryMetric === "std"
          ? "标准差"
          : "RMS",
      scale: secondaryMetric !== "sparsity",
      axisLabel:
        secondaryMetric === "sparsity"
          ? { formatter: (v: number) => `${Math.round(v * 100)}%` }
          : {},
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    series: buildMetricSeries(secondaryMetric),
  };

  return (
    <>
      <div className="grid" style={{ gridTemplateColumns: "1.55fr 1fr" }}>
        <div className="card">
          <h3>逐层隐藏状态 L2 范数叠放对照 (l2_norm)</h3>
          <EChart option={l2Option} height={275} />
        </div>

        <div className="card">
          <h3>单变量配置差异核对</h3>
          <ConfigDiffTable cmp={cmp} onOpenRun={onOpenRun} onCloneRun={onCloneRun} onStartSweep={onStartSweep} />
          <table style={{ marginTop: 10 }}>
            <thead>
              <tr>
                <th>运行</th>
                <th className="num">输入/总 tok</th>
                <th className="num">探针前向</th>
                <th className="num">尖峰 max_abs</th>
              </tr>
            </thead>
            <tbody>
              {cmp.runs.map((r) => {
                const sr = cmp.series[r.spec.id] || {};
                const acts: ProbeLayerActivation[] =
                  sr.layer_activations || r.summary?.layer_activations || [];
                const peak = acts.reduce(
                  (m, a) => Math.max(m, a.max_abs || 0),
                  0
                );
                const pLen =
                  sr.prompt_len ??
                  r.summary?.prompt_tokens ??
                  r.summary?.prompt_len ??
                  "—";
                const tLen =
                  sr.total_len ??
                  r.summary?.total_tokens ??
                  r.summary?.total_len ??
                  "—";
                const fwdS =
                  sr.timing?.probe_forward_s ??
                  r.summary?.probe_forward_s ??
                  r.summary?.timing?.probe_forward_s;
                return (
                  <tr key={r.spec.id}>
                    <td>{r.spec.id}</td>
                    <td className="num">
                      {pLen} / {tLen}
                    </td>
                    <td className="num">{fmtSec(fwdS)}</td>
                    <td className="num">{peak > 0 ? fmtNum(peak, 2) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid g2" style={{ marginTop: 14 }}>
        <div className="card">
          <h3>逐层激活最大绝对值对照 (max_abs · 异常尖峰观测)</h3>
          <EChart option={maxAbsOption} height={240} />
        </div>

        <div className="card">
          <h3>
            <span>逐层激活分布特征对照</span>
            <span className="r">
              <select
                value={secondaryMetric}
                onChange={(e) =>
                  setSecondaryMetric(e.target.value as "sparsity" | "std" | "rms")
                }
              >
                <option value="sparsity">稀疏度 (sparsity)</option>
                <option value="std">标准差 (std)</option>
                <option value="rms">均方根 (rms)</option>
              </select>
            </span>
          </h3>
          <EChart option={secondaryOption} height={240} />
        </div>
      </div>

      <div className="grid g2" style={{ marginTop: 14 }}>
        {cmp.runs.map((r, idx) => {
          const sr = cmp.series[r.spec.id] || {};
          const genText =
            sr.generated_text ?? r.summary?.generated_text ?? "（无生成文本）";
          return (
            <div key={r.spec.id} className="card">
              <h3>
                <span>
                  <span
                    style={{
                      color: RUN_COLORS[idx % RUN_COLORS.length],
                      marginRight: 6,
                    }}
                  >
                    ■
                  </span>
                  {r.spec.id} ·{" "}
                  {r.meta.label || r.spec.model?.name || r.spec.model?.model_ref}
                </span>
                <span className="r">
                  <button
                    className="btn sm"
                    onClick={() => onOpenRun(r.spec.id)}
                  >
                    注意力热力图下钻 →
                  </button>
                </span>
              </h3>
              <div className="gen" style={{ maxHeight: 180, minHeight: 90 }}>
                <div className="prompt">
                  提示词：{r.spec.input?.raw_prompt || r.spec.input?.prompt}
                </div>
                {genText}
              </div>
            </div>
          );
        })}
      </div>

      <div className="note warn" style={{ marginTop: 14 }}>
        <b>认知边界提示：</b>激活曲线差异反映的是不同输入或模型条件下的隐藏状态数值分布变化，不能单独作为模型高层语义因果机制的充分证明。
      </div>
    </>
  );
}

function ExternalCompareBody({
  cmp, onOpenRun, onCloneRun, onStartSweep,
}: {
  cmp: CompareResult;
  onOpenRun: (rid: string) => void;
  onCloneRun: (r: RunRecord) => void;
  onStartSweep?: (r: RunRecord) => void;
}) {
  const native = cmp.comparison.source === "ollama";
  const axisLabels = cmp.runs.map((r) => r.spec.id);
  const measurements: InferenceSummary[] = cmp.runs.map((r) => r.summary);
  const trialMetrics = [
    { name: "首分块延迟", source: "客户端", cells: measurements.map((m) => fmtSec(m.client?.ttft_s)) },
    { name: "整轮耗时", source: "客户端", cells: measurements.map((m) => fmtSec(m.client?.wall_s)) },
    ...(native ? [
      { name: "模型加载", source: "Ollama", cells: measurements.map((m) => fmtSec(m.server?.load_s)) },
      { name: "处理输入", source: "Ollama", cells: measurements.map((m) => fmtSec(m.server?.prompt_eval_s)) },
      { name: "生成输出", source: "Ollama", cells: measurements.map((m) => fmtSec(m.server?.eval_s)) },
      { name: "输入处理速度 (tok/s)", source: "token 数 ÷ 服务端耗时",
        cells: measurements.map((m) => fmtNum(m.derived?.prompt_tok_per_s, 1)) },
      { name: "输出生成速度 (tok/s)", source: "token 数 ÷ 服务端耗时",
        cells: measurements.map((m) => fmtNum(m.derived?.eval_tok_per_s, 1)) },
    ] : []),
  ];
  const option = {
    grid: { left: 85, right: 24, top: 38, bottom: 28 },
    tooltip: { trigger: "axis" as const, renderMode: "richText" as const },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: { type: "value" as const, name: "s", splitLine: { lineStyle: { color: "#262e3a" } } },
    yAxis: { type: "category" as const, data: axisLabels },
    series: native
      ? [
          { name: "模型加载", values: measurements.map((m) => m.server?.load_s), color: "#6b7a90" },
          { name: "处理输入", values: measurements.map((m) => m.server?.prompt_eval_s), color: "#4c9aff" },
          { name: "生成输出", values: measurements.map((m) => m.server?.eval_s), color: "#9b7bff" },
        ].map(({ name, values, color }) => ({
          name, type: "bar" as const, stack: "duration", itemStyle: { color }, data: values.map((v) => v ?? null),
        }))
      : [
          { name: "首分块", type: "bar" as const, itemStyle: { color: "#4c9aff" },
            data: measurements.map((m) => m.aggregate?.ttft_s?.median ?? null) },
          { name: "整轮耗时", type: "bar" as const, itemStyle: { color: "#36c5a0" },
            data: measurements.map((m) => m.aggregate?.wall_s?.median ?? null) },
        ],
  };

  return (
    <>
      <div className="grid g2">
        <div className="card" style={{ overflowX: "auto" }}>
          <h3>配置差异</h3>
          <ConfigDiffTable cmp={cmp} onOpenRun={onOpenRun} onCloneRun={onCloneRun} onStartSweep={onStartSweep} />
        </div>
        <div className="card">
          <h3>{native ? "最近一轮 · 服务端分段耗时" : "各轮中位数 · 客户端计时"}</h3>
          <EChart option={option} height={Math.max(180, cmp.runs.length * 56)} />
          {native && <div className="mini">缺少服务端读数的阶段留空。</div>}
        </div>
      </div>
      <div className="card" style={{ marginTop: 14, overflowX: "auto" }}>
        <h3>重复测量 <span className="r mini">只统计完成的测量轮次</span></h3>
        <table>
          <thead><tr><th>运行</th><th className="num">完成 / 计划</th><th className="num">首分块中位数</th>
            <th className="num">整轮中位数</th><th className="num">整轮标准差</th>
            <th className="num">最近一轮输入 / 输出 token</th>
            {native && <th className="num">生成速度中位数</th>}
          </tr></thead>
          <tbody>{cmp.runs.map((run, i) => {
            const { aggregate, server } = measurements[i];
            const wall = aggregate?.wall_s;
            return <tr key={run.spec.id}>
              <td>{run.spec.id}</td><td className="num">{wall?.n ?? 0} / {run.spec.config.repetitions ?? 1}</td>
              <td className="num">{fmtSec(aggregate?.ttft_s?.median)}</td>
              <td className="num">{fmtSec(wall?.median)}</td><td className="num">{fmtSec(wall?.stddev)}</td>
              <td className="num">{server?.prompt_eval_count ?? "—"} / {server?.eval_count ?? "—"}</td>
              {native && <td className="num">{fmtNum(aggregate?.eval_tok_per_s?.median, 1)} tok/s</td>}
            </tr>;
          })}</tbody>
        </table>
        <details className="mini" style={{ marginTop: 10 }}>
          <summary>最近一轮的逐项读数与出处</summary>
          <table>
            <thead><tr><th>指标</th><th>出处</th>{axisLabels.map((id) => <th className="num" key={id}>{id}</th>)}</tr></thead>
            <tbody>{trialMetrics.map((metric) => <tr key={metric.name}>
              <td>{metric.name}</td><td>{metric.source}</td>
              {metric.cells.map((cell, i) => <td className="num" key={axisLabels[i]}>{cell}</td>)}
            </tr>)}</tbody>
          </table>
        </details>
      </div>
      <div className="grid g2" style={{ marginTop: 14 }}>
        {cmp.runs.map((r) => (
          <div key={r.spec.id} className="card">
            <h3>{r.spec.id} · {r.meta.label || r.spec.model.name}
              <span className="r mini">{cmp.series[r.spec.id]?.trial ? `第 ${cmp.series[r.spec.id].trial} 轮` : "等待测量"}</span>
            </h3>
            <div className="gen" style={{ maxHeight: 200 }}>
              <div className="prompt">{r.spec.input.prompt}</div>
              {cmp.series[r.spec.id]?.text || "（无输出）"}
            </div>
          </div>
        ))}
      </div>
    </>
  );
}

function TorchCompareBody({
  cmp,
  heatRunId,
  onChangeHeatRun,
  onOpenRun,
  onCloneRun,
  onStartSweep,
}: {
  cmp: CompareResult;
  heatRunId: string;
  onChangeHeatRun: (rid: string) => void;
  onOpenRun: (rid: string) => void;
  onCloneRun: (r: RunRecord) => void;
  onStartSweep?: (r: RunRecord) => void;
}) {
  const lossSeries: any[] = [];
  cmp.runs.forEach((r, idx) => {
    const color = RUN_COLORS[idx % RUN_COLORS.length];
    const sdata = cmp.series[r.spec.id] || {};
    lossSeries.push({
      name: `${r.spec.id} (${r.meta.label || `lr=${r.spec.config?.lr}`})`,
      type: "line",
      showSymbol: false,
      data: (sdata.steps || []).map((s: any) => [s.step, s.loss]),
      lineStyle: { width: 1.9, color },
      itemStyle: { color },
    });
    const snaps = snapshotMeasurements(r, sdata.snapshots || [], sdata.vals || []).filter((s) => typeof s.loss === "number");
    if (snaps.length > 0) {
      lossSeries.push({
        name: `${r.spec.id} 快照`,
        type: "scatter",
        symbol: "diamond",
        symbolSize: 9,
        data: snaps.map((s: any) => [s.step, s.loss, s.tag]),
        itemStyle: { color },
      });
    }
  });

  const lossOption = {
    grid: { left: 48, right: 18, top: 32, bottom: 28 },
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
    series: lossSeries,
  };

  const gradOption = {
    grid: { left: 52, right: 18, top: 30, bottom: 28 },
    tooltip: { trigger: "axis" as const },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "value" as const,
      name: "训练步",
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    yAxis: {
      type: "log" as const,
      name: "梯度 L2 范数",
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    series: cmp.runs.map((r, idx) => ({
      name: `${r.spec.id} (${r.meta.label || `lr=${r.spec.config?.lr}`})`,
      type: "line" as const,
      showSymbol: false,
      data: (cmp.series[r.spec.id]?.steps || [])
        .filter((s: any) => (s.grad_norm ?? 0) > 0)
        .map((s: any) => [s.step, s.grad_norm]),
      lineStyle: { width: 1.7, color: RUN_COLORS[idx % RUN_COLORS.length] },
      itemStyle: { color: RUN_COLORS[idx % RUN_COLORS.length] },
    })),
  };

  const paramOption = {
    grid: { left: 52, right: 18, top: 30, bottom: 28 },
    tooltip: { trigger: "axis" as const },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "value" as const,
      name: "训练步",
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    yAxis: {
      type: "value" as const,
      name: "||θ - θ₀||₂",
      scale: true,
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    series: cmp.runs.map((r, idx) => ({
      name: `${r.spec.id} (${r.meta.label || `lr=${r.spec.config?.lr}`})`,
      type: "line" as const,
      showSymbol: false,
      data: (cmp.series[r.spec.id]?.params || []).map((p: any) => [
        p.step,
        p.dist_from_init,
      ]),
      lineStyle: { width: 1.8, color: RUN_COLORS[idx % RUN_COLORS.length] },
      itemStyle: { color: RUN_COLORS[idx % RUN_COLORS.length] },
    })),
  };

  // 选中某次运行的各层梯度热力图
  const hSteps = cmp.series[heatRunId]?.steps || [];
  const layerNames = Object.keys(hSteps[0]?.layers || {});
  const heatData: [number, number, number][] = [];
  hSteps.forEach((ev: any, xIdx: number) => {
    layerNames.forEach((ln, yIdx) => {
      const val = ev.layers?.[ln];
      if (typeof val === "number" && Number.isFinite(val)) heatData.push([xIdx, yIdx, val]);
    });
  });

  const heatOption = {
    grid: { left: 68, right: 18, top: 14, bottom: 30 },
    tooltip: {
      position: "top" as const,
      formatter: (p: any) =>
        `步 ${hSteps[p.data[0]]?.step} · ${layerNames[p.data[1]]}: <b>${p.data[2]}</b>`,
    },
    xAxis: {
      type: "category" as const,
      data: hSteps.map((e: any) => String(e.step)),
    },
    yAxis: {
      type: "category" as const,
      data: layerNames,
    },
    visualMap: {
      min: 0,
      max: Math.max(0.5, ...heatData.map((d) => d[2])),
      show: false,
      inRange: {
        color: ["#141b26", "#254b7c", "#4c9aff", "#ff9f43", "#ff5d6c"],
      },
    },
    series: [{ type: "heatmap" as const, data: heatData }],
  };

  return (
    <>
      <div className="grid" style={{ gridTemplateColumns: "1.65fr 1fr" }}>
        <div className="card">
          <h3>训练损失曲线对照（◆ 为采集快照的步骤）</h3>
          <EChart option={lossOption} height={280} />
        </div>
        <div className="card">
          <h3>配置差异核对</h3>
          <ConfigDiffTable cmp={cmp} onOpenRun={onOpenRun} onCloneRun={onCloneRun} onStartSweep={onStartSweep} />
          <table style={{ marginTop: 10 }}>
            <thead>
              <tr>
                <th>运行</th>
                <th className="num">最低训练 Loss</th>
                <th className="num">最低验证 Loss</th>
                <th className="num">梯度峰值</th>
              </tr>
            </thead>
            <tbody>
              {cmp.runs.map((r) => (
                <tr key={r.spec.id}>
                  <td>{r.spec.id}</td>
                  <td className="num">{fmtNum(r.summary?.min_loss)}</td>
                  <td className="num">{fmtNum(r.summary?.min_val_loss)}</td>
                  <td className="num">{fmtNum(r.summary?.max_grad_norm, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid g2" style={{ marginTop: 14 }}>
        <div className="card">
          <h3>整体梯度范数对照（对数坐标）</h3>
          <EChart option={gradOption} height={230} />
        </div>
        <div className="card">
          <h3>参数偏离初始值幅度 ||θ - θ₀||₂ 对照</h3>
          <EChart option={paramOption} height={230} />
        </div>
      </div>

      <div className="card" style={{ marginTop: 14 }}>
        <h3>
          <span>各层梯度分布热力图</span>
          <span className="r">
            <span className="mini">选择运行：</span>
            <select
              value={heatRunId}
              onChange={(e) => onChangeHeatRun(e.target.value)}
            >
              {cmp.runs.map((r) => (
                <option key={r.spec.id} value={r.spec.id}>
                  {r.spec.id} · {r.meta.label}
                </option>
              ))}
            </select>
          </span>
        </h3>
        <EChart option={heatOption} height={220} />
      </div>
    </>
  );
}
