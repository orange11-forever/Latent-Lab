import { useState } from "react";
import { EChart, RUN_COLORS } from "../EChart";
import { fmtNum, fmtSec } from "../Formatters";
import type { ProbeLayerActivation } from "../../types";
import { ConfigDiffTable } from "./ConfigDiffTable";
import type { CompareResult, RunRecord } from "../../types";

export function ProbeCompareBody({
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
      <div className="grid comparison-panels">
        <div className="card">
          <h3>逐层隐藏状态 L2 范数叠放对照 (l2_norm)</h3>
          <EChart option={l2Option} height={275} />
        </div>

        <div className="card compare-table">
          <h3>单变量配置差异核对</h3>
          <ConfigDiffTable cmp={cmp} onOpenRun={onOpenRun} onCloneRun={onCloneRun} onStartSweep={onStartSweep} />
          <table style={{ marginTop: 10 }}>
            <thead>
              <tr>
                <th>运行</th>
                <th>实际条件</th>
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
                    <td>
                      {r.summary.resolved?.device ?? "未知"} · {r.summary.resolved?.dtype ?? "未知"}
                      <div className="mini">请求精度 {r.spec.config.dtype ?? "未知"}</div>
                      {r.summary.resolved?.truncated === true && <div className="mini">输入已截断</div>}
                    </td>
                    <td className="num">
                      {pLen} / {tLen}
                    </td>
                    <td className="num">{fmtSec(fwdS)}</td>
                    <td className="num">{acts.length ? fmtNum(peak, 2) : "—"}</td>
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
