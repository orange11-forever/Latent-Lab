import { useState } from "react";
import type { EChartsOption } from "echarts";
import type { SweepRecord } from "../types";
import { EChart } from "./EChart";

export function formatCandidate(value: unknown) {
  if (typeof value === "number" && value !== 0 && Math.abs(value) < 1e-4) return value.toExponential();
  if (value == null) return "—";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

export function SweepChart({ sweep }: { sweep: SweepRecord }) {
  const [scale, setScale] = useState<"linear" | "log">("linear");
  const { items, variable_label, metrics_meta: meta } = sweep;
  const numeric = items.every(item => Number.isFinite(item.value));
  const positive = numeric && items.every(item => item.value > 0);
  const sorted = [...items].sort((a, b) => numeric ? a.value - b.value : a.index - b.index);
  const counts = (key: "primary_metric" | "secondary_metric") =>
    items.filter(item => item.status === "done" && Number.isFinite(item[key])).length;
  const primary = counts("primary_metric");
  const secondary = meta.secondary_key ? counts("secondary_metric") : 0;

  function series(key: "primary_metric" | "secondary_metric", name: string, axis: number) {
    const color = axis === 0 ? "#36c5a0" : "#ff9f43";
    return {
      name, type: "line" as const, yAxisIndex: axis, showSymbol: true, symbolSize: 8,
      symbol: axis === 0 ? "circle" : "diamond", connectNulls: false,
      lineStyle: { color, type: axis === 0 ? "solid" as const : "dashed" as const },
      itemStyle: { color },
      data: sorted.map((item, index) => [
        numeric ? item.value : index,
        item.status === "done" && Number.isFinite(item[key]) ? item[key] : null,
      ]),
    };
  }

  const option: EChartsOption = {
    grid: { left: 10, right: 14, top: 10, bottom: 12, containLabel: true },
    tooltip: { trigger: "axis", renderMode: "richText", confine: true },
    xAxis: numeric ? {
      type: positive && scale === "log" ? "log" : "value", scale: true, splitNumber: 4,
      axisLabel: { hideOverlap: true, formatter: formatCandidate },
      splitLine: { lineStyle: { color: "#29313d" } },
    } : {
      type: "category", data: sorted.map(item => formatCandidate(item.value)),
      axisLabel: { hideOverlap: true, width: 100, overflow: "truncate" },
    },
    yAxis: [
      { type: "value", scale: true, splitLine: { lineStyle: { color: "#29313d" } }, show: !!primary },
      { type: "value", scale: true, splitLine: { show: false }, show: !!secondary },
    ],
    series: [
      ...(primary ? [series("primary_metric", meta.primary_label, 0)] : []),
      ...(secondary ? [series("secondary_metric", meta.secondary_label, 1)] : []),
    ],
  };

  return (
    <section className="sweep-chart" aria-label="候选参数与实测指标">
      <h3>
        <span>{variable_label} · 已完成运行的指标</span>
        <span className="r mini">
          {numeric ? <label>横轴刻度{" "}
            <select aria-label="横轴刻度" value={scale} onChange={e => setScale(e.target.value as "linear" | "log")}>
              <option value="linear">线性</option>
              <option value="log" disabled={!positive}>对数{!positive && "（仅正数）"}</option>
            </select>
          </label> : "分类轴"}
        </span>
      </h3>
      <div className="chart-key">
        <span style={{ color: "#36c5a0" }}>● 左轴 · {meta.primary_label} (n={primary})</span>
        {meta.secondary_key && <span style={{ color: "#ff9f43" }}>◆ 右轴 · {meta.secondary_label} (n={secondary})</span>}
      </div>
      {primary || secondary ? <EChart option={option} height={238} /> :
        <div className="mini">还没有可绘制的完成记录。</div>}
      <div className="mini">横轴为{variable_label}。n 为有该指标的成功运行数，未完成项和缺失读数不连线。</div>
    </section>
  );
}
