import { EChart } from "../EChart";
import { fmtNum, fmtSec } from "../Formatters";
import type { InferenceSummary } from "../../types";
import { ConfigDiffTable } from "./ConfigDiffTable";
import type { CompareResult, RunRecord } from "../../types";

export function ExternalCompareBody({
  cmp, onOpenRun, onCloneRun, onStartSweep,
}: {
  cmp: CompareResult;
  onOpenRun: (rid: string) => void;
  onCloneRun: (r: RunRecord) => void;
  onStartSweep?: (r: RunRecord) => void;
}) {
  const native = cmp.comparison.source === "ollama";
  const breakdown = native && cmp.runs.every(r => (r.spec.config.repetitions ?? 1) === 1);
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
    series: breakdown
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
          <h3>{breakdown ? "最近一轮 · 服务端分段耗时" : "各轮中位数 · 客户端计时"}</h3>
          <EChart option={option} height={Math.max(180, cmp.runs.length * 56)} />
          {breakdown && <div className="mini">缺少服务端读数的阶段留空。</div>}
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
