import { EChart, RUN_COLORS } from "../EChart";
import { fmtNum, gradientPeakLabel, snapshotMeasurements, validationInfo } from "../Formatters";
import { ConfigDiffTable } from "./ConfigDiffTable";
import type { CompareResult, RunRecord } from "../../types";

export function TorchCompareBody({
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
      renderMode: "richText" as const,
      formatter: (p: any) =>
        `步 ${hSteps[p.data[0]]?.step} · ${layerNames[p.data[1]]} · ${p.data[2]}`,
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
      max: heatData.reduce((max, cell) => Math.max(max, cell[2]), 0.5),
      show: false,
      inRange: {
        color: ["#141b26", "#254b7c", "#4c9aff", "#ff9f43", "#ff5d6c"],
      },
    },
    series: [{ type: "heatmap" as const, data: heatData }],
  };

  return (
    <>
      <div className="grid comparison-panels">
        <div className="card">
          <h3>训练损失曲线对照（◆ 为采集快照的步骤）</h3>
          <EChart option={lossOption} height={280} />
        </div>
        <div className="card compare-table">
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
                  <td>{r.spec.id}<div className="mini">{validationInfo(r)}</div></td>
                  <td className="num">{fmtNum(r.summary?.min_loss)}</td>
                  <td className="num">{fmtNum(r.summary?.min_val_loss)}</td>
                  <td className="num">
                    {fmtNum(r.summary?.max_grad_norm, 3)}
                    <div className="mini">{gradientPeakLabel(r.summary)}</div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid g2" style={{ marginTop: 14 }}>
        <div className="card">
          <h3>梯度范数曲线（仅含已记录点，对数坐标）</h3>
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
