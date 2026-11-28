import { useEffect, useState } from "react";
import { api } from "../api";
import { EChart, RUN_COLORS } from "../components/EChart";
import { fmtNum, fmtSec, SourceBadge, StatusBadge } from "../components/Formatters";
import type { CompareResult, RunRecord } from "../types";

export function CompareView({
  mode,
  allRuns,
  initialRunIds,
  onOpenRun,
  onCloneRun,
}: {
  mode: "ollama" | "pytorch";
  allRuns: RunRecord[];
  initialRunIds: string[];
  onOpenRun: (rid: string) => void;
  onCloneRun: (run: RunRecord) => void;
}) {
  const candidates = allRuns.filter((r) => r.spec.source === mode);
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

  useEffect(() => {
    const validInit = initialRunIds.filter((id) =>
      candidates.some((c) => c.spec.id === id)
    );
    if (validInit.length >= 2) {
      setSelectedIds(validInit);
    } else if (selectedIds.length < 2 && candidates.length >= 2) {
      setSelectedIds(candidates.slice(0, 2).map((r) => r.spec.id));
    }
  }, [mode, initialRunIds.join(","), candidates.length]);

  useEffect(() => {
    if (selectedIds.length < 2) {
      setCmp(null);
      return;
    }
    let alive = true;
    setErr("");
    api
      .compareRuns(selectedIds)
      .then((res) => {
        if (!alive) return;
        setCmp(res);
        if (!heatRunId || !selectedIds.includes(heatRunId)) {
          setHeatRunId(selectedIds[0]);
        }
      })
      .catch((e) => {
        if (alive) setErr(e.message || String(e));
      });
    return () => {
      alive = false;
    };
  }, [selectedIds.join(",")]);

  function toggleRun(id: string) {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  return (
    <div>
      <h1>
        <SourceBadge source={mode} />
        <span>
          {mode === "ollama"
            ? "推理耗时对照（Ollama 链路）"
            : "训练曲线对照（PyTorch 链路）"}
        </span>
      </h1>
      <div className="sub">
        {mode === "ollama"
          ? "核对两次推理的配置差异，并把耗时拆分为「加载 · 处理输入 · 生成输出」三段直接比较"
          : "核对训练实验的单变量条件，将损失、梯度范数和参数移动曲线叠放在同一坐标系中比较"}
      </div>

      <div className="card" style={{ marginBottom: 14 }}>
        <h3>
          <span>选择参与对照的运行（至少选 2 次，当前已选 {selectedIds.length} 次）</span>
          <span className="r mini">仅列出 {mode === "ollama" ? "Ollama" : "PyTorch"} 来源运行；两条数据链路绝不混叠</span>
        </h3>
        {candidates.length < 2 ? (
          <div className="note info">
            当前来源下共有 {candidates.length} 次运行，至少完成 2 次运行后即可在此并排对照。
          </div>
        ) : (
          <div className="chip-list">
            {candidates.map((r) => {
              const on = selectedIds.includes(r.spec.id);
              const colorIdx = selectedIds.indexOf(r.spec.id);
              return (
                <span
                  key={r.spec.id}
                  className={`chip ${on ? "on" : ""}`}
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
                  <span>{r.meta.label || r.spec.model?.name}</span>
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

          {mode === "ollama" ? (
            <OllamaCompareBody
              cmp={cmp}
              onOpenRun={onOpenRun}
              onCloneRun={onCloneRun}
            />
          ) : (
            <TorchCompareBody
              cmp={cmp}
              heatRunId={heatRunId || cmp.runs[0]?.spec.id}
              onChangeHeatRun={setHeatRunId}
              onOpenRun={onOpenRun}
              onCloneRun={onCloneRun}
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
}: {
  cmp: CompareResult;
  onOpenRun: (rid: string) => void;
  onCloneRun: (r: RunRecord) => void;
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
              <td key={r.spec.id}>{String(row.values[r.spec.id] ?? "—")}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function OllamaCompareBody({
  cmp,
  onOpenRun,
  onCloneRun,
}: {
  cmp: CompareResult;
  onOpenRun: (rid: string) => void;
  onCloneRun: (r: RunRecord) => void;
}) {
  const labels = cmp.runs.map(
    (r) => `${r.spec.id} · ${r.meta.label || r.spec.model?.name}`
  );
  const stackOption = {
    grid: { left: 165, right: 24, top: 30, bottom: 28 },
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
        name: "模型加载 (load)",
        type: "bar" as const,
        stack: "total",
        data: cmp.runs.map((r) => +(r.summary?.server?.load_s || 0).toFixed(4)),
        itemStyle: { color: "#6b7a90" },
      },
      {
        name: "处理输入 (prompt_eval)",
        type: "bar" as const,
        stack: "total",
        data: cmp.runs.map((r) => +(r.summary?.server?.prompt_eval_s || 0).toFixed(4)),
        itemStyle: { color: "#4c9aff" },
      },
      {
        name: "生成输出 (eval)",
        type: "bar" as const,
        stack: "total",
        data: cmp.runs.map((r) => +(r.summary?.server?.eval_s || 0).toFixed(4)),
        itemStyle: { color: "#9b7bff" },
      },
    ],
  };

  return (
    <>
      <div className="grid g2">
        <div className="card">
          <h3>配置差异表（高亮行即改动项）</h3>
          <ConfigDiffTable cmp={cmp} onOpenRun={onOpenRun} onCloneRun={onCloneRun} />
        </div>
        <div className="card">
          <h3>三阶段耗时堆叠对照（Ollama 服务端报告）</h3>
          <EChart option={stackOption} height={Math.max(180, cmp.runs.length * 64)} />
        </div>
      </div>

      <div className="card" style={{ marginTop: 14 }}>
        <h3>逐项指标对照与数据出处</h3>
        <table>
          <thead>
            <tr>
              <th>指标</th>
              {cmp.runs.map((r) => (
                <th key={r.spec.id} className="num">
                  {r.spec.id} ({r.meta.label || r.spec.model?.name})
                </th>
              ))}
              <th>出处说明</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>模型加载耗时 load_duration</td>
              {cmp.runs.map((r) => (
                <td key={r.spec.id} className="num">
                  {fmtSec(r.summary?.server?.load_s)}
                </td>
              ))}
              <td>
                <SourceBadge source="ollama" /> 服务端报告
              </td>
            </tr>
            <tr>
              <td>输入 token 数 prompt_eval_count</td>
              {cmp.runs.map((r) => (
                <td key={r.spec.id} className="num">
                  {r.summary?.server?.prompt_eval_count ?? "—"}
                </td>
              ))}
              <td>
                <SourceBadge source="ollama" /> 服务端报告
              </td>
            </tr>
            <tr>
              <td>处理输入耗时 prompt_eval_duration</td>
              {cmp.runs.map((r) => (
                <td key={r.spec.id} className="num">
                  {fmtSec(r.summary?.server?.prompt_eval_s)}
                </td>
              ))}
              <td>
                <SourceBadge source="ollama" /> 服务端报告
              </td>
            </tr>
            <tr>
              <td>输入处理速度 (tok/s)</td>
              {cmp.runs.map((r) => (
                <td key={r.spec.id} className="num">
                  {r.summary?.derived?.prompt_tok_per_s
                    ? `${r.summary.derived.prompt_tok_per_s.toFixed(1)} tok/s`
                    : "—"}
                </td>
              ))}
              <td className="mini">派生值</td>
            </tr>
            <tr>
              <td>输出 token 数 eval_count</td>
              {cmp.runs.map((r) => (
                <td key={r.spec.id} className="num">
                  {r.summary?.server?.eval_count ?? "—"}
                </td>
              ))}
              <td>
                <SourceBadge source="ollama" /> 服务端报告
              </td>
            </tr>
            <tr>
              <td>生成输出耗时 eval_duration</td>
              {cmp.runs.map((r) => (
                <td key={r.spec.id} className="num">
                  {fmtSec(r.summary?.server?.eval_s)}
                </td>
              ))}
              <td>
                <SourceBadge source="ollama" /> 服务端报告
              </td>
            </tr>
            <tr>
              <td>输出生成速度 (tok/s)</td>
              {cmp.runs.map((r) => (
                <td key={r.spec.id} className="num">
                  {r.summary?.derived?.eval_tok_per_s
                    ? `${r.summary.derived.eval_tok_per_s.toFixed(1)} tok/s`
                    : "—"}
                </td>
              ))}
              <td className="mini">派生值</td>
            </tr>
            <tr>
              <td>首分块到达延迟 (TTFT)</td>
              {cmp.runs.map((r) => (
                <td key={r.spec.id} className="num">
                  {fmtSec(r.summary?.client?.ttft_s)}
                </td>
              ))}
              <td className="mini">工作台测得（含本地通信）</td>
            </tr>
            <tr>
              <td>注意力 / 层激活</td>
              <td colSpan={cmp.runs.length} className="na" style={{ textAlign: "center" }}>
                不可用：Ollama 接口不提供模型内部数据
              </td>
              <td className="mini">—</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div className="grid g2" style={{ marginTop: 14 }}>
        {cmp.runs.map((r) => (
          <div key={r.spec.id} className="card">
            <h3>
              <span>
                {r.spec.id} · {r.meta.label}
              </span>
              <span className="r mini">{r.spec.input?.prompt_chars} 字提示词</span>
            </h3>
            <div className="gen" style={{ maxHeight: 200 }}>
              <div className="prompt">{r.spec.input?.prompt}</div>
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
}: {
  cmp: CompareResult;
  heatRunId: string;
  onChangeHeatRun: (rid: string) => void;
  onOpenRun: (rid: string) => void;
  onCloneRun: (r: RunRecord) => void;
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
    const snaps = (sdata.snapshots || []).filter((s: any) => typeof s.loss === "number");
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
      const val = ev.layers?.[ln] ?? 0;
      heatData.push([xIdx, yIdx, Math.min(+val.toFixed(4), 15)]);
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
          <h3>训练损失曲线对照（◆ 为已保存的关键快照）</h3>
          <EChart option={lossOption} height={280} />
        </div>
        <div className="card">
          <h3>配置差异核对</h3>
          <ConfigDiffTable cmp={cmp} onOpenRun={onOpenRun} onCloneRun={onCloneRun} />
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
