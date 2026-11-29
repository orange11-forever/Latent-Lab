import { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import { api } from "../api";
import { EChart } from "../components/EChart";
import {
  fmtNum,
  fmtSec,
  ProvenanceBar,
  SourceBadge,
  StatusBadge,
} from "../components/Formatters";
import type {
  AttentionSlice,
  ProbeOverview,
  ProbeToken,
  RunRecord,
  TokenDrilldown,
} from "../types";

type HeadMetricKey = "norm_entropy" | "bos_mass" | "prev_mass";

function ClickableEChart({
  option,
  height = 280,
  onCellClick,
}: {
  option: echarts.EChartsOption;
  height?: number | string;
  onCellClick?: (params: any) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const clickRef = useRef(onCellClick);
  clickRef.current = onCellClick;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = chart;
    chart.on("click", (params) => {
      if (clickRef.current) clickRef.current(params);
    });
    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!chartRef.current) return;
    chartRef.current.setOption(
      {
        backgroundColor: "transparent",
        textStyle: {
          fontFamily: '"Microsoft YaHei UI", "Segoe UI", sans-serif',
          color: "#8a95a5",
        },
        ...option,
      },
      { notMerge: true, lazyUpdate: true }
    );
  }, [option]);

  return <div ref={containerRef} style={{ width: "100%", height }} />;
}

function formatTokenChipText(tok: ProbeToken): string {
  const t = tok.text;
  if (!t) return tok.raw_token || "∅";
  if (/^\n+$/.test(t)) return "↵".repeat(Math.min(t.length, 2));
  if (/^\s+$/.test(t)) return "␣".repeat(Math.min(t.length, 2));
  return t.replace(/\n/g, "↵").replace(/\t/g, "⇥");
}

function formatAxisToken(tok: ProbeToken): string {
  const clean = formatTokenChipText(tok);
  const clipped = clean.length > 7 ? `${clean.slice(0, 6)}…` : clean;
  return `${tok.index}:${clipped}`;
}

export function ProbeInspector({
  runId,
  run,
  embedded = false,
  onCloneRun,
  onOpenRun,
}: {
  runId: string;
  run?: RunRecord | null;
  embedded?: boolean;
  onCloneRun?: (run: RunRecord) => void;
  onOpenRun?: (rid: string) => void;
}) {
  const [overview, setOverview] = useState<ProbeOverview | null>(null);
  const [loadingOverview, setLoadingOverview] = useState<boolean>(true);
  const [err, setErr] = useState<string>("");

  const [selectedLayer, setSelectedLayer] = useState<number>(0);
  const [selectedHead, setSelectedHead] = useState<number>(0);
  const [selectedPos, setSelectedPos] = useState<number>(0);
  const [headMetric, setHeadMetric] = useState<HeadMetricKey>("norm_entropy");
  const [selectedStepIdx, setSelectedStepIdx] = useState<number>(0);

  const [attnSlice, setAttnSlice] = useState<AttentionSlice | null>(null);
  const [tokenDrill, setTokenDrill] = useState<TokenDrilldown | null>(null);

  // 1. 加载探针总览
  useEffect(() => {
    let alive = true;
    setLoadingOverview(true);
    setErr("");
    setOverview(null);
    setAttnSlice(null);
    setTokenDrill(null);

    api
      .getProbeOverview(runId)
      .then((ov) => {
        if (!alive) return;
        setOverview(ov);
        const midLayer = Math.min(
          Math.max(0, Math.floor(ov.model.n_layer / 2)),
          Math.max(0, ov.model.n_layer - 1)
        );
        const initPos = Math.max(
          0,
          Math.min(ov.total_len - 1, ov.prompt_len > 0 ? ov.prompt_len - 1 : ov.total_len - 1)
        );
        setSelectedLayer(midLayer);
        setSelectedHead(0);
        setSelectedPos(initPos);
        setSelectedStepIdx(0);
      })
      .catch((e: any) => {
        if (!alive) return;
        setErr(e.message || String(e));
      })
      .finally(() => {
        if (alive) setLoadingOverview(false);
      });

    return () => {
      alive = false;
    };
  }, [runId]);

  // 2. 加载当前 (layer, head) 注意力矩阵切片
  useEffect(() => {
    if (!overview) return;
    let alive = true;
    api
      .getProbeAttention(runId, selectedLayer, selectedHead)
      .then((sl) => {
        if (alive) setAttnSlice(sl);
      })
      .catch(() => {
        // ignore transient error
      });
    return () => {
      alive = false;
    };
  }, [runId, overview?.run_id, selectedLayer, selectedHead]);

  // 3. 加载当前选中 token 的跨层轨迹与头分布下钻
  useEffect(() => {
    if (!overview) return;
    let alive = true;
    api
      .getProbeToken(runId, selectedPos, selectedLayer)
      .then((td) => {
        if (alive) setTokenDrill(td);
      })
      .catch(() => {
        // ignore transient error
      });
    return () => {
      alive = false;
    };
  }, [runId, overview?.run_id, selectedPos, selectedLayer]);

  const queryRowWeights = useMemo(() => {
    if (!overview) return [];
    if (attnSlice && attnSlice.matrix[selectedPos]) {
      return attnSlice.matrix[selectedPos];
    }
    if (tokenDrill && tokenDrill.heads_weights_at_layer?.[selectedHead]) {
      return tokenDrill.heads_weights_at_layer[selectedHead];
    }
    return [];
  }, [overview, attnSlice, tokenDrill, selectedPos, selectedHead]);

  if (loadingOverview) {
    return (
      <div className="card">
        正在加载 {runId} 的注意力张量与层激活快照…
      </div>
    );
  }

  if (err || !overview) {
    return (
      <div className="card">
        <div className="note bad">
          无法读取探针数据：{err || "未知错误"}
        </div>
      </div>
    );
  }

  const m = overview.model;
  const revDisplay = m.commit_hash
    ? `commit ${m.commit_hash.slice(0, 10)}`
    : m.fingerprint
    ? `指纹 ${m.fingerprint.slice(0, 10)}`
    : m.snapshot_step !== undefined
    ? `训练步 ${m.snapshot_step}`
    : "本地权重";

  const selectedToken: ProbeToken | undefined = overview.tokens[selectedPos];
  const selectedTokenDisplay = selectedToken
    ? formatTokenChipText(selectedToken)
    : `#${selectedPos}`;

  // ==================== 面板 1：注意力热力图 [Query × Key] ====================
  const seqLen = overview.tokens.length;
  const xLabels = overview.tokens.map(formatAxisToken);
  const yLabels = overview.tokens.map(formatAxisToken);
  const attnHeatData: [number, number, number][] = [];
  let maxCausalWeight = 0.15;

  if (attnSlice?.matrix) {
    for (let q = 0; q < attnSlice.matrix.length; q++) {
      const row = attnSlice.matrix[q] || [];
      for (let k = 0; k <= q && k < row.length; k++) {
        const w = +(row[k] ?? 0).toFixed(4);
        if (w > maxCausalWeight) maxCausalWeight = w;
        attnHeatData.push([k, q, w]);
      }
    }
  }

  const attnHeatmapHeight = Math.min(540, Math.max(300, seqLen * 15 + 90));
  const attnHeatOption: echarts.EChartsOption = {
    grid: {
      left: 88,
      right: 18,
      top: 14,
      bottom: 68,
      show: true,
      backgroundColor: "#0c1017",
      borderColor: "#222a36",
    },
    tooltip: {
      position: "top",
      formatter: (p: any) => {
        if (!p?.data) return "";
        const [kIdx, qIdx, w] = p.data as [number, number, number];
        const qTok = overview.tokens[qIdx];
        const kTok = overview.tokens[kIdx];
        return [
          `<b>L${selectedLayer} · H${selectedHead}</b>`,
          `查询位置 (Query #${qIdx}): <b>${qTok ? formatTokenChipText(qTok) : qIdx}</b>`,
          `关注位置 (Key #${kIdx}): <b>${kTok ? formatTokenChipText(kTok) : kIdx}</b>`,
          `注意力权重: <b>${(w * 100).toFixed(2)}%</b> (${w.toFixed(4)})`,
          `<span style="color:#8a95a5;font-size:11px">点击切换查询 token 到 #${qIdx}</span>`,
        ].join("<br/>");
      },
    },
    xAxis: {
      type: "category",
      data: xLabels,
      axisLabel: {
        rotate: 45,
        fontSize: 10,
        color: "#8a95a5",
        interval: seqLen > 36 ? Math.floor(seqLen / 20) : 0,
      },
      splitArea: { show: false },
    },
    yAxis: {
      type: "category",
      data: yLabels,
      inverse: true,
      axisLabel: {
        fontSize: 10,
        interval: seqLen > 36 ? Math.floor(seqLen / 22) : 0,
        color: ( (_val: string, idx?: number) =>
          idx === selectedPos ? "#ff9f43" : "#8a95a5" ) as any,
      },
      splitArea: { show: false },
    },
    visualMap: {
      min: 0,
      max: Math.min(1, Math.max(0.2, maxCausalWeight)),
      show: false,
      inRange: {
        color: ["#151d28", "#4a3018", "#9e561b", "#ff9f43", "#ffe1b5"],
      },
    },
    series: [
      {
        name: "注意力权重",
        type: "heatmap",
        data: attnHeatData,
        label: {
          show: seqLen <= 18,
          formatter: (p: any) => {
            const v = p.data?.[2] ?? 0;
            return v >= 0.08 ? v.toFixed(2) : "";
          },
          fontSize: 9,
          color: "#140e06",
        },
        markArea: {
          silent: true,
          itemStyle: {
            color: "rgba(255, 159, 67, 0.04)",
            borderColor: "#ff9f43",
            borderWidth: 1.4,
          },
          data: [
            [
              { yAxis: yLabels[selectedPos] },
              { yAxis: yLabels[selectedPos] },
            ],
          ],
        } as any,
      },
    ],
  };

  // ==================== 面板 2A：选中 Token 对前文 Top 权重条形图 ====================
  const attendedPairs = overview.tokens
    .slice(0, selectedPos + 1)
    .map((tok, idx) => ({
      tok,
      weight: +(queryRowWeights[idx] ?? 0),
    }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 10)
    .reverse();

  const barOption: echarts.EChartsOption = {
    grid: { left: 92, right: 52, top: 8, bottom: 20 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      formatter: (params: any) => {
        const item = Array.isArray(params) ? params[0] : params;
        const pair = attendedPairs[item.dataIndex];
        if (!pair) return "";
        return `位置 #${pair.tok.index}「${formatTokenChipText(pair.tok)}」<br/>权重: <b>${(
          pair.weight * 100
        ).toFixed(2)}%</b>`;
      },
    },
    xAxis: {
      type: "value",
      max: Math.min(
        1,
        Math.max(0.25, ...(attendedPairs.map((p) => p.weight * 1.18)))
      ),
      axisLabel: {
        formatter: (v: number) => `${Math.round(v * 100)}%`,
        fontSize: 10,
      },
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    yAxis: {
      type: "category",
      data: attendedPairs.map((p) => formatAxisToken(p.tok)),
      axisLabel: { color: "#c8d1dc", fontSize: 11 },
    },
    series: [
      {
        type: "bar",
        data: attendedPairs.map((p) => +p.weight.toFixed(4)),
        barMaxWidth: 15,
        itemStyle: {
          color: "rgba(255, 159, 67, 0.85)",
          borderRadius: [0, 3, 3, 0],
        },
        label: {
          show: true,
          position: "right",
          formatter: (p: any) => `${((p.value || 0) * 100).toFixed(1)}%`,
          fontSize: 10,
          color: "#9aa5b5",
        },
      },
    ],
  };

  // ==================== 面板 2B：选中 Token 的跨层隐藏状态范数 & 被关注度 ====================
  const drillLabels =
    tokenDrill?.layer_labels ||
    overview.layer_activations.map((la) => la.name);
  const drillNorms = tokenDrill?.layer_norms || [];
  const rawIncoming = tokenDrill?.incoming_mass_by_layer || [];
  const alignedIncoming: (number | null)[] =
    drillLabels.length === rawIncoming.length + 1
      ? [null, ...rawIncoming.map((v) => +v.toFixed(4))]
      : drillLabels.map((_, idx) =>
          rawIncoming[idx] !== undefined ? +rawIncoming[idx].toFixed(4) : null
        );

  const tokenLayerOption: echarts.EChartsOption = {
    grid: { left: 48, right: 48, top: 28, bottom: 26 },
    tooltip: { trigger: "axis" },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "category",
      data: drillLabels,
      axisLabel: { fontSize: 10, color: "#8a95a5" },
    },
    yAxis: [
      {
        type: "value",
        name: "||h||₂",
        scale: true,
        splitLine: { lineStyle: { color: "#1f2733" } },
      },
      {
        type: "value",
        name: "被关注度",
        splitLine: { show: false },
      },
    ],
    series: [
      {
        name: "该位置隐藏状态 L2 范数",
        type: "line",
        yAxisIndex: 0,
        showSymbol: drillLabels.length <= 16,
        data: drillNorms.map((v) => +v.toFixed(3)),
        lineStyle: { width: 1.9, color: "#ff9f43" },
        itemStyle: { color: "#ff9f43" },
      },
      {
        name: "后续位置对该 token 的累计关注",
        type: "line",
        yAxisIndex: 1,
        showSymbol: false,
        data: alignedIncoming,
        lineStyle: { width: 1.6, type: "dashed", color: "#4c9aff" },
        itemStyle: { color: "#4c9aff" },
      },
    ],
  };

  // 当前层各头对 selectedPos 的熵小格子
  const posLayerEntropies =
    tokenDrill?.head_entropies_at_pos?.[selectedLayer] ||
    (overview.head_summary[selectedLayer] || []).map((hs) => hs.norm_entropy);
  const maxPosEnt = Math.max(1, ...posLayerEntropies);

  // ==================== 面板 3A：全局 Layer × Head 矩阵热力图 ====================
  const headMetricLabels: Record<HeadMetricKey, string> = {
    norm_entropy: "归一化注意力熵 (norm_entropy · 越低越集中)",
    bos_mass: "首 token 汇聚度 (bos_mass · Attention Sink)",
    prev_mass: "前驱相邻关注度 (prev_mass · 局部/相邻跟随)",
  };

  const lhData: [number, number, number][] = [];
  for (let l = 0; l < m.n_layer; l++) {
    const row = overview.head_summary[l] || [];
    for (let h = 0; h < m.n_head; h++) {
      const val = +(row[h]?.[headMetric] ?? 0).toFixed(4);
      lhData.push([h, l, val]);
    }
  }

  const lhOption: echarts.EChartsOption = {
    grid: { left: 46, right: 16, top: 14, bottom: 32 },
    tooltip: {
      position: "top",
      formatter: (p: any) => {
        if (!p?.data) return "";
        const [h, l] = p.data as [number, number, number];
        const st = overview.head_summary[l]?.[h];
        if (!st) return "";
        return [
          `<b>层 L${l} · 头 H${h}</b>`,
          `归一化熵 (norm_entropy): <b>${st.norm_entropy.toFixed(3)}</b> (原始熵 ${st.entropy.toFixed(2)})`,
          `首 token 汇聚 (bos_mass): <b>${(st.bos_mass * 100).toFixed(1)}%</b>`,
          `前驱相邻占比 (prev_mass): <b>${(st.prev_mass * 100).toFixed(1)}%</b>`,
          `自身位置占比 (self_mass): <b>${(st.self_mass * 100).toFixed(1)}%</b>`,
          `<span style="color:#ff9f43;font-size:11px">点击切换到 L${l} · H${h} 热力图</span>`,
        ].join("<br/>");
      },
    },
    xAxis: {
      type: "category",
      data: Array.from({ length: m.n_head }, (_, h) => `H${h}`),
      axisLabel: { fontSize: 10, color: "#8a95a5" },
    },
    yAxis: {
      type: "category",
      data: Array.from({ length: m.n_layer }, (_, l) => `L${l}`),
      axisLabel: { fontSize: 10, color: "#8a95a5" },
    },
    visualMap: {
      min: 0,
      max: 1,
      show: false,
      inRange:
        headMetric === "norm_entropy"
          ? { color: ["#ff9f43", "#b86322", "#3a4b63", "#161f2c"] }
          : { color: ["#151d28", "#2d4f7c", "#4c9aff", "#ff9f43"] },
    },
    series: [
      {
        type: "heatmap",
        data: lhData,
        itemStyle: {
          borderColor: "#10151c",
          borderWidth: 1,
        },
        markPoint: {
          silent: true,
          symbol: "rect",
          symbolSize: [14, 10],
          itemStyle: {
            color: "transparent",
            borderColor: "#ffffff",
            borderWidth: 2,
          },
          data: [{ coord: [`H${selectedHead}`, `L${selectedLayer}`] }],
        } as any,
      },
    ],
  };

  // ==================== 面板 3B：逐层激活统计曲线 ====================
  const actNames = overview.layer_activations.map((a) => a.name);
  const peakMaxAbsLayer = overview.layer_activations.reduce(
    (best, cur) => (cur.max_abs > best.max_abs ? cur : best),
    overview.layer_activations[0] || {
      index: 0,
      name: "—",
      mean: 0,
      std: 0,
      rms: 0,
      l2_norm: 0,
      max_abs: 0,
      sparsity: 0,
    }
  );

  const layerActOption: echarts.EChartsOption = {
    grid: { left: 52, right: 50, top: 32, bottom: 30 },
    tooltip: { trigger: "axis" },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "category",
      data: actNames,
      axisLabel: { fontSize: 10, color: "#8a95a5" },
    },
    yAxis: [
      {
        type: "value",
        name: "幅值",
        scale: true,
        splitLine: { lineStyle: { color: "#1f2733" } },
      },
      {
        type: "value",
        name: "稀疏度",
        min: 0,
        max: 1,
        axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%`, fontSize: 10 },
        splitLine: { show: false },
      },
    ],
    series: [
      {
        name: "L2 范数 (l2_norm)",
        type: "line",
        yAxisIndex: 0,
        showSymbol: false,
        data: overview.layer_activations.map((a) => +a.l2_norm.toFixed(3)),
        lineStyle: { width: 2, color: "#ff9f43" },
        itemStyle: { color: "#ff9f43" },
      },
      {
        name: "最大绝对值 (max_abs 尖峰)",
        type: "line",
        yAxisIndex: 0,
        showSymbol: true,
        symbolSize: 4,
        data: overview.layer_activations.map((a) => +a.max_abs.toFixed(3)),
        lineStyle: { width: 1.7, color: "#ff5d6c" },
        itemStyle: { color: "#ff5d6c" },
      },
      {
        name: "标准差 (std)",
        type: "line",
        yAxisIndex: 0,
        showSymbol: false,
        data: overview.layer_activations.map((a) => +a.std.toFixed(4)),
        lineStyle: { width: 1.5, color: "#b18cff" },
        itemStyle: { color: "#b18cff" },
      },
      {
        name: "稀疏度 (sparsity)",
        type: "line",
        yAxisIndex: 1,
        showSymbol: false,
        data: overview.layer_activations.map((a) => +a.sparsity.toFixed(4)),
        lineStyle: { width: 1.5, type: "dashed", color: "#36c5a0" },
        itemStyle: { color: "#36c5a0" },
      },
    ],
  };

  const activeStepPred =
    overview.step_predictions[
      Math.min(selectedStepIdx, Math.max(0, overview.step_predictions.length - 1))
    ];

  return (
    <div>
      {/* 顶部出处与双链路隔离横幅（严格对齐 prototype/index.html 与 P1/P2/P8） */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: 8,
          marginBottom: 8,
          fontSize: 12,
          color: "var(--muted)",
        }}
      >
        <SourceBadge source="pytorch" kind="inference" />
        <span>
          运行 <strong style={{ color: "var(--text)" }}>{overview.run_id}</strong>
        </span>
        <span>·</span>
        <span>
          模型 <strong style={{ color: "var(--text)" }}>{m.name}</strong> ({m.arch} ·{" "}
          {revDisplay})
        </span>
        <span>·</span>
        <span>
          {m.n_layer} 层 × {m.n_head} 头 · d={m.d_model} ·{" "}
          {(m.params / 1e6).toFixed(1)}M 参数
        </span>
        <span>·</span>
        <span>
          <code>eager attention</code> · {m.dtype} · {m.device}
        </span>
        <span style={{ marginLeft: "auto" }} className="mini">
          加载 {fmtSec(overview.timing.load_s)} · 探针前向{" "}
          {fmtSec(overview.timing.probe_forward_s)} · 生成{" "}
          {fmtSec(overview.timing.generate_s)}
        </span>
        {!embedded && run && onCloneRun && (
          <button className="btn sm" onClick={() => onCloneRun(run)}>
            改一个条件重跑
          </button>
        )}
        {!embedded && onOpenRun && (
          <button className="btn sm" onClick={() => onOpenRun(overview.run_id)}>
            运行记录详情 →
          </button>
        )}
      </div>

      <div className="note info" style={{ marginBottom: 12 }}>
        <b>出处与链路隔离声明：</b>这张图来自独立的 PyTorch 推理运行，绝不代表 Ollama 同名模型的内部状态。（当前数据出自{" "}
        <code>{overview.run_id}</code> · <code>{m.name}</code> @ {revDisplay} ·{" "}
        <code>eager attention</code> · {m.dtype} · {m.device}）
      </div>

      {/* 交互式 Token 条带 */}
      <div className="card" style={{ marginBottom: 14 }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: 8,
            flexWrap: "wrap",
            gap: 8,
          }}
        >
          <div className="sel-row">
            <span>
              点击任意 token 作为<b>查询位置 (Query)</b>：当前选中{" "}
              <strong style={{ color: "var(--torch)" }}>
                #{selectedPos}「{selectedTokenDisplay}」
              </strong>
            </span>
            <span className="mini">
              （前文背景橙色深浅 = 层 L{selectedLayer} 头 H{selectedHead} 下{" "}
              #{selectedPos} 分配给各位置的权重；虚线框为新生成 token）
            </span>
          </div>
          <span className="mini">
            输入 {overview.prompt_len} tok + 生成 {overview.generated_len} tok = 共{" "}
            {overview.total_len} tok
          </span>
        </div>

        <div className="tokens">
          {overview.tokens.map((tok) => {
            const isSel = tok.index === selectedPos;
            const isMasked = tok.index > selectedPos;
            const w = !isMasked ? queryRowWeights[tok.index] ?? 0 : 0;
            const shadeAlpha =
              !isMasked && !isSel && w > 0.015
                ? Math.min(0.68, 0.06 + Math.pow(w, 0.65) * 0.66)
                : 0;

            return (
              <span
                key={tok.index}
                className={`tok ${tok.is_generated ? "gen" : ""} ${
                  isMasked ? "masked" : ""
                } ${isSel ? "sel" : ""}`}
                style={
                  shadeAlpha > 0
                    ? {
                        background: `rgba(255, 159, 67, ${shadeAlpha.toFixed(3)})`,
                        borderColor:
                          w > 0.15
                            ? "rgba(255, 159, 67, 0.65)"
                            : "var(--border)",
                        color: w > 0.25 ? "#fff" : undefined,
                      }
                    : undefined
                }
                title={`#${tok.index} | id=${tok.id} | raw=${tok.raw_token} | ${
                  tok.is_generated ? "模型生成" : "提示词输入"
                }${
                  !isMasked
                    ? ` | L${selectedLayer}H${selectedHead} 注意力权重=${(
                        w * 100
                      ).toFixed(2)}%`
                    : " | 位于查询位置之后（因果遮罩）"
                }`}
                onClick={() => setSelectedPos(tok.index)}
              >
                <span className="tok-idx">{tok.index}</span>
                <span>{formatTokenChipText(tok)}</span>
              </span>
            );
          })}
        </div>
      </div>

      {/* 第一排：左 = 注意力热力图 [Query × Key]，右 = 选中 Token 下钻 */}
      <div className="grid g-main">
        <div className="card">
          <h3>
            <span>注意力热力图 [Query × Key]</span>
            <span className="r sel-row">
              <span>层</span>
              <select
                value={selectedLayer}
                onChange={(e) => setSelectedLayer(Number(e.target.value))}
              >
                {Array.from({ length: m.n_layer }, (_, l) => (
                  <option key={l} value={l}>
                    L{l} ({l + 1}/{m.n_layer})
                  </option>
                ))}
              </select>
              <span>头</span>
              <select
                value={selectedHead}
                onChange={(e) => setSelectedHead(Number(e.target.value))}
              >
                {Array.from({ length: m.n_head }, (_, h) => (
                  <option key={h} value={h}>
                    H{h} ({h + 1}/{m.n_head})
                  </option>
                ))}
              </select>
            </span>
          </h3>

          {attnSlice?.head_stats && (
            <div
              className="mini"
              style={{
                display: "flex",
                gap: 14,
                marginBottom: 6,
                flexWrap: "wrap",
              }}
            >
              <span>
                本头归一化熵：
                <b style={{ color: "var(--text)" }}>
                  {attnSlice.head_stats.norm_entropy.toFixed(3)}
                </b>
              </span>
              <span>
                首 token 汇聚度：
                <b style={{ color: "var(--text)" }}>
                  {(attnSlice.head_stats.bos_mass * 100).toFixed(1)}%
                </b>
              </span>
              <span>
                前驱相邻占比：
                <b style={{ color: "var(--text)" }}>
                  {(attnSlice.head_stats.prev_mass * 100).toFixed(1)}%
                </b>
              </span>
              <span>
                自身占比：
                <b style={{ color: "var(--text)" }}>
                  {(attnSlice.head_stats.self_mass * 100).toFixed(1)}%
                </b>
              </span>
            </div>
          )}

          <ClickableEChart
            option={attnHeatOption}
            height={attnHeatmapHeight}
            onCellClick={(params) => {
              const qIdx = params?.data?.[1];
              if (typeof qIdx === "number" && qIdx >= 0 && qIdx < seqLen) {
                setSelectedPos(qIdx);
              }
            }}
          />
          <div className="mini" style={{ marginTop: 4 }}>
            行：查询 token (Query) · 列：被看的 token (Key) · 右上三角深暗区域为因果遮罩（不可见未来位置）· 点击任意格切换查询位置
          </div>
        </div>

        <div className="card">
          <h3>
            <span>
              「{selectedTokenDisplay}」(#{selectedPos}) 分配给前文的 Top 权重
            </span>
            <span className="r mini">
              L{selectedLayer} · H{selectedHead}
            </span>
          </h3>
          <EChart
            option={barOption}
            height={Math.max(150, attendedPairs.length * 22 + 34)}
          />

          <h3 style={{ marginTop: 12 }}>
            <span>
              层 L{selectedLayer} 的 {m.n_head} 个头 · 在 #{selectedPos} 处的注意力熵
            </span>
            <span className="r mini">点击切换头 · 越亮越集中</span>
          </h3>
          <div
            className="hgrid"
            style={{
              gridTemplateColumns: `repeat(${Math.min(m.n_head, 8)}, 1fr)`,
              marginBottom: 12,
            }}
          >
            {Array.from({ length: m.n_head }, (_, h) => {
              const ent = posLayerEntropies[h] ?? 0;
              const focus = Math.max(0, Math.min(1, 1 - ent / maxPosEnt));
              const light = Math.round(14 + focus * 38);
              return (
                <div
                  key={h}
                  className={`hcell ${h === selectedHead ? "sel" : ""}`}
                  style={{ background: `hsl(28, 78%, ${light}%)` }}
                  title={`L${selectedLayer} H${h} | 在位置 #${selectedPos} 的注意力熵=${ent.toFixed(
                    3
                  )}`}
                  onClick={() => setSelectedHead(h)}
                >
                  <span style={{ opacity: 0.7 }}>H{h}</span>
                  <span>{ent.toFixed(2)}</span>
                </div>
              );
            })}
          </div>

          <h3>
            <span>
              「{selectedTokenDisplay}」(#{selectedPos}) 跨层隐藏状态范数与被关注度
            </span>
          </h3>
          <EChart option={tokenLayerOption} height={175} />
        </div>
      </div>

      {/* 第二排：左 = 全局 Layer × Head 矩阵，右 = 逐层激活统计 */}
      <div className="grid g2" style={{ marginTop: 14 }}>
        <div className="card">
          <h3>
            <span>全模型层 × 头特征分布 ({m.n_layer} × {m.n_head})</span>
            <span className="r sel-row">
              <select
                value={headMetric}
                onChange={(e) => setHeadMetric(e.target.value as HeadMetricKey)}
              >
                <option value="norm_entropy">{headMetricLabels.norm_entropy}</option>
                <option value="bos_mass">{headMetricLabels.bos_mass}</option>
                <option value="prev_mass">{headMetricLabels.prev_mass}</option>
              </select>
            </span>
          </h3>
          <ClickableEChart
            option={lhOption}
            height={Math.min(340, Math.max(220, m.n_layer * 13 + 60))}
            onCellClick={(params) => {
              const h = params?.data?.[0];
              const l = params?.data?.[1];
              if (typeof l === "number" && typeof h === "number") {
                setSelectedLayer(l);
                setSelectedHead(h);
              }
            }}
          />
          <div className="mini" style={{ marginTop: 4 }}>
            白框标记当前选中的 (L{selectedLayer}, H{selectedHead}) · 点击任意格直接跳转查看该头的注意力热力图
          </div>
        </div>

        <div className="card">
          <h3>
            <span>逐层隐藏状态激活统计（embed → L{m.n_layer - 1}）</span>
            <span className="r mini">
              尖峰层：{peakMaxAbsLayer.name} (max_abs={fmtNum(peakMaxAbsLayer.max_abs, 2)})
            </span>
          </h3>
          <EChart
            option={layerActOption}
            height={Math.min(340, Math.max(220, m.n_layer * 13 + 60))}
          />
          <div className="mini" style={{ marginTop: 4 }}>
            可点击顶部图例单独开关曲线 · 观察深层 L2 范数增长趋势与异常激活尖峰 (Massive Activations)
          </div>
        </div>
      </div>

      {/* 第三排：生成步骤逐位 Top-K 候选概率 */}
      <div className="card" style={{ marginTop: 14 }}>
        <h3>
          <span>生成阶段逐位 Top-K 候选分布 ({overview.step_predictions.length} 步)</span>
          {overview.generated_text && (
            <span className="r mini">
              生成文本：<b style={{ color: "var(--text)" }}>{overview.generated_text}</b>
            </span>
          )}
        </h3>

        {overview.step_predictions.length === 0 ? (
          <div className="mini">
            本次探针未开启新 token 生成（max_new_tokens=0）或无逐步候选记录。
          </div>
        ) : (
          <div className="grid" style={{ gridTemplateColumns: "1fr 1.35fr" }}>
            <div>
              <div className="mini" style={{ marginBottom: 6 }}>
                点击生成步查看模型在该步输出前的 Top-K 候选概率：
              </div>
              <div className="chip-list">
                {overview.step_predictions.map((sp, idx) => {
                  const chosenTxt = (sp.chosen_text ?? "").replace(/\n/g, "↵") || "∅";
                  return (
                    <span
                      key={sp.step}
                      className={`chip ${idx === selectedStepIdx ? "on-p" : ""}`}
                      onClick={() => {
                        setSelectedStepIdx(idx);
                        const targetPos = overview.prompt_len + idx - 1;
                        if (targetPos >= 0 && targetPos < overview.tokens.length) {
                          setSelectedPos(targetPos);
                        }
                      }}
                    >
                      <span className="mini">步 {sp.step}</span>
                      <b>{chosenTxt}</b>
                    </span>
                  );
                })}
              </div>
            </div>

            {activeStepPred && (
              <div>
                <table>
                  <thead>
                    <tr>
                      <th>候选 Token</th>
                      <th className="num">Token ID</th>
                      <th className="num">Logit</th>
                      <th className="num">概率</th>
                      <th style={{ width: "36%" }}>分布占比</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeStepPred.candidates.map((c) => {
                      const isChosen = c.token_id === activeStepPred.chosen_id;
                      const disp = (c.text || "").replace(/\n/g, "↵") || "␣";
                      return (
                        <tr
                          key={c.token_id}
                          style={
                            isChosen
                              ? { background: "rgba(255, 159, 67, 0.09)" }
                              : undefined
                          }
                        >
                          <td style={{ fontFamily: "Consolas, monospace" }}>
                            <b>{disp}</b>{" "}
                            {isChosen && (
                              <span
                                style={{
                                  color: "var(--ok)",
                                  fontSize: 10,
                                  marginLeft: 4,
                                }}
                              >
                                ✓ 选中
                              </span>
                            )}
                          </td>
                          <td className="num mini">{c.token_id}</td>
                          <td className="num">{c.logit.toFixed(2)}</td>
                          <td className="num">{(c.prob * 100).toFixed(1)}%</td>
                          <td>
                            <div className="prob-bar-track">
                              <div
                                className="prob-bar-fill"
                                style={{
                                  width: `${Math.max(1, Math.min(100, c.prob * 100))}%`,
                                }}
                              />
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>

      {/* 底部认知边界常驻提示（P8 铁律） */}
      <div className="note warn" style={{ marginTop: 14 }}>
        <b>认知边界提示：</b>热力图与激活统计展示的是权重与激活的数值分布，不能单凭它断言模型为什么给出某个答案。若要验证某个上下文因素是否影响内部表征，请结合「改一个条件重跑」进行单变量对照实验。
      </div>

      {!embedded && run && (
        <div className="card" style={{ marginTop: 14 }}>
          <ProvenanceBar run={run} />
        </div>
      )}
    </div>
  );
}

export function InternalsView({
  runs,
  onNewProbeRun,
  onOpenRun,
  onCloneRun,
  onOpenCompareProbe,
}: {
  runs: RunRecord[];
  onNewProbeRun: () => void;
  onOpenRun: (rid: string) => void;
  onCloneRun: (run: RunRecord) => void;
  onOpenCompareProbe: (runIds: string[]) => void;
}) {
  const probeRuns = useMemo(
    () =>
      runs.filter(
        (r) => r.spec.source === "pytorch" && r.spec.kind === "inference"
      ),
    [runs]
  );
  const doneProbeRuns = useMemo(
    () => probeRuns.filter((r) => r.status.status === "done"),
    [probeRuns]
  );

  const [selectedRunId, setSelectedRunId] = useState<string>(
    () => doneProbeRuns[0]?.spec.id || probeRuns[0]?.spec.id || ""
  );

  useEffect(() => {
    if (
      !selectedRunId ||
      !probeRuns.some((r) => r.spec.id === selectedRunId)
    ) {
      setSelectedRunId(doneProbeRuns[0]?.spec.id || probeRuns[0]?.spec.id || "");
    }
  }, [probeRuns, doneProbeRuns, selectedRunId]);

  const activeRun = probeRuns.find((r) => r.spec.id === selectedRunId) || null;

  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 3 }}>
        <h1 style={{ margin: 0 }}>
          <span>注意力与层激活探针</span>
          <SourceBadge source="pytorch" kind="inference" />
        </h1>
        <div className="spacer" />
        {doneProbeRuns.length >= 2 && (
          <button
            className="btn sm"
            onClick={() =>
              onOpenCompareProbe(doneProbeRuns.slice(0, 3).map((r) => r.spec.id))
            }
          >
            🔬 多运行层激活对照 →
          </button>
        )}
        <button className="btn sm primary" onClick={onNewProbeRun}>
          ＋ 发起一次 PyTorch 内部探针
        </button>
      </div>
      <div className="sub">
        在独立 PyTorch 推理进程中通过 eager attention 与前向钩子实测每个 token 的注意力矩阵、多头熵与逐层隐藏状态激活
      </div>

      {probeRuns.length === 0 ? (
        <div className="card">
          <h3>还没有 PyTorch 内部探针运行记录</h3>
          <div className="note info" style={{ marginBottom: 12 }}>
            Latent Lab 坚持<b>「每张图都必须来自真实测得的运行记录，绝不用模拟数据冒充模型内部状态」</b>。点击下方按钮发起一次 PyTorch 内部探针，支持三种权重来源：
          </div>
          <div className="grid" style={{ gridTemplateColumns: "repeat(3, 1fr)", marginBottom: 14 }}>
            <div className="stat">
              <div style={{ fontWeight: 600, marginBottom: 4, color: "var(--torch)" }}>
                1. 按模型名自动拉取 / 读缓存
              </div>
              <div className="mini">
                支持 Qwen3-0.6B、Qwen2.5-0.5B-Instruct、GPT-2 等，内置国内 HF 镜像源加速配置，缓存后秒级复用。
              </div>
            </div>
            <div className="stat">
              <div style={{ fontWeight: 600, marginBottom: 4, color: "var(--torch)" }}>
                2. 本机权重文件夹直连
              </div>
              <div className="mini">
                直接指向本机已有的 config.json + safetensors 目录，支持一键校验层数、注意力头数与权重指纹。
              </div>
            </div>
            <div className="stat">
              <div style={{ fontWeight: 600, marginBottom: 4, color: "var(--torch)" }}>
                3. 工作台自训练快照（离线 1 秒）
              </div>
              <div className="mini">
                直接载入你在「小型训练实验」中保存的 snap_init / snap_best.pt，零网络依赖观察训练前后注意力演化。
              </div>
            </div>
          </div>
          <div className="note warn" style={{ marginBottom: 14 }}>
            <b>边界说明：</b>即使加载同名千问模型、输入相同提示词，PyTorch 探针数据也只属于该次 PyTorch 运行，绝不回贴到 Ollama 运行上；热力图展示的是数值分布，不等同于因果推理证明。
          </div>
          <button className="btn primary" onClick={onNewProbeRun}>
            ＋ 发起一次 PyTorch 内部探针
          </button>
        </div>
      ) : (
        <>
          <div
            className="card"
            style={{
              marginBottom: 14,
              display: "flex",
              alignItems: "center",
              gap: 10,
              flexWrap: "wrap",
              padding: "10px 14px",
            }}
          >
            <span className="mini">选择要探查的 PyTorch 推理运行：</span>
            <select
              value={selectedRunId}
              onChange={(e) => setSelectedRunId(e.target.value)}
              style={{ minWidth: 300 }}
            >
              {probeRuns.map((r) => (
                <option key={r.spec.id} value={r.spec.id}>
                  {r.spec.id} · {r.meta.label || r.spec.model?.name || r.spec.model?.model_ref} [
                  {r.status.status}]
                </option>
              ))}
            </select>
            {activeRun && <StatusBadge status={activeRun.status.status} />}
            {activeRun && activeRun.spec.input?.prompt && (
              <span
                className="mini"
                style={{
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                  maxWidth: 360,
                }}
              >
                提示词：{activeRun.spec.input.raw_prompt || activeRun.spec.input.prompt}
              </span>
            )}
          </div>

          {activeRun && activeRun.status.status !== "done" ? (
            <div className="card">
              <h3>
                <span>{activeRun.spec.id} 尚未生成完整探针快照</span>
                <StatusBadge status={activeRun.status.status} />
              </h3>
              {activeRun.status.status === "running" ||
              activeRun.status.status === "queued" ? (
                <div className="note info" style={{ marginBottom: 10 }}>
                  该探针运行正在后台加载权重或执行前向采集中，完成后本页将自动渲染注意力热力图与逐层激活。你也可以点下方按钮查看实时事件日志。
                </div>
              ) : (
                <div className="note bad" style={{ marginBottom: 10 }}>
                  运行未成功完成：{activeRun.status.error || activeRun.status.status}
                </div>
              )}
              <button className="btn" onClick={() => onOpenRun(activeRun.spec.id)}>
                查看运行实时状态与日志 →
              </button>
            </div>
          ) : (
            activeRun && (
              <ProbeInspector
                runId={activeRun.spec.id}
                run={activeRun}
                onCloneRun={onCloneRun}
                onOpenRun={onOpenRun}
              />
            )
          )}
        </>
      )}
    </div>
  );
}
