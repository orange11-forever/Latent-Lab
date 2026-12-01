import { useEffect, useState } from "react";
import type { EChartsOption } from "echarts";
import { req } from "../api";
import type { RunRecord } from "../types";
import { EChart } from "./EChart";

interface Checkpoint {
  id: string;
  step: number;
  tags: string[];
  available: boolean;
  reason: string | null;
}

interface ReplayIndex {
  checkpoints: Checkpoint[];
  n_layer: number;
  n_head: number;
  input_text: string;
}

interface ReplayFrame {
  before: Checkpoint;
  after: Checkpoint;
  layer: number;
  head: number;
  tokens: { id: number; text: string }[];
  weight_deltas: { name: string; l2: number }[];
  attention: { before: number[][]; after: number[][]; delta: number[][] };
}

function checkpointLabel(point: Checkpoint) {
  return [`第 ${point.step} 步`, ...point.tags].join(" · ");
}

function AttentionMap({ frame, view }: { frame: ReplayFrame; view: keyof ReplayFrame["attention"] }) {
  const delta = view === "delta";
  const labels = frame.tokens.map((t, i) => `${i} ${t.text.replace(/\n/g, "↵").replace(/ /g, "␣")}`);
  const cells = frame.attention[view].flatMap((row, q) => row.map((value, k) => [k, q, value]));
  const scale = delta ? Math.max(0.000001, ...cells.map((cell) => Math.abs(cell[2]))) : 1;
  const option: EChartsOption = {
    grid: { top: 12, right: 12, bottom: 58, left: 38 },
    tooltip: {
      trigger: "item", renderMode: "richText",
      formatter: (p) => {
        const [k, q, value] = (Array.isArray(p) ? p[0] : p).value as number[];
        return `查询 ${labels[q]} → 键 ${labels[k]}\n${delta ? "权重变化" : "权重"} ${value.toFixed(5)}`;
      },
    },
    xAxis: { type: "category", data: labels, axisLabel: { fontSize: 9, rotate: 45 } },
    yAxis: { type: "category", inverse: true, data: labels, axisLabel: { fontSize: 9 } },
    visualMap: {
      show: false, min: delta ? -scale : 0, max: scale,
      inRange: { color: delta ? ["#559eed", "#202732", "#f2a95d"] : ["#141b26", "#695243", "#ffb469"] },
    },
    series: [{ type: "heatmap", data: cells }],
  };
  return (
    <figure>
      <figcaption>{delta
        ? `注意力变化（目标 − 基准） · 本帧色阶 ±${scale.toPrecision(2)}`
        : checkpointLabel(frame[view])}</figcaption>
      <EChart option={option} height={232} />
    </figure>
  );
}

export function TrainingReplay({ run }: { run: RunRecord }) {
  const [index, setIndex] = useState<ReplayIndex | null>(null);
  const [baselineId, setBaselineId] = useState("");
  const [targetId, setTargetId] = useState("");
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState<ReplayFrame | null>(null);
  const [indexError, setIndexError] = useState("");
  const [frameError, setFrameError] = useState("");
  const path = `/api/runs/${run.spec.id}/replay`;
  const snapshotCount = (run.events || []).filter((e) => e.type === "snapshot").length;

  useEffect(() => {
    const aborter = new AbortController();
    req<ReplayIndex>(path, { signal: aborter.signal })
      .then((data) => { setIndex(data); setIndexError(""); })
      .catch((e: Error) => { if (!aborter.signal.aborted) setIndexError(e.message); });
    return () => aborter.abort();
  }, [path, snapshotCount, run.status.status]);

  const available = (index?.checkpoints || []).filter((p) => p.available);
  const before = available.slice(0, -1).find((p) => p.id === baselineId) || available[0];
  const targets = available.filter((p) => before && p.step > before.step);
  const after = targets.find((p) => p.id === targetId) || targets[targets.length - 1];
  const beforeId = before?.id;
  const afterId = after?.id;
  const targetIndex = targets.findIndex((p) => p.id === afterId);
  const nextId = targets[targetIndex + 1]?.id;

  useEffect(() => {
    setFrame(null);
    setFrameError("");
    if (!beforeId || !afterId) return;
    const params = new URLSearchParams({ before: beforeId, after: afterId, layer: String(layer), head: String(head) });
    const aborter = new AbortController();
    req<ReplayFrame>(`${path}/compare?${params}`, { signal: aborter.signal })
      .then(setFrame)
      .catch((e: Error) => {
        if (!aborter.signal.aborted) { setFrameError(e.message); setPlaying(false); }
      });
    return () => aborter.abort();
  }, [path, beforeId, afterId, layer, head]);

  const current = frame?.before.id === beforeId && frame?.after.id === afterId &&
    frame?.layer === layer && frame?.head === head ? frame : null;
  useEffect(() => {
    if (!playing || !current) return;
    if (!nextId) { setPlaying(false); return; }
    const timer = window.setTimeout(() => setTargetId(nextId), 1200);
    return () => window.clearTimeout(timer);
  }, [playing, current, nextId]);

  const missing = index?.checkpoints.filter((p) => !p.available) || [];
  return (
    <section className="card replay" aria-label="训练演化回放">
      <h3>训练演化回放</h3>
      {indexError ? <div className="note bad">{indexError}</div> : !index ? (
        <div className="mini">正在读取快照…</div>
      ) : targets.length === 0 ? (
        <div className="mini">已保留 {available.length} 个步骤的权重，至少需要两个不同步骤才能回放。</div>
      ) : (
        <>
          <div className="replay-controls">
            <label>基准快照
              <select value={beforeId} onChange={(e) => { setPlaying(false); setBaselineId(e.target.value); }}>
                {available.slice(0, -1).map((p) => <option key={p.id} value={p.id}>{checkpointLabel(p)}</option>)}
              </select>
            </label>
            <label>目标快照
              <select value={afterId} onChange={(e) => { setPlaying(false); setTargetId(e.target.value); }}>
                {targets.map((p) => <option key={p.id} value={p.id}>{checkpointLabel(p)}</option>)}
              </select>
            </label>
            <button className="btn sm" disabled={targetIndex <= 0}
              onClick={() => { setPlaying(false); setTargetId(targets[targetIndex - 1].id); }}>上一帧</button>
            <button className="btn sm" disabled={!nextId}
              onClick={() => { setPlaying(false); if (nextId) setTargetId(nextId); }}>下一帧</button>
            <button className="btn sm" disabled={targets.length < 2} onClick={() => {
              if (!playing && !nextId) setTargetId(targets[0].id);
              setPlaying(!playing);
            }}>{playing ? "暂停" : "连续播放"}</button>
          </div>
          <div className="replay-input"><b>固定输入</b> <code>{index.input_text}</code></div>
          {frameError && <div className="note bad" role="alert">{frameError}</div>}
          {current ? (
            <div className="replay-weights">
              <h4>逐层权重变化 <small>‖目标 − 基准‖₂</small></h4>
              <EChart height={166} option={{
                grid: { left: 52, right: 18, top: 12, bottom: 36 },
                tooltip: { trigger: "axis", renderMode: "richText" },
                xAxis: { type: "category", data: current.weight_deltas.map((p) => p.name) },
                yAxis: { type: "value", splitLine: { lineStyle: { color: "#262e3a" } } },
                series: [{ type: "bar", barMaxWidth: 36, itemStyle: { color: "#da9a5c" },
                  data: current.weight_deltas.map((p) => p.l2) }],
              }} />
            </div>
          ) : !frameError && <div className="mini" role="status">正在读取权重并计算差异…</div>}
          <div className="replay-controls">
            <h4>跨步注意力</h4>
            <label>层 <select value={layer} onChange={(e) => setLayer(Number(e.target.value))}>
              {Array.from({ length: index.n_layer }, (_, i) => <option key={i} value={i}>L{i}</option>)}
            </select></label>
            <label>头 <select value={head} onChange={(e) => setHead(Number(e.target.value))}>
              {Array.from({ length: index.n_head }, (_, i) => <option key={i} value={i}>H{i}</option>)}
            </select></label>
          </div>
          {current && <>
            <div className="replay-maps">
              {(["before", "after", "delta"] as const).map((view) => <AttentionMap key={view} view={view} frame={current} />)}
            </div>
            <div className="mini">纵轴为查询位置，横轴为键位置。两张权重图共用 0–1 色阶。差值图中蓝色表示减少，橙色表示增加。</div>
          </>}
        </>
      )}
      {missing.length > 0 && <details className="mini"><summary>不可用的快照（{missing.length}）</summary>
        {missing.map((p) => <div key={p.id}>第 {p.step} 步 · {p.reason}</div>)}
      </details>}
    </section>
  );
}
