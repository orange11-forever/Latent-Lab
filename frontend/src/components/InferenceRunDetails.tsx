import { useMemo, useState } from "react";
import type {
  AggregateMetric, InferenceSummary, InferenceTrial, RunEvent, RunRecord,
} from "../types";
import { EChart } from "./EChart";
import { fmtSec, ProvenanceBar, StatusBadge } from "./Formatters";

interface TrialView extends InferenceTrial {
  chunks: RunEvent[];
  arrivalTimes: number[];
}

function measuredTrials(run: RunRecord, events: RunEvent[]): TrialView[] {
  const summary: InferenceSummary = run.summary;
  const legacy = run.spec.config.repetitions === undefined;
  const trials = new Map<number, TrialView>();
  for (const trial of summary.trials ?? []) {
    trials.set(trial.trial, { ...trial, chunks: [], arrivalTimes: [] });
  }
  if (!summary.trials && legacy) {
    trials.set(1, { ...summary, trial: 1, status: run.status.status, chunks: [], arrivalTimes: [] });
  }
  for (const event of events) {
    if (event.phase || !["start", "chunk", "final", "error"].includes(event.type)) continue;
    const id = event.trial ?? (legacy ? 1 : undefined);
    if (id === undefined) continue;
    const trial = trials.get(id) ?? { trial: id, status: "running", chunks: [], arrivalTimes: [] };
    if (event.type === "chunk") {
      trial.chunks.push(event);
    } else if (event.type === "final") {
      trial.status = "done";
      trial.client = { ...trial.client, wall_s: event.t };
    } else if (event.type === "error") {
      trial.status = event.status === "cancelled" || event.message === "用户取消" ? "cancelled" : "failed";
      trial.error = event.message;
      trial.client = { ...trial.client, wall_s: event.interrupted ? null : event.t };
    }
    trials.set(id, trial);
  }
  for (const trial of trials.values()) {
    const { chunks, arrivalTimes } = trial;
    const seen = new Set<number>();
    for (const chunk of chunks) {
      if (typeof chunk.arrival_id === "number") {
        if (seen.has(chunk.arrival_id)) continue;
        seen.add(chunk.arrival_id);
      }
      arrivalTimes.push(chunk.t);
    }
    if (arrivalTimes.length) {
      trial.client = {
        ...trial.client,
        ttft_s: arrivalTimes[0],
        chunks: arrivalTimes.length,
        wall_s: trial.status === "running" ? arrivalTimes[arrivalTimes.length - 1] : trial.client?.wall_s,
      };
    }
  }
  return [...trials.values()].sort((a, b) => a.trial - b.trial);
}

function speed(value?: number | null) {
  return value == null ? "—" : `${value.toFixed(1)} tok/s`;
}

const AGGREGATE_METRICS: { key: AggregateMetric; label: string; format: typeof fmtSec }[] = [
  { key: "ttft_s", label: "首分块延迟", format: fmtSec },
  { key: "wall_s", label: "客户端总耗时", format: fmtSec },
  { key: "eval_tok_per_s", label: "输出生成速度", format: speed },
];

function TrialAggregate({ aggregate }: { aggregate: NonNullable<InferenceSummary["aggregate"]> }) {
  return (
    <div style={{ overflowX: "auto" }}>
      <table aria-label="成功测量轮次的统计">
        <thead><tr>
          <th>指标</th><th className="num">有效轮数</th><th className="num">均值</th>
          <th className="num">中位数</th><th className="num">总体标准差</th>
          <th className="num">最小值</th><th className="num">最大值</th>
        </tr></thead>
        <tbody>{AGGREGATE_METRICS.map(({ key, label, format }) => {
          const stat = aggregate[key];
          if (!stat) return null;
          return <tr key={key}>
            <td>{label}</td><td className="num">{stat.n}</td>
            {(["mean", "median", "stddev", "min", "max"] as const).map((field) => (
              <td className="num" key={field}>{format(stat[field])}</td>
            ))}
          </tr>;
        })}</tbody>
      </table>
    </div>
  );
}

function warmupLabel(run: RunRecord, events: RunEvent[]) {
  if (!run.spec.config.warmup) return "";
  const stages = events.filter((event) => event.type === "warmup").map((event) => event.stage);
  if (stages.includes("done")) return "预热已完成";
  if (run.status.status === "failed" || run.status.status === "cancelled") return "预热未完成";
  return stages.includes("start") ? "正在预加载模型" : "等待预热";
}

export function InferenceRunDetails({ run, events }: { run: RunRecord; events: RunEvent[] }) {
  const summary: InferenceSummary = run.summary;
  const rows = useMemo(() => measuredTrials(run, events), [run, events]);
  const [selection, setSelection] = useState<number | "latest">("latest");
  const selected = rows.find((row) => row.trial === selection) ?? rows[rows.length - 1];
  const chunks = selected?.chunks ?? [];
  const text = chunks.filter((chunk) => chunk.channel === "response").map((chunk) => chunk.text).join("");
  const thinking = chunks.filter((chunk) => chunk.channel === "thinking").map((chunk) => chunk.text).join("");
  const server = selected?.server;
  const client = selected?.client;
  const derived = selected?.derived;
  const live = selected?.status === "running";
  const ollama = run.spec.source === "ollama";
  const warmup = warmupLabel(run, events);
  const formalCount = run.spec.config.repetitions ?? 1;
  const showRounds = run.spec.config.repetitions !== undefined || rows.length > 1;
  const responseTime = live ? "最近分块到达时间" : "客户端总耗时";

  const phases = [
    { name: "模型加载", value: server?.load_s, color: "#6b7a90" },
    { name: "处理输入", value: server?.prompt_eval_s, color: "#4c9aff" },
    { name: "生成输出", value: server?.eval_s, color: "#9b7bff" },
  ].filter((phase) => typeof phase.value === "number");
  const ratePoints: number[][] = [];
  const arrivalTimes = selected?.arrivalTimes ?? [];
  for (let index = 4; index < arrivalTimes.length; index++) {
    const interval = arrivalTimes[index] - arrivalTimes[index - 4];
    if (interval > 0) ratePoints.push([index + 1, +(4 / interval).toFixed(1)]);
  }

  const metrics = [
    ["首分块延迟 (TTFT)", fmtSec(client?.ttft_s), "客户端 · 首个内容分块"],
    [responseTime, fmtSec(client?.wall_s), "客户端 · 本轮流式请求"],
    ["流式分块数", client?.chunks ?? "—", "客户端 · 收到的内容分块"],
    ["输入 token 数", server?.prompt_eval_count ?? "—", ollama ? "Ollama · prompt_eval_count" : "usage.prompt_tokens"],
    ["输出 token 数", server?.eval_count ?? "—", ollama ? "Ollama · eval_count" : "usage.completion_tokens"],
    ["服务端总耗时", fmtSec(server?.total_s), "服务端"],
    ["模型加载耗时", fmtSec(server?.load_s), "服务端"],
    ["处理输入耗时", fmtSec(server?.prompt_eval_s), "服务端"],
    ["生成输出耗时", fmtSec(server?.eval_s), "服务端"],
    ["输入处理速度", speed(derived?.prompt_tok_per_s), "输入 token 数 ÷ 服务端输入耗时"],
    ["输出生成速度", speed(derived?.eval_tok_per_s), "输出 token 数 ÷ 服务端生成耗时"],
  ];

  return (
    <>
      {showRounds && (
        <section className="card" style={{ marginBottom: 14 }}>
          <h3 style={{ flexWrap: "wrap" }}>
            正式测量
            <span className="mini">{rows.filter((row) => row.status === "done").length} / {formalCount} 轮完成
              {warmup && ` · ${warmup}`}</span>
            {rows.length > 0 && (
              <label className="r mini">查看轮次
                <select aria-label="查看测量轮次" value={selection}
                  onChange={(event) => setSelection(event.target.value === "latest" ? "latest" : Number(event.target.value))}>
                  <option value="latest">跟随最新一轮</option>
                  {rows.map((row) => <option value={row.trial} key={row.trial}>第 {row.trial} 轮</option>)}
                </select>
              </label>
            )}
          </h3>
          {rows.length > 0 ? (
            <div style={{ overflowX: "auto" }}>
              <table aria-label="逐轮测量">
                <thead><tr><th>轮次</th><th>状态</th>
                  <th className="num">首分块延迟</th><th className="num">客户端用时</th>
                  <th className="num">输入 token</th><th className="num">输出 token</th>
                  <th className="num">输出生成速度</th>
                </tr></thead>
                <tbody>{rows.map((row) => (
                  <tr key={row.trial}>
                    <td><button type="button" className={`btn sm${row.trial === selected?.trial ? " primary" : ""}`}
                      aria-pressed={row.trial === selected?.trial} onClick={() => setSelection(row.trial)}>
                      第 {row.trial} 轮
                    </button></td>
                    <td><StatusBadge status={row.status} /></td>
                    <td className="num">{fmtSec(row.client?.ttft_s)}</td>
                    <td className="num">{fmtSec(row.client?.wall_s)}</td>
                    <td className="num">{row.server?.prompt_eval_count ?? "—"}</td>
                    <td className="num">{row.server?.eval_count ?? "—"}</td>
                    <td className="num">{speed(row.derived?.eval_tok_per_s)}</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          ) : <div className="mini">尚无正式测量记录</div>}
          {summary.aggregate && formalCount > 1 && (
            <div style={{ marginTop: 14 }}>
              <h3>成功轮次统计 <span className="mini">按各指标实际采集到的轮数计算</span></h3>
              <TrialAggregate aggregate={summary.aggregate} />
            </div>
          )}
        </section>
      )}
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 360px), 1fr))" }}>
        <section className="card">
          <h3>生成文本流 {selected && showRounds && <span className="r mini">第 {selected.trial} 轮</span>}</h3>
          <div className="gen" style={{ maxHeight: 420 }}>
            <div className="prompt"><b>提示词（{run.spec.input.prompt_chars ?? Array.from(run.spec.input.prompt ?? "").length} 字符）</b>
              {"\n"}{run.spec.input.prompt}</div>
            {thinking && <div className="think"><b>思考片段</b>{"\n"}{thinking}</div>}
            <span>{text || (live ? "生成中…" : selected ? "本轮没有回答文本" : "等待正式测量")}</span>
            {live && <span className="cursor" />}
          </div>
          {selected?.error && <p className="note bad" style={{ marginTop: 8 }}>{selected.error}</p>}
          <ProvenanceBar run={run} />
        </section>
        <section className="card">
          <h3>耗时与用量 {selected && showRounds && <span className="r mini">第 {selected.trial} 轮</span>}</h3>
          {phases.length > 0 && (
            <EChart height={100} option={{
              grid: { left: 16, right: 32, top: 30, bottom: 26 },
              tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
              legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
              xAxis: { type: "value", name: "秒", splitLine: { lineStyle: { color: "#1f2733" } } },
              yAxis: { type: "category", show: false, data: ["服务端阶段"] },
              series: phases.map((phase) => ({
                name: phase.name, type: "bar", stack: "time", data: [phase.value!],
                itemStyle: { color: phase.color },
              })),
            }} />
          )}
          <table aria-label="所选轮次的实测指标"><thead><tr>
            <th>指标</th><th className="num">数值</th><th>出处</th>
          </tr></thead><tbody>
            {metrics.map(([name, value, origin]) => (
              <tr key={name}><td>{name}</td><td className={value === "—" ? "num na" : "num"}>{value}</td>
                <td className="mini">{origin}</td></tr>
            ))}
          </tbody></table>
          <p className="mini" style={{ marginTop: 6 }}>— 表示本轮尚无该指标。{selected?.unavailable?.prompt_eval}</p>
          {selected?.unavailable?.internals && <p className="mini">{selected.unavailable.internals}</p>}
        </section>
      </div>
      <div className="grid g2" style={{ marginTop: 14 }}>
        <section className="card">
          <h3>分块到达速率 <span className="r mini">客户端 · 5 个分块的滑动窗口</span></h3>
          {ratePoints.length > 0 ? <EChart height={190} option={{
            grid: { left: 44, right: 54, top: 32, bottom: 28 }, tooltip: { trigger: "axis" },
            xAxis: { type: "value", name: "分块序号", splitLine: { lineStyle: { color: "#1f2733" } } },
            yAxis: { type: "value", name: "分块/秒", splitLine: { lineStyle: { color: "#1f2733" } } },
            series: [{ name: "分块/秒", type: "line", showSymbol: false, data: ratePoints,
              lineStyle: { width: 1.7, color: "#4c9aff" }, itemStyle: { color: "#4c9aff" } }],
          }} /> : <p className="mini">本轮尚无可计算速率的分块窗口</p>}
        </section>
        <section className="card">
          <h3>冻结的运行配置 (spec.json)</h3>
          <pre style={{ background: "var(--panel3)", padding: 10, borderRadius: 8,
            fontSize: 11, color: "var(--muted)", maxHeight: 190, overflow: "auto" }}>
            {JSON.stringify({ model: run.spec.model, config: run.spec.config,
              environment: run.spec.environment }, null, 2)}
          </pre>
        </section>
      </div>
    </>
  );
}
