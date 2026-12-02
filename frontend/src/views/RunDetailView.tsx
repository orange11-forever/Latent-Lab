import { useEffect, useState } from "react";
import { api } from "../api";
import { EChart } from "../components/EChart";
import { InferenceRunDetails } from "../components/InferenceRunDetails";
import { TrainingReplay } from "../components/TrainingReplay";
import {
  fmtNum,
  fmtSec,
  ProvenanceBar,
  snapshotMeasurements,
  SourceBadge,
  StatusBadge,
} from "../components/Formatters";
import type { Question, RunEvent, RunRecord } from "../types";
import { ProbeInspector } from "./InternalsView";

export function RunDetailView({
  runId,
  questions,
  onBack,
  onCloneRun,
  onStartSweep,
  onOpenQuestion,
  onRefreshGlobal,
}: {
  runId: string;
  questions: Question[];
  onBack: () => void;
  onCloneRun: (run: RunRecord) => void;
  onStartSweep: (run: RunRecord) => void;
  onOpenQuestion: (qid: string) => void;
  onRefreshGlobal: () => void;
}) {
  const [run, setRun] = useState<RunRecord | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [selectedSnapIdx, setSelectedSnapIdx] = useState<number>(0);
  const [loadError, setLoadError] = useState("");
  const [cancelError, setCancelError] = useState<{ id: string; message: string } | null>(null);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    let alive = true;
    let offset = 0;
    let timer: ReturnType<typeof setTimeout>;
    setRun(null);
    setEvents([]);
    setSelectedSnapIdx(0);
    setLoadError("");
    setCancelError(null);

    async function poll() {
      try {
        const update = await api.pollEvents(runId, offset);
        if (!alive) return;
        offset = update.next_offset;
        if (update.events.length) setEvents((prev) => [...prev, ...update.events]);
        setRun((prev) => prev && ({
          ...prev, status: update.status, summary: update.summary ?? prev.summary,
        }));
        if (!["queued", "running", "stalled"].includes(update.status.status)) {
          const finalRun = await api.getRun(runId);
          if (!alive) return;
          setRun(finalRun);
          setEvents(finalRun.events ?? []);
          onRefreshGlobal();
          return;
        }
      } catch {
        // Resume from the last received offset after a transient connection failure.
      }
      if (alive) timer = setTimeout(poll, 400);
    }

    api.getRun(runId).then((record) => {
      if (!alive) return;
      setRun(record);
      setEvents(record.events ?? []);
      offset = record.next_offset ?? 0;
      if (["queued", "running", "stalled"].includes(record.status.status)) timer = setTimeout(poll, 400);
    }).catch((error: Error) => {
      if (alive) setLoadError(error.message);
    });

    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [runId, reload]);

  if (loadError) return <div className="note bad">{loadError}{" "}
    <button className="btn sm" onClick={() => setReload((value) => value + 1)}>重试</button></div>;
  if (!run || run.spec.id !== runId) {
    return <div className="card">加载运行记录 {runId}…</div>;
  }

  const isRunning =
    ["running", "queued", "stalled"].includes(run.status.status);

  async function handleCancel() {
    if (!run) return;
    const id = run.spec.id;
    setCancelError(null);
    try {
      const updated = await api.cancelRun(id);
      setRun((prev) => (prev?.spec.id === id ? { ...prev, status: updated.status } : prev));
      onRefreshGlobal();
    } catch (error) {
      setCancelError({ id, message: error instanceof Error ? error.message : String(error) });
    }
  }

  async function handleAssignQuestion(qid: string) {
    if (!run) return;
    const res = await api.patchRun(run.spec.id, {
      question_id: qid || null,
    });
    setRun((prev) => (prev ? { ...prev, meta: res.meta } : prev));
    onRefreshGlobal();
  }

  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 6 }}>
        <button className="btn sm" onClick={onBack}>
          ← 返回
        </button>
        <h1 style={{ margin: 0 }}>
          <span>{run.spec.id}</span>
          <SourceBadge source={run.spec.source} kind={run.spec.kind} />
          <span>{run.meta.label || run.spec.model?.name || run.spec.model?.model_ref}</span>
          <StatusBadge status={run.status.status} />
        </h1>
        <div className="spacer" />
        <select
          value={run.meta.question_id || ""}
          onChange={(e) => handleAssignQuestion(e.target.value)}
          title="关联到研究问题"
        >
          <option value="">未关联问题</option>
          {questions.map((q) => (
            <option key={q.id} value={q.id}>
              关联：{q.id} · {q.title.slice(0, 22)}
            </option>
          ))}
        </select>
        {run.meta.question_id && (
          <button
            className="btn sm"
            onClick={() => onOpenQuestion(run.meta.question_id!)}
          >
            打开所属问题
          </button>
        )}
        <a
          className="btn sm"
          href={api.getRunExportZipUrl(run.spec.id, true)}
          download
          title="导出包含冻结配置、事件流与快照产物的自包含实验包 (.zip)"
        >
          ↓ 导出 (.zip)
        </a>
        <button
          className="btn sm"
          onClick={() => onStartSweep(run)}
          title="固定该次运行的其余配置，仅对单个参数批量取多个候选值串行扫参"
        >
          ⇄ 单变量扫参
        </button>
        <button className="btn sm primary" onClick={() => onCloneRun(run)}>
          改一个条件重跑
        </button>
        {isRunning && (
          <button className="btn sm danger" onClick={handleCancel}>
            终止运行
          </button>
        )}
      </div>

      <div className="sub">
        创建于 {run.spec.created_at} · 配置已冻结只读（保存在 data/runs/{run.spec.id}/）
      </div>

      {run.status.status === "stalled" && (
        <div className="note warn" style={{ marginBottom: 12 }}>
          {run.status.stall_reason || "长时间未收到心跳"}。已落盘的数据仍可正常查看；你可以继续等待，或点击右上角「终止运行」。
        </div>
      )}
      {isRunning && cancelError?.id === runId && (
        <div className="note warn" role="alert" style={{ marginBottom: 12 }}>{cancelError.message}</div>
      )}
      {run.status.error && (
        <div className="note bad" style={{ marginBottom: 12 }}>
          运行中断原因：{run.status.error}（中断前已写入事件流的数据全部保留在下方图表中）
        </div>
      )}

      {run.spec.source !== "pytorch" ? (
        <InferenceRunDetails key={run.spec.id} run={run} events={events} />
      ) : run.spec.kind === "inference" ? (
        <TorchProbeRunBody run={run} events={events} />
      ) : (
        <TorchRunBody
          run={run}
          events={events}
          selectedSnapIdx={selectedSnapIdx}
          onSelectSnap={setSelectedSnapIdx}
        />
      )}
    </div>
  );
}

function TorchProbeRunBody({
  run,
  events,
}: {
  run: RunRecord;
  events: RunEvent[];
}) {
  const isRunning =
    run.status.status === "running" || run.status.status === "queued";
  const isDone = run.status.status === "done";
  const chunks = events.filter((e) => e.type === "chunk");
  const streamedText = chunks.map((c) => c.text || "").join("");
  const stageEvents = events.filter(
    (e) => e.message || e.stage || e.type === "start" || e.type === "status" || e.type === "progress"
  );

  if (isDone) {
    return (
      <>
        <ProbeInspector runId={run.spec.id} run={run} embedded />

        <div className="grid g2" style={{ marginTop: 14 }}>
          <div className="card">
            <h3>探针阶段耗时与数据出处</h3>
            <table>
              <thead>
                <tr>
                  <th>阶段指标</th>
                  <th className="num">实测数值</th>
                  <th>数据出处</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>权重与分词器加载耗时 (load_s)</td>
                  <td className="num">{fmtSec(run.summary?.load_s ?? run.summary?.timing?.load_s)}</td>
                  <td>
                    <SourceBadge source="pytorch" kind="inference" /> 子进程计时
                  </td>
                </tr>
                <tr>
                  <td>生成阶段耗时 (generate_s)</td>
                  <td className="num">{fmtSec(run.summary?.generate_s ?? run.summary?.timing?.generate_s)}</td>
                  <td>
                    <SourceBadge source="pytorch" kind="inference" /> 子进程计时
                  </td>
                </tr>
                <tr>
                  <td>注意力与激活前向提取耗时 (probe_forward_s)</td>
                  <td className="num">{fmtSec(run.summary?.probe_forward_s ?? run.summary?.timing?.probe_forward_s)}</td>
                  <td>
                    <SourceBadge source="pytorch" kind="inference" /> eager forward
                  </td>
                </tr>
                <tr>
                  <td>总耗时 (total_s)</td>
                  <td className="num">{fmtSec(run.summary?.total_s ?? run.summary?.timing?.total_s)}</td>
                  <td className="mini">端到端合计</td>
                </tr>
              </tbody>
            </table>
            <ProvenanceBar run={run} />
          </div>

          <div className="card">
            <h3>冻结的运行配置 (spec.json)</h3>
            <pre
              style={{
                background: "var(--panel3)",
                padding: 10,
                borderRadius: 8,
                fontSize: 11,
                color: "var(--muted)",
                maxHeight: 220,
                overflow: "auto",
              }}
            >
              {JSON.stringify(
                {
                  model: run.spec.model,
                  input: run.spec.input,
                  config: run.spec.config,
                  capture: run.spec.capture,
                  environment: run.spec.environment,
                },
                null,
                2
              )}
            </pre>
          </div>
        </div>
      </>
    );
  }

  return (
    <div className="grid g-main">
      <div className="card">
        <h3>
          <span>PyTorch 内部探针实时进展</span>
          <span className="r">
            <StatusBadge status={run.status.status} />
          </span>
        </h3>
        <div className="gen" style={{ maxHeight: 360 }}>
          <div className="prompt">
            <b>输入提示词：</b>
            {"\n"}
            {run.spec.input?.raw_prompt || run.spec.input?.prompt}
          </div>
          {stageEvents.length > 0 && (
            <div className="think">
              <b>子进程阶段日志：</b>
              {stageEvents.map((ev, idx) => (
                <div key={idx}>
                  [{ev.t?.toFixed(2)}s] {ev.stage ? `${ev.stage}: ` : ""}
                  {ev.message || ev.type}
                </div>
              ))}
            </div>
          )}
          <span>
            {streamedText ||
              (isRunning
                ? "正在加载权重并执行 eager attention 前向钩子采集（首次拉取模型可能需要下载时间）…"
                : "（探针未产出文本）")}
          </span>
          {isRunning && (
            <span
              className="cursor"
              style={{ background: "var(--torch)" }}
            />
          )}
        </div>
        {run.stdout_tail && !isRunning && (
          <pre
            style={{
              marginTop: 10,
              background: "var(--panel3)",
              padding: 10,
              borderRadius: 8,
              fontSize: 11,
              color: "var(--muted)",
              maxHeight: 160,
              overflow: "auto",
            }}
          >
            {run.stdout_tail}
          </pre>
        )}
        <ProvenanceBar run={run} />
      </div>

      <div className="card">
        <h3>冻结的探针配置 (spec.json)</h3>
        <pre
          style={{
            background: "var(--panel3)",
            padding: 10,
            borderRadius: 8,
            fontSize: 11,
            color: "var(--muted)",
            maxHeight: 340,
            overflow: "auto",
          }}
        >
          {JSON.stringify(
            {
              model: run.spec.model,
              input: run.spec.input,
              config: run.spec.config,
              capture: run.spec.capture,
            },
            null,
            2
          )}
        </pre>
      </div>
    </div>
  );
}


function TorchRunBody({
  run,
  events,
  selectedSnapIdx,
  onSelectSnap,
}: {
  run: RunRecord;
  events: RunEvent[];
  selectedSnapIdx: number;
  onSelectSnap: (idx: number) => void;
}) {
  const startEv = events.find((e) => e.type === "start");
  const stepEvs = events.filter((e) => e.type === "step");
  const lrEvents = events.filter((e) =>
    (e.type === "step" || e.type === "lr") && typeof e.step === "number" && typeof e.lr === "number"
  );
  const valEvs = events.filter((e) => e.type === "val");
  const paramEvs = events.filter((e) => e.type === "param");
  const snapEvs = snapshotMeasurements(run, events.filter((e) => e.type === "snapshot"), valEvs);

  const lossOption = {
    grid: { left: 48, right: 18, top: 28, bottom: 28 },
    tooltip: { trigger: "axis" as const },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "value" as const,
      name: "步",
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    yAxis: {
      type: "value" as const,
      name: "Loss",
      scale: true,
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    series: [
      {
        name: "训练 Loss",
        type: "line" as const,
        showSymbol: false,
        data: stepEvs.map((e) => [e.step, e.loss]),
        lineStyle: { width: 1.8, color: "#ff6b8b" },
        itemStyle: { color: "#ff6b8b" },
      },
      {
        name: "验证 Loss",
        type: "line" as const,
        showSymbol: true,
        symbolSize: 5,
        data: valEvs.map((e) => [e.step, e.val_loss]),
        lineStyle: { width: 1.7, type: "dashed" as const, color: "#36c5a0" },
        itemStyle: { color: "#36c5a0" },
      },
      {
        name: "关键快照",
        type: "scatter" as const,
        symbol: "diamond",
        symbolSize: 10,
        data: snapEvs
          .filter((s) => typeof s.loss === "number")
          .map((s) => [s.step, s.loss, s.tag]),
        itemStyle: { color: "#f5c04a" },
      },
    ],
  };

  const gradOption = {
    grid: { left: 52, right: 18, top: 26, bottom: 28 },
    tooltip: { trigger: "axis" as const },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "value" as const,
      name: "步",
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    yAxis: {
      type: "log" as const,
      name: "L2 范数",
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    series: [
      {
        name: "总梯度范数 (裁剪前)",
        type: "line" as const,
        showSymbol: false,
        data: stepEvs
          .filter((e) => (e.grad_norm ?? 0) > 0)
          .map((e) => [e.step, e.grad_norm]),
        lineStyle: { width: 1.6, color: "#ff9f43" },
        itemStyle: { color: "#ff9f43" },
      },
    ],
  };

  const paramOption = {
    grid: { left: 52, right: 18, top: 26, bottom: 28 },
    tooltip: { trigger: "axis" as const },
    legend: { top: 0, textStyle: { color: "#8a95a5", fontSize: 11 } },
    xAxis: {
      type: "value" as const,
      name: "步",
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    yAxis: {
      type: "value" as const,
      scale: true,
      splitLine: { lineStyle: { color: "#1f2733" } },
    },
    series: [
      {
        name: "距初始参数距离 ||θ - θ₀||₂",
        type: "line" as const,
        showSymbol: false,
        data: paramEvs.map((e) => [e.step, e.dist_from_init]),
        lineStyle: { width: 1.8, color: "#b18cff" },
        itemStyle: { color: "#b18cff" },
      },
      {
        name: "区间参数更新量 ||Δθ||₂",
        type: "line" as const,
        showSymbol: false,
        data: paramEvs.map((e) => [e.step, e.update_norm]),
        lineStyle: { width: 1.5, color: "#4c9aff" },
        itemStyle: { color: "#4c9aff" },
      },
    ],
  };

  // 各层梯度热力图
  const layerNames =
    startEv?.layer_groups ||
    Object.keys(stepEvs[0]?.layers || {});
  const heatData: [number, number, number][] = [];
  let maxHeat = 0.5;
  stepEvs.forEach((ev, xIdx) => {
    layerNames.forEach((ln, yIdx) => {
      const val = ev.layers?.[ln];
      if (typeof val !== "number" || !Number.isFinite(val)) return;
      maxHeat = Math.max(maxHeat, Math.min(val, 15));
      heatData.push([xIdx, yIdx, +val.toFixed(4)]);
    });
  });

  const heatOption = {
    grid: { left: 68, right: 18, top: 14, bottom: 32 },
    tooltip: {
      position: "top" as const,
      renderMode: "richText" as const,
      formatter: (p: any) => {
        const stepNum = stepEvs[p.data[0]]?.step;
        const lname = layerNames[p.data[1]];
        return `步 ${stepNum} · ${lname}\n梯度范数 ${p.data[2]}`;
      },
    },
    xAxis: {
      type: "category" as const,
      data: stepEvs.map((e) => String(e.step)),
      axisLabel: { color: "#5b6676" },
    },
    yAxis: {
      type: "category" as const,
      data: layerNames,
      axisLabel: { color: "#8a95a5", fontSize: 11 },
    },
    visualMap: {
      min: 0,
      max: maxHeat,
      show: false,
      inRange: {
        color: ["#141b26", "#254b7c", "#4c9aff", "#ff9f43", "#ff5d6c"],
      },
      outOfRange: { color: "#ff5d6c" },
    },
    series: [
      {
        type: "heatmap" as const,
        data: heatData,
      },
    ],
  };

  const activeSnap = snapEvs[Math.min(selectedSnapIdx, Math.max(0, snapEvs.length - 1))];

  return (
    <>
      <div className="grid" style={{ gridTemplateColumns: "repeat(4, 1fr)", marginBottom: 14 }}>
        <div className="stat">
          <div className="mini">参数总量</div>
          <div className="big">
            {startEv?.params ? `${(startEv.params / 1e6).toFixed(2)} M` : "—"}
          </div>
        </div>
        <div className="stat">
          <div className="mini">当前步 / 总步数</div>
          <div className="big">
            {run.summary?.last_step ?? 0} / {run.spec.config?.steps}
          </div>
        </div>
        <div className="stat">
          <div className="mini">最低训练 / 验证 Loss</div>
          <div className="big" style={{ color: "#36c5a0" }}>
            {fmtNum(run.summary?.min_loss)} / {fmtNum(run.summary?.min_val_loss)}
          </div>
        </div>
        <div className="stat">
          <div className="mini">梯度范数峰值</div>
          <div className="big" style={{ color: "#ff9f43" }}>
            {fmtNum(run.summary?.max_grad_norm, 2)}
          </div>
        </div>
      </div>

      <div className="grid g2">
        <div className="card">
          <h3>损失曲线（训练 Loss / 验证 Loss / 快照点）</h3>
          <EChart option={lossOption} height={240} />
        </div>
        <div className="card">
          <h3>总梯度范数（对数坐标）</h3>
          <EChart option={gradOption} height={240} />
        </div>
      </div>

      <div className="grid g2" style={{ marginTop: 14 }}>
        <div className="card">
          <h3>各层梯度范数热力图（随训练步变化）</h3>
          <EChart option={heatOption} height={230} />
        </div>
        <div className="card">
          <h3>参数变化幅度（更新步长与距初始权重距离）</h3>
          <EChart option={paramOption} height={230} />
        </div>
      </div>

      {lrEvents.length > 0 && (
        <section className="card" style={{ marginTop: 14 }}>
          <h3>优化器实际学习率
            <span className="r mini">{run.spec.config.lr_schedule ?? "constant"}</span>
          </h3>
          <EChart height={165} option={{
            grid: { left: 74, right: 34, top: 20, bottom: 28 },
            tooltip: { trigger: "axis" },
            xAxis: { type: "value", name: "步", splitLine: { lineStyle: { color: "#1f2733" } } },
            yAxis: { type: "value", scale: true, axisLabel: {
              formatter: (value: number) => value === 0 ? "0" : value.toExponential(1),
            }, splitLine: { lineStyle: { color: "#1f2733" } } },
            series: [{ name: "学习率", type: "line", showSymbol: lrEvents.length === 1,
              data: lrEvents.map((event) => [event.step!, event.lr!]),
              itemStyle: { color: "#ff9f43" }, lineStyle: { width: 1.7 } }],
          }} />
        </section>
      )}
      <TrainingReplay key={run.spec.id} run={{ ...run, events }} />

      <div className="grid g2" style={{ marginTop: 14 }}>
        <div className="card">
          <h3>
            <span>关键步骤权重快照 ({snapEvs.length})</span>
            <span className="r mini">各步权重的可用性见训练演化回放</span>
          </h3>
          {snapEvs.length === 0 ? (
            <div className="mini">暂无快照</div>
          ) : (
            <>
              <div className="chip-list" style={{ marginBottom: 10 }}>
                {snapEvs.map((s, idx) => (
                  <span
                    key={`${s.tag}-${s.step}-${idx}`}
                    className={`chip ${idx === selectedSnapIdx ? "on" : ""}`}
                    onClick={() => onSelectSnap(idx)}
                  >
                    ◆ {s.tag} @ 步 {s.step}
                  </span>
                ))}
              </div>
              {activeSnap?.layer_stats && (
                <table>
                  <thead>
                    <tr>
                      <th>层组</th>
                      <th className="num">均值 (mean)</th>
                      <th className="num">标准差 (std)</th>
                      <th className="num">权重 L2 范数</th>
                      <th className="num">最大绝对值</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(activeSnap.layer_stats).map(([ln, st]) => (
                      <tr key={ln}>
                        <td>{ln}</td>
                        <td className="num">{fmtNum(st?.mean, 4)}</td>
                        <td className="num">{fmtNum(st?.std, 4)}</td>
                        <td className="num">{fmtNum(st?.l2, 2)}</td>
                        <td className="num">{fmtNum(st?.max_abs, 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </>
          )}
        </div>

        <div className="card">
          <h3>训练过程中的模型采样输出演变</h3>
          <div style={{ maxHeight: 240, overflowY: "auto" }}>
            {valEvs.map((v) => (
              <div
                key={v.step}
                style={{
                  borderBottom: "1px solid var(--border)",
                  padding: "6px 0",
                  fontSize: 12,
                }}
              >
                <div className="mini">
                  步 {v.step} · val_loss={fmtNum(v.val_loss)}
                </div>
                <div style={{ color: "var(--text)", whiteSpace: "pre-wrap" }}>
                  {v.sample}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 14 }}>
        <ProvenanceBar run={run} />
      </div>
    </>
  );
}
