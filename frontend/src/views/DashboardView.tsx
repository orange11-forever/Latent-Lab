import { useEffect, useState } from "react";
import { api } from "../api";
import { EChart } from "../components/EChart";
import {
  ConclusionBadge,
  fmtNum,
  fmtSec,
  ProvenanceBar,
  SourceBadge,
  StatusBadge,
} from "../components/Formatters";
import type { ExperimentMode, Question, RunRecord, SweepRecord } from "../types";

export function DashboardView({
  runs,
  questions,
  sweeps = [],
  onOpenRun,
  onOpenQuestion,
  onOpenInternals,
  onOpenSweeps,
  onOpenNewSweep,
  onOpenImport,
  onNewRun,
  onNewQuestion,
}: {
  runs: RunRecord[];
  questions: Question[];
  sweeps?: SweepRecord[];
  onOpenRun: (rid: string) => void;
  onOpenQuestion: (qid: string) => void;
  onOpenInternals?: () => void;
  onOpenSweeps?: (sid?: string) => void;
  onOpenNewSweep?: (baselineRunId?: string | null) => void;
  onOpenImport?: () => void;
  onNewRun: (source?: "ollama" | "pytorch" | ExperimentMode) => void;
  onNewQuestion: () => void;
}) {
  const latestExternal = runs.find((r) => r.spec.source !== "pytorch" && r.spec.kind === "inference") || null;
  const latestTorchTrain =
    runs.find((r) => r.spec.source === "pytorch" && r.spec.kind !== "inference") ||
    null;
  const latestProbe =
    runs.find((r) => r.spec.source === "pytorch" && r.spec.kind === "inference") ||
    null;

  const [inferenceDetail, setInferenceDetail] = useState<RunRecord | null>(null);
  const [torchDetail, setTorchDetail] = useState<RunRecord | null>(null);

  useEffect(() => {
    if (!latestExternal) {
      setInferenceDetail(null);
      return;
    }
    let alive = true;
    const load = () =>
      api.getRun(latestExternal.spec.id).then((d) => {
        if (alive) setInferenceDetail(d);
      });
    load();
    if (
      latestExternal.status.status === "running" ||
      latestExternal.status.status === "queued"
    ) {
      const iv = setInterval(load, 500);
      return () => {
        alive = false;
        clearInterval(iv);
      };
    }
    return () => {
      alive = false;
    };
  }, [latestExternal?.spec.id, latestExternal?.status.status]);

  useEffect(() => {
    if (!latestTorchTrain) {
      setTorchDetail(null);
      return;
    }
    let alive = true;
    const load = () =>
      api.getRun(latestTorchTrain.spec.id).then((d) => {
        if (alive) setTorchDetail(d);
      });
    load();
    if (
      latestTorchTrain.status.status === "running" ||
      latestTorchTrain.status.status === "queued"
    ) {
      const iv = setInterval(load, 600);
      return () => {
        alive = false;
        clearInterval(iv);
      };
    }
    return () => {
      alive = false;
    };
  }, [latestTorchTrain?.spec.id, latestTorchTrain?.status.status]);

  return (
    <div>
      <h1>仪表盘</h1>
      <div className="sub">
        当前运行状态、实时曲线与模型内部探针 · 点击任意卡片可下钻查看详情或发起单变量对照
      </div>

      <div className="grid g-main">
        {/* 左侧：最新外部推理 */}
        <div className="card">
          <h3>
            {inferenceDetail && <SourceBadge source={inferenceDetail.spec.source} />}
            <span>
              推理观察{" "}
              {inferenceDetail ? `· ${inferenceDetail.spec.model?.name}` : ""}
            </span>
            <span className="r">
              {inferenceDetail ? (
                <>
                  <StatusBadge status={inferenceDetail.status.status} />
                  <button
                    className="btn sm"
                    onClick={() => onOpenRun(inferenceDetail.spec.id)}
                  >
                    详情 →
                  </button>
                </>
              ) : (
                <button className="btn sm" onClick={() => onNewRun("ollama")}>
                  ＋ 跑一次推理
                </button>
              )}
            </span>
          </h3>

          {!inferenceDetail ? (
            <div className="note info">
              还没有推理记录。新建一次推理，选择服务和模型后即可观察生成过程。
            </div>
          ) : (
            <InferenceLiveCard run={inferenceDetail} />
          )}
        </div>

        {/* 右侧：最新 PyTorch 训练 */}
        <div className="card">
          <h3>
            <SourceBadge source="pytorch" kind="training" />
            <span>
              训练观察{" "}
              {torchDetail
                ? `· ${torchDetail.meta.label || torchDetail.spec.model?.name}`
                : ""}
            </span>
            <span className="r">
              {torchDetail ? (
                <>
                  <StatusBadge
                    status={torchDetail.status.status}
                    detail={
                      torchDetail.summary?.last_step
                        ? `步 ${torchDetail.summary.last_step}/${torchDetail.spec.config?.steps}`
                        : undefined
                    }
                  />
                  <button
                    className="btn sm"
                    onClick={() => onOpenRun(torchDetail.spec.id)}
                  >
                    详情 →
                  </button>
                </>
              ) : (
                <button
                  className="btn sm"
                  onClick={() => onNewRun("pytorch-train")}
                >
                  ＋ 跑一次训练
                </button>
              )}
            </span>
          </h3>

          {!torchDetail ? (
            <div className="note info">
              还没有 PyTorch 训练记录。点击右上角「▶ 新运行」启动小型字符级 Transformer 训练，实时观察损失与梯度变化。
            </div>
          ) : (
            <TorchLiveCard run={torchDetail} />
          )}
        </div>
      </div>

      {/* 中间栏：PyTorch 内部探针（注意力热力图与层激活）快捷入口 */}
      <div className="card" style={{ marginTop: 14 }}>
        <h3>
          <SourceBadge source="pytorch" kind="inference" />
          <span>
            模型内部探针（注意力热力图 · 多头熵 · 逐层激活）
            {latestProbe
              ? ` · 最新 ${latestProbe.spec.id} (${
                  latestProbe.meta.label ||
                  latestProbe.spec.model?.name ||
                  latestProbe.spec.model?.model_ref
                })`
              : ""}
          </span>
          <span className="r">
            {latestProbe && <StatusBadge status={latestProbe.status.status} />}
            {onOpenInternals && (
              <button className="btn sm" onClick={onOpenInternals}>
                ▦ 打开注意力与激活视图 →
              </button>
            )}
            <button
              className="btn sm primary"
              onClick={() => onNewRun("pytorch-probe")}
            >
              ＋ 发起内部探针
            </button>
          </span>
        </h3>

        {!latestProbe ? (
          <div className="mini">
            支持通过 HF 镜像拉取千问/GPT-2、读取本机权重目录或直接加载上方训练实验保存的{" "}
            <code>snap_*.pt</code> 快照，在独立 PyTorch 进程中实测每个 token 的注意力分布与隐藏层激活。
          </div>
        ) : (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              flexWrap: "wrap",
            }}
          >
            <div className="mini" style={{ flex: 1, minWidth: 260 }}>
              提示词：
              <span style={{ color: "var(--text)" }}>
                {latestProbe.spec.input?.raw_prompt || latestProbe.spec.input?.prompt}
              </span>
              {latestProbe.summary?.generated_text ? (
                <>
                  {" "}
                  · 生成：
                  <span style={{ color: "var(--torch)" }}>
                    {latestProbe.summary.generated_text}
                  </span>
                </>
              ) : null}
            </div>
            <div className="mini" style={{ display: "flex", gap: 14 }}>
              {latestProbe.summary?.total_len ? (
                <span>序列长度 {latestProbe.summary.total_len} tok</span>
              ) : null}
              {latestProbe.summary?.timing?.probe_forward_s !== undefined ? (
                <span>
                  探针前向 {fmtSec(latestProbe.summary.timing.probe_forward_s)}
                </span>
              ) : null}
              <a
                href={`#${latestProbe.spec.id}`}
                style={{ color: "var(--torch)" }}
                onClick={(e) => {
                  e.preventDefault();
                  onOpenRun(latestProbe.spec.id);
                }}
              >
                下钻该次探针详情 →
              </a>
            </div>
          </div>
        )}
      </div>

      {/* 单变量批量扫参与离线实验包快捷栏 (v0.4) */}
      <div className="card" style={{ marginTop: 14 }}>
        <h3>
          <span>⇄ 单变量批量扫参与离线实验包</span>
          <span className="r">
            {onOpenImport && (
              <button className="btn sm" onClick={onOpenImport}>
                ↑ 导入实验包 (.zip)
              </button>
            )}
            {onOpenSweeps && sweeps.length > 0 && (
              <button className="btn sm" onClick={() => onOpenSweeps(sweeps[0]?.id)}>
                查看全部扫参 ({sweeps.length}) →
              </button>
            )}
            {onOpenNewSweep && (
              <button
                className="btn sm primary"
                onClick={() => onOpenNewSweep(runs[0]?.spec.id || null)}
              >
                ＋ 新建单变量扫参
              </button>
            )}
          </span>
        </h3>
        {sweeps.length === 0 ? (
          <div className="mini">
            选定任意一次基准运行后，可指定单个参数（如学习率、批大小、温度或最大长度）依次串行跑完多组候选值，自动生成参数敏感度曲线并支持导出离线 `.zip` 实验包。
          </div>
        ) : (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              flexWrap: "wrap",
            }}
          >
            <div className="mini" style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <SourceBadge source={sweeps[0].source} kind={sweeps[0].kind} />
              <strong style={{ color: "var(--text)" }}>{sweeps[0].title}</strong>
              <span>
                完成 {sweeps[0].items.filter((i) => i.status === "done").length}/
                {sweeps[0].items.length}
              </span>
              <StatusBadge
                status={sweeps[0].status === "pending" ? "queued" : sweeps[0].status}
              />
            </div>
            {onOpenSweeps && (
              <a
                href={`#${sweeps[0].id}`}
                style={{ color: "var(--ollama)", fontSize: 12 }}
                onClick={(e) => {
                  e.preventDefault();
                  onOpenSweeps(sweeps[0].id);
                }}
              >
                打开参数敏感度汇总曲线 →
              </a>
            )}
          </div>
        )}
      </div>

      {/* 下半屏：最近的问题 + 运行历史 */}
      <div className="grid g-main" style={{ marginTop: 14 }}>
        <div className="card">
          <h3>
            <span>研究问题与猜想</span>
            <span className="r">
              <button className="btn sm" onClick={onNewQuestion}>
                ＋ 新问题
              </button>
            </span>
          </h3>
          {questions.length === 0 ? (
            <div className="mini" style={{ padding: "12px 0" }}>
              暂未创建问题。点击「＋ 新问题」写下你的第一个模型猜想。
            </div>
          ) : (
            questions.slice(0, 6).map((q) => (
              <div
                key={q.id}
                className="q-item"
                onClick={() => onOpenQuestion(q.id)}
              >
                <div className="t">{q.title}</div>
                <div className="meta">
                  <span>{q.id}</span>
                  {q.sources?.includes("ollama") && <SourceBadge source="ollama" />}
                  {q.sources?.includes("openai_compatible") && <SourceBadge source="openai_compatible" />}
                  {q.sources?.includes("pytorch") && <SourceBadge source="pytorch" />}
                  <span>{q.run_count || 0} 次运行</span>
                  {q.variable && <span>变量：{q.variable}</span>}
                  <span style={{ marginLeft: "auto" }}>
                    <ConclusionBadge conclusion={q.conclusion} />
                  </span>
                </div>
              </div>
            ))
          )}
        </div>

        <div className="card">
          <h3>
            <span>最近运行记录</span>
            <span className="r mini">共 {runs.length} 次</span>
          </h3>
          {runs.length === 0 ? (
            <div className="mini" style={{ padding: "12px 0" }}>
              暂无运行记录。
            </div>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>编号</th>
                  <th>来源</th>
                  <th>标签 / 模型</th>
                  <th>状态</th>
                </tr>
              </thead>
              <tbody>
                {runs.slice(0, 8).map((r) => (
                  <tr
                    key={r.spec.id}
                    className="clickable"
                    onClick={() => onOpenRun(r.spec.id)}
                  >
                    <td>{r.spec.id}</td>
                    <td>
                      <SourceBadge source={r.spec.source} kind={r.spec.kind} />
                    </td>
                    <td>
                      {r.meta.label || r.spec.model?.name || r.spec.model?.model_ref}
                    </td>
                    <td>
                      <StatusBadge status={r.status.status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}

function InferenceLiveCard({ run }: { run: RunRecord }) {
  const evs = run.events || [];
  const latest = run.summary?.trials?.at(-1)?.trial ?? 1;
  const chunks = evs.filter((e) => e.type === "chunk" && (e.trial ?? 1) === latest);
  const native = run.spec.source === "ollama";
  const respText = chunks
    .filter((c) => c.channel === "response")
    .map((c) => c.text)
    .join("");
  const thinkText = chunks
    .filter((c) => c.channel === "thinking")
    .map((c) => c.text)
    .join("");
  const sv = run.summary?.server;
  const cl = run.summary?.client;
  const dv = run.summary?.derived || {};
  const isRunning = run.status.status === "running" || run.status.status === "queued";

  return (
    <>
      <div className="gen">
        <div className="prompt">{(run.spec.config.repetitions ?? 1) > 1 && `第 ${latest} 轮 · `}提示词：{run.spec.input?.prompt}</div>
        {thinkText && (
          <div className="think">
            <b>思考片段：</b>
            {thinkText}
          </div>
        )}
        <span>{respText || (isRunning ? "等待首个分块返回…" : "（无生成文本）")}</span>
        {isRunning && <span className="cursor" />}
      </div>

      {run.status.error && (
        <div className="note bad" style={{ marginTop: 8 }}>
          {run.status.error}
        </div>
      )}

      <div className="grid g2" style={{ marginTop: 10 }}>
        <div>
          <div className="mini" style={{ marginBottom: 4 }}>
            工作台计时（客户端测得）
          </div>
          <div className="kv">
            <span className="k">首分块延迟</span>
            <span className="v">{fmtSec(cl?.ttft_s)}</span>
            <span className="m">客户端测得</span>
            <span className="k">已接收分块</span>
            <span className="v">{cl?.chunks ?? 0}</span>
            <span className="m">流式计数</span>
            <span className="k">总墙钟耗时</span>
            <span className="v">{fmtSec(cl?.wall_s)}</span>
            <span className="m">客户端测得</span>
          </div>
        </div>
        <div>
          <div className="mini" style={{ marginBottom: 4 }}>
            {native ? "Ollama 计时与 token 计数" : "OpenAI 兼容服务的 token 计数"}
          </div>
          {sv ? (
            <div className="kv">
              {native && <>
                <span className="k">加载耗时</span>
                <span className="v">{fmtSec(sv.load_s)}</span>
                <span className="m">服务端</span>
              </>}
              <span className="k">输入处理</span>
              <span className="v">
                {sv.prompt_eval_count ?? "—"} tok {native && ` / ${fmtSec(sv.prompt_eval_s)}`}
              </span>
              <span className="m">服务端</span>
              <span className="k">输出生成</span>
              <span className="v">
                {sv.eval_count ?? "—"} tok {native && ` · ${dv.eval_tok_per_s ? `${dv.eval_tok_per_s.toFixed(1)} tok/s` : fmtSec(sv.eval_s)}`}
              </span>
              <span className="m">服务端</span>
            </div>
          ) : (
            <div className="kv">
              <span className="k">推理统计</span>
              <span className="v na">
                {isRunning ? "生成结束后返回…" : "未返回"}
              </span>
              <span className="m">服务端</span>
            </div>
          )}
        </div>
      </div>

      <ProvenanceBar run={run} />
    </>
  );
}

function TorchLiveCard({ run }: { run: RunRecord }) {
  const evs = run.events || [];
  const stepEvs = evs.filter((e) => e.type === "step");
  const valEvs = evs.filter((e) => e.type === "val");

  const option = {
    grid: { left: 44, right: 14, top: 18, bottom: 26 },
    tooltip: { trigger: "axis" as const },
    legend: {
      top: 0,
      right: 4,
      textStyle: { color: "#8a95a5", fontSize: 11 },
    },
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
        lineStyle: { width: 1.6, type: "dashed" as const, color: "#36c5a0" },
        itemStyle: { color: "#36c5a0" },
      },
    ],
  };

  return (
    <>
      <EChart option={option} height={190} />
      <div className="grid g2" style={{ marginTop: 6 }}>
        <div className="stat">
          <div className="mini">最新训练损失 / 最低损失</div>
          <div className="big" style={{ color: "#ff6b8b" }}>
            {fmtNum(run.summary?.last_loss)} / {fmtNum(run.summary?.min_loss)}
          </div>
        </div>
        <div className="stat">
          <div className="mini">梯度范数峰值</div>
          <div className="big">{fmtNum(run.summary?.max_grad_norm, 2)}</div>
        </div>
      </div>
      {run.status.error && (
        <div className="note warn" style={{ marginTop: 8 }}>
          {run.status.error}
        </div>
      )}
      <ProvenanceBar run={run} />
    </>
  );
}
