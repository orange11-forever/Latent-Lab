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
import type { Question, RunRecord } from "../types";

export function DashboardView({
  runs,
  questions,
  onOpenRun,
  onOpenQuestion,
  onNewRun,
  onNewQuestion,
}: {
  runs: RunRecord[];
  questions: Question[];
  onOpenRun: (rid: string) => void;
  onOpenQuestion: (qid: string) => void;
  onNewRun: (source?: "ollama" | "pytorch") => void;
  onNewQuestion: () => void;
}) {
  const latestOllama = runs.find((r) => r.spec.source === "ollama") || null;
  const latestTorch = runs.find((r) => r.spec.source === "pytorch") || null;

  const [ollamaDetail, setOllamaDetail] = useState<RunRecord | null>(null);
  const [torchDetail, setTorchDetail] = useState<RunRecord | null>(null);

  useEffect(() => {
    if (!latestOllama) {
      setOllamaDetail(null);
      return;
    }
    let alive = true;
    const load = () =>
      api.getRun(latestOllama.spec.id).then((d) => {
        if (alive) setOllamaDetail(d);
      });
    load();
    if (latestOllama.status.status === "running" || latestOllama.status.status === "queued") {
      const iv = setInterval(load, 500);
      return () => {
        alive = false;
        clearInterval(iv);
      };
    }
    return () => {
      alive = false;
    };
  }, [latestOllama?.spec.id, latestOllama?.status.status]);

  useEffect(() => {
    if (!latestTorch) {
      setTorchDetail(null);
      return;
    }
    let alive = true;
    const load = () =>
      api.getRun(latestTorch.spec.id).then((d) => {
        if (alive) setTorchDetail(d);
      });
    load();
    if (latestTorch.status.status === "running" || latestTorch.status.status === "queued") {
      const iv = setInterval(load, 600);
      return () => {
        alive = false;
        clearInterval(iv);
      };
    }
    return () => {
      alive = false;
    };
  }, [latestTorch?.spec.id, latestTorch?.status.status]);

  return (
    <div>
      <h1>仪表盘</h1>
      <div className="sub">
        当前运行状态、实时曲线与实验记录 · 点击任意卡片可下钻查看详情或发起单变量对照
      </div>

      <div className="grid g-main">
        {/* 左侧：最新 Ollama 推理 */}
        <div className="card">
          <h3>
            <SourceBadge source="ollama" />
            <span>
              推理观察{" "}
              {ollamaDetail ? `· ${ollamaDetail.spec.model?.name}` : ""}
            </span>
            <span className="r">
              {ollamaDetail ? (
                <>
                  <StatusBadge status={ollamaDetail.status.status} />
                  <button
                    className="btn sm"
                    onClick={() => onOpenRun(ollamaDetail.spec.id)}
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

          {!ollamaDetail ? (
            <div className="note info">
              还没有 Ollama 推理记录。点击右上角「▶ 新运行」选择通义千问模型（如{" "}
              <b>qwen3:4b</b> 或 <b>qwen3.5</b>），即可逐字观察生成与阶段耗时。
            </div>
          ) : (
            <OllamaLiveCard run={ollamaDetail} />
          )}
        </div>

        {/* 右侧：最新 PyTorch 训练 */}
        <div className="card">
          <h3>
            <SourceBadge source="pytorch" />
            <span>
              训练观察{" "}
              {torchDetail ? `· ${torchDetail.meta.label || torchDetail.spec.model?.name}` : ""}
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
                <button className="btn sm" onClick={() => onNewRun("pytorch")}>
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
                      <SourceBadge source={r.spec.source} />
                    </td>
                    <td>{r.meta.label || r.spec.model?.name}</td>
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

function OllamaLiveCard({ run }: { run: RunRecord }) {
  const evs = run.events || [];
  const chunks = evs.filter((e) => e.type === "chunk");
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
        <div className="prompt">提示词：{run.spec.input?.prompt}</div>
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
            Ollama 接口统计（服务端报告）
          </div>
          {sv ? (
            <div className="kv">
              <span className="k">加载耗时</span>
              <span className="v">{fmtSec(sv.load_s)}</span>
              <span className="m">Ollama 报告</span>
              <span className="k">输入处理</span>
              <span className="v">
                {sv.prompt_eval_count ?? "—"} tok / {fmtSec(sv.prompt_eval_s)}
              </span>
              <span className="m">Ollama 报告</span>
              <span className="k">输出生成</span>
              <span className="v">
                {sv.eval_count ?? "—"} tok ·{" "}
                {dv.eval_tok_per_s ? `${dv.eval_tok_per_s.toFixed(1)} tok/s` : fmtSec(sv.eval_s)}
              </span>
              <span className="m">Ollama 报告</span>
            </div>
          ) : (
            <div className="kv">
              <span className="k">加载 / 输入 / 输出统计</span>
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
