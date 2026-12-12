import { useState } from "react";
import { api } from "../api";
import { InferenceRunForm } from "./InferenceRunForm";
import { TrainingRunForm } from "./TrainingRunForm";
import { ProbeRunForm } from "./ProbeRunForm";
import type { ExperimentMode, Question, RunRecord, RunSource, SystemStatus } from "../types";

const SHORT_PROMPT_SAMPLE =
  "请用三句话概括：为什么白天看到的天空是蓝色的，而傍晚太阳附近会偏红？";

const LONG_PROMPT_SAMPLE =
  `下面是一份关于实验方法与模型观测的研究笔记，请阅读全文后，用 4 条要点总结文中提到的核心原则，不要编造原文未提到的信息：

` +
  Array.from(
    { length: 14 },
    (_, i) =>
      `【第 ${i + 1} 节】在观察本地语言模型或神经网络训练过程时，最常见的误区是同时改动多个超参数却试图把结果归因给单一因素。例如，当我们同时修改上下文长度、采样温度与系统提示词时，输出分布与耗时的变化会混杂在一起。同理，在比较两次推理速度时，如果第一次运行包含了模型从磁盘加载到显存的冷启动开销，而第二次运行直接复用了驻留显存中的权重，总耗时就会产生系统性偏差。因此，每一次实验记录都应当把模型版本摘要、输入内容、采样或优化器参数、随机种子以及运行环境状态完整保存下来，并且把服务端原生统计与客户端外部计时明确区分开。`
  ).join("\n\n");


export function NewQuestionModal({
  onClose,
  onCreated,
}: {
  onClose: () => void;
  onCreated: (q: Question) => void;
}) {
  const [title, setTitle] = useState("");
  const [hypothesis, setHypothesis] = useState("");
  const [variable, setVariable] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!title.trim()) return;
    setBusy(true);
    setErr("");
    try {
      const q = await api.createQuestion({ title, hypothesis, variable });
      onCreated(q);
    } catch (ex: any) {
      setErr(ex.message || String(ex));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h3 style={{ fontSize: 15, marginBottom: 6 }}>＋ 提出一个新问题</h3>
        <div className="sub">
          先写下问题、猜想和准备改动的唯一变量，再在它下面跑对照实验。
        </div>
        <div className="chip-list" style={{ marginBottom: 12 }}>
          <span
            className="chip"
            onClick={() => {
              setTitle("同一个千问模型处理短文和长文，时间主要花在处理输入还是生成输出？");
              setHypothesis(
                "提示词变长几十倍后，处理输入的耗时占比会显著上升，但短回复下生成输出仍是主要耗时。"
              );
              setVariable("提示词长度（短文 vs 长文）");
            }}
          >
            示例 1：短文 vs 长文耗时（Ollama）
          </span>
          <span
            className="chip"
            onClick={() => {
              setTitle("只改变代词前的因果语境，中高层注意力头对候选人名的权重会随之转移吗？");
              setHypothesis(
                "部分中高层注意力头在查询代词「他」时，会对因果上合理的先行词分配更高注意力权重。"
              );
              setVariable("提示词中的因果子句（借伞原因）");
            }}
          >
            示例 2：指代消歧注意力对照（PyTorch 探针）
          </span>
          <span
            className="chip"
            onClick={() => {
              setTitle("只把学习率从 1e-3 提高到 1e-2，损失下降更快还是开始震荡？");
              setHypothesis("1e-2 前期下降更快，但中后期会出现损失震荡与梯度尖峰。");
              setVariable("学习率 (lr)");
            }}
          >
            示例 3：学习率对照（PyTorch 训练）
          </span>
        </div>

        <form onSubmit={submit}>
          <div className="field">
            <label>问题标题 *</label>
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="例如：学习率翻 10 倍会让训练更快收敛还是开始震荡？"
              required
            />
          </div>
          <div className="field">
            <label>我的猜想（跑实验前的判断）</label>
            <textarea
              rows={3}
              value={hypothesis}
              onChange={(e) => setHypothesis(e.target.value)}
              placeholder="跑实验之前先写下预期，避免事后合理化…"
            />
          </div>
          <div className="field">
            <label>准备改变的那个条件（控制变量）</label>
            <input
              value={variable}
              onChange={(e) => setVariable(e.target.value)}
              placeholder="例如：学习率 lr / 提示词长度 / 对话模板开关"
            />
          </div>
          {err && (
            <div role="alert" className="note bad" style={{ marginBottom: 10 }}>
              {err}
            </div>
          )}
          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
            <button type="button" className="btn" onClick={onClose}>
              取消
            </button>
            <button type="submit" className="btn primary" disabled={busy || !title.trim()}>
              {busy ? "创建中…" : "创建问题"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

function resolveInitialTab(
  cloneFrom?: RunRecord | null,
  defaultSource?: RunSource | ExperimentMode
): ExperimentMode {
  if (cloneFrom) {
    if (cloneFrom.spec.source !== "pytorch") return "ollama";
    if (cloneFrom.spec.kind === "inference") return "pytorch-probe";
    return "pytorch-train";
  }
  if (defaultSource === "ollama" || defaultSource === "openai_compatible") return "ollama";
  if (defaultSource === "pytorch-probe") return "pytorch-probe";
  if (defaultSource === "pytorch-train" || defaultSource === "pytorch") {
    return "pytorch-train";
  }
  return "ollama";
}

export function NewRunModal({
  system,
  questions,
  defaultQuestionId,
  defaultSource,
  defaultModel,
  cloneFrom,
  onClose,
  onStarted,
}: {
  system: SystemStatus | null;
  questions: Question[];
  defaultQuestionId?: string | null;
  defaultSource?: RunSource | ExperimentMode;
  defaultModel?: string;
  cloneFrom?: RunRecord | null;
  onClose: () => void;
  onStarted: (run: RunRecord) => void;
}) {
  const [tab, setTab] = useState<ExperimentMode>(() =>
    resolveInitialTab(cloneFrom, defaultSource)
  );
  const [questionId, setQuestionId] = useState<string>(
    cloneFrom?.meta.question_id || defaultQuestionId || ""
  );
  const [label, setLabel] = useState<string>("");

  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const [checkingBackend, setCheckingBackend] = useState(true);

  async function launch(start: () => Promise<RunRecord>) {
    setBusy(true);
    setErr("");
    try {
      onStarted(await start());
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : String(ex));
    } finally {
      setBusy(false);
    }
  }

  const labelPlaceholder =
    tab === "ollama"
      ? "例如：短文 34 字 / 长文 2600 字"
      : tab === "pytorch-probe"
      ? "例如：Qwen2.5-0.5B 指代消歧探针"
      : "例如：lr=1e-2 对照组";

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h3 style={{ fontSize: 15, marginBottom: 6 }}>
          {cloneFrom
            ? `基于 ${cloneFrom.spec.id} 发起对照运行（只改一个条件）`
            : "▶ 发起一次新运行"}
        </h3>
        <div className="sub">
          每次运行只属于一条独立数据链路，运行开始后配置即冻结存档。
        </div>

        {!cloneFrom ? (
          <div className="tabs">
            <button
              type="button"
              className={tab === "ollama" ? "on-o" : ""}
              onClick={() => setTab("ollama")}
            >
              外部推理测量
            </button>
            <button
              type="button"
              className={tab === "pytorch-probe" ? "on-p" : ""}
              onClick={() => setTab("pytorch-probe")}
            >
              🟧 PyTorch 内部探针（注意力与激活）
            </button>
            <button
              type="button"
              className={tab === "pytorch-train" ? "on-p" : ""}
              onClick={() => setTab("pytorch-train")}
            >
              🟧 PyTorch 小型训练实验
            </button>
          </div>
        ) : (
          <div className="note info" style={{ marginBottom: 12 }}>
            当前克隆模式：
            <b>
              {tab === "ollama"
                ? "外部推理测量"
                : tab === "pytorch-probe"
                ? "🟧 PyTorch 内部探针（注意力与激活）"
                : "🟧 PyTorch 小型训练实验"}
            </b>
            （沿用 {cloneFrom.spec.id} 的配置）
          </div>
        )}

        <div className="grid g2">
          <div className="field">
            <label>挂在哪个问题下（推荐关联以便对照）</label>
            <select value={questionId} onChange={(e) => setQuestionId(e.target.value)}>
              <option value="">（暂不关联问题）</option>
              {questions.map((q) => (
                <option key={q.id} value={q.id}>
                  {q.id} · {q.title}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>本次运行标签（留空将自动生成）</label>
            <input
              value={label}
              onChange={(e) => setLabel(e.target.value)}
              placeholder={labelPlaceholder}
            />
          </div>
        </div>


        <InferenceRunForm active={tab === "ollama"}
          cloneFrom={cloneFrom?.spec.source === "pytorch" ? undefined : cloneFrom}
          defaultBackend={defaultSource === "openai_compatible" ? "openai_compatible" : "ollama"}
          initialOllama={system?.ollama} defaultModel={defaultModel}
          samples={{ short: SHORT_PROMPT_SAMPLE, long: LONG_PROMPT_SAMPLE }}
          onExample={setLabel} questionId={questionId} label={label} launch={launch}
          onChecking={setCheckingBackend} />


        <ProbeRunForm active={tab === "pytorch-probe"} cloneFrom={cloneFrom} system={system}
          questionId={questionId} label={label} launch={launch} setErr={setErr} />
        <TrainingRunForm active={tab === "pytorch-train"} cloneFrom={cloneFrom} system={system}
          questionId={questionId} label={label} launch={launch} setLabel={setLabel} />
        {err && (
          <div className="note bad" style={{ marginBottom: 10 }}>
            {err}
          </div>
        )}
        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
          <button type="button" className="btn" onClick={onClose}>
            取消
          </button>
          <button type="submit" form={tab === "ollama" ? "new-inference-run" : tab}
            className="btn primary" disabled={busy || (tab === "ollama" && checkingBackend)}>
            {busy ? "启动中…" : "开始运行"}
          </button>
        </div>
      </div>
    </div>
  );
}
