import { useState } from "react";
import { api } from "../api";
import type { Question, RunRecord, SystemStatus } from "../types";

const SHORT_PROMPT_SAMPLE =
  "请用三句话概括：为什么白天看到的天空是蓝色的，而傍晚太阳附近会偏红？";

const LONG_PROMPT_SAMPLE = `下面是一份关于实验方法与模型观测的研究笔记，请阅读全文后，用 4 条要点总结文中提到的核心原则，不要编造原文未提到的信息：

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
              setHypothesis("提示词变长几十倍后，处理输入的耗时占比会显著上升，但短回复下生成输出仍是主要耗时。");
              setVariable("提示词长度（短文 vs 长文）");
            }}
          >
            示例 1：短文 vs 长文耗时（Ollama）
          </span>
          <span
            className="chip"
            onClick={() => {
              setTitle("只把学习率从 1e-3 提高到 1e-2，损失下降更快还是开始震荡？");
              setHypothesis("1e-2 前期下降更快，但中后期会出现损失震荡与梯度尖峰。");
              setVariable("学习率 (lr)");
            }}
          >
            示例 2：学习率对照（PyTorch）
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
              placeholder="例如：学习率 lr / 提示词长度 / 采样温度"
            />
          </div>
          {err && <div className="note bad" style={{ marginBottom: 10 }}>{err}</div>}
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
  defaultSource?: "ollama" | "pytorch";
  defaultModel?: string;
  cloneFrom?: RunRecord | null;
  onClose: () => void;
  onStarted: (run: RunRecord) => void;
}) {
  const initSource = cloneFrom?.spec.source || defaultSource || "ollama";
  const [source, setSource] = useState<"ollama" | "pytorch">(initSource);
  const [questionId, setQuestionId] = useState<string>(
    cloneFrom?.meta.question_id || defaultQuestionId || ""
  );
  const [label, setLabel] = useState<string>("");

  // Ollama 状态
  const models = system?.ollama.models || [];
  const fallbackModel =
    (cloneFrom?.spec.source === "ollama" ? cloneFrom.spec.model?.name : "") ||
    defaultModel ||
    models.find((m) => m.name.includes("qwen3:4b"))?.name ||
    models.find((m) => m.name.includes("qwen"))?.name ||
    models[0]?.name ||
    "qwen3:4b";

  const [ollamaModel, setOllamaModel] = useState<string>(fallbackModel);
  const [prompt, setPrompt] = useState<string>(
    cloneFrom?.spec.source === "ollama"
      ? cloneFrom.spec.input?.prompt || ""
      : SHORT_PROMPT_SAMPLE
  );
  const [systemPrompt, setSystemPrompt] = useState<string>(
    cloneFrom?.spec.source === "ollama" ? cloneFrom.spec.input?.system || "" : ""
  );
  const [temperature, setTemperature] = useState<string>(
    String(cloneFrom?.spec.config?.options?.temperature ?? 0.7)
  );
  const [numPredict, setNumPredict] = useState<string>(
    String(cloneFrom?.spec.config?.options?.num_predict ?? 256)
  );
  const [numCtx, setNumCtx] = useState<string>(
    String(cloneFrom?.spec.config?.options?.num_ctx ?? 8192)
  );
  const [ollamaSeed, setOllamaSeed] = useState<string>(
    String(cloneFrom?.spec.config?.options?.seed ?? 42)
  );
  const [thinkMode, setThinkMode] = useState<string>(
    cloneFrom?.spec.config?.think === true
      ? "true"
      : cloneFrom?.spec.config?.think === false
      ? "false"
      : "false"
  );

  // PyTorch 训练状态
  const [datasetId, setDatasetId] = useState<string>(
    cloneFrom?.spec.source === "pytorch"
      ? cloneFrom.spec.input?.dataset_id || "classical_cn"
      : "classical_cn"
  );
  const [customText, setCustomText] = useState<string>("");
  const [lr, setLr] = useState<string>(
    String(cloneFrom?.spec.source === "pytorch" ? cloneFrom.spec.config?.lr ?? 0.001 : 0.001)
  );
  const [steps, setSteps] = useState<string>(
    String(cloneFrom?.spec.source === "pytorch" ? cloneFrom.spec.config?.steps ?? 600 : 600)
  );
  const [batchSize, setBatchSize] = useState<string>(
    String(cloneFrom?.spec.source === "pytorch" ? cloneFrom.spec.config?.batch_size ?? 64 : 64)
  );
  const [blockSize, setBlockSize] = useState<string>(
    String(cloneFrom?.spec.source === "pytorch" ? cloneFrom.spec.config?.block_size ?? 128 : 128)
  );
  const [nLayer, setNLayer] = useState<string>(
    String(cloneFrom?.spec.source === "pytorch" ? cloneFrom.spec.model?.n_layer ?? 4 : 4)
  );
  const [nHead, setNHead] = useState<string>(
    String(cloneFrom?.spec.source === "pytorch" ? cloneFrom.spec.model?.n_head ?? 4 : 4)
  );
  const [dModel, setDModel] = useState<string>(
    String(cloneFrom?.spec.source === "pytorch" ? cloneFrom.spec.model?.d_model ?? 128 : 128)
  );
  const [gradClip, setGradClip] = useState<string>(
    String(cloneFrom?.spec.source === "pytorch" ? cloneFrom.spec.config?.grad_clip ?? 0 : 0)
  );
  const [seed, setSeed] = useState<string>(
    String(cloneFrom?.spec.source === "pytorch" ? cloneFrom.spec.config?.seed ?? 42 : 42)
  );

  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr("");
    try {
      if (source === "ollama") {
        const options: Record<string, any> = {
          temperature: Number(temperature),
          num_predict: Number(numPredict),
          num_ctx: Number(numCtx),
          seed: Number(ollamaSeed),
        };
        const think =
          thinkMode === "true" ? true : thinkMode === "false" ? false : undefined;
        const run = await api.startOllamaRun({
          model: ollamaModel,
          prompt,
          system: systemPrompt || undefined,
          options,
          think,
          question_id: questionId || undefined,
          label: label.trim() || undefined,
        });
        onStarted(run);
      } else {
        const run = await api.startTrainRun({
          dataset_id: datasetId,
          custom_text: datasetId === "custom" ? customText : undefined,
          lr: Number(lr),
          steps: Number(steps),
          batch_size: Number(batchSize),
          block_size: Number(blockSize),
          n_layer: Number(nLayer),
          n_head: Number(nHead),
          d_model: Number(dModel),
          grad_clip: Number(gradClip),
          seed: Number(seed),
          question_id: questionId || undefined,
          label: label.trim() || undefined,
        });
        onStarted(run);
      }
    } catch (ex: any) {
      setErr(ex.message || String(ex));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h3 style={{ fontSize: 15, marginBottom: 6 }}>
          {cloneFrom
            ? `基于 ${cloneFrom.spec.id} 发起对照运行（只改一个条件）`
            : "▶ 发起一次新运行"}
        </h3>
        <div className="sub">
          每次运行只属于一条数据链路，运行开始后配置即冻结存档。
        </div>

        {!cloneFrom && (
          <div className="tabs">
            <button
              type="button"
              className={source === "ollama" ? "on-o" : ""}
              onClick={() => setSource("ollama")}
            >
              Ollama 推理观察
            </button>
            <button
              type="button"
              className={source === "pytorch" ? "on-p" : ""}
              onClick={() => setSource("pytorch")}
            >
              PyTorch 小型训练实验
            </button>
          </div>
        )}

        <form onSubmit={submit}>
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
                placeholder={source === "ollama" ? "例如：短文 34 字 / 长文 2600 字" : "例如：lr=1e-2 对照组"}
              />
            </div>
          </div>

          {source === "ollama" ? (
            <>
              {!system?.ollama.connected && (
                <div className="note warn" style={{ marginBottom: 10 }}>
                  当前未连接到本机 Ollama 服务（{system?.ollama.url || "127.0.0.1:11434"}
                  ）。请先点击顶栏「启动 Ollama」或打开 Ollama 应用。
                </div>
              )}
              <div className="grid g2">
                <div className="field">
                  <label>Ollama 模型</label>
                  {models.length > 0 ? (
                    <select
                      value={ollamaModel}
                      onChange={(e) => setOllamaModel(e.target.value)}
                    >
                      {models.map((m) => (
                        <option key={m.name} value={m.name}>
                          {m.name}
                          {m.details?.parameter_size ? ` (${m.details.parameter_size})` : ""}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      value={ollamaModel}
                      onChange={(e) => setOllamaModel(e.target.value)}
                      placeholder="例如 qwen3:4b 或 qwen3.5"
                    />
                  )}
                </div>
                <div className="field">
                  <label>思考模式 (Qwen3 think 参数)</label>
                  <select value={thinkMode} onChange={(e) => setThinkMode(e.target.value)}>
                    <option value="false">关闭思考（直接输出回答，便于纯粹比较输入/输出耗时）</option>
                    <option value="true">开启思考（同时采集 thinking 与 response）</option>
                    <option value="default">跟随模型默认</option>
                  </select>
                </div>
              </div>

              <div className="field">
                <label style={{ display: "flex", justifyContent: "space-between" }}>
                  <span>提示词（当前 {prompt.length} 字符）</span>
                  <span style={{ display: "flex", gap: 8 }}>
                    <a
                      href="#short"
                      style={{ color: "var(--ollama)" }}
                      onClick={(e) => {
                        e.preventDefault();
                        setPrompt(SHORT_PROMPT_SAMPLE);
                        setLabel("短文输入");
                      }}
                    >
                      填入短文示例
                    </a>
                    <a
                      href="#long"
                      style={{ color: "var(--ollama)" }}
                      onClick={(e) => {
                        e.preventDefault();
                        setPrompt(LONG_PROMPT_SAMPLE);
                        setLabel("长文输入");
                      }}
                    >
                      填入长文示例（约 2600 字）
                    </a>
                  </span>
                </label>
                <textarea
                  rows={5}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  required
                />
              </div>

              <div className="grid" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
                <div className="field">
                  <label>温度 (temperature)</label>
                  <input
                    type="number"
                    step="0.05"
                    value={temperature}
                    onChange={(e) => setTemperature(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>最大输出 token</label>
                  <input
                    type="number"
                    value={numPredict}
                    onChange={(e) => setNumPredict(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>上下文窗口 (num_ctx)</label>
                  <input
                    type="number"
                    value={numCtx}
                    onChange={(e) => setNumCtx(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>随机种子 (seed)</label>
                  <input
                    type="number"
                    value={ollamaSeed}
                    onChange={(e) => setOllamaSeed(e.target.value)}
                  />
                </div>
              </div>
              <div className="field">
                <label>系统提示词（可选）</label>
                <input
                  value={systemPrompt}
                  onChange={(e) => setSystemPrompt(e.target.value)}
                  placeholder="留空则不传 system 字段"
                />
              </div>
            </>
          ) : (
            <>
              {!system?.pytorch.available && (
                <div className="note bad" style={{ marginBottom: 10 }}>
                  {system?.pytorch.error || "PyTorch 尚未就绪"}
                </div>
              )}
              <div className="grid g2">
                <div className="field">
                  <label>训练语料</label>
                  <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
                    {(system?.pytorch.datasets || [
                      { id: "classical_cn", name: "古诗文选集（内置）" },
                      { id: "math_seq", name: "算术与等差数列（内置）" },
                    ]).map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.name}
                      </option>
                    ))}
                    <option value="custom">自定义粘贴文本</option>
                  </select>
                </div>
                <div className="field">
                  <label style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>学习率 (lr)</span>
                    <span style={{ display: "flex", gap: 6 }}>
                      {["0.001", "0.01", "0.03"].map((v) => (
                        <a
                          key={v}
                          href={`#${v}`}
                          style={{ color: "var(--torch)" }}
                          onClick={(e) => {
                            e.preventDefault();
                            setLr(v);
                            setLabel(`lr=${Number(v).toExponential(0)}`);
                          }}
                        >
                          {Number(v).toExponential(0)}
                        </a>
                      ))}
                    </span>
                  </label>
                  <input
                    type="number"
                    step="any"
                    value={lr}
                    onChange={(e) => setLr(e.target.value)}
                    required
                  />
                </div>
              </div>

              {datasetId === "custom" && (
                <div className="field">
                  <label>自定义训练文本（至少 256 个字符）</label>
                  <textarea
                    rows={4}
                    value={customText}
                    onChange={(e) => setCustomText(e.target.value)}
                    placeholder="粘贴想让字符级 Transformer 学习的文本…"
                  />
                </div>
              )}

              <div className="grid" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
                <div className="field">
                  <label>训练步数 (steps)</label>
                  <input
                    type="number"
                    value={steps}
                    onChange={(e) => setSteps(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>批大小 (batch_size)</label>
                  <input
                    type="number"
                    value={batchSize}
                    onChange={(e) => setBatchSize(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>序列长度 (block_size)</label>
                  <input
                    type="number"
                    value={blockSize}
                    onChange={(e) => setBlockSize(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>随机种子 (seed)</label>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(e.target.value)}
                  />
                </div>
              </div>

              <div className="grid" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
                <div className="field">
                  <label>层数 (n_layer)</label>
                  <input
                    type="number"
                    value={nLayer}
                    onChange={(e) => setNLayer(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>注意力头数 (n_head)</label>
                  <input
                    type="number"
                    value={nHead}
                    onChange={(e) => setNHead(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>隐藏维度 (d_model)</label>
                  <input
                    type="number"
                    value={dModel}
                    onChange={(e) => setDModel(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>梯度裁剪 (0=关闭)</label>
                  <input
                    type="number"
                    step="0.1"
                    value={gradClip}
                    onChange={(e) => setGradClip(e.target.value)}
                  />
                </div>
              </div>
            </>
          )}

          {err && <div className="note bad" style={{ marginBottom: 10 }}>{err}</div>}
          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
            <button type="button" className="btn" onClick={onClose}>
              取消
            </button>
            <button type="submit" className="btn primary" disabled={busy}>
              {busy ? "启动中…" : "开始运行"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
