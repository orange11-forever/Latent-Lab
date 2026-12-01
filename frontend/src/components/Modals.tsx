import { useEffect, useState } from "react";
import { api } from "../api";
import { InferenceRunForm } from "./InferenceRunForm";
import type {
  CharSnapshotItem,
  ExperimentMode,
  LearningRateSchedule,
  LocalModelValidation,
  ProbeConfig,
  ProbePreset,
  Question,
  RunRecord,
  RunSource,
  StartProbeRunRequest,
  SystemStatus,
} from "../types";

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

const PROBE_PROMPT_SAMPLE =
  "小李把雨伞借给了小张，因为他在出门前看了天气预报说下午有暴雨。请问这里的「他」更可能指谁？请用一句话回答。";

const CHAR_SNAP_PROMPT_SAMPLE = "春眠不觉晓，处处闻啼鸟。";

const FALLBACK_PROBE_PRESETS: ProbePreset[] = [
  {
    repo_id: "Qwen/Qwen3-0.6B",
    name: "Qwen3-0.6B",
    description: "轻量千问3模型，适合在单卡上观察多层多头注意力",
  },
  {
    repo_id: "Qwen/Qwen2.5-0.5B-Instruct",
    name: "Qwen2.5-0.5B-Instruct",
    description: "24层×14头指令微调小模型，下载快、显存占用低",
  },
  {
    repo_id: "Qwen/Qwen2.5-1.5B-Instruct",
    name: "Qwen2.5-1.5B-Instruct",
    description: "28层中等规模指令模型，适合对照规模变化对层激活的影响",
  },
  {
    repo_id: "gpt2",
    name: "GPT-2 (124M)",
    description: "经典 12层×12头因果 Transformer 基准模型",
  },
];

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
            <div className="note bad" style={{ marginBottom: 10 }}>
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

  const isCloningProbe =
    cloneFrom?.spec.source === "pytorch" && cloneFrom?.spec.kind === "inference";
  const isCloningTrain =
    cloneFrom?.spec.source === "pytorch" && cloneFrom?.spec.kind === "training";


  // ==================== 2. PyTorch 内部探针状态 ====================
  const initProbeModelSource = (
    isCloningProbe
      ? cloneFrom?.spec.model?.source_type ||
        cloneFrom?.spec.model?.model_source ||
        cloneFrom?.spec.config?.model_source ||
        "hf_hub"
      : "hf_hub"
  ) as "hf_hub" | "local_dir" | "char_snapshot";

  const [probeConfig, setProbeConfig] = useState<ProbeConfig | null>(null);
  const [charSnapshots, setCharSnapshots] = useState<CharSnapshotItem[]>([]);

  const [probeModelSource, setProbeModelSource] = useState<
    "hf_hub" | "local_dir" | "char_snapshot"
  >(initProbeModelSource);

  const [hfModelRef, setHfModelRef] = useState<string>(
    isCloningProbe && initProbeModelSource === "hf_hub"
      ? cloneFrom?.spec.model?.model_ref ||
          cloneFrom?.spec.model?.repo_id ||
          cloneFrom?.spec.model?.name ||
          "Qwen/Qwen2.5-0.5B-Instruct"
      : "Qwen/Qwen2.5-0.5B-Instruct"
  );
  const [hfEndpoint, setHfEndpoint] = useState<string>(
    isCloningProbe
      ? cloneFrom?.spec.model?.hf_endpoint ||
          cloneFrom?.spec.config?.hf_endpoint ||
          ""
      : ""
  );
  const [hfRevision, setHfRevision] = useState<string>(
    isCloningProbe
      ? cloneFrom?.spec.model?.revision || cloneFrom?.spec.config?.revision || ""
      : ""
  );
  const [probeCacheDir, setProbeCacheDir] = useState<string>(
    isCloningProbe
      ? cloneFrom?.spec.model?.cache_dir || cloneFrom?.spec.config?.cache_dir || ""
      : ""
  );
  const [savingEndpoint, setSavingEndpoint] = useState(false);
  const [endpointSavedMsg, setEndpointSavedMsg] = useState("");

  const [localModelPath, setLocalModelPath] = useState<string>(
    isCloningProbe && initProbeModelSource === "local_dir"
      ? cloneFrom?.spec.model?.model_ref ||
          cloneFrom?.spec.model?.path ||
          cloneFrom?.spec.model?.name ||
          ""
      : ""
  );
  const [validatingLocal, setValidatingLocal] = useState(false);
  const [localValidation, setLocalValidation] = useState<LocalModelValidation | null>(
    null
  );
  const [localValidateErr, setLocalValidateErr] = useState<string>("");

  const [selectedSnapshotKey, setSelectedSnapshotKey] = useState<string>(() => {
    if (isCloningProbe && initProbeModelSource === "char_snapshot") {
      const rId =
        cloneFrom?.spec.model?.snapshot_run_id ||
        cloneFrom?.spec.config?.snapshot_run_id ||
        "";
      const sTag =
        cloneFrom?.spec.model?.snapshot_tag ||
        cloneFrom?.spec.config?.snapshot_tag ||
        "";
      if (rId && sTag) return `${rId}::${sTag}`;
    }
    return "";
  });

  const [probePrompt, setProbePrompt] = useState<string>(
    isCloningProbe
      ? cloneFrom?.spec.input?.raw_prompt ??
          cloneFrom?.spec.input?.prompt ??
          PROBE_PROMPT_SAMPLE
      : PROBE_PROMPT_SAMPLE
  );
  const [applyChatTemplate, setApplyChatTemplate] = useState<boolean>(
    isCloningProbe
      ? Boolean(
          cloneFrom?.spec.input?.apply_chat_template ??
            cloneFrom?.spec.config?.apply_chat_template ??
            true
        )
      : true
  );
  const [probeMaxNewTokens, setProbeMaxNewTokens] = useState<string>(
    String(isCloningProbe ? cloneFrom?.spec.config?.max_new_tokens ?? 16 : 16)
  );
  const [probeMaxSeqLen, setProbeMaxSeqLen] = useState<string>(
    String(isCloningProbe ? cloneFrom?.spec.config?.max_seq_len ?? 256 : 256)
  );
  const [probeDtype, setProbeDtype] = useState<string>(
    String(
      isCloningProbe
        ? cloneFrom?.spec.config?.dtype || cloneFrom?.spec.model?.dtype || "auto"
        : "auto"
    )
  );
  const [probeTemperature, setProbeTemperature] = useState<string>(
    String(isCloningProbe ? cloneFrom?.spec.config?.temperature ?? 0 : 0)
  );
  const [probeSeed, setProbeSeed] = useState<string>(
    String(isCloningProbe ? cloneFrom?.spec.config?.seed ?? 42 : 42)
  );

  // 加载探针全局配置与可用训练快照
  useEffect(() => {
    let alive = true;
    api
      .getProbeConfig()
      .then((cfg) => {
        if (!alive) return;
        setProbeConfig(cfg);
        setHfEndpoint((prev) => prev || cfg.hf_endpoint || "https://hf-mirror.com");
        if (!isCloningProbe) setProbeCacheDir((prev) => prev || cfg.cache_dir || "");
      })
      .catch(() => {
        if (!alive) return;
        setHfEndpoint((prev) => prev || "https://hf-mirror.com");
      });

    api
      .listCharSnapshots()
      .then((snaps) => {
        if (!alive) return;
        setCharSnapshots(snaps);
        if (snaps.length > 0) {
          setSelectedSnapshotKey((prev) =>
            prev || `${snaps[0].run_id}::${snaps[0].snapshot_tag}`
          );
        }
      })
      .catch(() => {
        // ignore
      });

    return () => {
      alive = false;
    };
  }, []);

  // ==================== 3. PyTorch 训练状态 ====================
  const [datasetId, setDatasetId] = useState<string>(
    isCloningTrain
      ? cloneFrom?.spec.input?.dataset_id || "classical_cn"
      : "classical_cn"
  );
  const [customText, setCustomText] = useState<string>("");
  const [lr, setLr] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.lr ?? 0.001 : 0.001)
  );
  const [lrSchedule, setLrSchedule] = useState<LearningRateSchedule>(
    isCloningTrain ? cloneFrom?.spec.config.lr_schedule ?? "constant" : "constant"
  );
  const [steps, setSteps] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.steps ?? 600 : 600)
  );
  const [batchSize, setBatchSize] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.batch_size ?? 64 : 64)
  );
  const [blockSize, setBlockSize] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.block_size ?? 128 : 128)
  );
  const [nLayer, setNLayer] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.model?.n_layer ?? 4 : 4)
  );
  const [nHead, setNHead] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.model?.n_head ?? 4 : 4)
  );
  const [dModel, setDModel] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.model?.d_model ?? 128 : 128)
  );
  const [gradClip, setGradClip] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.grad_clip ?? 0 : 0)
  );
  const [seed, setSeed] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.seed ?? 42 : 42)
  );

  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  const [checkingBackend, setCheckingBackend] = useState(true);
  const presets =
    probeConfig?.presets && probeConfig.presets.length > 0
      ? probeConfig.presets
      : FALLBACK_PROBE_PRESETS;

  async function handleSaveProbeConfig() {
    if (!hfEndpoint.trim()) return;
    setSavingEndpoint(true);
    setEndpointSavedMsg("");
    try {
      const updated = await api.setProbeConfig({
        hf_endpoint: hfEndpoint.trim(),
        cache_dir: probeCacheDir.trim() || null,
      });
      setProbeConfig(updated);
      setEndpointSavedMsg("✓ 已保存为默认镜像配置");
    } catch (ex: any) {
      setErr(ex.message || String(ex));
    } finally {
      setSavingEndpoint(false);
    }
  }

  async function handleValidateLocalDir() {
    if (!localModelPath.trim()) {
      setLocalValidateErr("请先填写本机模型文件夹路径");
      return;
    }
    setValidatingLocal(true);
    setLocalValidation(null);
    setLocalValidateErr("");
    try {
      const res = await api.validateLocalModel(localModelPath.trim());
      if (res.valid) {
        setLocalValidation(res);
      } else {
        setLocalValidateErr(res.error || "该目录未识别为有效的 HuggingFace 权重目录");
      }
    } catch (ex: any) {
      setLocalValidateErr(ex.message || String(ex));
    } finally {
      setValidatingLocal(false);
    }
  }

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

  function submit(e: React.FormEvent) {
    e.preventDefault();
    launch(async () => {
      if (tab === "pytorch-probe") {
        if (!probePrompt.trim()) {
          throw new Error("请输入探针提示词");
        }
        const body: StartProbeRunRequest = {
          model_source: probeModelSource,
          prompt: probePrompt,
          apply_chat_template:
            probeModelSource === "char_snapshot" ? false : applyChatTemplate,
          max_new_tokens: Number(probeMaxNewTokens),
          max_seq_len: Number(probeMaxSeqLen),
          temperature: Number(probeTemperature),
          dtype: probeDtype,
          device: isCloningProbe ? cloneFrom?.spec.environment?.device : undefined,
          seed: Number(probeSeed),
          question_id: questionId || null,
          label: label.trim() || undefined,
        };
        if (probeModelSource === "hf_hub") {
          if (!hfModelRef.trim()) {
            throw new Error("请填写或选择 HuggingFace 模型仓库名（如 Qwen/Qwen2.5-0.5B-Instruct）");
          }
          body.model_ref = hfModelRef.trim();
          if (hfEndpoint.trim()) body.hf_endpoint = hfEndpoint.trim();
          if (hfRevision.trim()) body.revision = hfRevision.trim();
          if (probeCacheDir.trim() || isCloningProbe) body.cache_dir = probeCacheDir.trim();
        } else if (probeModelSource === "local_dir") {
          if (!localModelPath.trim()) {
            throw new Error("请填写本机权重目录路径");
          }
          body.model_ref = localModelPath.trim();
        } else if (probeModelSource === "char_snapshot") {
          if (!selectedSnapshotKey || !selectedSnapshotKey.includes("::")) {
            throw new Error("请先选择一个工作台自训练权重快照");
          }
          const [sRunId, sTag] = selectedSnapshotKey.split("::");
          body.snapshot_run_id = sRunId;
          body.snapshot_tag = sTag;
          const frozen = isCloningProbe && initProbeModelSource === "char_snapshot" ? cloneFrom?.spec.model : undefined;
          if (frozen && frozen.snapshot_run_id === sRunId && frozen.snapshot_tag === sTag) {
            body.snapshot_step = frozen.snapshot_step;
            body.snapshot_fingerprint = frozen.fingerprint;
          }
        }
        return api.startProbeRun(body);
      } else {
        const original = isCloningTrain ? cloneFrom?.spec : undefined;
        return api.startTrainRun({
          dataset_id: datasetId,
          custom_text: datasetId === "custom" && customText ? customText : undefined,
          corpus_run_id: datasetId === "custom" && !customText && original?.input.dataset_id === "custom"
            ? original.id : undefined,
          lr: Number(lr),
          lr_schedule: lrSchedule,
          batch_sampler: original ? original.config.batch_sampler ?? "legacy_v02" : undefined,
          steps: Number(steps),
          batch_size: Number(batchSize),
          block_size: Number(blockSize),
          n_layer: Number(nLayer),
          n_head: Number(nHead),
          d_model: Number(dModel),
          grad_clip: Number(gradClip),
          seed: Number(seed),
          dropout: original?.model.dropout,
          weight_decay: original?.config.weight_decay,
          device: original?.environment.device,
          log_every: original?.capture.log_every,
          val_every: original?.capture.val_every,
          param_every: original?.capture.param_every,
          question_id: questionId || undefined,
          label: label.trim() || undefined,
        });
      }
    });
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

        <form id="new-pytorch-run" onSubmit={submit} hidden={tab === "ollama"}>
          {tab === "pytorch-probe" && (
            <>
              {!system?.pytorch.available && (
                <div className="note bad" style={{ marginBottom: 10 }}>
                  {system?.pytorch.error || "PyTorch 尚未就绪"}
                </div>
              )}
              {probeConfig &&
                !probeConfig.transformers.available &&
                probeModelSource !== "char_snapshot" && (
                  <div className="note warn" style={{ marginBottom: 10 }}>
                    检测到 transformers 未就绪（
                    {probeConfig.transformers.error || "未安装 transformers"}
                    ）。你仍可切换到「工作台自训练快照」离线探查注意力与激活，或安装
                    transformers 后探查 HuggingFace 模型。
                  </div>
                )}

              <div className="field">
                <label>权重来源 (model_source)</label>
                <div className="chip-list">
                  <span
                    className={`chip ${probeModelSource === "hf_hub" ? "on-p" : ""}`}
                    onClick={() => setProbeModelSource("hf_hub")}
                  >
                    🌐 按模型名自动拉取 / 读取缓存 (hf_hub)
                  </span>
                  <span
                    className={`chip ${probeModelSource === "local_dir" ? "on-p" : ""}`}
                    onClick={() => setProbeModelSource("local_dir")}
                  >
                    📁 本机权重文件夹 (local_dir)
                  </span>
                  <span
                    className={`chip ${
                      probeModelSource === "char_snapshot" ? "on-p" : ""
                    }`}
                    onClick={() => {
                      setProbeModelSource("char_snapshot");
                      if (probePrompt === PROBE_PROMPT_SAMPLE) {
                        setProbePrompt(CHAR_SNAP_PROMPT_SAMPLE);
                      }
                    }}
                  >
                    ⚡ 工作台自训练快照 (char_snapshot · 秒级离线)
                  </span>
                </div>
              </div>

              {probeModelSource === "hf_hub" && (
                <div
                  style={{
                    background: "var(--panel2)",
                    border: "1px solid var(--border)",
                    borderRadius: 8,
                    padding: "10px 12px",
                    marginBottom: 10,
                  }}
                >
                  <div className="grid g2">
                    <div className="field" style={{ marginBottom: 6 }}>
                      <label>快速选择推荐模型预设</label>
                      <select
                        value={
                          presets.some((p) => p.repo_id === hfModelRef)
                            ? hfModelRef
                            : "__custom__"
                        }
                        onChange={(e) => {
                          if (e.target.value !== "__custom__") {
                            setHfModelRef(e.target.value);
                          }
                        }}
                      >
                        {presets.map((p) => (
                          <option key={p.repo_id} value={p.repo_id}>
                            {p.repo_id} — {p.description}
                          </option>
                        ))}
                        <option value="__custom__">自定义 HuggingFace 模型 ID…</option>
                      </select>
                    </div>
                    <div className="field" style={{ marginBottom: 6 }}>
                      <label>模型仓库 ID（可自由编辑，本地已缓存则直接秒读）</label>
                      <input
                        value={hfModelRef}
                        onChange={(e) => setHfModelRef(e.target.value)}
                        placeholder="例如 Qwen/Qwen3-0.6B 或 Qwen/Qwen2.5-0.5B-Instruct"
                      />
                    </div>
                  </div>

                  <div className="grid" style={{ gridTemplateColumns: "1fr auto", alignItems: "end", gap: 8 }}>
                    <div className="field" style={{ marginBottom: 0 }}>
                      <label style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                        <span>HF 下载源 / 镜像地址 (hf_endpoint)</span>
                        <span style={{ display: "flex", gap: 10 }}>
                          <a
                            href="#mirror"
                            style={{ color: "var(--torch)" }}
                            onClick={(e) => {
                              e.preventDefault();
                              setHfEndpoint("https://hf-mirror.com");
                              setEndpointSavedMsg("");
                            }}
                          >
                            国内镜像加速 (hf-mirror.com)
                          </a>
                          <a
                            href="#official"
                            style={{ color: "var(--torch)" }}
                            onClick={(e) => {
                              e.preventDefault();
                              setHfEndpoint("https://huggingface.co");
                              setEndpointSavedMsg("");
                            }}
                          >
                            官方源 (huggingface.co)
                          </a>
                        </span>
                      </label>
                      <input
                        value={hfEndpoint}
                        onChange={(e) => {
                          setHfEndpoint(e.target.value);
                          setEndpointSavedMsg("");
                        }}
                        placeholder="https://hf-mirror.com"
                      />
                    </div>
                    <button
                      type="button"
                      className="btn"
                      style={{ height: 31 }}
                      disabled={savingEndpoint || !hfEndpoint.trim()}
                      onClick={handleSaveProbeConfig}
                    >
                      {savingEndpoint ? "保存中…" : "保存为默认源"}
                    </button>
                  </div>

                  <div
                    className="grid g2"
                    style={{ marginTop: 8 }}
                  >
                    <div className="field" style={{ marginBottom: 0 }}>
                      <label>指定缓存目录 cache_dir（可选，留空用默认 HF 缓存）</label>
                      <input
                        value={probeCacheDir}
                        onChange={(e) => setProbeCacheDir(e.target.value)}
                        placeholder="留空使用系统默认 ~/.cache/huggingface"
                      />
                    </div>
                    <div className="field" style={{ marginBottom: 0 }}>
                      <label>指定分支或 Commit 哈希 revision（可选）</label>
                      <input
                        value={hfRevision}
                        onChange={(e) => setHfRevision(e.target.value)}
                        placeholder="默认 main"
                      />
                    </div>
                  </div>

                  {endpointSavedMsg && (
                    <div className="mini" style={{ color: "var(--ok)", marginTop: 6 }}>
                      {endpointSavedMsg}
                    </div>
                  )}
                </div>
              )}

              {probeModelSource === "local_dir" && (
                <div
                  style={{
                    background: "var(--panel2)",
                    border: "1px solid var(--border)",
                    borderRadius: 8,
                    padding: "10px 12px",
                    marginBottom: 10,
                  }}
                >
                  <div
                    className="grid"
                    style={{ gridTemplateColumns: "1fr auto", alignItems: "end", gap: 8 }}
                  >
                    <div className="field" style={{ marginBottom: 0 }}>
                      <label>
                        本机 HuggingFace 权重文件夹（需含 config.json 与 safetensors/bin 权重）
                      </label>
                      <input
                        value={localModelPath}
                        onChange={(e) => {
                          setLocalModelPath(e.target.value);
                          setLocalValidation(null);
                          setLocalValidateErr("");
                        }}
                        placeholder="例如 E:\Models\Qwen2.5-0.5B-Instruct"
                      />
                    </div>
                    <button
                      type="button"
                      className="btn"
                      style={{ height: 31 }}
                      disabled={validatingLocal}
                      onClick={handleValidateLocalDir}
                    >
                      {validatingLocal ? "校验中…" : "校验目录"}
                    </button>
                  </div>
                  {localValidation && (
                    <div className="note ok" style={{ marginTop: 8 }}>
                      ✓ 识别成功：
                      <b>
                        {localValidation.architectures?.[0] || localValidation.model_type}
                      </b>{" "}
                      · {localValidation.num_hidden_layers} 层 ×{" "}
                      {localValidation.num_attention_heads} 头 · d=
                      {localValidation.hidden_size} · 词表 {localValidation.vocab_size} ·
                      权重文件 {localValidation.weight_files.length} 个 · 指纹{" "}
                      <code>{localValidation.fingerprint.slice(0, 10)}…</code>
                    </div>
                  )}
                  {localValidateErr && (
                    <div className="note bad" style={{ marginTop: 8 }}>
                      {localValidateErr}
                    </div>
                  )}
                </div>
              )}

              {probeModelSource === "char_snapshot" && (
                <div
                  style={{
                    background: "var(--panel2)",
                    border: "1px solid var(--border)",
                    borderRadius: 8,
                    padding: "10px 12px",
                    marginBottom: 10,
                  }}
                >
                  {charSnapshots.length === 0 ? (
                    <div className="note warn">
                      当前还没有已保存的工作台训练快照。请先切到「🟧 PyTorch 小型训练实验」跑几百步（约数秒），生成的{" "}
                      <code>snap_init / snap_best / snap_final</code> 即可在此离线秒级探查内部注意力与激活！
                    </div>
                  ) : (
                    <div className="field" style={{ marginBottom: 0 }}>
                      <label htmlFor="probe-snapshot">自训练模型快照</label>
                      <select id="probe-snapshot"
                        value={selectedSnapshotKey}
                        onChange={(e) => setSelectedSnapshotKey(e.target.value)}
                      >
                        {selectedSnapshotKey && !charSnapshots.some(
                          (s) => `${s.run_id}::${s.snapshot_tag}` === selectedSnapshotKey
                        ) && <option value={selectedSnapshotKey}>{selectedSnapshotKey}（当前列表中缺失）</option>}
                        {charSnapshots.map((s) => {
                          const k = `${s.run_id}::${s.snapshot_tag}`;
                          return (
                            <option key={k} value={k}>
                              {s.run_id} · {s.run_label || s.model_name} · {s.snapshot_tag} (
                              {s.file}, {s.size_kb.toFixed(0)} KB)
                            </option>
                          );
                        })}
                      </select>
                    </div>
                  )}
                </div>
              )}

              <div className="field">
                <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span>探针输入提示词（当前 {probePrompt.length} 字符）</span>
                  <span style={{ display: "flex", gap: 10, alignItems: "center" }}>
                    <a
                      href="#pronoun"
                      style={{ color: "var(--torch)" }}
                      onClick={(e) => {
                        e.preventDefault();
                        setProbePrompt(PROBE_PROMPT_SAMPLE);
                      }}
                    >
                      示例：代词指代句
                    </a>
                    <a
                      href="#sky"
                      style={{ color: "var(--torch)" }}
                      onClick={(e) => {
                        e.preventDefault();
                        setProbePrompt("用一句话解释：为什么白天天空是蓝色的？");
                      }}
                    >
                      示例：简短物理问答
                    </a>
                    <a
                      href="#poem"
                      style={{ color: "var(--torch)" }}
                      onClick={(e) => {
                        e.preventDefault();
                        setProbePrompt(CHAR_SNAP_PROMPT_SAMPLE);
                      }}
                    >
                      示例：古诗句（适配训练快照）
                    </a>
                  </span>
                </label>
                <textarea
                  rows={3}
                  value={probePrompt}
                  onChange={(e) => setProbePrompt(e.target.value)}
                  required
                />
              </div>

              {probeModelSource !== "char_snapshot" && (
                <div style={{ marginBottom: 10, display: "flex", alignItems: "center", gap: 8 }}>
                  <label
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 6,
                      fontSize: 12,
                      cursor: "pointer",
                      color: "var(--text)",
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={applyChatTemplate}
                      onChange={(e) => setApplyChatTemplate(e.target.checked)}
                    />
                    套用模型的对话模板 (apply_chat_template，Instruct 模型推荐勾选；纯续写观测可取消勾选)
                  </label>
                </div>
              )}

              <div className="grid" style={{ gridTemplateColumns: "repeat(5, 1fr)" }}>
                <div className="field">
                  <label>生成步数 (max_new_tokens)</label>
                  <input
                    type="number"
                    min={0}
                    max={128}
                    value={probeMaxNewTokens}
                    onChange={(e) => setProbeMaxNewTokens(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>最大序列 (max_seq_len)</label>
                  <input
                    type="number"
                    min={16}
                    max={1024}
                    value={probeMaxSeqLen}
                    onChange={(e) => setProbeMaxSeqLen(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>精度 (dtype)</label>
                  <select
                    value={probeDtype}
                    onChange={(e) => setProbeDtype(e.target.value)}
                  >
                    <option value="auto">auto（自动）</option>
                    <option value="float16">float16</option>
                    <option value="bfloat16">bfloat16</option>
                    <option value="float32">float32</option>
                  </select>
                </div>
                <div className="field">
                  <label>温度 (temperature)</label>
                  <input
                    type="number"
                    step="0.05"
                    min={0}
                    value={probeTemperature}
                    onChange={(e) => setProbeTemperature(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label>随机种子 (seed)</label>
                  <input
                    type="number"
                    value={probeSeed}
                    onChange={(e) => setProbeSeed(e.target.value)}
                  />
                </div>
              </div>

              <div className="mini" style={{ marginBottom: 10 }}>
                链路说明：探针在独立 PyTorch 子进程中强制使用 <code>eager attention</code>{" "}
                与前向钩子提取真实注意力矩阵和逐层激活统计，绝不混同于 Ollama 推理链路。
              </div>
            </>
          )}

          {tab === "pytorch-train" && (
            <>
              {!system?.pytorch.available && (
                <div className="note bad" style={{ marginBottom: 10 }}>
                  {system?.pytorch.error || "PyTorch 尚未就绪"}
                </div>
              )}
              <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))" }}>
                <div className="field">
                  <label>训练语料</label>
                  <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
                    {(
                      system?.pytorch.datasets || [
                        { id: "classical_cn", name: "古诗文选集（内置）" },
                        { id: "math_seq", name: "算术与等差数列（内置）" },
                      ]
                    ).map((d) => (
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
                <div className="field">
                  <label htmlFor="train-lr-schedule">学习率调度 (lr_schedule)</label>
                  <select id="train-lr-schedule" value={lrSchedule}
                    onChange={(event) => setLrSchedule(event.target.value as LearningRateSchedule)}>
                    <option value="constant">恒定学习率</option>
                    <option value="linear">线性衰减</option>
                    <option value="cosine">余弦衰减</option>
                  </select>
                </div>
              </div>

              {datasetId === "custom" && (
                <div className="field">
                  <label htmlFor="train-corpus">
                    {isCloningTrain && cloneFrom?.spec.input.dataset_id === "custom"
                      ? `沿用 ${cloneFrom.spec.id} 的语料，可粘贴新文本替换` : "自定义训练文本（至少 256 个字符）"}
                  </label>
                  <textarea
                    id="train-corpus"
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
        </form>
        {err && (
          <div className="note bad" style={{ marginBottom: 10 }}>
            {err}
          </div>
        )}
        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
          <button type="button" className="btn" onClick={onClose}>
            取消
          </button>
          <button type="submit" form={tab === "ollama" ? "new-inference-run" : "new-pytorch-run"}
            className="btn primary" disabled={busy || (tab === "ollama" && checkingBackend)}>
            {busy ? "启动中…" : "开始运行"}
          </button>
        </div>
      </div>
    </div>
  );
}
