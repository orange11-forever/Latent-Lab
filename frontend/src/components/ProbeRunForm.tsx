import { useEffect, useState } from "react";
import { api } from "../api";
import type { CharSnapshotItem, LocalModelValidation, ProbeConfig, ProbePreset, RunRecord, StartProbeRunRequest, SystemStatus } from "../types";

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

export function ProbeRunForm({ active, cloneFrom, system, questionId, label, launch, setErr }: {
  active: boolean;
  system: SystemStatus | null;
  cloneFrom?: RunRecord | null;
  questionId: string;
  label: string;
  launch: (start: () => Promise<RunRecord>) => void;
  setErr: (message: string) => void;
}) {
  const isCloningProbe =
    cloneFrom?.spec.source === "pytorch" && cloneFrom?.spec.kind === "inference";
  const missingParent = isCloningProbe && cloneFrom.spec.model.origin_snapshot_run_id &&
    !cloneFrom.spec.model.snapshot_run_id;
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
      ? cloneFrom?.summary.resolved?.commit_hash || cloneFrom?.spec.model?.revision || cloneFrom?.spec.config?.revision || ""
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
    if (!active) return;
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
        if (snaps.length > 0 && !missingParent) {
          setSelectedSnapshotKey((prev) =>
            prev || `${snaps[0].run_id}::${snaps[0].snapshot_tag}`
          );
        }
      })
      .catch(() => {
        if (alive) setCharSnapshots([]);
      });

    return () => {
      alive = false;
    };
  }, [active]);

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

  function submit(e: React.FormEvent) {
    e.preventDefault();
    launch(async () => {
      if (Number(probeMaxNewTokens) >= Number(probeMaxSeqLen)) {
        throw new Error("生成步数必须小于最大序列长度，至少保留一个输入 token。");
      }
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
        if (isCloningProbe && initProbeModelSource === "local_dir" &&
            body.model_ref === cloneFrom.spec.model.model_ref) {
          body.model_sha256 = cloneFrom.spec.model.sha256;
        } else {
          body.model_sha256 = localValidation?.sha256;
        }
      } else if (probeModelSource === "char_snapshot") {
        if (!selectedSnapshotKey || !selectedSnapshotKey.includes("::")) {
          throw new Error("请先选择一个工作台自训练权重快照");
        }
        const [sRunId, sTag] = selectedSnapshotKey.split("::");
        if (!charSnapshots.some(s => s.run_id === sRunId && s.snapshot_tag === sTag)) {
          throw new Error("原训练快照缺失，请选择可用快照。");
        }
        body.snapshot_run_id = sRunId;
        body.snapshot_tag = sTag;
        const frozen = isCloningProbe && initProbeModelSource === "char_snapshot" ? cloneFrom?.spec.model : undefined;
        if (frozen && frozen.snapshot_run_id === sRunId && frozen.snapshot_tag === sTag) {
          body.snapshot_step = frozen.snapshot_step;
          body.snapshot_fingerprint = frozen.sha256 ?? frozen.fingerprint;
        }
      }
      return api.startProbeRun(body);
    });
  }

  const fixedPrecision = probeModelSource === "char_snapshot" ||
    (isCloningProbe ? cloneFrom.spec.environment.device : system?.pytorch.device) === "cpu";
  return (
    <form id="pytorch-probe" hidden={!active} onSubmit={submit}>
      {missingParent && probeModelSource === "char_snapshot" &&
        <div className="note warn">原父训练 {cloneFrom?.spec.model.origin_snapshot_run_id} 未导入。请手动选择可用快照后重跑。</div>}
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
                    setHfRevision("");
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
                onChange={(e) => { setHfModelRef(e.target.value); setHfRevision(""); }}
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
                value={localModelPath} readOnly={validatingLocal}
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
                <option disabled value="">请选择自训练快照</option>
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
          <label htmlFor="probe-new-tokens">生成步数 (max_new_tokens)</label>
          <input id="probe-new-tokens" required
            type="number"
            min={0}
            max={128}
            value={probeMaxNewTokens}
            onChange={(e) => setProbeMaxNewTokens(e.target.value)}
          />
        </div>
        <div className="field">
          <label htmlFor="probe-max-seq">最大序列 (max_seq_len)</label>
          <input id="probe-max-seq" required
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
            value={probeDtype} disabled={fixedPrecision}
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
            step="any"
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
        {fixedPrecision ? "当前模型或设备仅支持 float32。 " : "实际精度取决于硬件支持。 "}
        将按模型上下文长度限制输入与生成总量，采集前估算张量占用。
      </div>
    </form>
  );
}
