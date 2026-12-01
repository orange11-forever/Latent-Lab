import { useEffect, useState } from "react";
import { api } from "../api";
import type {
  InferenceBackend,
  InferenceBackends,
  OllamaStatus,
  RunRecord,
  StartInferenceRunRequest,
} from "../types";

const BACKEND_NAMES: Record<InferenceBackend, string> = {
  ollama: "Ollama",
  openai_compatible: "OpenAI 兼容服务",
};

interface ProviderDraft {
  url?: string;
  model?: string;
  options: Record<string, unknown>;
  think: string;
  keepAlive: string;
  warmup: boolean;
}

function providerDraft(backend: InferenceBackend, run?: RunRecord | null): ProviderDraft {
  const spec = run?.spec.source === backend ? run.spec : undefined;
  const defaults = backend === "ollama"
    ? { temperature: 0.7, num_predict: 256, num_ctx: 8192, seed: 42 }
    : { max_tokens: 256 };
  return {
    url: spec?.environment.base_url ?? spec?.environment.ollama_url,
    model: spec?.model.name,
    options: spec ? { ...spec.config.options } : defaults,
    think: spec ? String(spec.config.think ?? "default") : "default",
    keepAlive: String(spec?.config.keep_alive ?? ""),
    warmup: Boolean(spec?.config.warmup),
  };
}

interface OptionField {
  key: string;
  label: string;
  step?: string;
  min?: number;
  max?: number;
  advanced?: boolean;
}

const OPTION_FIELDS: OptionField[] = [
  { key: "temperature", label: "温度", step: "any", min: 0 },
  { key: "num_predict", label: "最大输出 token" },
  { key: "max_tokens", label: "最大输出 token", min: 1 },
  { key: "num_ctx", label: "上下文窗口", min: 1 },
  { key: "seed", label: "随机种子" },
  { key: "top_p", label: "核采样阈值", step: "any", min: 0, max: 1, advanced: true },
  { key: "top_k", label: "候选 token 数", min: 0, advanced: true },
  { key: "repeat_penalty", label: "重复惩罚", step: "any", min: 0, advanced: true },
];

const OPENAI_OPTIONS = ["max_tokens", "temperature", "top_p", "seed"];

export function InferenceRunForm({
  active, cloneFrom, initialOllama, defaultModel, defaultBackend, samples, onExample,
  questionId, label, launch, onChecking,
}: {
  active: boolean;
  cloneFrom?: RunRecord | null;
  initialOllama?: OllamaStatus;
  defaultModel?: string;
  defaultBackend: InferenceBackend;
  samples: { short: string; long: string };
  onExample: (label: string) => void;
  questionId: string;
  label: string;
  launch: (start: () => Promise<RunRecord>) => void;
  onChecking: (checking: boolean) => void;
}) {
  const [backend, setBackend] = useState<InferenceBackend>(
    cloneFrom?.spec.source === "openai_compatible" ? "openai_compatible"
      : cloneFrom?.spec.source === "ollama" ? "ollama" : defaultBackend
  );
  const [drafts, setDrafts] = useState(() => ({
    ollama: providerDraft("ollama", cloneFrom),
    openai_compatible: providerDraft("openai_compatible", cloneFrom),
  }));
  const [catalog, setCatalog] = useState<Partial<InferenceBackends>>({});
  const [discovered, setDiscovered] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [discoveryError, setDiscoveryError] = useState("");
  const [connectionErrors, setConnectionErrors] = useState<Partial<Record<InferenceBackend, string>>>({});
  const [prompt, setPrompt] = useState<string>(cloneFrom?.spec.input.prompt ?? samples.short);
  const [systemPrompt, setSystemPrompt] = useState<string>(cloneFrom?.spec.input.system ?? "");
  const [repetitions, setRepetitions] = useState(String(cloneFrom?.spec.config.repetitions ?? 1));

  useEffect(() => { onChecking(!discovered || connecting); }, [discovered, connecting, onChecking]);

  useEffect(() => {
    if (!active || discovered) return;
    let current = true;
    api.getInferenceBackends()
      .then((result) => { if (current) setCatalog(result); })
      .catch((error: Error) => { if (current) setDiscoveryError(error.message); })
      .finally(() => { if (current) setDiscovered(true); });
    return () => { current = false; };
  }, [active, discovered]);

  const draft = drafts[backend];
  const status = catalog[backend] ?? (backend === "ollama" ? initialOllama : undefined);
  const url = draft.url ?? status?.url ?? "";
  const urlMatches = Boolean(status?.url) &&
    url.trim().replace(/\/+$/, "") === status?.url.replace(/\/+$/, "");
  const models = urlMatches ? status?.models ?? [] : [];
  const preferred = (backend === defaultBackend ? models.find((item) => item.name === defaultModel) : undefined)
    ?? (backend === "ollama" ? models.find((item) => item.name.includes("qwen3:4b")) : undefined);
  const model = draft.model || preferred?.name || models[0]?.name || "";
  const capabilities = catalog[backend]?.capabilities;
  const isOllama = backend === "ollama";
  const fields = OPTION_FIELDS.filter(({ key }) =>
    (isOllama ? key !== "max_tokens" : OPENAI_OPTIONS.includes(key)) &&
    (!capabilities || capabilities.options.includes(key))
  );
  const otherOptions = Object.entries(draft.options).filter(([key]) =>
    !fields.some((field) => field.key === key)
  );
  const error = connectionErrors[backend] || (urlMatches ? status?.error : undefined) ||
    (!catalog[backend] ? discoveryError : "");

  function updateDraft(patch: Partial<ProviderDraft>) {
    setDrafts((prev) => ({ ...prev, [backend]: { ...prev[backend], ...patch } }));
  }

  async function connect() {
    setConnecting(true);
    setConnectionErrors((prev) => ({ ...prev, [backend]: "" }));
    try {
      const updated = await api.setInferenceBackendUrl(backend, url.trim());
      setCatalog((prev) => ({ ...prev, [backend]: updated }));
      updateDraft({ url: updated.url });
    } catch (error) {
      setConnectionErrors((prev) => ({ ...prev, [backend]: String((error as Error).message) }));
    } finally {
      setConnecting(false);
    }
  }

  function submit(event: React.FormEvent) {
    event.preventDefault();
    launch(() => {
      if (connecting || !discovered) throw new Error("正在读取服务模型，请稍候。");
      if (!urlMatches || !status?.connected) throw new Error("请先连接当前服务地址并读取模型。");
      if (!model.trim() || !prompt.trim()) throw new Error("请填写模型名称和提示词。");
      const options = { ...draft.options };
      for (const { key } of fields) {
        if (typeof options[key] === "string") options[key] = Number(options[key]);
      }
      const body: StartInferenceRunRequest = {
        backend,
        base_url: status.url,
        model: model.trim(),
        prompt,
        system: systemPrompt || undefined,
        options,
        repetitions: Number(repetitions),
        warmup: isOllama && draft.warmup,
        question_id: questionId || undefined,
        label: label.trim() || undefined,
      };
      if (isOllama) {
        if (draft.think !== "default") body.think = draft.think === "true";
        if (draft.keepAlive.trim()) body.keep_alive = draft.keepAlive.trim();
      }
      return api.startInferenceRun(body);
    });
  }

  function optionField(field: OptionField) {
    return (
      <div key={field.key} className="field">
        <label htmlFor={`inference-${field.key}`}>{field.label} ({field.key})</label>
        <input id={`inference-${field.key}`} type="number" step={field.step ?? "1"}
          min={field.min} max={!isOllama && field.key === "temperature" ? 2 : field.max}
          value={String(draft.options[field.key] ?? "")}
          placeholder="后端默认"
          onChange={(event) => {
            const options = { ...draft.options };
            if (event.target.value === "") delete options[field.key];
            else options[field.key] = event.target.value;
            updateDraft({ options });
          }} />
      </div>
    );
  }

  return (
    <form id="new-inference-run" hidden={!active} onSubmit={submit}>
      <div className="grid g2">
        <div className="field">
          <label htmlFor="inference-backend">推理后端</label>
          <select id="inference-backend" value={backend} disabled={connecting}
            onChange={(event) => setBackend(event.target.value as InferenceBackend)}>
            <option value="ollama">{BACKEND_NAMES.ollama}</option>
            <option value="openai_compatible">{BACKEND_NAMES.openai_compatible}</option>
          </select>
        </div>
        <div className="field">
          <label htmlFor="inference-model">服务模型</label>
          {models.length > 0 ? (
            <select id="inference-model" value={model} required
              onChange={(event) => updateDraft({ model: event.target.value })}>
              {model && !models.some((item) => item.name === model) && (
                <option value={model}>{model}（当前服务未列出）</option>
              )}
              {models.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name}{item.details?.parameter_size ? ` (${item.details.parameter_size})` : ""}
                </option>
              ))}
            </select>
          ) : (
            <input id="inference-model" required value={model} placeholder="服务上的模型标识"
              onChange={(event) => updateDraft({ model: event.target.value })} />
          )}
        </div>
      </div>

      <div className="field">
        <label htmlFor="inference-url">服务地址（Base URL）</label>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
          <input id="inference-url" type="url" required value={url} disabled={connecting}
            style={{ flex: "1 1 220px", minWidth: 0 }}
            placeholder={isOllama ? "http://127.0.0.1:11434" : "http://127.0.0.1:8000/v1"}
            onChange={(event) => {
              updateDraft({ url: event.target.value });
              setConnectionErrors((prev) => ({ ...prev, [backend]: "" }));
            }} />
          <button type="button" className="btn" disabled={!discovered || connecting || !url.trim()}
            onClick={connect}>{connecting ? "连接中…" : "连接并读取模型"}</button>
        </div>
        <span className="mini" role="status">
          {!discovered ? "正在读取后端配置…" : error ? error : !urlMatches
            ? "连接此地址后即可使用该服务的模型。"
            : status?.connected ? `已连接 · 服务列出 ${models.length} 个模型` : "等待连接"}
        </span>
      </div>

      <div className="field">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <label htmlFor="inference-prompt">提示词（{Array.from(prompt).length} 字符）</label>
          <span style={{ display: "flex", gap: 6 }}>
            <button type="button" className="btn sm" onClick={() => {
              setPrompt(samples.short); onExample("短文输入");
            }}>填入短文示例</button>
            <button type="button" className="btn sm" onClick={() => {
              setPrompt(samples.long); onExample("长文输入");
            }}>填入长文示例</button>
          </span>
        </div>
        <textarea id="inference-prompt" rows={4} value={prompt} required
          onChange={(event) => setPrompt(event.target.value)} />
      </div>
      <div className="field">
        <label htmlFor="inference-system">系统提示词（可选）</label>
        <textarea id="inference-system" rows={1} value={systemPrompt}
          onChange={(event) => setSystemPrompt(event.target.value)} />
      </div>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))" }}>
        {fields.filter((field) => !field.advanced).map(optionField)}
      </div>
      <div className="grid g2">
        <div className="field">
          <label htmlFor="inference-repetitions">测量轮数（1–20）</label>
          <input id="inference-repetitions" type="number" min={1} max={20} step={1}
            required value={repetitions} onChange={(event) => setRepetitions(event.target.value)} />
        </div>
        {isOllama && capabilities?.warmup !== false && (
          <div className="field">
            <label htmlFor="inference-warmup">预热策略</label>
            <select id="inference-warmup" value={draft.warmup ? "yes" : "no"}
              onChange={(event) => updateDraft({ warmup: event.target.value === "yes" })}>
              <option value="no">直接开始测量</option>
              <option value="yes">先预加载模型一次，随后开始测量</option>
            </select>
          </div>
        )}
      </div>
      <details style={{ marginBottom: 12 }}>
        <summary style={{ cursor: "pointer", color: "var(--muted)" }}>更多推理参数</summary>
        <div className="grid g2" style={{ marginTop: 8 }}>
          {fields.filter((field) => field.advanced).map(optionField)}
          {isOllama && capabilities?.think !== false && (
            <div className="field">
              <label htmlFor="inference-think">思考模式 (think)</label>
              <select id="inference-think" value={draft.think}
                onChange={(event) => updateDraft({ think: event.target.value })}>
                <option value="default">跟随模型默认</option>
                <option value="false">关闭思考</option>
                <option value="true">开启思考</option>
              </select>
            </div>
          )}
          {isOllama && capabilities?.keep_alive !== false && (
            <div className="field">
              <label htmlFor="inference-keep-alive">模型驻留时长 (keep_alive)</label>
              <input id="inference-keep-alive" value={draft.keepAlive} placeholder="例如 5m"
                onChange={(event) => updateDraft({ keepAlive: event.target.value })} />
            </div>
          )}
        </div>
        {otherOptions.length > 0 && (
          <div className="mini">
            沿用原运行的其他参数
            <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
              {JSON.stringify(Object.fromEntries(otherOptions), null, 2)}
            </pre>
          </div>
        )}
      </details>
    </form>
  );
}
