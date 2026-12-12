import type {
  ArchiveImportResponse,
  AttentionSlice,
  CharSnapshotItem,
  CompareResult,
  InferenceBackend,
  InferenceBackends,
  InferenceBackendStatus,
  LocalModelValidation,
  OllamaStatus,
  ProbeConfig,
  ProbeOverview,
  Question,
  QuestionReportMdResponse,
  RunRecord,
  RunEvent,
  RunStatus,
  StartInferenceRunRequest,
  StartProbeRunRequest,
  StartSweepRequest,
  SweepRecord,
  SweepVariablesResponse,
  SystemStatus,
  TokenDrilldown,
} from "./types";

let session: Promise<string> | undefined;

async function request(path: string, init: RequestInit = {}, retry = true): Promise<Response> {
  if (!init.method || init.method === "GET") return fetch(path, init);
  const pending = session ??= req<{ token: string }>("/api/session", { cache: "no-store" })
    .then(({ token }) => token)
    .catch((error) => { session = undefined; throw error; });
  const headers = new Headers(init.headers);
  if (!headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  headers.set("X-LatentLab-Session", await pending);
  const res = await fetch(path, { ...init, headers, mode: "same-origin", redirect: "error" });
  if (res.status === 403 && retry) {
    const rejected = await res.clone().json().catch(() => null);
    if (rejected?.code === "session_expired") {
      if (session === pending) session = undefined;
      return request(path, init, false);
    }
  }
  return res;
}

async function checkedResponse(path: string, init?: RequestInit): Promise<Response> {
  const res = await request(path, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (Array.isArray(data.detail)) {
        detail = data.detail.map((issue: { loc?: string[]; msg?: string }) =>
          [issue.loc?.slice(1).join("."), issue.msg].filter(Boolean).join(" · ")
        ).join("\n");
      } else {
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data);
      }
    } catch {
      // ignore
    }
    if (res.status === 413 && !detail.includes("按运行分别备份")) {
      detail += "。请按运行分别备份，或取消附带权重快照和探针张量。";
    }
    throw new Error(detail);
  }
  return res;
}

export async function req<T>(path: string, init?: RequestInit): Promise<T> {
  return (await checkedResponse(path, init)).json();
}

export const api = {
  getInferenceBackends: () => req<InferenceBackends>("/api/inference/backends"),
  setInferenceBackendUrl: (backend: InferenceBackend, url: string) =>
    req<InferenceBackendStatus>(`/api/inference/backends/${backend}/url`, {
      method: "POST",
      body: JSON.stringify({ url }),
    }),
  startInferenceRun: (body: StartInferenceRunRequest) =>
    req<RunRecord>("/api/runs/inference", { method: "POST", body: JSON.stringify(body) }),
  getSystemStatus: () => req<SystemStatus>("/api/system/status"),
  startOllama: () => req<OllamaStatus>("/api/system/start-ollama", { method: "POST" }),
  setOllamaUrl: (url: string) =>
    req<OllamaStatus>("/api/system/ollama-url", {
      method: "POST",
      body: JSON.stringify({ url }),
    }),
  rebuildIndex: () =>
    req<{ ok: boolean; questions: number; runs: number }>("/api/index/rebuild", {
      method: "POST",
    }),

  listQuestions: () => req<Question[]>("/api/questions"),
  createQuestion: (body: { title: string; hypothesis: string; variable: string }) =>
    req<Question>("/api/questions", { method: "POST", body: JSON.stringify(body) }),
  getQuestion: (qid: string) =>
    req<{ question: Question; runs: RunRecord[] }>(`/api/questions/${qid}`),
  patchQuestion: (qid: string, body: Partial<Question>) =>
    req<Question>(`/api/questions/${qid}`, { method: "PATCH", body: JSON.stringify(body) }),

  listRuns: (params?: { question_id?: string; source?: string; kind?: string; limit?: number; offset?: number }) => {
    const sp = new URLSearchParams();
    if (params?.question_id) sp.set("question_id", params.question_id);
    if (params?.source) sp.set("source", params.source);
    if (params?.kind) sp.set("kind", params.kind);
    if (params?.limit != null) sp.set("limit", String(params.limit));
    if (params?.offset != null) sp.set("offset", String(params.offset));
    const qs = sp.toString();
    return req<RunRecord[]>(`/api/runs${qs ? `?${qs}` : ""}`);
  },
  getRun: (rid: string) => req<RunRecord>(`/api/runs/${rid}`),
  pollEvents: (rid: string, offset: number) =>
    req<{ events: RunEvent[]; next_offset: number; status: RunStatus; summary?: RunRecord["summary"] }>(
      `/api/runs/${rid}/events?offset=${offset}`
    ),
  patchRun: (rid: string, body: { question_id?: string | null; label?: string; note?: string }) =>
    req<{ meta: any; run: RunRecord }>(`/api/runs/${rid}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  startOllamaRun: (body: Record<string, any>) =>
    req<RunRecord>("/api/runs/ollama", { method: "POST", body: JSON.stringify(body) }),
  startTrainRun: (body: Record<string, any>) =>
    req<RunRecord>("/api/runs/pytorch-train", { method: "POST", body: JSON.stringify(body) }),
  startProbeRun: (body: StartProbeRunRequest) =>
    req<RunRecord>("/api/runs/pytorch-probe", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  cancelRun: (rid: string) =>
    req<RunRecord>(`/api/runs/${rid}/cancel`, { method: "POST" }),
  compareRuns: (run_ids: string[]) =>
    req<CompareResult>("/api/runs/compare", {
      method: "POST",
      body: JSON.stringify({ run_ids }),
    }),

  // PyTorch 内部探针配置、校验与下钻查询
  getProbeConfig: () => req<ProbeConfig>("/api/probe/config"),
  setProbeConfig: (body: { hf_endpoint: string; cache_dir?: string | null }) =>
    req<ProbeConfig>("/api/probe/config", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  validateLocalModel: (path: string) =>
    req<LocalModelValidation>("/api/probe/validate-local", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),
  listCharSnapshots: () => req<CharSnapshotItem[]>("/api/probe/char-snapshots"),
  getProbeOverview: (rid: string) =>
    req<ProbeOverview>(`/api/runs/${rid}/probe/overview`),
  getProbeAttention: (rid: string, layer: number, head: number) =>
    req<AttentionSlice>(`/api/runs/${rid}/probe/attention?layer=${layer}&head=${head}`),
  getProbeToken: (rid: string, pos: number, layer: number) =>
    req<TokenDrilldown>(`/api/runs/${rid}/probe/token?pos=${pos}&layer=${layer}`),

  // 单变量批量扫参 (v0.4)
  getSweepVariables: (rid: string) =>
    req<SweepVariablesResponse>(`/api/sweeps/variables/${rid}`),
  startSweep: (body: StartSweepRequest) =>
    req<SweepRecord>("/api/sweeps", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  listSweeps: () => req<SweepRecord[]>("/api/sweeps"),
  getSweep: (sid: string) => req<SweepRecord>(`/api/sweeps/${sid}`),
  cancelSweep: (sid: string) =>
    req<SweepRecord>(`/api/sweeps/${sid}/cancel`, { method: "POST" }),

  // 研究报告导出与离线自包含实验包归档 (v0.4)
  getQuestionReportMd: (qid: string, share: boolean) =>
    req<QuestionReportMdResponse>(`/api/questions/${encodeURIComponent(qid)}/report.md?share=${share}`),
  getQuestionReportDownloadUrl: (qid: string, share: boolean) =>
    `/api/questions/${encodeURIComponent(qid)}/report.md?download=1&share=${share}`,
  exportBackup: async (kind: "question" | "run", id: string, includeArtifacts: boolean) => {
    const res = await checkedResponse(
      `/api/${kind}s/${encodeURIComponent(id)}/export.zip?include_artifacts=${includeArtifacts}`
    );
    if (!res.headers.get("content-type")?.startsWith("application/zip")) {
      throw new Error("未收到有效 ZIP 文件，请检查工作台服务。");
    }
    return res.blob();
  },
  importBundleZip: (body: File | ArrayBuffer): Promise<ArchiveImportResponse> => {
    return req<ArchiveImportResponse>("/api/archive/import", {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body,
    });
  },
};
