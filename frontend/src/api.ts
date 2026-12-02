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

export async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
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
    throw new Error(detail);
  }
  return res.json();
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

  listRuns: (params?: { question_id?: string; source?: string; kind?: string }) => {
    const sp = new URLSearchParams();
    if (params?.question_id) sp.set("question_id", params.question_id);
    if (params?.source) sp.set("source", params.source);
    if (params?.kind) sp.set("kind", params.kind);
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
  getQuestionReportMd: (qid: string) =>
    req<QuestionReportMdResponse>(`/api/questions/${qid}/report.md`),
  getQuestionReportDownloadUrl: (qid: string) =>
    `/api/questions/${encodeURIComponent(qid)}/report.md?download=1`,
  getQuestionExportZipUrl: (qid: string, includeArtifacts: boolean) =>
    `/api/questions/${encodeURIComponent(qid)}/export.zip?include_artifacts=${
      includeArtifacts ? "true" : "false"
    }`,
  getRunExportZipUrl: (rid: string, includeArtifacts: boolean) =>
    `/api/runs/${encodeURIComponent(rid)}/export.zip?include_artifacts=${
      includeArtifacts ? "true" : "false"
    }`,
  importBundleZip: async (file: File | ArrayBuffer): Promise<ArchiveImportResponse> => {
    const body = file instanceof ArrayBuffer ? file : await file.arrayBuffer();
    return req<ArchiveImportResponse>("/api/archive/import", {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body,
    });
  },
};
