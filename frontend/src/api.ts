import type {
  CompareResult,
  OllamaStatus,
  Question,
  RunRecord,
  SystemStatus,
} from "./types";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || JSON.stringify(data);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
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

  listRuns: (params?: { question_id?: string; source?: string }) => {
    const sp = new URLSearchParams();
    if (params?.question_id) sp.set("question_id", params.question_id);
    if (params?.source) sp.set("source", params.source);
    const qs = sp.toString();
    return req<RunRecord[]>(`/api/runs${qs ? `?${qs}` : ""}`);
  },
  getRun: (rid: string) => req<RunRecord>(`/api/runs/${rid}`),
  pollEvents: (rid: string, offset: number) =>
    req<{ events: any[]; next_offset: number; status: any; summary?: any }>(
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
  cancelRun: (rid: string) =>
    req<RunRecord>(`/api/runs/${rid}/cancel`, { method: "POST" }),
  compareRuns: (run_ids: string[]) =>
    req<CompareResult>("/api/runs/compare", {
      method: "POST",
      body: JSON.stringify({ run_ids }),
    }),
};
