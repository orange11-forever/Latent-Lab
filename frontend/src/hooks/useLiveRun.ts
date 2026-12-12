import { useEffect, useState } from "react";
import { api } from "../api";
import type { RunRecord } from "../types";

export const activeStatus = (status: string) => ["queued", "running", "stalled"].includes(status);

// One reader per panel. Never start another request before advancing the byte offset.
export function useLiveRun(id?: string, listed?: RunRecord, onFinished?: () => void) {
  const [record, setRun] = useState<RunRecord | null>(null);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    setRun(null);
    setError("");
    if (!id) return;
    const runId = id;
    let current = true;
    let offset: number | undefined;
    let timer: ReturnType<typeof setTimeout>;

    async function read() {
      try {
        if (offset == null) {
          const first = await api.getRun(runId);
          if (!current) return;
          setRun(first);
          if (!activeStatus(first.status.status)) return;
          offset = first.next_offset ?? 0;
        } else {
          const update = await api.pollEvents(runId, offset);
          if (!current) return;
          const reset = offset === 0;
          offset = update.next_offset;
          setRun(prev => prev?.spec.id === runId ? {
            ...prev,
            status: update.status,
            summary: update.summary ?? prev.summary,
            next_offset: update.next_offset,
            events: reset ? update.events : update.events.length ? [...prev.events ?? [], ...update.events] : prev.events,
          } : prev);
          setError("");
          if (!activeStatus(update.status.status)) {
            onFinished?.();
            // The full detail view also includes final stdout and metadata.
            if (onFinished) {
              const final = await api.getRun(runId);
              if (current) setRun(final);
            }
            return;
          }
        }
      } catch (e) {
        if (!current) return;
        setError(e instanceof Error ? e.message : String(e));
        if (offset == null) return;
      }
      if (current) timer = setTimeout(read, 500);
    }
    read();
    return () => { current = false; clearTimeout(timer); };
  }, [id, revision, onFinished]);

  let run = record?.spec.id === id ? record : null;
  // Incremental responses may omit a summary. Use a fresher indexed summary
  // only for active runs, without downgrading the final record to a stale list row.
  if (run && listed && listed.spec.id === id && activeStatus(run.status.status) &&
    ((listed.summary.last_step ?? -1) > (run.summary.last_step ?? -1) ||
     (listed.summary.trials?.length ?? 0) > (run.summary.trials?.length ?? 0))) {
    run = { ...run, summary: listed.summary };
  }
  return { run, setRun, error, retry: () => setRevision(prev => prev + 1) };
}
