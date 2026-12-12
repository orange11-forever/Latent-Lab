import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Question, RunRecord, SweepRecord, SystemStatus } from "../types";
import { activeStatus } from "./useLiveRun";

// Newest first. Refresh through the last active row, then reuse unchanged history.
// A manual change or periodic full pass also picks up metadata edits in other windows.
async function readRuns(cached: RunRecord[]) {
  const limit = 100;
  const result = new Map<string, RunRecord>();
  for (let offset = 0; ; offset += limit) {
    const page = await api.listRuns({ limit, offset });
    const count = result.size;
    for (const record of page) result.set(record.spec.id, record);
    if (page.length < limit || result.size === count) break;
    if (cached.length && result.has(cached[0].spec.id) &&
        cached.every(r => !activeStatus(r.status.status) || result.has(r.spec.id))) {
      for (const record of cached) {
        if (!result.has(record.spec.id)) result.set(record.spec.id, record);
      }
      break;
    }
  }
  return [...result.values()];
}

export function useWorkspace() {
  const [system, setSystem] = useState<SystemStatus | null>(null);
  const [questions, setQuestions] = useState<Question[]>([]);
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [sweeps, setSweeps] = useState<SweepRecord[]>([]);
  const [refreshError, setRefreshError] = useState("");
  const discovering = useRef(false);
  const refreshing = useRef(false);
  const requested = useRef(false);
  const history = useRef<RunRecord[]>([]);
  const lastFull = useRef(0);

  const refreshAll = useCallback(async (force = true) => {
    if (!discovering.current) {
      discovering.current = true;
      api.getSystemStatus().then(setSystem).catch(() => setSystem(null))
        .finally(() => { discovering.current = false; });
    }
    if (refreshing.current) {
      // Never drop a mutation's refresh when a background poll is still in flight.
      if (force) requested.current = true;
      return;
    }
    refreshing.current = true;
    do {
      requested.current = false;
      const full = force || Date.now() - lastFull.current >= 60_000;
      const results = await Promise.allSettled([
        api.listQuestions().then(setQuestions),
        readRuns(full ? [] : history.current).then(records => {
          history.current = records;
          if (full) lastFull.current = Date.now();
          setRuns(records);
        }),
        api.listSweeps().then(setSweeps),
      ]);
      const failure = results.find(r => r.status === "rejected");
      setRefreshError(failure?.status === "rejected" ? String(failure.reason) : "");
      force = true;
    } while (requested.current);
    refreshing.current = false;
  }, []);

  useEffect(() => { refreshAll(); }, [refreshAll]);
  const active = runs.some(r => activeStatus(r.status.status)) || sweeps.some(s => activeStatus(s.status));
  useEffect(() => {
    const timer = setInterval(() => refreshAll(false), active ? 1500 : 6000);
    return () => clearInterval(timer);
  }, [active, refreshAll]);
  return { system, questions, runs, sweeps, refreshError, refreshAll };
}
