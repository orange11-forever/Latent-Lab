import { useEffect, useState } from "react";

// Include all selection parameters in key. Hide the previous result during render,
// before React runs the effect, and ignore out-of-order responses after cleanup.
export function useQuery<T>(key: string | null, fetchData: () => Promise<T>, refresh?: unknown) {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{
    key: string;
    attempt: number;
    data?: T;
    error?: string;
  }>();

  useEffect(() => {
    if (key === null) return;
    let current = true;
    fetchData().then(data => {
      if (current) setResult({ key, attempt, data });
    }).catch(error => {
      if (current) setResult({ key, attempt, error: error instanceof Error ? error.message : String(error) });
    });
    return () => { current = false; };
  }, [key, attempt, refresh]);

  const current = result?.key === key && result?.attempt === attempt ? result : null;
  return {
    data: current?.data,
    error: current?.error,
    retry: () => setAttempt(index => index + 1),
  };
}
