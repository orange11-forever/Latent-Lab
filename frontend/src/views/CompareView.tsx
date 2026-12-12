import { useEffect, useState } from "react";
import { api } from "../api";
import { RUN_COLORS } from "../components/EChart";
import { SourceBadge, StatusBadge } from "../components/Formatters";
import { ExternalCompareBody } from "../components/compare/ExternalCompareBody";
import { TorchCompareBody } from "../components/compare/TorchCompareBody";
import { ProbeCompareBody } from "../components/compare/ProbeCompareBody";
import { useQuery } from "../hooks/useQuery";
import type {
  ExperimentMode,
  InferenceBackend,
  RunRecord,
} from "../types";

export function CompareView({
  mode,
  onChangeBackend,
  allRuns,
  initialRunIds,
  onOpenRun,
  onCloneRun,
  onStartSweep,
}: {
  mode: InferenceBackend | "pytorch" | ExperimentMode;
  onChangeBackend?: (backend: InferenceBackend) => void;
  allRuns: RunRecord[];
  initialRunIds: string[];
  onOpenRun: (rid: string) => void;
  onCloneRun: (run: RunRecord) => void;
  onStartSweep?: (run: RunRecord) => void;
}) {
  const effectiveMode = mode === "pytorch" ? "pytorch-train" : mode;
  const external = effectiveMode === "ollama" || effectiveMode === "openai_compatible";

  const candidates = allRuns.filter((r) => {
    if (external) return r.spec.source === effectiveMode;
    if (effectiveMode === "pytorch-probe") {
      return r.spec.source === "pytorch" && r.spec.kind === "inference";
    }
    return r.spec.source === "pytorch" && r.spec.kind !== "inference";
  });

  const [selectedIds, setSelectedIds] = useState<string[]>(() => {
    const validInit = initialRunIds.filter((id) =>
      candidates.some((c) => c.spec.id === id)
    );
    if (validInit.length >= 2) return validInit;
    return candidates.slice(0, Math.min(3, candidates.length)).map((r) => r.spec.id);
  });
  const [heatRunId, setHeatRunId] = useState<string>("");
  const measurementState = candidates.filter((r) => selectedIds.includes(r.spec.id)).map((r) =>
    [r.spec.id, r.status.status, r.summary.aggregate?.wall_s?.n, r.summary.last_step].join("/")
  ).join(",");

  useEffect(() => {
    const validInit = initialRunIds.filter((id) =>
      candidates.some((c) => c.spec.id === id)
    );
    if (validInit.length >= 2) {
      setSelectedIds(validInit);
      return;
    }
    setSelectedIds((prev) => {
      const stillValid = prev.filter((id) =>
        candidates.some((c) => c.spec.id === id)
      );
      if (stillValid.length >= 2) return stillValid;
      return candidates
        .slice(0, Math.min(3, candidates.length))
        .map((r) => r.spec.id);
    });
  }, [effectiveMode, initialRunIds.join(","), candidates.length]);

  const validSelected = selectedIds.filter(id => candidates.some(c => c.spec.id === id));
  const { data: cmp, error: err, retry } = useQuery(
    validSelected.length >= 2 ? `${effectiveMode}/${validSelected.join(",")}` : null,
    () => api.compareRuns(validSelected),
    measurementState,
  );

  function toggleRun(id: string) {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  const titleText =
    external
      ? "推理耗时对照"
      : effectiveMode === "pytorch-probe"
      ? "内部层激活对照（PyTorch 探针链路）"
      : "训练曲线对照（PyTorch 训练链路）";

  const subText =
    external
      ? "选择同一服务的实验，对照采样设置、首分块延迟和各轮耗时。"
      : effectiveMode === "pytorch-probe"
      ? "核对两次 PyTorch 内部探针的单变量条件（如提示词变化、精度、训练前后快照），将逐层 L2 范数、异常尖峰与稀疏度叠放对照"
      : "核对训练实验的单变量条件，将损失、梯度范数和参数移动曲线叠放在同一坐标系中比较";

  const badgeSource = external ? effectiveMode : "pytorch";
  const badgeKind =
    effectiveMode === "pytorch-probe"
      ? "inference"
      : effectiveMode === "pytorch-train"
      ? "training"
      : undefined;

  return (
    <div>
      <h1>
        <SourceBadge source={badgeSource} kind={badgeKind} />
        <span>{titleText}</span>
      </h1>
      <div className="sub">{subText}</div>

      <div className="card" style={{ marginBottom: 14 }}>
        <h3>
          <span>选择参与对照的运行（至少选 2 次，当前已选 {selectedIds.length} 次）</span>
          <span className="r">
            {onStartSweep && candidates.length > 0 && (
              <button
                className="btn sm"
                onClick={() => {
                  const base =
                    candidates.find((c) => c.spec.id === selectedIds[0]) ||
                    candidates[0];
                  if (base) onStartSweep(base);
                }}
                title="基于当前首项运行发起单变量多组扫参"
              >
                ⇄ 批量扫参
              </button>
            )}
            {external && onChangeBackend && (
              <label className="mini" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                推理后端
                <select
                  value={effectiveMode}
                  onChange={(e) => onChangeBackend(e.target.value as InferenceBackend)}
                >
                  <option value="ollama">Ollama</option>
                  <option value="openai_compatible">OpenAI 兼容</option>
                </select>
              </label>
            )}
          </span>
        </h3>
        {candidates.length < 2 ? (
          <div className="note info">
            当前模式下共有 {candidates.length} 次运行，至少完成 2 次运行后即可在此进行单变量并排对照。
          </div>
        ) : (
          <div className="chip-list">
            {candidates.map((r) => {
              const on = selectedIds.includes(r.spec.id);
              const colorIdx = selectedIds.indexOf(r.spec.id);
              return (
                <button
                  type="button" aria-pressed={on}
                  key={r.spec.id}
                  className={`chip ${
                    on ? (external ? "on" : "on-p") : ""
                  }`}
                  onClick={() => toggleRun(r.spec.id)}
                >
                  {on && (
                    <span
                      style={{
                        color: RUN_COLORS[colorIdx % RUN_COLORS.length],
                        fontWeight: 700,
                      }}
                    >
                      ■
                    </span>
                  )}
                  <b>{r.spec.id}</b>
                  <span>
                    {r.meta.label || r.spec.model?.name || r.spec.model?.model_ref}
                  </span>
                  <StatusBadge status={r.status.status} />
                </button>
              );
            })}
          </div>
        )}
      </div>

      {err && <div className="note bad" role="alert">{err} <button className="btn sm" onClick={retry}>重试</button></div>}

      {cmp && (
        <>
          <div
            className={`note ${
              cmp.comparison.control_status === "single_variable"
                ? "ok"
                : cmp.comparison.control_status === "identical"
                ? "info"
                : "warn"
            }`}
            style={{ marginBottom: 12 }}
          >
            <b>控制变量核验：</b>
            {cmp.comparison.control_message}
            {cmp.comparison.env_warnings.map((w, i) => (
              <div key={i} style={{ marginTop: 4 }}>
                ⚠ {w}
              </div>
            ))}
          </div>

          {!cmp.comparison.can_overlay ? (
            <div className="chip-list">{cmp.runs.map((r) => (
              <button key={r.spec.id} className="btn" onClick={() => onOpenRun(r.spec.id)}>
                {r.spec.id} · {r.spec.environment.base_url || r.spec.source} →
              </button>
            ))}</div>
          ) : external ? (
            <ExternalCompareBody
              cmp={cmp}
              onOpenRun={onOpenRun}
              onCloneRun={onCloneRun}
              onStartSweep={onStartSweep}
            />
          ) : effectiveMode === "pytorch-probe" ? (
            <ProbeCompareBody
              cmp={cmp}
              onOpenRun={onOpenRun}
              onCloneRun={onCloneRun}
              onStartSweep={onStartSweep}
            />
          ) : (
            <TorchCompareBody
              cmp={cmp}
              heatRunId={validSelected.includes(heatRunId) ? heatRunId : cmp.runs[0]?.spec.id}
              onChangeHeatRun={setHeatRunId}
              onOpenRun={onOpenRun}
              onCloneRun={onCloneRun}
              onStartSweep={onStartSweep}
            />
          )}
        </>
      )}
    </div>
  );
}
