import { lazy, Suspense, useState } from "react";
import { api } from "./api";
import { useWorkspace } from "./hooks/useWorkspace";
import { SourceBadge } from "./components/Formatters";
import type {
  ExperimentMode,
  InferenceBackend,
  RunRecord,
  RunSource,
} from "./types";
import { DashboardView } from "./views/DashboardView";
import type { QuestionDrafts } from "./views/QuestionsView";

const CompareView = lazy(() => import("./views/CompareView").then(m => ({ default: m.CompareView })));
const InternalsView = lazy(() => import("./views/InternalsView").then(m => ({ default: m.InternalsView })));
const QuestionsView = lazy(() => import("./views/QuestionsView").then(m => ({ default: m.QuestionsView })));
const RunDetailView = lazy(() => import("./views/RunDetailView").then(m => ({ default: m.RunDetailView })));
const SweepsView = lazy(() => import("./views/SweepsView").then(m => ({ default: m.SweepsView })));
const ImportBundleModal = lazy(() => import("./components/ArchiveModal").then(m => ({ default: m.ImportBundleModal })));
const QuestionReportModal = lazy(() => import("./components/ArchiveModal").then(m => ({ default: m.QuestionReportModal })));
const NewQuestionModal = lazy(() => import("./components/Modals").then(m => ({ default: m.NewQuestionModal })));
const NewRunModal = lazy(() => import("./components/Modals").then(m => ({ default: m.NewRunModal })));
const SweepModal = lazy(() => import("./components/SweepModal").then(m => ({ default: m.SweepModal })));

type Page =
  | "dashboard"
  | "questions"
  | "sweeps"
  | "compare-inference"
  | "compare-pytorch"
  | "compare-probe"
  | "run-detail"
  | "internals";

export function App() {
  const { system, questions, runs, sweeps, refreshError, refreshAll } = useWorkspace();
  const [drafts, setDrafts] = useState<QuestionDrafts>({});
  const [page, setPage] = useState<Page>("dashboard");
  const [selectedQuestionId, setSelectedQuestionId] = useState<string | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedSweepId, setSelectedSweepId] = useState<string | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [backend, setBackend] = useState<InferenceBackend>("ollama");
  const [compareBackend, setCompareBackend] = useState<InferenceBackend>("ollama");
  const [preferredModels, setPreferredModels] = useState<Record<InferenceBackend, string>>({
    ollama: "qwen3:4b", openai_compatible: "",
  });

  const [showNewQuestion, setShowNewQuestion] = useState(false);
  const [showImportModal, setShowImportModal] = useState(false);
  const [reportModalQuestion, setReportModalQuestion] = useState<{
    id: string;
    title?: string;
  } | null>(null);
  const [sweepModalState, setSweepModalState] = useState<{
    open: boolean;
    baselineRunId?: string | null;
    questionId?: string | null;
  }>({ open: false });
  const [runModalState, setRunModalState] = useState<{
    open: boolean;
    source?: RunSource | ExperimentMode;
    questionId?: string | null;
    cloneFrom?: RunRecord | null;
  }>({ open: false });
  const [startingOllama, setStartingOllama] = useState(false);

  async function handleStartOllama() {
    setStartingOllama(true);
    try {
      await api.startOllama();
      await refreshAll();
    } catch (e: any) {
      alert(e.message || String(e));
    } finally {
      setStartingOllama(false);
    }
  }

  function openRun(rid: string) {
    setSelectedRunId(rid);
    setPage("run-detail");
  }

  function openQuestion(qid: string) {
    setSelectedQuestionId(qid);
    setPage("questions");
  }

  function openCompare(
    source: RunSource | ExperimentMode,
    runIds: string[]
  ) {
    setCompareIds(runIds);
    if (source === "ollama" || source === "openai_compatible") {
      setCompareBackend(source);
      setPage("compare-inference");
      return;
    }
    if (source === "pytorch-probe") {
      setPage("compare-probe");
      return;
    }
    if (source === "pytorch-train") {
      setPage("compare-pytorch");
      return;
    }
    const matched = runs.filter((r) => runIds.includes(r.spec.id));
    if (
      matched.length > 0 &&
      matched.every(
        (r) => r.spec.source === "pytorch" && r.spec.kind === "inference"
      )
    ) {
      setPage("compare-probe");
    } else {
      setPage("compare-pytorch");
    }
  }

  const provider = system?.inference_backends[backend];
  const models = provider?.models || [];
  const preferredModel = models.some((m) => m.name === preferredModels[backend])
    ? preferredModels[backend] : models[0]?.name || "";
  const pt = system?.pytorch;
  const probeRunCount = runs.filter(
    (r) => r.spec.source === "pytorch" && r.spec.kind === "inference"
  ).length;

  return (
    <div className="app">
      <header className="top">
        <div className="logo" onClick={() => setPage("dashboard")}>
          Latent <b>La</b>
          <i>b</i>
        </div>

        <span className="pill">
          <span
            className="dot"
            style={{ background: provider?.connected ? "var(--ok)" : "var(--dim)" }}
          />
          <select aria-label="默认推理后端" value={backend} onChange={(e) => setBackend(e.target.value as InferenceBackend)}>
            <option value="ollama">Ollama</option>
            <option value="openai_compatible">OpenAI 兼容</option>
          </select>
          <span>{!provider ? "检测中" : provider.connected ? "已连接" : "未连接"}</span>
          {backend === "ollama" && provider && !provider.connected && (
              <button
                className="btn sm"
                disabled={startingOllama}
                onClick={handleStartOllama}
              >
                {startingOllama ? "启动中…" : "一键启动"}
              </button>
          )}
        </span>

        {provider?.connected && models.length > 0 && (
          <span className="pill">
            默认模型
            <select
              style={{ padding: "1px 6px", border: 0, background: "transparent" }}
              value={preferredModel}
              aria-label="默认模型"
              onChange={(e) => setPreferredModels({ ...preferredModels, [backend]: e.target.value })}
            >
              {models.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.name}
                </option>
              ))}
            </select>
          </span>
        )}

        <span className="pill">
          <span
            className="dot"
            style={{ background: pt?.available ? "var(--torch)" : "var(--dim)" }}
          />
          {pt?.available ? (
            <>
              PyTorch <strong>{pt.device}</strong>
              {pt.gpu_name ? <span>· {pt.gpu_name}</span> : null}
              {pt.vram_total_gb ? (
                <span>
                  显存 <strong>{pt.vram_used_gb} / {pt.vram_total_gb} GB</strong>
                </span>
              ) : null}
            </>
          ) : (
            <span>PyTorch 未就绪</span>
          )}
        </span>

        <div className="spacer" />
        <button
          className="btn"
          onClick={() => setShowImportModal(true)}
          title="导入实验备份 (.zip)"
        >
          ↑ 导入实验包
        </button>
        <button className="btn" onClick={() => setShowNewQuestion(true)}>
          ＋ 新问题
        </button>
        <button
          className="btn primary"
          onClick={() => setRunModalState({ open: true })}
        >
          ▶ 新运行
        </button>
      </header>

      <nav className="side">
        <button
          className={`nav ${page === "dashboard" ? "on" : ""}`}
          onClick={() => setPage("dashboard")}
        >
          ◫ 仪表盘
        </button>
        <button
          className={`nav ${page === "questions" ? "on" : ""}`}
          onClick={() => setPage("questions")}
        >
          ？ 问题与实验
          <span className="tag" style={{ marginLeft: "auto" }}>
            {questions.length}
          </span>
        </button>

        <div className="sec">单变量对照</div>
        <button
          className={`nav ${page === "sweeps" ? "on" : ""}`}
          onClick={() => setPage("sweeps")}
        >
          ⇄ 批量扫参
          <span
            className="tag"
            style={{
              marginLeft: "auto",
              borderColor: sweeps.some((s) => s.status === "running")
                ? "var(--ok)"
                : undefined,
              color: sweeps.some((s) => s.status === "running")
                ? "var(--ok)"
                : undefined,
            }}
          >
            {sweeps.length}
          </span>
        </button>
        <button
          className={`nav ${page === "compare-inference" ? "on" : ""}`}
          onClick={() => { setCompareBackend(backend); setCompareIds([]); setPage("compare-inference"); }}
        >
          ⏱ 推理耗时对照
        </button>
        <button
          className={`nav ${page === "compare-pytorch" ? "on" : ""}`}
          onClick={() => setPage("compare-pytorch")}
        >
          📉 训练曲线对照
          <span className="src p" style={{ marginLeft: "auto" }}>
            P
          </span>
        </button>
        <button
          className={`nav ${page === "compare-probe" ? "on" : ""}`}
          onClick={() => setPage("compare-probe")}
        >
          🔬 内部激活对照
          <span className="src p" style={{ marginLeft: "auto" }}>
            P
          </span>
        </button>

        <div className="sec">模型内部</div>
        <button
          className={`nav ${page === "internals" ? "on" : ""}`}
          onClick={() => setPage("internals")}
        >
          ▦ 注意力与激活
          <span className="src p" style={{ marginLeft: "auto" }}>
            {probeRunCount > 0 ? probeRunCount : "P"}
          </span>
        </button>

        <div className="sec">最近运行 ({runs.length})</div>
        <div style={{ overflowY: "auto", flex: 1 }}>
          {runs.slice(0, 12).map((r) => (
            <button
              key={r.spec.id}
              className={`nav ${
                page === "run-detail" && selectedRunId === r.spec.id ? "on" : ""
              }`}
              style={{ fontSize: 12, padding: "5px 10px" }}
              onClick={() => openRun(r.spec.id)}
              title={`${r.spec.id} (${r.spec.source} / ${r.spec.kind})`}
            >
              <SourceBadge source={r.spec.source} kind={r.spec.kind} />
              <span
                style={{
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                {r.spec.id.replace("run-00", "#")} ·{" "}
                {r.meta.label || r.spec.model?.name || r.spec.model?.model_ref}
              </span>
            </button>
          ))}
        </div>
      </nav>

      <main className="main">
        {refreshError && <div role="alert" className="note warn">
          列表刷新失败，部分数据可能已过时。{refreshError} <button className="btn sm" onClick={() => refreshAll()}>重试</button>
        </div>}
        <Suspense fallback={<div role="status">正在加载…</div>}>
        {page === "dashboard" && (
          <DashboardView
            runs={runs}
            questions={questions}
            sweeps={sweeps}
            onOpenRun={openRun}
            onOpenQuestion={openQuestion}
            onOpenInternals={() => setPage("internals")}
            onOpenSweeps={(sid) => {
              if (sid) setSelectedSweepId(sid);
              setPage("sweeps");
            }}
            onOpenNewSweep={(baselineRunId) =>
              setSweepModalState({ open: true, baselineRunId })
            }
            onOpenImport={() => setShowImportModal(true)}
            onNewRun={(source) => setRunModalState({ open: true, source })}
            onNewQuestion={() => setShowNewQuestion(true)}
          />
        )}

        {page === "questions" && (
          <QuestionsView
            questions={questions}
            drafts={drafts}
            setDrafts={setDrafts}
            selectedId={selectedQuestionId}
            onSelectQuestion={setSelectedQuestionId}
            onNewQuestion={() => setShowNewQuestion(true)}
            onNewRunForQuestion={(qid, source) =>
              setRunModalState({ open: true, questionId: qid, source })
            }
            onCloneRun={(run) =>
              setRunModalState({
                open: true,
                cloneFrom: run,
                questionId: run.meta.question_id,
              })
            }
            onStartSweepForQuestion={(baselineRun, qid) =>
              setSweepModalState({
                open: true,
                baselineRunId: baselineRun.spec.id,
                questionId: qid,
              })
            }
            onExportQuestion={(question) =>
              setReportModalQuestion({ id: question.id, title: question.title })
            }
            onOpenRun={openRun}
            onOpenCompare={openCompare}
            onRefreshGlobal={refreshAll}
          />
        )}

        {page === "sweeps" && (
          <SweepsView
            sweeps={sweeps}
            selectedSweepId={selectedSweepId}
            onSelectSweep={setSelectedSweepId}
            onOpenNewSweep={(baselineRunId) =>
              setSweepModalState({ open: true, baselineRunId })
            }
            onOpenRun={openRun}
            onOpenQuestion={openQuestion}
            onOpenCompare={openCompare}
            onRefreshGlobal={refreshAll}
          />
        )}

        {page === "compare-inference" && (
          <CompareView
            key={compareBackend}
            mode={compareBackend}
            onChangeBackend={(value) => { setCompareIds([]); setCompareBackend(value); }}
            allRuns={runs}
            initialRunIds={compareIds}
            onOpenRun={openRun}
            onCloneRun={(run) =>
              setRunModalState({
                open: true,
                cloneFrom: run,
                questionId: run.meta.question_id,
              })
            }
            onStartSweep={(run) =>
              setSweepModalState({
                open: true,
                baselineRunId: run.spec.id,
                questionId: run.meta.question_id,
              })
            }
          />
        )}

        {page === "compare-pytorch" && (
          <CompareView
            mode="pytorch-train"
            allRuns={runs}
            initialRunIds={compareIds}
            onOpenRun={openRun}
            onCloneRun={(run) =>
              setRunModalState({
                open: true,
                cloneFrom: run,
                questionId: run.meta.question_id,
              })
            }
            onStartSweep={(run) =>
              setSweepModalState({
                open: true,
                baselineRunId: run.spec.id,
                questionId: run.meta.question_id,
              })
            }
          />
        )}

        {page === "compare-probe" && (
          <CompareView
            mode="pytorch-probe"
            allRuns={runs}
            initialRunIds={compareIds}
            onOpenRun={openRun}
            onCloneRun={(run) =>
              setRunModalState({
                open: true,
                cloneFrom: run,
                questionId: run.meta.question_id,
              })
            }
            onStartSweep={(run) =>
              setSweepModalState({
                open: true,
                baselineRunId: run.spec.id,
                questionId: run.meta.question_id,
              })
            }
          />
        )}

        {page === "run-detail" && selectedRunId && (
          <RunDetailView
            key={selectedRunId}
            runId={selectedRunId}
            listed={runs.find(r => r.spec.id === selectedRunId)}
            questions={questions}
            onBack={() => setPage("dashboard")}
            onCloneRun={(run) =>
              setRunModalState({
                open: true,
                cloneFrom: run,
                questionId: run.meta.question_id,
              })
            }
            onStartSweep={(run) =>
              setSweepModalState({
                open: true,
                baselineRunId: run.spec.id,
                questionId: run.meta.question_id,
              })
            }
            onOpenQuestion={openQuestion}
            onRefreshGlobal={refreshAll}
          />
        )}

        {page === "internals" && (
          <InternalsView
            runs={runs}
            onNewProbeRun={() =>
              setRunModalState({ open: true, source: "pytorch-probe" })
            }
            onOpenRun={openRun}
            onCloneRun={(run) =>
              setRunModalState({
                open: true,
                cloneFrom: run,
                questionId: run.meta.question_id,
              })
            }
            onOpenCompareProbe={(runIds) => openCompare("pytorch-probe", runIds)}
          />
        )}
        </Suspense>
      </main>

      <Suspense fallback={null}>
      {showNewQuestion && (
        <NewQuestionModal
          onClose={() => setShowNewQuestion(false)}
          onCreated={(q) => {
            setShowNewQuestion(false);
            refreshAll();
            openQuestion(q.id);
          }}
        />
      )}

      {sweepModalState.open && (
        <SweepModal
          runs={runs}
          questions={questions}
          defaultBaselineRunId={sweepModalState.baselineRunId}
          defaultQuestionId={sweepModalState.questionId}
          onClose={() => setSweepModalState({ open: false })}
          onStarted={(sweep) => {
            setSweepModalState({ open: false });
            refreshAll();
            setSelectedSweepId(sweep.id);
            setPage("sweeps");
          }}
        />
      )}

      {reportModalQuestion && (
        <QuestionReportModal
          questionId={reportModalQuestion.id}
          questionTitle={reportModalQuestion.title}
          onClose={() => setReportModalQuestion(null)}
        />
      )}

      {showImportModal && (
        <ImportBundleModal
          onClose={() => setShowImportModal(false)}
          onImported={() => {
            refreshAll();
          }}
          onOpenQuestion={openQuestion}
          onOpenSweep={(id) => { setSelectedSweepId(id); setPage("sweeps"); }}
          onOpenRun={openRun}
        />
      )}

      {runModalState.open && (
        <NewRunModal
          system={system}
          questions={questions}
          defaultQuestionId={runModalState.questionId}
          defaultSource={runModalState.source && runModalState.source !== "ollama" ? runModalState.source : backend}
          defaultModel={preferredModel}
          cloneFrom={runModalState.cloneFrom}
          onClose={() => setRunModalState({ open: false })}
          onStarted={(run) => {
            setRunModalState({ open: false });
            refreshAll();
            openRun(run.spec.id);
          }}
        />
      )}
      </Suspense>
    </div>
  );
}
