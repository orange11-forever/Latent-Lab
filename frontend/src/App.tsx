import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { SourceBadge } from "./components/Formatters";
import { NewQuestionModal, NewRunModal } from "./components/Modals";
import type { Question, RunRecord, SystemStatus } from "./types";
import { CompareView } from "./views/CompareView";
import { DashboardView } from "./views/DashboardView";
import { QuestionsView } from "./views/QuestionsView";
import { RoadmapV2View } from "./views/RoadmapV2View";
import { RunDetailView } from "./views/RunDetailView";

type Page =
  | "dashboard"
  | "questions"
  | "compare-ollama"
  | "compare-pytorch"
  | "run-detail"
  | "roadmap-v2";

export function App() {
  const [system, setSystem] = useState<SystemStatus | null>(null);
  const [questions, setQuestions] = useState<Question[]>([]);
  const [runs, setRuns] = useState<RunRecord[]>([]);

  const [page, setPage] = useState<Page>("dashboard");
  const [selectedQuestionId, setSelectedQuestionId] = useState<string | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [preferredModel, setPreferredModel] = useState<string>("qwen3:4b");

  const [showNewQuestion, setShowNewQuestion] = useState(false);
  const [runModalState, setRunModalState] = useState<{
    open: boolean;
    source?: "ollama" | "pytorch";
    questionId?: string | null;
    cloneFrom?: RunRecord | null;
  }>({ open: false });
  const [startingOllama, setStartingOllama] = useState(false);

  const refreshAll = useCallback(async () => {
    try {
      const [sys, qs, rs] = await Promise.all([
        api.getSystemStatus(),
        api.listQuestions(),
        api.listRuns(),
      ]);
      setSystem(sys);
      setQuestions(qs);
      setRuns(rs);
      if (sys.ollama.models && sys.ollama.models.length > 0) {
        setPreferredModel((prev) =>
          sys.ollama.models!.some((m) => m.name === prev)
            ? prev
            : sys.ollama.models!.find((m) => m.name.includes("qwen3:4b"))?.name ||
              sys.ollama.models!.find((m) => m.name.includes("qwen"))?.name ||
              sys.ollama.models![0].name
        );
      }
    } catch {
      // ignore transient error
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  // 有运行在进行时加快刷新频率
  const hasActiveRun = runs.some(
    (r) => r.status.status === "running" || r.status.status === "queued"
  );
  useEffect(() => {
    const iv = setInterval(refreshAll, hasActiveRun ? 1500 : 6000);
    return () => clearInterval(iv);
  }, [hasActiveRun, refreshAll]);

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

  function openCompare(source: "ollama" | "pytorch", runIds: string[]) {
    setCompareIds(runIds);
    setPage(source === "ollama" ? "compare-ollama" : "compare-pytorch");
  }

  const ollamaOk = Boolean(system?.ollama.connected);
  const pt = system?.pytorch;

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
            style={{ background: ollamaOk ? "var(--ok)" : "var(--bad)" }}
          />
          {ollamaOk ? (
            <>
              Ollama 已连接 <strong>v{system?.ollama.version}</strong>
            </>
          ) : (
            <>
              <span>Ollama 未启动</span>
              <button
                className="btn sm"
                disabled={startingOllama}
                onClick={handleStartOllama}
              >
                {startingOllama ? "启动中…" : "一键启动"}
              </button>
            </>
          )}
        </span>

        {ollamaOk && (system?.ollama.models?.length || 0) > 0 && (
          <span className="pill">
            默认模型
            <select
              style={{ padding: "1px 6px", border: 0, background: "transparent" }}
              value={preferredModel}
              onChange={(e) => setPreferredModel(e.target.value)}
            >
              {system!.ollama.models!.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.name}
                </option>
              ))}
            </select>
            <SourceBadge source="ollama" />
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
          className={`nav ${page === "compare-ollama" ? "on" : ""}`}
          onClick={() => setPage("compare-ollama")}
        >
          ⏱ 推理耗时对照
          <span className="src o" style={{ marginLeft: "auto" }}>
            O
          </span>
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

        <div className="sec">模型内部（路线）</div>
        <button
          className={`nav ${page === "roadmap-v2" ? "on" : ""}`}
          onClick={() => setPage("roadmap-v2")}
        >
          ▦ 注意力与激活
          <span className="tag" style={{ marginLeft: "auto" }}>
            v2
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
            >
              <span
                className={`src ${r.spec.source === "ollama" ? "o" : "p"}`}
                style={{ padding: "0 5px", fontSize: 10 }}
              >
                {r.spec.source === "ollama" ? "O" : "P"}
              </span>
              <span
                style={{
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                {r.spec.id.replace("run-00", "#")} ·{" "}
                {r.meta.label || r.spec.model?.name}
              </span>
            </button>
          ))}
        </div>
      </nav>

      <main className="main">
        {page === "dashboard" && (
          <DashboardView
            runs={runs}
            questions={questions}
            onOpenRun={openRun}
            onOpenQuestion={openQuestion}
            onNewRun={(source) => setRunModalState({ open: true, source })}
            onNewQuestion={() => setShowNewQuestion(true)}
          />
        )}

        {page === "questions" && (
          <QuestionsView
            questions={questions}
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
            onOpenRun={openRun}
            onOpenCompare={openCompare}
            onRefreshGlobal={refreshAll}
          />
        )}

        {page === "compare-ollama" && (
          <CompareView
            mode="ollama"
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
          />
        )}

        {page === "compare-pytorch" && (
          <CompareView
            mode="pytorch"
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
          />
        )}

        {page === "run-detail" && selectedRunId && (
          <RunDetailView
            runId={selectedRunId}
            questions={questions}
            onBack={() => setPage("dashboard")}
            onCloneRun={(run) =>
              setRunModalState({
                open: true,
                cloneFrom: run,
                questionId: run.meta.question_id,
              })
            }
            onOpenQuestion={openQuestion}
            onRefreshGlobal={refreshAll}
          />
        )}

        {page === "roadmap-v2" && <RoadmapV2View />}
      </main>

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

      {runModalState.open && (
        <NewRunModal
          system={system}
          questions={questions}
          defaultQuestionId={runModalState.questionId}
          defaultSource={runModalState.source}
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
    </div>
  );
}
