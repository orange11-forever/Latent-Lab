import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { SourceBadge } from "./Formatters";
import type {
  Question,
  RunRecord,
  SweepRecord,
  SweepVariableOption,
  SweepVariablesResponse,
} from "../types";

function fmtCandidateVal(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "object") return JSON.stringify(v);
  const s = String(v);
  return s.length > 48 ? `${s.slice(0, 45)}…` : s;
}

function sameVal(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

function dedupeValues(arr: any[]): any[] {
  const seen = new Set<string>();
  const out: any[] = [];
  for (const item of arr) {
    const key = JSON.stringify(item);
    if (!seen.has(key)) {
      seen.add(key);
      out.push(item);
    }
  }
  return out;
}

export function SweepModal({
  runs,
  questions,
  defaultBaselineRunId,
  defaultQuestionId,
  onClose,
  onStarted,
}: {
  runs: RunRecord[];
  questions: Question[];
  defaultBaselineRunId?: string | null;
  defaultQuestionId?: string | null;
  onClose: () => void;
  onStarted: (sweep: SweepRecord) => void;
}) {
  const initialRunId = defaultBaselineRunId || runs[0]?.spec.id || "";
  const [baselineRunId, setBaselineRunId] = useState<string>(initialRunId);

  const [varsResp, setVarsResp] = useState<SweepVariablesResponse | null>(null);
  const [loadingVars, setLoadingVars] = useState<boolean>(false);
  const [varsErr, setVarsErr] = useState<string>("");

  const [variableKey, setVariableKey] = useState<string>("");
  const [rawNumericInput, setRawNumericInput] = useState<string>("");
  const [choicePool, setChoicePool] = useState<any[]>([]);
  const [selectedChoices, setSelectedChoices] = useState<any[]>([]);
  const [customEnumVal, setCustomEnumVal] = useState<string>("");

  const resolveDefaultQuestion = (rid: string, preferExplicit: boolean) => {
    if (preferExplicit && defaultQuestionId) {
      return { mode: "existing" as const, qid: defaultQuestionId };
    }
    const matchedRun = runs.find((r) => r.spec.id === rid);
    if (matchedRun?.meta.question_id) {
      return { mode: "existing" as const, qid: matchedRun.meta.question_id };
    }
    return { mode: "auto" as const, qid: questions[0]?.id || "" };
  };

  const initQ = resolveDefaultQuestion(initialRunId, true);
  const [questionMode, setQuestionMode] = useState<"auto" | "existing">(initQ.mode);
  const [selectedQuestionId, setSelectedQuestionId] = useState<string>(initQ.qid);
  const [title, setTitle] = useState<string>("");

  const [submitting, setSubmitting] = useState<boolean>(false);
  const [submitErr, setSubmitErr] = useState<string>("");

  useEffect(() => {
    if (!baselineRunId) {
      setVarsResp(null);
      setVariableKey("");
      return;
    }
    let alive = true;
    setLoadingVars(true);
    setVarsErr("");
    api
      .getSweepVariables(baselineRunId)
      .then((res) => {
        if (!alive) return;
        setVarsResp(res);
        const firstVar = res.variables[0];
        setVariableKey(firstVar ? firstVar.key : "");
      })
      .catch((e: any) => {
        if (!alive) return;
        setVarsResp(null);
        setVariableKey("");
        setVarsErr(e.message || String(e));
      })
      .finally(() => {
        if (alive) setLoadingVars(false);
      });
    return () => {
      alive = false;
    };
  }, [baselineRunId]);

  const selectedVar: SweepVariableOption | undefined = useMemo(
    () => varsResp?.run_id === baselineRunId ? varsResp.variables.find((v) => v.key === variableKey) : undefined,
    [baselineRunId, varsResp, variableKey]
  );

  useEffect(() => {
    if (!selectedVar) {
      setRawNumericInput("");
      setChoicePool([]);
      setSelectedChoices([]);
      setCustomEnumVal("");
      return;
    }
    if (selectedVar.type === "float" || selectedVar.type === "int") {
      setRawNumericInput((selectedVar.suggested || []).map((v) => String(v)).join(", "));
      setChoicePool([]);
      setSelectedChoices([]);
    } else {
      const baseChoices =
        selectedVar.choices && selectedVar.choices.length > 0
          ? selectedVar.choices
          : selectedVar.type === "bool"
          ? [false, true]
          : [];
      const merged = dedupeValues([
        ...baseChoices,
        ...(selectedVar.suggested || []),
        ...(selectedVar.current !== undefined && selectedVar.current !== null
          ? [selectedVar.current]
          : []),
      ]);
      setChoicePool(merged);
      const preselected =
        selectedVar.suggested && selectedVar.suggested.length > 0
          ? dedupeValues(selectedVar.suggested)
          : merged;
      setSelectedChoices(preselected);
      setCustomEnumVal("");
    }
  }, [selectedVar]);

  const parsedCandidates = useMemo(() => {
    if (!selectedVar) {
      return { values: [] as any[], parseError: "" };
    }
    if (selectedVar.type === "float" || selectedVar.type === "int") {
      const tokens = rawNumericInput
        .split(/[,，;；\s]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      const invalid: string[] = [];
      const nums: number[] = [];
      for (const tok of tokens) {
        const n = Number(tok);
        if (!Number.isFinite(n)) {
          invalid.push(tok);
          continue;
        }
        if (selectedVar.type === "int" && !Number.isInteger(n)) {
          invalid.push(tok);
          continue;
        }
        nums.push(n);
      }
      const distinct = dedupeValues(nums);
      if (invalid.length > 0) {
        return {
          values: distinct,
          parseError:
            selectedVar.type === "int"
              ? `存在非整数输入：${invalid.join(", ")}`
              : `存在无效数值：${invalid.join(", ")}`,
        };
      }
      return { values: distinct, parseError: "" };
    }
    return { values: dedupeValues(selectedChoices), parseError: "" };
  }, [selectedVar, rawNumericInput, selectedChoices]);

  const countValid =
    parsedCandidates.values.length >= 2 && parsedCandidates.values.length <= 12;
  const canSubmit =
    Boolean(baselineRunId) &&
    Boolean(selectedVar) &&
    !loadingVars &&
    !parsedCandidates.parseError &&
    countValid &&
    !submitting;

  function handleBaselineChange(nextRid: string) {
    setBaselineRunId(nextRid);
    setVarsResp(null);
    setSubmitErr("");
    const nextQ = resolveDefaultQuestion(nextRid, false);
    setQuestionMode(nextQ.mode);
    setSelectedQuestionId(nextQ.qid);
  }

  function toggleChoice(val: any) {
    setSelectedChoices((prev) => {
      const exists = prev.some((item) => sameVal(item, val));
      if (exists) {
        return prev.filter((item) => !sameVal(item, val));
      }
      return [...prev, val];
    });
  }

  function fillSuggestedChoices() {
    if (!selectedVar) return;
    const rec =
      selectedVar.suggested && selectedVar.suggested.length > 0
        ? dedupeValues(selectedVar.suggested)
        : choicePool;
    setSelectedChoices(rec);
  }

  function addCustomEnum() {
    const trimmed = customEnumVal.trim();
    if (!trimmed) return;
    setChoicePool((prev) => dedupeValues([...prev, trimmed]));
    setSelectedChoices((prev) => dedupeValues([...prev, trimmed]));
    setCustomEnumVal("");
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!canSubmit || !selectedVar) return;
    setSubmitting(true);
    setSubmitErr("");
    try {
      const sweep = await api.startSweep({
        baseline_run_id: baselineRunId,
        variable_key: selectedVar.key,
        values: parsedCandidates.values,
        auto_create_question: questionMode === "auto",
        question_id:
          questionMode === "existing" ? selectedQuestionId || null : null,
        title: title.trim() || null,
      });
      onStarted(sweep);
    } catch (ex: any) {
      setSubmitErr(ex.message || String(ex));
    } finally {
      setSubmitting(false);
    }
  }

  const activeBaselineRun = runs.find((r) => r.spec.id === baselineRunId);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h3 style={{ fontSize: 15, marginBottom: 4 }}>
          ⇄ 「只改一个条件」批量单变量扫参向导
        </h3>
        <div className="sub">
          以一次已有运行为基准冻结其余全部条件，仅让单个控制变量依次取多个候选值执行对照实验。
        </div>

        {runs.length === 0 && !defaultBaselineRunId ? (
          <div>
            <div className="note info" style={{ marginBottom: 14 }}>
              还没有任何运行记录。请先执行至少一次推理、探针或训练运行作为基准实验，再发起单变量扫参。
            </div>
            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button className="btn" onClick={onClose}>
                关闭
              </button>
            </div>
          </div>
        ) : (
          <form onSubmit={handleSubmit}>
            <div className="field">
              <label>1. 选择基准运行（将完整继承其模型、输入、随机种子与其余超参）</label>
              <select
                value={baselineRunId}
                onChange={(e) => handleBaselineChange(e.target.value)}
              >
                {runs.map((r) => (
                  <option key={r.spec.id} value={r.spec.id}>
                    {r.spec.id} · [{r.spec.source}/{r.spec.kind}] ·{" "}
                    {r.meta.label || r.spec.model?.name || r.spec.model?.model_ref || "未命名"}{" "}
                    ({r.status.status})
                  </option>
                ))}
                {baselineRunId && !activeBaselineRun && (
                  <option value={baselineRunId}>{baselineRunId}</option>
                )}
              </select>
              {varsResp && (
                <div className="mini" style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 2 }}>
                  <SourceBadge source={varsResp.source} kind={varsResp.kind} />
                  <span>基准摘要：{varsResp.baseline_label}</span>
                </div>
              )}
            </div>

            {loadingVars && (
              <div className="note info" style={{ marginBottom: 10 }}>
                正在读取该基准运行支持的控制变量列表…
              </div>
            )}
            {varsErr && (
              <div className="note bad" style={{ marginBottom: 10 }}>
                读取控制变量失败：{varsErr}
              </div>
            )}

            {varsResp && varsResp.variables.length > 0 && (
              <>
                <div className="field">
                  <label>2. 选择唯一要改变的控制变量</label>
                  <select
                    value={variableKey}
                    onChange={(e) => setVariableKey(e.target.value)}
                  >
                    {varsResp.variables.map((v) => (
                      <option key={v.key} value={v.key}>
                        {v.label} ({v.key}) — 当前基准值: {fmtCandidateVal(v.current)}
                      </option>
                    ))}
                  </select>
                </div>

                {selectedVar && (
                  <div
                    className="card"
                    style={{
                      background: "var(--panel2)",
                      marginBottom: 12,
                      padding: "11px 13px",
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                        marginBottom: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <span style={{ fontSize: 12 }}>
                        当前基准值:{" "}
                        <strong style={{ color: "var(--warn)" }}>
                          {fmtCandidateVal(selectedVar.current)}
                        </strong>{" "}
                        <span className="tag" style={{ marginLeft: 4 }}>
                          类型: {selectedVar.type}
                        </span>
                      </span>

                      {selectedVar.type === "float" || selectedVar.type === "int" ? (
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() =>
                            setRawNumericInput(
                              (selectedVar.suggested || []).map((v) => String(v)).join(", ")
                            )
                          }
                        >
                          恢复推荐值
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn sm"
                          onClick={fillSuggestedChoices}
                        >
                          填入推荐候选值
                        </button>
                      )}
                    </div>

                    {selectedVar.type === "float" || selectedVar.type === "int" ? (
                      <div className="field" style={{ marginBottom: 6 }}>
                        <label>
                          输入候选值序列（逗号或空格分隔，需 2–12 个不同{selectedVar.type === "int" ? "整数" : "数值"}）
                        </label>
                        <input
                          type="text"
                          value={rawNumericInput}
                          onChange={(e) => setRawNumericInput(e.target.value)}
                          placeholder={(selectedVar.suggested || []).join(", ")}
                        />
                      </div>
                    ) : (
                      <div>
                        <div className="mini" style={{ marginBottom: 6 }}>
                          点击切换要纳入扫参的候选值（需选 2–12 项）：
                        </div>
                        <div className="chip-list" style={{ marginBottom: 8 }}>
                          {choicePool.map((c, idx) => {
                            const active = selectedChoices.some((item) => sameVal(item, c));
                            const isBase = sameVal(c, selectedVar.current);
                            return (
                              <span
                                key={`${idx}-${JSON.stringify(c)}`}
                                className={`chip ${active ? "on" : ""}`}
                                onClick={() => toggleChoice(c)}
                              >
                                <input
                                  type="checkbox"
                                  checked={active}
                                  readOnly
                                  style={{ pointerEvents: "none" }}
                                />
                                <span>{fmtCandidateVal(c)}</span>
                                {isBase && <span className="tag">基准</span>}
                              </span>
                            );
                          })}
                        </div>
                        {selectedVar.type === "enum" && !selectedVar.choices?.length && (
                          <div style={{ display: "flex", gap: 6, marginTop: 6 }}>
                            <input
                              type="text"
                              style={{ flex: 1 }}
                              value={customEnumVal}
                              onChange={(e) => setCustomEnumVal(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter") {
                                  e.preventDefault();
                                  addCustomEnum();
                                }
                              }}
                              placeholder="可选：输入其他候选枚举值后回车添加…"
                            />
                            <button
                              type="button"
                              className="btn sm"
                              onClick={addCustomEnum}
                            >
                              ＋ 添加候选
                            </button>
                          </div>
                        )}
                      </div>
                    )}

                    {parsedCandidates.parseError ? (
                      <div className="mini" style={{ color: "var(--bad)", marginTop: 4 }}>
                        ✕ {parsedCandidates.parseError}
                      </div>
                    ) : (
                      <div className="mini" style={{ marginTop: 6 }}>
                        <span>
                          已解析{" "}
                          <strong
                            style={{
                              color: countValid ? "var(--ok)" : "var(--warn)",
                            }}
                          >
                            {parsedCandidates.values.length}
                          </strong>{" "}
                          个候选值（要求 2–12 个）：
                        </span>
                        <div className="chip-list" style={{ marginTop: 5 }}>
                          {parsedCandidates.values.map((v, i) => (
                            <span key={`${i}-${JSON.stringify(v)}`} className="tag">
                              #{i + 1}: {fmtCandidateVal(v)}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                <div className="grid g2">
                  <div className="field">
                    <label>3. 研究问题归属</label>
                    <div className="tabs" style={{ marginBottom: 6 }}>
                      <button
                        type="button"
                        className={questionMode === "auto" ? "on-o" : ""}
                        onClick={() => setQuestionMode("auto")}
                      >
                        ✦ 自动新建专属研究问题
                      </button>
                      <button
                        type="button"
                        className={questionMode === "existing" ? "on-o" : ""}
                        onClick={() => setQuestionMode("existing")}
                      >
                        关联已有问题
                      </button>
                    </div>
                    {questionMode === "existing" ? (
                      <select
                        value={selectedQuestionId}
                        onChange={(e) => setSelectedQuestionId(e.target.value)}
                      >
                        <option value="">不关联研究问题</option>
                        {questions.map((q) => (
                          <option key={q.id} value={q.id}>
                            {q.id} · {q.title}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <div className="mini">
                        将自动创建一条记录该控制变量与候选区间的研究问题，并把全部扫参运行归入其下。
                      </div>
                    )}
                  </div>

                  <div className="field">
                    <label>4. 扫参标题（可选）</label>
                    <input
                      type="text"
                      value={title}
                      onChange={(e) => setTitle(e.target.value)}
                      placeholder={
                        selectedVar
                          ? `留空自动生成，如：${selectedVar.label} 单变量扫参`
                          : "留空自动生成"
                      }
                    />
                    <div className="mini">
                      将创建 {parsedCandidates.values.length || 0} 次独立实验运行记录。
                    </div>
                  </div>
                </div>
              </>
            )}

            <div className="note info" style={{ marginBottom: 12 }}>
              后台队列将严格串行依次执行各组候选值，避免并发争抢显卡或推理服务造成计时失真。
            </div>

            {submitErr && (
              <div className="note bad" style={{ marginBottom: 12 }}>
                启动扫参失败：{submitErr}
              </div>
            )}

            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button type="button" className="btn" onClick={onClose}>
                取消
              </button>
              <button type="submit" className="btn primary" disabled={!canSubmit}>
                {submitting
                  ? "正在提交扫参队列…"
                  : `▶ 启动串行扫参 (${parsedCandidates.values.length} 组)`}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
