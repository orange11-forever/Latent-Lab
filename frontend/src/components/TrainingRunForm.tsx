import { useState } from "react";
import { api } from "../api";
import type { LearningRateSchedule, RunRecord, SystemStatus } from "../types";

export function TrainingRunForm({ active, cloneFrom, system, questionId, label, launch, setLabel }: {
  active: boolean;
  system: SystemStatus | null;
  cloneFrom?: RunRecord | null;
  questionId: string;
  label: string;
  launch: (start: () => Promise<RunRecord>) => void;
  setLabel: (label: string) => void;
}) {
  const isCloningTrain =
    cloneFrom?.spec.source === "pytorch" && cloneFrom?.spec.kind === "training";
  const [datasetId, setDatasetId] = useState<string>(
    isCloningTrain
      ? cloneFrom?.spec.input?.dataset_id || "classical_cn"
      : "classical_cn"
  );
  const [customText, setCustomText] = useState<string>("");
  const [lr, setLr] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.lr ?? 0.001 : 0.001)
  );
  const [lrSchedule, setLrSchedule] = useState<LearningRateSchedule>(
    isCloningTrain ? cloneFrom?.spec.config.lr_schedule ?? "constant" : "constant"
  );
  const [steps, setSteps] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.steps ?? 600 : 600)
  );
  const [batchSize, setBatchSize] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.batch_size ?? 64 : 64)
  );
  const [blockSize, setBlockSize] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.block_size ?? 128 : 128)
  );
  const [nLayer, setNLayer] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.model?.n_layer ?? 4 : 4)
  );
  const [nHead, setNHead] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.model?.n_head ?? 4 : 4)
  );
  const [dModel, setDModel] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.model?.d_model ?? 128 : 128)
  );
  const [gradClip, setGradClip] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.grad_clip ?? 0 : 0)
  );
  const [seed, setSeed] = useState<string>(
    String(isCloningTrain ? cloneFrom?.spec.config?.seed ?? 42 : 42)
  );

  function submit(e: React.FormEvent) {
    e.preventDefault();
    launch(async () => {
      const original = isCloningTrain ? cloneFrom?.spec : undefined;
      return api.startTrainRun({
        dataset_id: datasetId,
        custom_text: datasetId === "custom" && customText ? customText : undefined,
        corpus_run_id: datasetId === "custom" && !customText && original?.input.dataset_id === "custom"
          ? original.id : undefined,
        lr: Number(lr),
        lr_schedule: lrSchedule,
        batch_sampler: original ? original.config.batch_sampler ?? "legacy_v02" : undefined,
        data_split: original && datasetId === original.input.dataset_id
          ? original.input.data_split ?? "legacy_v1" : undefined,
        validation_mode: original ? original.config.validation_mode ?? "legacy_v1" : undefined,
        val_seed: original?.config.validation_mode === "fixed_v1" ? original.config.val_seed : undefined,
        val_samples: original?.config.validation_mode === "fixed_v1" ? original.config.val_samples : undefined,
        steps: Number(steps),
        batch_size: Number(batchSize),
        block_size: Number(blockSize),
        n_layer: Number(nLayer),
        n_head: Number(nHead),
        d_model: Number(dModel),
        grad_clip: Number(gradClip),
        seed: Number(seed),
        dropout: original?.model.dropout,
        weight_decay: original?.config.weight_decay,
        device: original?.environment.device,
        log_every: original?.capture.log_every,
        val_every: original?.capture.val_every,
        param_every: original?.capture.param_every,
        question_id: questionId || undefined,
        label: label.trim() || undefined,
      });
    });
  }

  return (
    <form id="pytorch-train" hidden={!active} onSubmit={submit}>
      {isCloningTrain && <div className="mini" style={{ marginBottom: 8 }}>
        {cloneFrom.spec.config.validation_mode === "fixed_v1"
          ? `沿用固定验证窗口，种子 ${cloneFrom.spec.config.val_seed}，最多 ${cloneFrom.spec.config.val_samples} 个样本。`
          : "沿用旧版验证方式，改变训练批大小也会改变验证样本。"}
      </div>}
      {!system?.pytorch.available && (
        <div className="note bad" style={{ marginBottom: 10 }}>
          {system?.pytorch.error || "PyTorch 尚未就绪"}
        </div>
      )}
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))" }}>
        <div className="field">
          <label>训练语料</label>
          <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
            {(
              system?.pytorch.datasets || [
                { id: "classical_cn", name: "古诗文选集（内置）" },
                { id: "math_seq", name: "算术与等差数列（内置）" },
              ]
            ).map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
            <option value="custom">自定义粘贴文本</option>
          </select>
        </div>
        <div className="field">
          <label style={{ display: "flex", justifyContent: "space-between" }}>
            <span>学习率 (lr)</span>
            <span style={{ display: "flex", gap: 6 }}>
              {["0.001", "0.01", "0.03"].map((v) => (
                <a
                  key={v}
                  href={`#${v}`}
                  style={{ color: "var(--torch)" }}
                  onClick={(e) => {
                    e.preventDefault();
                    setLr(v);
                    setLabel(`lr=${Number(v).toExponential(0)}`);
                  }}
                >
                  {Number(v).toExponential(0)}
                </a>
              ))}
            </span>
          </label>
          <input
            type="number"
            step="any"
            value={lr}
            onChange={(e) => setLr(e.target.value)}
            required
          />
        </div>
        <div className="field">
          <label htmlFor="train-lr-schedule">学习率调度 (lr_schedule)</label>
          <select id="train-lr-schedule" value={lrSchedule}
            onChange={(event) => setLrSchedule(event.target.value as LearningRateSchedule)}>
            <option value="constant">恒定学习率</option>
            <option value="linear">线性衰减</option>
            <option value="cosine">余弦衰减</option>
          </select>
        </div>
      </div>

      {datasetId === "custom" && (
        <div className="field">
          <label htmlFor="train-corpus">
            {isCloningTrain && cloneFrom?.spec.input.dataset_id === "custom"
              ? `沿用 ${cloneFrom.spec.id} 的语料，可粘贴新文本替换` : "自定义训练文本（至少 256 个字符）"}
          </label>
          <textarea
            id="train-corpus"
            rows={4}
            value={customText}
            onChange={(e) => setCustomText(e.target.value)}
            placeholder="粘贴想让字符级 Transformer 学习的文本…"
          />
        </div>
      )}

      <div className="grid" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
        <div className="field">
          <label>训练步数 (steps)</label>
          <input
            type="number"
            value={steps}
            onChange={(e) => setSteps(e.target.value)}
          />
        </div>
        <div className="field">
          <label>批大小 (batch_size)</label>
          <input
            type="number"
            value={batchSize}
            onChange={(e) => setBatchSize(e.target.value)}
          />
        </div>
        <div className="field">
          <label>序列长度 (block_size)</label>
          <input
            type="number"
            value={blockSize}
            onChange={(e) => setBlockSize(e.target.value)}
          />
        </div>
        <div className="field">
          <label>随机种子 (seed)</label>
          <input
            type="number"
            value={seed}
            onChange={(e) => setSeed(e.target.value)}
          />
        </div>
      </div>

      <div className="grid" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
        <div className="field">
          <label>层数 (n_layer)</label>
          <input
            type="number"
            value={nLayer}
            onChange={(e) => setNLayer(e.target.value)}
          />
        </div>
        <div className="field">
          <label>注意力头数 (n_head)</label>
          <input
            type="number"
            value={nHead}
            onChange={(e) => setNHead(e.target.value)}
          />
        </div>
        <div className="field">
          <label>隐藏维度 (d_model)</label>
          <input
            type="number"
            value={dModel}
            onChange={(e) => setDModel(e.target.value)}
          />
        </div>
        <div className="field">
          <label>梯度裁剪 (0=关闭)</label>
          <input
            type="number"
            step="any"
            value={gradClip}
            onChange={(e) => setGradClip(e.target.value)}
          />
        </div>
      </div>
    </form>
  );
}
