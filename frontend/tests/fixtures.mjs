export const time = "2026-12-01T12:00:00Z";
const offline = { connected: false, models: [], url: "http://127.0.0.1" };
export const system = {
  ollama: offline, pytorch: { available: true, device: "cpu", datasets: [{ id: "classical_cn", name: "古诗文" }] },
  inference_backends: { ollama: offline, openai_compatible: offline }, data_dir: "test",
};
export const question = (id, title, note) => ({
  id, title, note, hypothesis: "假设", variable: "学习率", conclusion: "pending",
  created_at: time, updated_at: time, run_count: 0,
});

export const run = (id, source = "pytorch", kind = "inference", status = "done") => ({
  spec: {
    id, seq: Number(id.split("-")[1]), source, kind, created_at: time,
    model: { name: "Tiny", n_layer: 1, n_head: 2, d_model: 16 },
    config: { seed: 42, steps: 100, lr: 0.001 }, environment: { device: "cpu" },
    input: { prompt: "春", dataset_id: "classical_cn" }, capture: {},
  },
  status: { status }, meta: {}, summary: {},
});

const tokens = ["春", "风"].map((text, index) => ({
  text, index, id: index + 1, raw_token: text, is_generated: index === 1,
}));
const stats = [0.967, 0.991].map(norm_entropy => ({
  norm_entropy, entropy: 0.6, bos_mass: 0.2, prev_mass: 0.5, self_mass: 0.3,
}));
export const overview = {
  run_id: "run-0006", source: "pytorch", kind: "inference",
  model: { name: "Tiny", arch: "char", n_layer: 1, n_head: 2, d_model: 16, params: 1800, dtype: "float32", device: "cpu" },
  timing: { load_s: 0.1, probe_forward_s: 0.05, generate_s: 0.2, total_s: 0.4, capture_s: 0.01 },
  resolved: { dtype: "float32", device: "cpu", apply_chat_template: false, prompt_tokens: 1,
    original_prompt_tokens: 5, truncated: true, max_seq_len: 2, max_new_tokens: 1, input_sha256: "11".repeat(32) },
  prompt_len: 1, generated_len: 1, total_len: 2, generated_text: "风", tokens,
  layer_activations: [{ index: 0, name: "L0", mean: 0, std: 1, rms: 1, l2_norm: 1, max_abs: 1, sparsity: 0 }],
  head_summary: [stats], step_predictions: [], epistemic_notice: "",
};
export const probe = run("run-0009");
export const attention = head => ({
  run_id: probe.spec.id, layer: 0, head, n_layer: 1, n_head: 2, seq_len: 2, tokens,
  head_stats: stats[head], matrix: [[1, 0], [0.3, 0.7]], epistemic_notice: "",
});
export const token = pos => ({
  run_id: probe.spec.id, pos, selected_layer: 0, token: tokens[pos], tokens_up_to_pos: tokens.slice(0, pos + 1),
  layer_labels: ["L0"], layer_norms: [1.1], head_entropies_at_pos: [pos ? [0.42, 0.57] : [0, 0]],
  incoming_mass_by_layer: [0.25], heads_weights_at_layer: [[1], [1]], epistemic_notice: "",
});

export const sweep = {
  id: "sweep-0003", title: "学习率测试", created_at: time, updated_at: time, baseline_run_id: null,
  origin_baseline_run_id: "run-0010", source: "pytorch", kind: "training",
  variable_key: "lr", variable_label: "学习率", status: "running",
  values: [0.0001, 0.001, 0.1, 0.5],
  items: [
    { value: 0.0001, index: 0, run_id: "run-0001", status: "done", primary_metric: 2.9, sample_count: 64 },
    { value: 0.001, index: 1, run_id: "run-0002", status: "failed", error: "启动失败", primary_metric: 9.7 },
    { value: 0.1, index: 2, run_id: "run-0003", status: "done", primary_metric: 2.7, sample_count: 64 },
    { value: 0.5, index: 3, run_id: null, status: "pending" },
  ],
  metrics_meta: { primary_key: "min_val_loss", primary_label: "最低验证 Loss", secondary_key: "max_grad_norm", secondary_label: "梯度范数峰值" },
  comparison: { control_status: "unverified", control_message: "无法核实基准" },
};
