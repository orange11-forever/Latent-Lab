export type ExperimentMode = "ollama" | "pytorch-probe" | "pytorch-train";

export interface OllamaModelItem {
  name: string;
  digest?: string;
  size?: number;
  details?: {
    family?: string;
    parameter_size?: string;
    quantization_level?: string;
  };
  remote?: boolean;
}

export interface OllamaStatus {
  connected: boolean;
  url: string;
  version?: string;
  error?: string;
  models?: OllamaModelItem[];
  loaded?: string[];
}

export interface PyTorchStatus {
  available: boolean;
  error?: string;
  torch_version?: string;
  cuda_available?: boolean;
  cuda_version?: string | null;
  device?: string;
  gpu_name?: string;
  vram_total_gb?: number;
  vram_used_gb?: number;
  datasets?: { id: string; name: string; description: string }[];
}

export interface SystemStatus {
  ollama: OllamaStatus;
  pytorch: PyTorchStatus;
  data_dir: string;
}

export interface Question {
  id: string;
  title: string;
  hypothesis: string;
  variable: string;
  conclusion: "pending" | "supported" | "unsupported" | "inconclusive" | string;
  note: string;
  created_at: string;
  updated_at: string;
  run_count?: number;
  sources?: string | null;
}

export interface RunSpec {
  id: string;
  seq: number;
  created_at: string;
  source: "ollama" | "pytorch";
  kind: "inference" | "training";
  model: Record<string, any>;
  input: Record<string, any>;
  config: Record<string, any>;
  capture: Record<string, any>;
  environment: Record<string, any>;
}

export interface RunMeta {
  question_id?: string | null;
  label?: string;
  note?: string;
}

export interface RunStatus {
  status: "queued" | "running" | "done" | "failed" | "cancelled" | "stalled" | string;
  started_at?: string;
  ended_at?: string;
  error?: string;
  idle_seconds?: number;
  stall_reason?: string;
  last_step?: number;
}

export interface RunRecord {
  spec: RunSpec;
  meta: RunMeta;
  status: RunStatus;
  summary: Record<string, any>;
  events?: RunEvent[];
  next_offset?: number;
  stdout_tail?: string;
}

export interface RunEvent {
  type:
    | "start"
    | "chunk"
    | "final"
    | "step"
    | "val"
    | "param"
    | "snapshot"
    | "status"
    | "progress"
    | "error"
    | string;
  t: number;
  step?: number;
  channel?: "response" | "thinking" | string;
  text?: string;
  stage?: string;
  stats?: Record<string, any>;
  loss?: number;
  val_loss?: number;
  sample?: string;
  grad_norm?: number;
  lr?: number;
  layers?: Record<string, number>;
  update_norm?: number;
  dist_from_init?: number;
  tag?: string;
  file?: string;
  layer_stats?: Record<string, { mean: number; std: number; l2: number; max_abs: number }>;
  params?: number;
  total_steps?: number;
  layer_groups?: string[];
  device?: string;
  message?: string;
}

export interface CompareRow {
  key: string;
  label: string;
  values: Record<string, any>;
  changed: boolean;
  is_env?: boolean;
}

export interface CompareResult {
  comparison: {
    same_source: boolean;
    can_overlay: boolean;
    source?: "ollama" | "pytorch";
    kind?: "inference" | "training";
    control_status: "single_variable" | "identical" | "multi_variable" | "cross_source" | string;
    control_message: string;
    changed_keys: string[];
    changed_labels?: string[];
    rows: CompareRow[];
    env_warnings: string[];
  };
  runs: RunRecord[];
  series: Record<string, any>;
}

export interface ProbePreset {
  repo_id: string;
  name: string;
  description: string;
}

export interface ProbeConfig {
  hf_endpoint: string;
  cache_dir: string | null;
  presets: ProbePreset[];
  transformers: {
    available: boolean;
    version?: string;
    error?: string;
  };
}

export interface LocalModelValidation {
  valid: boolean;
  path: string;
  name: string;
  model_type: string;
  architectures: string[];
  num_hidden_layers: number;
  num_attention_heads: number;
  hidden_size: number;
  vocab_size: number;
  weight_files: string[];
  fingerprint: string;
  error?: string;
}

export interface CharSnapshotItem {
  run_id: string;
  run_label: string;
  model_name: string;
  dataset_id: string;
  snapshot_tag: string;
  file: string;
  size_kb: number;
}

export interface StartProbeRunRequest {
  model_source: "hf_hub" | "local_dir" | "char_snapshot";
  model_ref?: string;
  hf_endpoint?: string;
  revision?: string;
  cache_dir?: string | null;
  snapshot_run_id?: string;
  snapshot_tag?: string;
  prompt: string;
  apply_chat_template?: boolean;
  max_new_tokens?: number;
  max_seq_len?: number;
  temperature?: number;
  dtype?: string;
  seed?: number;
  question_id?: string | null;
  label?: string;
}

export interface ProbeToken {
  index: number;
  id: number;
  text: string;
  raw_token: string;
  is_generated: boolean;
}

export interface ProbeLayerActivation {
  index: number;
  name: string;
  mean: number;
  std: number;
  rms: number;
  l2_norm: number;
  max_abs: number;
  sparsity: number;
}

export interface ProbeHeadStat {
  entropy: number;
  norm_entropy: number;
  bos_mass: number;
  prev_mass: number;
  self_mass: number;
}

export interface ProbeStepCandidate {
  token_id: number;
  text: string;
  prob: number;
  logit: number;
}

export interface ProbeStepPrediction {
  step: number;
  chosen_id: number | null;
  chosen_text: string | null;
  candidates: ProbeStepCandidate[];
}

export interface ProbeOverview {
  run_id: string;
  source: string;
  kind: string;
  model: {
    name: string;
    arch: string;
    commit_hash?: string;
    fingerprint?: string;
    snapshot_step?: number;
    n_layer: number;
    n_head: number;
    d_model: number;
    params: number;
    dtype: string;
    device: string;
  };
  prompt_len: number;
  total_len: number;
  generated_len: number;
  generated_text: string;
  tokens: ProbeToken[];
  timing: {
    load_s: number;
    probe_forward_s: number;
    generate_s: number;
    total_s: number;
  };
  layer_activations: ProbeLayerActivation[];
  head_summary: ProbeHeadStat[][];
  step_predictions: ProbeStepPrediction[];
  epistemic_notice: string;
}

export interface AttentionSlice {
  layer: number;
  head: number;
  n_layer: number;
  n_head: number;
  seq_len: number;
  tokens: ProbeToken[];
  head_stats: ProbeHeadStat;
  matrix: number[][];
  epistemic_notice: string;
}

export interface TokenDrilldown {
  pos: number;
  token: ProbeToken;
  tokens_up_to_pos: ProbeToken[];
  layer_norms: number[];
  layer_labels: string[];
  head_entropies_at_pos: number[][];
  incoming_mass_by_layer: number[];
  selected_layer: number;
  heads_weights_at_layer: number[][];
  epistemic_notice: string;
}
