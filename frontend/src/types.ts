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
  type: "start" | "chunk" | "final" | "step" | "val" | "param" | "snapshot" | "error";
  t: number;
  step?: number;
  channel?: "response" | "thinking";
  text?: string;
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
    control_status: "single_variable" | "identical" | "multi_variable" | "cross_source";
    control_message: string;
    changed_keys: string[];
    changed_labels?: string[];
    rows: CompareRow[];
    env_warnings: string[];
  };
  runs: RunRecord[];
  series: Record<string, any>;
}
