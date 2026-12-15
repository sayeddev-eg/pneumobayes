export type EvidenceState = "unknown" | "present" | "absent";
export type DecisionZone = "NORMAL" | "UNCERTAIN" | "PNEUMONIA";
export type DecisionMode = "loss" | "fixed";
export type BiasCategory =
  | "WELL_CALIBRATED"
  | "OVERESTIMATION"
  | "UNDERESTIMATION_BASE_RATE_NEGLECT";

export type WorkspaceTab = "workspace" | "bias_lab";

export interface EvidenceCatalogItem {
  id: string;
  label_en: string;
  label_ar: string;
  p_given_pneumonia: number;
  p_given_normal: number;
  present_lr: number;
  absent_lr: number;
}

export interface HealthResponse {
  status: string;
  model_name: string;
  target_layer: string;
  is_trained_weights: boolean;
  temperature: number;
  prior_bounds: [number, number];
  uncertainty_band: [number, number];
  decision_boundary: number;
  decision_mode?: DecisionMode;
  loss_costs?: {
    false_alarm: number;
    miss: number;
  } | null;
  disclaimer?: string;
  evidence_catalog: EvidenceCatalogItem[];
}

export interface SampleScanItem {
  id: string;
  filename: string;
  title: string;
  ground_truth?: string | null;
  p_h_given_e0?: number | null;
  calibrated_prior?: number | null;
}

export interface SamplesListResponse {
  samples: SampleScanItem[];
}

export interface AnalyzeResponse {
  scan_id: string;
  filename: string;
  dimensions: [number, number];
  raw_logit: number;
  raw_prob: number;
  temperature: number;
  p_h_given_e0: number;
  calibrated_prior: number;
  is_trained_weights: boolean;
  initial_decision: DecisionZone;
  decision_label: string;
  disclaimer?: string;
  original_b64: string;
  heatmap_b64: string;
  overlay_b64: string;
  latency_ms: number;
}

export interface BayesTraceStep {
  step_index: number;
  evidence_id: string;
  label_en: string;
  label_ar: string;
  state: "prior" | "present" | "absent";
  prior_before: number;
  p_e_given_h: number;
  p_e_given_hc: number;
  likelihood_ratio: number;
  posterior_after: number;
}

export interface BayesUpdateResponse {
  p_h_given_e0?: number;
  prior: number;
  posterior: number;
  posterior_complement: number;
  delta_from_prior: number;
  decision_zone: DecisionZone;
  decision_label: string;
  g1_discriminant: number;
  g2_discriminant: number;
  active_evidence_count: number;
  step_trace: BayesTraceStep[];
  likelihood_ratios: Record<string, number>;
  latency_ms: number;
}

export interface BiasEvaluateResponse {
  p_h_given_e0?: number;
  prior: number;
  human_probability: number;
  bayesian_posterior: number;
  bias_delta: number;
  abs_bias_delta: number;
  bias_category: BiasCategory;
  bias_title: string;
  cognitive_explanation: string;
  decision_zone: DecisionZone;
  step_trace: BayesTraceStep[];
}
