from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

EvidenceState = Literal["unknown", "present", "absent"]
DecisionZone = Literal["NORMAL", "UNCERTAIN", "PNEUMONIA"]
BiasCategory = Literal[
    "WELL_CALIBRATED",
    "OVERESTIMATION",
    "UNDERESTIMATION_BASE_RATE_NEGLECT",
]


class EvidenceCatalogItem(BaseModel):
    id: str
    label_en: str
    label_ar: str
    p_given_pneumonia: float
    p_given_normal: float
    present_lr: float
    absent_lr: float


class HealthResponse(BaseModel):
    status: str
    model_name: str
    target_layer: str
    is_trained_weights: bool
    temperature: float
    prior_bounds: Tuple[float, float]
    uncertainty_band: Tuple[float, float]
    decision_boundary: float
    evidence_catalog: List[EvidenceCatalogItem]


class SampleScanItem(BaseModel):
    id: str
    filename: str
    title: str
    ground_truth: Optional[str] = None
    calibrated_prior: Optional[float] = None


class SamplesListResponse(BaseModel):
    samples: List[SampleScanItem]


class AnalyzeResponse(BaseModel):
    scan_id: str
    filename: str
    dimensions: Tuple[int, int]
    raw_logit: float
    raw_prob: float
    temperature: float
    calibrated_prior: float
    is_trained_weights: bool
    initial_decision: DecisionZone
    decision_label: str
    original_b64: str
    heatmap_b64: str
    overlay_b64: str
    latency_ms: float


class BayesTraceStep(BaseModel):
    step_index: int
    evidence_id: str
    label_en: str
    label_ar: str
    state: Literal["prior", "present", "absent"]
    prior_before: float
    p_e_given_h: float
    p_e_given_hc: float
    likelihood_ratio: float
    posterior_after: float


class BayesUpdateRequest(BaseModel):
    prior: float = Field(..., gt=0.0, lt=1.0)
    evidence_states: Dict[str, EvidenceState] = Field(default_factory=dict)


class BayesUpdateResponse(BaseModel):
    prior: float
    posterior: float
    posterior_complement: float
    delta_from_prior: float
    decision_zone: DecisionZone
    decision_label: str
    g1_discriminant: float
    g2_discriminant: float
    active_evidence_count: int
    step_trace: List[BayesTraceStep]
    likelihood_ratios: Dict[str, float]
    latency_ms: float


class BiasEvaluateRequest(BaseModel):
    prior: float = Field(..., gt=0.0, lt=1.0)
    evidence_states: Dict[str, EvidenceState] = Field(default_factory=dict)
    human_probability: float = Field(..., ge=0.0, le=1.0)


class BiasEvaluateResponse(BaseModel):
    prior: float
    human_probability: float
    bayesian_posterior: float
    bias_delta: float
    abs_bias_delta: float
    bias_category: BiasCategory
    bias_title: str
    cognitive_explanation: str
    decision_zone: DecisionZone
    step_trace: List[BayesTraceStep]
