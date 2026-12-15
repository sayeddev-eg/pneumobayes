from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, model_validator

from app.config import CLINICAL_DISCLAIMER

EvidenceState = Literal["unknown", "present", "absent"]
DecisionZone = Literal["NORMAL", "UNCERTAIN", "PNEUMONIA"]
DecisionMode = Literal["loss", "fixed"]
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
    decision_mode: DecisionMode = "loss"
    loss_costs: Optional[Dict[str, float]] = None
    disclaimer: str = CLINICAL_DISCLAIMER
    evidence_catalog: List[EvidenceCatalogItem]


class SampleScanItem(BaseModel):
    id: str
    filename: str
    title: str
    ground_truth: Optional[str] = None
    p_h_given_e0: Optional[float] = None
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
    p_h_given_e0: float
    calibrated_prior: float
    is_trained_weights: bool
    initial_decision: DecisionZone
    decision_label: str
    disclaimer: str = CLINICAL_DISCLAIMER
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
    p_h_given_e0: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    prior: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    evidence_states: Dict[str, EvidenceState] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _resolve_image_posterior(self) -> "BayesUpdateRequest":
        if self.p_h_given_e0 is None and self.prior is None:
            raise ValueError("Either 'p_h_given_e0' or 'prior' must be provided.")
        resolved = self.p_h_given_e0 if self.p_h_given_e0 is not None else self.prior
        self.p_h_given_e0 = resolved
        self.prior = resolved
        return self


class BayesUpdateResponse(BaseModel):
    p_h_given_e0: float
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
    p_h_given_e0: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    prior: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    evidence_states: Dict[str, EvidenceState] = Field(default_factory=dict)
    human_probability: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _resolve_image_posterior(self) -> "BiasEvaluateRequest":
        if self.p_h_given_e0 is None and self.prior is None:
            raise ValueError("Either 'p_h_given_e0' or 'prior' must be provided.")
        resolved = self.p_h_given_e0 if self.p_h_given_e0 is not None else self.prior
        self.p_h_given_e0 = resolved
        self.prior = resolved
        return self


class BiasEvaluateResponse(BaseModel):
    p_h_given_e0: float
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
