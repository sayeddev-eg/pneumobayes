from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BACKEND_DIR / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "densenet121_pneumonia.pth"
MODEL_META_PATH = WEIGHTS_DIR / "model_meta.json"
SAMPLE_SCANS_DIR = BACKEND_DIR / "sample_scans"
SAMPLES_MANIFEST_PATH = SAMPLE_SCANS_DIR / "samples_manifest.json"

MODEL_NAME = "DenseNet121"
TARGET_LAYER = "features.denseblock4"
INPUT_IMAGE_SIZE: Tuple[int, int] = (224, 224)

CLINICAL_DISCLAIMER = "Research prototype. Not for clinical use."

DEFAULT_TEMPERATURE = 1.0
PRIOR_MIN = 0.05
PRIOR_MAX = 0.95

# Minimum-risk Bayes decision rule (Lecture 9):
#   Decide pneumonia (w1) when p > C_false_alarm / (C_false_alarm + C_miss).
#   - Default 1:5 ratio (1.0 / (1.0 + 5.0)) yields threshold = 0.1667.
#   - A 1:10 ratio (1.0 / (1.0 + 10.0)) yields threshold = 0.0909.
#   The cost ratio is a clinical sensitivity parameter chosen by policy,
#   not an empirically fitted model parameter.
#   Set DECISION_MODE = "fixed" to reproduce the fixed 0.40 / 0.60 band around 0.50.
DECISION_MODE: Literal["loss", "fixed"] = "loss"
LOSS_COST_FALSE_ALARM = 1.0
LOSS_COST_MISS = 5.0
LOSS_REVIEW_BAND_HALF_WIDTH = 0.05

UNCERTAINTY_LOW = 0.40
DECISION_BOUNDARY = 0.50
UNCERTAINTY_HIGH = 0.60

WELL_CALIBRATED_BIAS_THRESHOLD = 0.08

MAX_UPLOAD_SIZE_BYTES = 15 * 1024 * 1024
UPLOAD_READ_CHUNK_BYTES = 64 * 1024
ALLOWED_EXTENSIONS = {".jpeg", ".jpg", ".png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}


@dataclass(frozen=True)
class EvidenceDefinition:
    id: str
    label_en: str
    label_ar: str
    p_given_pneumonia: float
    p_given_normal: float


EVIDENCE_CATALOG: Dict[str, EvidenceDefinition] = {
    "E1": EvidenceDefinition(
        id="E1",
        label_en="High Fever (> 38.5°C)",
        label_ar="ارتفاع الحرارة (> 38.5°C)",
        p_given_pneumonia=0.82,
        p_given_normal=0.15,
    ),
    "E2": EvidenceDefinition(
        id="E2",
        label_en="Productive Cough (Sputum)",
        label_ar="كحة مصحوبة ببلغم",
        p_given_pneumonia=0.78,
        p_given_normal=0.20,
    ),
    "E3": EvidenceDefinition(
        id="E3",
        label_en="Dyspnea / Tachypnea",
        label_ar="ضيق أو سرعة بالتنفس",
        p_given_pneumonia=0.72,
        p_given_normal=0.12,
    ),
    "E4": EvidenceDefinition(
        id="E4",
        label_en="Hypoxemia (SpO2 < 94%)",
        label_ar="انخفاض تشبع الأكسجين (SpO2 < 94%)",
        p_given_pneumonia=0.68,
        p_given_normal=0.06,
    ),
    "E5": EvidenceDefinition(
        id="E5",
        label_en="Pleuritic Chest Pain / Leukocytosis",
        label_ar="ألم بالصدر مع التنفس / ارتفاع WBC",
        p_given_pneumonia=0.55,
        p_given_normal=0.14,
    ),
}
