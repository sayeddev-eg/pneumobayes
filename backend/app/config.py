from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BACKEND_DIR / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "densenet121_pneumonia.pth"
MODEL_META_PATH = WEIGHTS_DIR / "model_meta.json"
SAMPLE_SCANS_DIR = BACKEND_DIR / "sample_scans"
SAMPLES_MANIFEST_PATH = SAMPLE_SCANS_DIR / "samples_manifest.json"

MODEL_NAME = "DenseNet121"
TARGET_LAYER = "features.denseblock4"
INPUT_IMAGE_SIZE: Tuple[int, int] = (224, 224)

DEFAULT_TEMPERATURE = 1.0
PRIOR_MIN = 0.05
PRIOR_MAX = 0.95

UNCERTAINTY_LOW = 0.40
DECISION_BOUNDARY = 0.50
UNCERTAINTY_HIGH = 0.60

WELL_CALIBRATED_BIAS_THRESHOLD = 0.08

MAX_UPLOAD_SIZE_BYTES = 15 * 1024 * 1024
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
