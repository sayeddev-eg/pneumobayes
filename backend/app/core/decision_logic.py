from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from app.config import DECISION_BOUNDARY, UNCERTAINTY_HIGH, UNCERTAINTY_LOW
from app.schemas.diagnosis import DecisionZone

DECISION_LABELS = {
    "NORMAL": "Normal — Low Pneumonia Probability",
    "UNCERTAIN": "Uncertain — Physician Review Required",
    "PNEUMONIA": "Pneumonia Detected — Clinical Action Indicated",
}


@dataclass(frozen=True)
class DecisionResult:
    probability: float
    g1_pneumonia: float
    g2_normal: float
    zone: DecisionZone
    label: str
    boundary: float = DECISION_BOUNDARY


def classify_probability(
    probability: float,
    low_threshold: float = UNCERTAINTY_LOW,
    high_threshold: float = UNCERTAINTY_HIGH,
) -> Tuple[DecisionZone, str]:
    p = float(probability)
    if p < low_threshold - 1e-9:
        zone: DecisionZone = "NORMAL"
    elif p <= high_threshold + 1e-9:
        zone = "UNCERTAIN"
    else:
        zone = "PNEUMONIA"
    return zone, DECISION_LABELS[zone]


def evaluate_decision_boundary(probability: float) -> DecisionResult:
    p = float(max(0.0, min(1.0, probability)))
    zone, label = classify_probability(p)
    return DecisionResult(
        probability=round(p, 6),
        g1_pneumonia=round(p, 6),
        g2_normal=round(1.0 - p, 6),
        zone=zone,
        label=label,
        boundary=DECISION_BOUNDARY,
    )
