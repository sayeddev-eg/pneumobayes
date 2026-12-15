from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

from app import config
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
    boundary: float
    uncertainty_band: Tuple[float, float]
    decision_mode: Literal["loss", "fixed"]


def compute_loss_threshold(
    cost_false_alarm: float,
    cost_miss: float,
) -> float:
    """
    Minimum-risk Bayes decision threshold (Lecture 9):
        decide w1 (pneumonia) if p > C_false_alarm / (C_false_alarm + C_miss).

    Examples:
        - C_fa = 1.0, C_miss = 5.0  -> 1 / 6  = 0.166667
        - C_fa = 1.0, C_miss = 10.0 -> 1 / 11 = 0.090909

    The cost ratio is a sensitivity parameter controlling the trade-off between
    false alarms and missed pneumonia cases.
    """
    c_fa = float(cost_false_alarm)
    c_miss = float(cost_miss)
    if c_fa <= 0.0 or c_miss <= 0.0:
        raise ValueError("Loss matrix costs must be strictly positive.")
    return float(c_fa / (c_fa + c_miss))


def get_decision_thresholds(
    mode: Optional[Literal["loss", "fixed"]] = None,
    cost_false_alarm: Optional[float] = None,
    cost_miss: Optional[float] = None,
    band_half_width: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Return (decision_boundary, band_low, band_high) for the active decision mode."""
    active_mode = mode if mode is not None else config.DECISION_MODE
    if active_mode == "fixed":
        return (
            float(config.DECISION_BOUNDARY),
            float(config.UNCERTAINTY_LOW),
            float(config.UNCERTAINTY_HIGH),
        )
    if active_mode != "loss":
        raise ValueError(f"Unsupported DECISION_MODE '{active_mode}'. Expected 'loss' or 'fixed'.")

    c_fa = config.LOSS_COST_FALSE_ALARM if cost_false_alarm is None else cost_false_alarm
    c_miss = config.LOSS_COST_MISS if cost_miss is None else cost_miss
    half_w = (
        config.LOSS_REVIEW_BAND_HALF_WIDTH
        if band_half_width is None
        else max(0.0, float(band_half_width))
    )

    threshold = compute_loss_threshold(c_fa, c_miss)
    low = max(0.0, threshold - half_w)
    high = min(1.0, threshold + half_w)
    return threshold, low, high


def classify_probability(
    probability: float,
    low_threshold: Optional[float] = None,
    high_threshold: Optional[float] = None,
    mode: Optional[Literal["loss", "fixed"]] = None,
    cost_false_alarm: Optional[float] = None,
    cost_miss: Optional[float] = None,
) -> Tuple[DecisionZone, str]:
    p = float(probability)
    if low_threshold is None or high_threshold is None:
        _, calc_low, calc_high = get_decision_thresholds(
            mode=mode,
            cost_false_alarm=cost_false_alarm,
            cost_miss=cost_miss,
        )
        low_t = calc_low if low_threshold is None else float(low_threshold)
        high_t = calc_high if high_threshold is None else float(high_threshold)
    else:
        low_t = float(low_threshold)
        high_t = float(high_threshold)

    if p < low_t - 1e-9:
        zone: DecisionZone = "NORMAL"
    elif p <= high_t + 1e-9:
        zone = "UNCERTAIN"
    else:
        zone = "PNEUMONIA"
    return zone, DECISION_LABELS[zone]


def evaluate_decision_boundary(
    probability: float,
    mode: Optional[Literal["loss", "fixed"]] = None,
    cost_false_alarm: Optional[float] = None,
    cost_miss: Optional[float] = None,
) -> DecisionResult:
    p = float(max(0.0, min(1.0, probability)))
    active_mode: Literal["loss", "fixed"] = mode if mode is not None else config.DECISION_MODE
    threshold, low, high = get_decision_thresholds(
        mode=active_mode,
        cost_false_alarm=cost_false_alarm,
        cost_miss=cost_miss,
    )
    zone, label = classify_probability(p, low_threshold=low, high_threshold=high)
    return DecisionResult(
        probability=round(p, 6),
        g1_pneumonia=round(p, 6),
        g2_normal=round(1.0 - p, 6),
        zone=zone,
        label=label,
        boundary=round(threshold, 6),
        uncertainty_band=(round(low, 6), round(high, 6)),
        decision_mode=active_mode,
    )
