from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from app.config import (
    EVIDENCE_CATALOG,
    EvidenceDefinition,
    WELL_CALIBRATED_BIAS_THRESHOLD,
)
from app.core.decision_logic import evaluate_decision_boundary
from app.schemas.diagnosis import (
    BayesTraceStep,
    BayesUpdateResponse,
    BiasCategory,
    BiasEvaluateResponse,
    EvidenceCatalogItem,
    EvidenceState,
)


def bayes_single_step(
    prior: float,
    p_e_given_h: float,
    p_e_given_hc: float,
) -> float:
    p_h = float(prior)
    if not (0.0 < p_h < 1.0):
        raise ValueError("prior must be strictly between 0.0 and 1.0")
    lh = float(p_e_given_h)
    lhc = float(p_e_given_hc)
    if not (0.0 <= lh <= 1.0 and 0.0 <= lhc <= 1.0):
        raise ValueError("Likelihoods must be within [0.0, 1.0]")

    p_hc = 1.0 - p_h
    numerator = p_h * lh
    denominator = numerator + (p_hc * lhc)
    if denominator <= 0.0:
        raise ValueError("Total probability denominator cannot be zero")
    return float(numerator / denominator)


def bayes_joint_product(
    prior: float,
    likelihood_pairs: Sequence[Tuple[float, float]],
) -> float:
    """
    Test-only mathematical cross-check computing the joint product form of Bayes'
    rule under conditional independence. Not used in the runtime decision path;
    sequential_bayesian_update is the single source of truth.
    """
    p_h = float(prior)
    if not (0.0 < p_h < 1.0):
        raise ValueError("prior must be strictly between 0.0 and 1.0")
    if not likelihood_pairs:
        return p_h

    arr = np.asarray(likelihood_pairs, dtype=np.float64)
    prod_h = float(np.prod(arr[:, 0]))
    prod_hc = float(np.prod(arr[:, 1]))
    numerator = p_h * prod_h
    denominator = numerator + ((1.0 - p_h) * prod_hc)
    if denominator <= 0.0:
        raise ValueError("Total probability denominator cannot be zero")
    return float(numerator / denominator)


def get_evidence_catalog_items() -> List[EvidenceCatalogItem]:
    items: List[EvidenceCatalogItem] = []
    for ev in EVIDENCE_CATALOG.values():
        present_lr = ev.p_given_pneumonia / ev.p_given_normal
        absent_lr = (1.0 - ev.p_given_pneumonia) / (1.0 - ev.p_given_normal)
        items.append(
            EvidenceCatalogItem(
                id=ev.id,
                label_en=ev.label_en,
                label_ar=ev.label_ar,
                p_given_pneumonia=ev.p_given_pneumonia,
                p_given_normal=ev.p_given_normal,
                present_lr=round(present_lr, 4),
                absent_lr=round(absent_lr, 4),
            )
        )
    return items


# Conditional-independence assumption:
# This sequential updater treats the chest radiograph as evidence E0, using the
# calibrated CNN image posterior P(H | E0) as the starting prior for clinical
# symptoms E1..E5, and assumes E1..E5 are conditionally independent given H and
# given H^c (and conditionally independent of E0). In clinical practice,
# respiratory symptoms (e.g., dyspnea and hypoxemia, or fever and productive
# cough) are positively correlated, so naive sequential multiplication can
# double-count shared evidence and overstate posterior confidence.
def sequential_bayesian_update(
    prior: float,
    evidence_states: Dict[str, EvidenceState],
    catalog: Dict[str, EvidenceDefinition] = EVIDENCE_CATALOG,
) -> BayesUpdateResponse:
    t0 = time.perf_counter()
    p_e0 = float(prior)
    if not (0.0 < p_e0 < 1.0):
        raise ValueError("Image posterior P(H | E0) must be strictly inside (0.0, 1.0)")

    step_trace: List[BayesTraceStep] = [
        BayesTraceStep(
            step_index=0,
            evidence_id="E0",
            label_en="Image Posterior P(H | E0) [CNN]",
            label_ar="احتمال الأشعة P(H | E0)",
            state="prior",
            prior_before=round(p_e0, 6),
            p_e_given_h=1.0,
            p_e_given_hc=1.0,
            likelihood_ratio=1.0,
            posterior_after=round(p_e0, 6),
        )
    ]

    current_p = p_e0
    likelihood_ratios: Dict[str, float] = {}
    step_idx = 0

    for ev_id, ev_def in catalog.items():
        state = evidence_states.get(ev_id, "unknown")
        if state == "unknown":
            continue
        if state not in ("present", "absent"):
            raise ValueError(f"Invalid state '{state}' for evidence '{ev_id}'")

        if state == "present":
            lh = ev_def.p_given_pneumonia
            lhc = ev_def.p_given_normal
        else:
            lh = 1.0 - ev_def.p_given_pneumonia
            lhc = 1.0 - ev_def.p_given_normal

        lr = float(lh / lhc)
        next_p = bayes_single_step(current_p, lh, lhc)
        step_idx += 1

        likelihood_ratios[ev_id] = round(lr, 4)

        step_trace.append(
            BayesTraceStep(
                step_index=step_idx,
                evidence_id=ev_id,
                label_en=ev_def.label_en,
                label_ar=ev_def.label_ar,
                state=state,
                prior_before=round(current_p, 6),
                p_e_given_h=round(lh, 4),
                p_e_given_hc=round(lhc, 4),
                likelihood_ratio=round(lr, 4),
                posterior_after=round(next_p, 6),
            )
        )
        current_p = next_p

    # Sequential trace is the single source of truth for the final posterior.
    decision = evaluate_decision_boundary(current_p)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return BayesUpdateResponse(
        p_h_given_e0=round(p_e0, 6),
        prior=round(p_e0, 6),
        posterior=round(current_p, 6),
        posterior_complement=round(1.0 - current_p, 6),
        delta_from_prior=round(current_p - p_e0, 6),
        decision_zone=decision.zone,
        decision_label=decision.label,
        g1_discriminant=decision.g1_pneumonia,
        g2_discriminant=decision.g2_normal,
        active_evidence_count=step_idx,
        step_trace=step_trace,
        likelihood_ratios=likelihood_ratios,
        latency_ms=round(latency_ms, 3),
    )


def evaluate_cognitive_bias(
    prior: float,
    evidence_states: Dict[str, EvidenceState],
    human_probability: float,
) -> BiasEvaluateResponse:
    human_p = float(human_probability)
    if not (0.0 <= human_p <= 1.0):
        raise ValueError("human_probability must be between 0.0 and 1.0")

    bayes_res = sequential_bayesian_update(prior=prior, evidence_states=evidence_states)
    bayes_p = bayes_res.posterior
    bias_delta = human_p - bayes_p
    abs_delta = abs(bias_delta)

    combined_lr = (
        float(np.prod(list(bayes_res.likelihood_ratios.values())))
        if bayes_res.likelihood_ratios
        else 1.0
    )

    if abs_delta <= WELL_CALIBRATED_BIAS_THRESHOLD + 1e-9:
        category: BiasCategory = "WELL_CALIBRATED"
        title = "Well-Calibrated Probabilistic Judgment"
        explanation = (
            f"Human estimate ({human_p * 100:.1f}%) aligns closely with the normative posterior "
            f"given the stated likelihoods ({bayes_p * 100:.1f}%, Δ = {bias_delta * 100:+.1f}%). "
            f"Both the image posterior P(H | E0) = {prior * 100:.1f}% and combined likelihood ratio "
            f"(Λ = {combined_lr:.2f}) were integrated without systematic distortion."
        )
    elif bias_delta > 0:
        category = "OVERESTIMATION"
        if prior < 0.35 and combined_lr > 1.0:
            title = "Overestimation — Base-Rate Neglect (Representativeness Heuristic)"
            explanation = (
                f"Human estimate ({human_p * 100:.1f}%) exceeds the normative posterior given the "
                f"stated likelihoods ({bayes_p * 100:.1f}%) by {bias_delta * 100:+.1f}%. Despite "
                f"positive clinical symptoms (Λ = {combined_lr:.2f}), the low image posterior "
                f"P(H | E0) = {prior * 100:.1f}% anchors the normative posterior lower than "
                f"intuitive symptom matching suggests."
            )
        else:
            title = "Overestimation — Symptom Salience Bias"
            explanation = (
                f"Human estimate ({human_p * 100:.1f}%) overweights positive evidence relative to the "
                f"normative posterior given the stated likelihoods ({bayes_p * 100:.1f}%, "
                f"Δ = {bias_delta * 100:+.1f}%), exceeding the multiplicative likelihood ratio "
                f"(Λ = {combined_lr:.2f})."
            )
    else:
        category = "UNDERESTIMATION_BASE_RATE_NEGLECT"
        if prior > 0.65:
            title = "Underestimation — Discounting Radiographic Evidence P(H | E0)"
            explanation = (
                f"Human estimate ({human_p * 100:.1f}%) underestimates the normative posterior given "
                f"the stated likelihoods ({bayes_p * 100:.1f}%) by {bias_delta * 100:.1f}%, "
                f"discounting the strong image posterior P(H | E0) = {prior * 100:.1f}%."
            )
        else:
            title = "Underestimation — Diagnostic Conservatism Bias"
            explanation = (
                f"Human estimate ({human_p * 100:.1f}%) is {abs_delta * 100:.1f}% below the normative "
                f"posterior given the stated likelihoods ({bayes_p * 100:.1f}%). Human intuition "
                f"commonly updates linearly rather than multiplicatively when compounding multiple "
                f"clinical findings (Λ = {combined_lr:.2f})."
            )

    return BiasEvaluateResponse(
        p_h_given_e0=bayes_res.p_h_given_e0,
        prior=bayes_res.prior,
        human_probability=round(human_p, 6),
        bayesian_posterior=bayes_p,
        bias_delta=round(bias_delta, 6),
        abs_bias_delta=round(abs_delta, 6),
        bias_category=category,
        bias_title=title,
        cognitive_explanation=explanation,
        decision_zone=bayes_res.decision_zone,
        step_trace=bayes_res.step_trace,
    )
