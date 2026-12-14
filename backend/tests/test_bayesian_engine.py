from __future__ import annotations

import pytest

from app.core.bayesian_engine import (
    bayes_joint_product,
    bayes_single_step,
    evaluate_cognitive_bias,
    sequential_bayesian_update,
)
from app.core.decision_logic import classify_probability, evaluate_decision_boundary


def test_lecture_4_car_fault_example():
    prior = 0.05
    p_e_given_h = 0.85
    p_e_given_hc = 0.15

    posterior = bayes_single_step(prior, p_e_given_h, p_e_given_hc)
    assert round(posterior, 2) == 0.23
    assert pytest.approx(posterior, rel=1e-6) == (0.05 * 0.85) / (0.05 * 0.85 + 0.95 * 0.15)


def test_decision_boundary_and_uncertainty_band_edges():
    assert classify_probability(0.12)[0] == "NORMAL"
    assert classify_probability(0.3999)[0] == "NORMAL"

    assert classify_probability(0.40)[0] == "UNCERTAIN"
    res_mid = evaluate_decision_boundary(0.50)
    assert res_mid.zone == "UNCERTAIN"
    assert res_mid.g1_pneumonia == 0.50
    assert res_mid.g2_normal == 0.50
    assert classify_probability(0.60)[0] == "UNCERTAIN"

    assert classify_probability(0.6001)[0] == "PNEUMONIA"
    assert classify_probability(0.88)[0] == "PNEUMONIA"


def test_unknown_evidence_preserves_prior():
    res = sequential_bayesian_update(
        prior=0.48,
        evidence_states={
            "E1": "unknown",
            "E2": "unknown",
            "E3": "unknown",
            "E4": "unknown",
            "E5": "unknown",
        },
    )
    assert res.posterior == pytest.approx(0.48, abs=1e-6)
    assert res.delta_from_prior == pytest.approx(0.0, abs=1e-6)
    assert res.active_evidence_count == 0
    assert len(res.step_trace) == 1
    assert res.decision_zone == "UNCERTAIN"


def test_present_and_absent_three_state_updating():
    prior = 0.45
    res_present = sequential_bayesian_update(
        prior=prior,
        evidence_states={"E1": "present", "E4": "present"},
    )
    assert res_present.posterior > 0.85
    assert res_present.decision_zone == "PNEUMONIA"
    assert res_present.active_evidence_count == 2
    assert len(res_present.step_trace) == 3

    expected_joint = bayes_joint_product(
        prior=prior,
        likelihood_pairs=[(0.82, 0.15), (0.68, 0.06)],
    )
    assert res_present.posterior == pytest.approx(expected_joint, abs=1e-6)

    res_absent = sequential_bayesian_update(
        prior=prior,
        evidence_states={"E1": "absent", "E2": "absent", "E3": "absent"},
    )
    assert res_absent.posterior < 0.10
    assert res_absent.decision_zone == "NORMAL"
    assert res_absent.step_trace[1].p_e_given_h == pytest.approx(1.0 - 0.82, abs=1e-4)
    assert res_absent.step_trace[1].p_e_given_hc == pytest.approx(1.0 - 0.15, abs=1e-4)


def test_cognitive_bias_evaluation_categories():
    prior = 0.25
    evidence = {"E1": "present"}
    exact_post = sequential_bayesian_update(prior, evidence).posterior

    calibrated = evaluate_cognitive_bias(prior, evidence, human_probability=exact_post + 0.04)
    assert calibrated.bias_category == "WELL_CALIBRATED"
    assert calibrated.bias_delta == pytest.approx(0.04, abs=1e-5)

    over = evaluate_cognitive_bias(prior, evidence, human_probability=min(1.0, exact_post + 0.20))
    assert over.bias_category == "OVERESTIMATION"
    assert over.bias_delta > 0.08

    under = evaluate_cognitive_bias(prior, evidence, human_probability=max(0.0, exact_post - 0.20))
    assert under.bias_category == "UNDERESTIMATION_BASE_RATE_NEGLECT"
    assert under.bias_delta < -0.08


def test_bayesian_latency_under_50ms():
    res = sequential_bayesian_update(
        prior=0.50,
        evidence_states={
            "E1": "present",
            "E2": "present",
            "E3": "absent",
            "E4": "present",
            "E5": "absent",
        },
    )
    assert res.latency_ms < 50.0
