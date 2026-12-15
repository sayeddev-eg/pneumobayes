from __future__ import annotations

import pytest

from app import config
from app.core.bayesian_engine import (
    bayes_joint_product,
    bayes_single_step,
    evaluate_cognitive_bias,
    sequential_bayesian_update,
)
from app.core.decision_logic import (
    classify_probability,
    compute_loss_threshold,
    evaluate_decision_boundary,
    get_decision_thresholds,
)


def test_lecture_4_car_fault_example():
    prior = 0.05
    p_e_given_h = 0.85
    p_e_given_hc = 0.15

    posterior = bayes_single_step(prior, p_e_given_h, p_e_given_hc)
    assert round(posterior, 2) == 0.23
    assert pytest.approx(posterior, rel=1e-6) == (0.05 * 0.85) / (0.05 * 0.85 + 0.95 * 0.15)


def test_decision_boundary_fixed_mode_reproduces_040_060(monkeypatch):
    monkeypatch.setattr(config, "DECISION_MODE", "fixed")
    threshold, low, high = get_decision_thresholds()
    assert (threshold, low, high) == (0.50, 0.40, 0.60)

    assert classify_probability(0.12)[0] == "NORMAL"
    assert classify_probability(0.3999)[0] == "NORMAL"

    assert classify_probability(0.40)[0] == "UNCERTAIN"
    res_mid = evaluate_decision_boundary(0.50)
    assert res_mid.zone == "UNCERTAIN"
    assert res_mid.boundary == 0.50
    assert res_mid.uncertainty_band == (0.40, 0.60)
    assert res_mid.g1_pneumonia == 0.50
    assert res_mid.g2_normal == 0.50
    assert classify_probability(0.60)[0] == "UNCERTAIN"

    assert classify_probability(0.6001)[0] == "PNEUMONIA"
    assert classify_probability(0.88)[0] == "PNEUMONIA"


def test_decision_boundary_loss_mode_threshold_equals_cost_ratio(monkeypatch):
    # Default 1:5 loss ratio -> 1 / (1 + 5) = 1/6 ~= 0.166667
    monkeypatch.setattr(config, "DECISION_MODE", "loss")
    monkeypatch.setattr(config, "LOSS_COST_FALSE_ALARM", 1.0)
    monkeypatch.setattr(config, "LOSS_COST_MISS", 5.0)
    monkeypatch.setattr(config, "LOSS_REVIEW_BAND_HALF_WIDTH", 0.05)

    expected_1_to_5 = 1.0 / (1.0 + 5.0)
    assert compute_loss_threshold(1.0, 5.0) == pytest.approx(expected_1_to_5, abs=1e-9)

    threshold, low, high = get_decision_thresholds()
    assert threshold == pytest.approx(expected_1_to_5, abs=1e-9)
    assert low == pytest.approx(expected_1_to_5 - 0.05, abs=1e-9)
    assert high == pytest.approx(expected_1_to_5 + 0.05, abs=1e-9)

    assert classify_probability(low - 0.01)[0] == "NORMAL"
    assert classify_probability(threshold)[0] == "UNCERTAIN"
    assert classify_probability(high + 0.01)[0] == "PNEUMONIA"

    # Documented 1:10 sensitivity ratio -> 1 / 11 ~= 0.0909
    assert compute_loss_threshold(1.0, 10.0) == pytest.approx(1.0 / 11.0, abs=1e-9)
    assert round(compute_loss_threshold(1.0, 10.0), 4) == 0.0909

    # Arbitrary cost ratio check
    res_custom = evaluate_decision_boundary(0.40, mode="loss", cost_false_alarm=2.0, cost_miss=3.0)
    assert res_custom.boundary == pytest.approx(2.0 / 5.0, abs=1e-6)
    assert res_custom.zone == "UNCERTAIN"


def test_unknown_evidence_preserves_image_posterior(monkeypatch):
    monkeypatch.setattr(config, "DECISION_MODE", "loss")
    monkeypatch.setattr(config, "LOSS_COST_FALSE_ALARM", 1.0)
    monkeypatch.setattr(config, "LOSS_COST_MISS", 5.0)

    res = sequential_bayesian_update(
        prior=0.17,
        evidence_states={
            "E1": "unknown",
            "E2": "unknown",
            "E3": "unknown",
            "E4": "unknown",
            "E5": "unknown",
        },
    )
    assert res.p_h_given_e0 == pytest.approx(0.17, abs=1e-6)
    assert res.prior == pytest.approx(0.17, abs=1e-6)
    assert res.posterior == pytest.approx(0.17, abs=1e-6)
    assert res.delta_from_prior == pytest.approx(0.0, abs=1e-6)
    assert res.active_evidence_count == 0
    assert len(res.step_trace) == 1
    assert res.step_trace[0].evidence_id == "E0"
    assert res.decision_zone == "UNCERTAIN"


def test_present_and_absent_three_state_updating_and_single_source_of_truth():
    prior = 0.45
    res_present = sequential_bayesian_update(
        prior=prior,
        evidence_states={"E1": "present", "E4": "present"},
    )
    assert res_present.posterior > 0.85
    assert res_present.decision_zone == "PNEUMONIA"
    assert res_present.active_evidence_count == 2
    assert len(res_present.step_trace) == 3
    # Sequential trace is the single source of truth
    assert res_present.posterior == res_present.step_trace[-1].posterior_after

    # Test-only mathematical cross-check with joint product form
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
    assert res_absent.posterior == res_absent.step_trace[-1].posterior_after
    assert res_absent.step_trace[1].p_e_given_h == pytest.approx(1.0 - 0.82, abs=1e-4)
    assert res_absent.step_trace[1].p_e_given_hc == pytest.approx(1.0 - 0.15, abs=1e-4)


def test_cognitive_bias_evaluation_categories_and_wording():
    prior = 0.25
    evidence = {"E1": "present"}
    normative_post = sequential_bayesian_update(prior, evidence).posterior

    calibrated = evaluate_cognitive_bias(prior, evidence, human_probability=normative_post + 0.04)
    assert calibrated.bias_category == "WELL_CALIBRATED"
    assert calibrated.bias_delta == pytest.approx(0.04, abs=1e-5)
    assert "normative posterior given the stated likelihoods" in calibrated.cognitive_explanation
    assert "exact bayesian" not in calibrated.cognitive_explanation.lower()

    over = evaluate_cognitive_bias(prior, evidence, human_probability=min(1.0, normative_post + 0.20))
    assert over.bias_category == "OVERESTIMATION"
    assert over.bias_delta > 0.08
    assert "normative posterior given the stated likelihoods" in over.cognitive_explanation
    assert "exact bayesian" not in over.cognitive_explanation.lower()

    under = evaluate_cognitive_bias(prior, evidence, human_probability=max(0.0, normative_post - 0.20))
    assert under.bias_category == "UNDERESTIMATION_BASE_RATE_NEGLECT"
    assert under.bias_delta < -0.08
    assert "normative posterior given the stated likelihoods" in under.cognitive_explanation
    assert "exact bayesian" not in under.cognitive_explanation.lower()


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
