from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app.api.routes import _discover_sample_scans
from app.core.model_loader import ModelManager, build_densenet121
from app.main import app

client = TestClient(app)


def _create_test_xray_bytes(fmt: str = "PNG") -> bytes:
    grid_x, grid_y = np.meshgrid(np.linspace(-1.0, 1.0, 224), np.linspace(-1.0, 1.0, 224))
    radial = np.clip(1.0 - np.sqrt(grid_x**2 + grid_y**2), 0.0, 1.0)
    pixel_u8 = np.uint8(radial * 210 + 25)
    rgb = np.stack([pixel_u8, pixel_u8, pixel_u8], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _create_color_photo_bytes() -> bytes:
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:112, :, 0] = 220
    arr[112:, :112, 1] = 200
    arr[112:, 112:, 2] = 235
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_blank_white_bytes() -> bytes:
    arr = np.full((224, 224, 3), 252, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint_exposes_loss_threshold_and_fixed_mode(monkeypatch):
    # Default loss mode: C_fa / (C_fa + C_miss) = 1.0 / (1.0 + 5.0)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ready"
    assert data["model_name"] == "DenseNet121"
    assert data["target_layer"] == "features.denseblock4"
    assert data["is_trained_weights"] is True
    assert data["prior_bounds"] == [0.05, 0.95]
    assert data["decision_mode"] == "loss"
    expected_threshold = config.LOSS_COST_FALSE_ALARM / (
        config.LOSS_COST_FALSE_ALARM + config.LOSS_COST_MISS
    )
    assert data["decision_boundary"] == pytest.approx(expected_threshold, abs=1e-5)
    assert data["uncertainty_band"][0] == pytest.approx(
        expected_threshold - config.LOSS_REVIEW_BAND_HALF_WIDTH, abs=1e-5
    )
    assert data["uncertainty_band"][1] == pytest.approx(
        expected_threshold + config.LOSS_REVIEW_BAND_HALF_WIDTH, abs=1e-5
    )
    assert data["disclaimer"] == "Research prototype. Not for clinical use."
    assert len(data["evidence_catalog"]) == 5

    # Fixed mode must reproduce 0.40 / 0.50 / 0.60 exactly
    monkeypatch.setattr(config, "DECISION_MODE", "fixed")
    resp_fixed = client.get("/api/v1/health")
    assert resp_fixed.status_code == 200
    fixed_data = resp_fixed.json()
    assert fixed_data["decision_mode"] == "fixed"
    assert fixed_data["decision_boundary"] == 0.50
    assert fixed_data["uncertainty_band"] == [0.40, 0.60]


def test_analyze_valid_xray_runs_real_gradcam():
    img_bytes = _create_test_xray_bytes("PNG")
    resp = client.post(
        "/api/v1/analyze",
        files={"file": ("chest_scan.png", img_bytes, "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert 0.05 <= data["p_h_given_e0"] <= 0.95
    assert data["calibrated_prior"] == data["p_h_given_e0"]
    assert data["disclaimer"] == "Research prototype. Not for clinical use."
    assert data["dimensions"] == [224, 224]
    assert data["initial_decision"] in ("NORMAL", "UNCERTAIN", "PNEUMONIA")
    assert data["original_b64"].startswith("data:image/png;base64,")
    assert data["heatmap_b64"].startswith("data:image/png;base64,")
    assert data["overlay_b64"].startswith("data:image/png;base64,")


def test_concurrent_analyze_requests_do_not_crash():
    img_bytes = _create_test_xray_bytes("PNG")

    def _call_analyze(_idx: int):
        return client.post(
            "/api/v1/analyze",
            files={"file": (f"parallel_{_idx}.png", img_bytes, "image/png")},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_call_analyze, i) for i in range(2)]
        responses = [f.result() for f in futures]

    assert all(r.status_code == 200 for r in responses)
    bodies = [r.json() for r in responses]
    assert bodies[0]["p_h_given_e0"] == pytest.approx(bodies[1]["p_h_given_e0"], abs=1e-6)
    assert bodies[0]["heatmap_b64"].startswith("data:image/png;base64,")
    assert bodies[1]["heatmap_b64"].startswith("data:image/png;base64,")


def test_regression_four_bundled_samples_match_documented_priors():
    expected_samples = {
        "case_01_normal": 0.0992,
        "case_02_uncertain": 0.4807,
        "case_03_pneumonia": 0.8996,
        "case_04_ambiguous": 0.5361,
    }
    for sample_id, expected_p in expected_samples.items():
        resp = client.post(f"/api/v1/samples/{sample_id}/analyze")
        assert resp.status_code == 200, f"Sample {sample_id} failed: {resp.text}"
        data = resp.json()
        assert data["is_trained_weights"] is True
        assert data["p_h_given_e0"] == pytest.approx(expected_p, abs=1e-3)
        assert data["calibrated_prior"] == data["p_h_given_e0"]
        assert data["disclaimer"] == "Research prototype. Not for clinical use."


def test_analyze_returns_503_and_startup_fails_when_weights_absent(monkeypatch, tmp_path: Path):
    missing_weights = tmp_path / "missing_densenet121_pneumonia.pth"
    monkeypatch.setattr(config, "WEIGHTS_PATH", missing_weights)

    try:
        # /health reports unavailable / untrained
        health_resp = client.get("/api/v1/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["is_trained_weights"] is False
        assert health_resp.json()["status"] == "unavailable"

        # /analyze refuses to serve diagnosis from untrained weights -> HTTP 503
        img_bytes = _create_test_xray_bytes("PNG")
        analyze_resp = client.post(
            "/api/v1/analyze",
            files={"file": ("chest_scan.png", img_bytes, "image/png")},
        )
        assert analyze_resp.status_code == 503
        assert "weights" in analyze_resp.json()["detail"].lower()

        # /samples/{id}/analyze also refuses -> HTTP 503
        sample_resp = client.post("/api/v1/samples/case_01_normal/analyze")
        assert sample_resp.status_code == 503

        # Lifespan startup fails loudly when weights are absent
        with pytest.raises(RuntimeError, match="startup aborted"):
            with TestClient(app):
                pass
    finally:
        monkeypatch.undo()
        # Restore trained weights in the singleton manager for subsequent tests
        ModelManager.instance().load(
            weights_path=config.WEIGHTS_PATH,
            meta_path=config.MODEL_META_PATH,
        )


def test_analyze_rejects_corrupted_invalid_content_type_and_oversized_files(monkeypatch):
    resp_corrupt = client.post(
        "/api/v1/analyze",
        files={"file": ("corrupted.png", b"not_a_real_png_stream_1234567890", "image/png")},
    )
    assert resp_corrupt.status_code == 400

    resp_ext = client.post(
        "/api/v1/analyze",
        files={"file": ("notes.txt", b"plain text file", "text/plain")},
    )
    assert resp_ext.status_code == 400

    # Valid .png extension but disallowed Content-Type must be rejected
    resp_ctype = client.post(
        "/api/v1/analyze",
        files={"file": ("spoofed.png", _create_test_xray_bytes("PNG"), "application/octet-stream")},
    )
    assert resp_ctype.status_code == 400
    assert "content type" in resp_ctype.json()["detail"].lower()

    resp_empty = client.post(
        "/api/v1/analyze",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert resp_empty.status_code == 400

    # Enforce size limit via bounded streaming read (test with a small patched limit)
    monkeypatch.setattr("app.api.routes.MAX_UPLOAD_SIZE_BYTES", 1024)
    resp_oversized = client.post(
        "/api/v1/analyze",
        files={"file": ("too_big.png", b"x" * 4096, "image/png")},
    )
    assert resp_oversized.status_code == 400
    assert "size limit" in resp_oversized.json()["detail"].lower()

    # /analyze must not declare sample_id as both query and form parameter
    openapi_analyze = app.openapi()["paths"]["/api/v1/analyze"]["post"]
    query_params = [p["name"] for p in openapi_analyze.get("parameters", [])]
    assert "sample_id" not in query_params


def test_ood_guard_rejects_non_radiograph_inputs():
    resp_color = client.post(
        "/api/v1/analyze",
        files={"file": ("landscape.png", _create_color_photo_bytes(), "image/png")},
    )
    assert resp_color.status_code == 400
    assert "not a chest x-ray" in resp_color.json()["detail"].lower()

    resp_blank = client.post(
        "/api/v1/analyze",
        files={"file": ("document.png", _create_blank_white_bytes(), "image/png")},
    )
    assert resp_blank.status_code == 400
    assert "not a chest x-ray" in resp_blank.json()["detail"].lower()


def test_bayes_update_endpoint_supports_p_h_given_e0_and_prior_alias(monkeypatch):
    # Verify loss mode threshold band via /bayes/update
    resp_loss = client.post(
        "/api/v1/bayes/update",
        json={"p_h_given_e0": 0.17, "evidence_states": {}},
    )
    assert resp_loss.status_code == 200
    body_l = resp_loss.json()
    assert body_l["p_h_given_e0"] == 0.17
    assert body_l["prior"] == 0.17
    assert body_l["posterior"] == 0.17
    assert body_l["decision_zone"] == "UNCERTAIN"
    assert body_l["latency_ms"] < 50.0

    # Verify legacy "prior" key + fixed mode 0.50 exact boundary
    monkeypatch.setattr(config, "DECISION_MODE", "fixed")
    resp_boundary = client.post(
        "/api/v1/bayes/update",
        json={"prior": 0.50, "evidence_states": {}},
    )
    assert resp_boundary.status_code == 200
    body_b = resp_boundary.json()
    assert body_b["posterior"] == 0.50
    assert body_b["decision_zone"] == "UNCERTAIN"

    resp_update = client.post(
        "/api/v1/bayes/update",
        json={
            "prior": 0.48,
            "evidence_states": {"E1": "present", "E3": "present", "E5": "absent"},
        },
    )
    assert resp_update.status_code == 200
    body_u = resp_update.json()
    assert body_u["posterior"] > 0.80
    assert body_u["decision_zone"] == "PNEUMONIA"
    assert len(body_u["step_trace"]) == 4


def test_bias_evaluate_endpoint():
    resp = client.post(
        "/api/v1/bias/evaluate",
        json={
            "p_h_given_e0": 0.20,
            "evidence_states": {"E1": "present"},
            "human_probability": 0.85,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["bias_category"] == "OVERESTIMATION"
    assert data["bias_delta"] > 0.08
    assert "normative posterior given the stated likelihoods" in data["cognitive_explanation"]


def test_colab_state_dict_and_metadata_exact_compatibility(tmp_path: Path):
    model = build_densenet121(use_imagenet_weights=False)
    weights_file = tmp_path / "densenet121_pneumonia.pth"
    meta_file = tmp_path / "model_meta.json"

    torch.save(model.state_dict(), weights_file)
    meta_file.write_text(
        json.dumps({"temperature": 1.385, "prior_bounds": [0.05, 0.95]}),
        encoding="utf-8",
    )

    mgr = ModelManager()
    bundle = mgr.load(weights_path=weights_file, meta_path=meta_file)
    assert bundle.is_trained_weights is True
    assert bundle.temperature == 1.385
    assert bundle.prior_bounds == (0.05, 0.95)


def test_samples_discovery_manifest_and_fallback(tmp_path: Path):
    img_bytes = _create_test_xray_bytes("JPEG")
    (tmp_path / "case_01_normal.jpeg").write_bytes(img_bytes)
    (tmp_path / "case_02_uncertain.jpeg").write_bytes(img_bytes)

    fallback_items = _discover_sample_scans(
        samples_dir=tmp_path,
        manifest_path=tmp_path / "samples_manifest.json",
    )
    assert len(fallback_items) == 2

    manifest_path = tmp_path / "samples_manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "id": "case_01_normal",
                    "filename": "case_01_normal.jpeg",
                    "title": "Case #01 — Clear Normal",
                    "ground_truth": "NORMAL",
                    "calibrated_prior": 0.09,
                }
            ]
        ),
        encoding="utf-8",
    )
    manifest_items = _discover_sample_scans(samples_dir=tmp_path, manifest_path=manifest_path)
    assert len(manifest_items) == 2
    assert manifest_items[0].title == "Case #01 — Clear Normal"
    assert manifest_items[0].p_h_given_e0 == 0.09
    assert manifest_items[0].calibrated_prior == 0.09
