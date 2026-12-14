from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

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


def test_health_endpoint():
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ready"
    assert data["model_name"] == "DenseNet121"
    assert data["target_layer"] == "features.denseblock4"
    assert isinstance(data["is_trained_weights"], bool)
    assert data["prior_bounds"] == [0.05, 0.95]
    assert data["uncertainty_band"] == [0.40, 0.60]
    assert len(data["evidence_catalog"]) == 5


def test_analyze_valid_xray_runs_real_gradcam():
    img_bytes = _create_test_xray_bytes("PNG")
    resp = client.post(
        "/api/v1/analyze",
        files={"file": ("chest_scan.png", img_bytes, "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert 0.05 <= data["calibrated_prior"] <= 0.95
    assert data["dimensions"] == [224, 224]
    assert data["initial_decision"] in ("NORMAL", "UNCERTAIN", "PNEUMONIA")
    assert data["original_b64"].startswith("data:image/png;base64,")
    assert data["heatmap_b64"].startswith("data:image/png;base64,")
    assert data["overlay_b64"].startswith("data:image/png;base64,")


def test_analyze_rejects_corrupted_or_invalid_files_with_http_400():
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

    resp_empty = client.post(
        "/api/v1/analyze",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert resp_empty.status_code == 400


def test_bayes_update_endpoint_and_exact_050_boundary():
    resp_boundary = client.post(
        "/api/v1/bayes/update",
        json={"prior": 0.50, "evidence_states": {}},
    )
    assert resp_boundary.status_code == 200
    body_b = resp_boundary.json()
    assert body_b["posterior"] == 0.50
    assert body_b["decision_zone"] == "UNCERTAIN"
    assert body_b["latency_ms"] < 50.0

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
            "prior": 0.20,
            "evidence_states": {"E1": "present"},
            "human_probability": 0.85,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["bias_category"] == "OVERESTIMATION"
    assert data["bias_delta"] > 0.08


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
    assert manifest_items[0].calibrated_prior == 0.09
