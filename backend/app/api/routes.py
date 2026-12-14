from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from app.config import (
    ALLOWED_EXTENSIONS,
    DECISION_BOUNDARY,
    MAX_UPLOAD_SIZE_BYTES,
    SAMPLE_SCANS_DIR,
    SAMPLES_MANIFEST_PATH,
    UNCERTAINTY_HIGH,
    UNCERTAINTY_LOW,
)
from app.core.bayesian_engine import (
    evaluate_cognitive_bias,
    get_evidence_catalog_items,
    sequential_bayesian_update,
)
from app.core.decision_logic import evaluate_decision_boundary
from app.core.gradcam import run_gradcam_inference
from app.core.model_loader import ModelManager
from app.schemas.diagnosis import (
    AnalyzeResponse,
    BayesUpdateRequest,
    BayesUpdateResponse,
    BiasEvaluateRequest,
    BiasEvaluateResponse,
    HealthResponse,
    SampleScanItem,
    SamplesListResponse,
)

router = APIRouter(prefix="/api/v1", tags=["PneumoBayes CDSS"])


def _discover_sample_scans(
    samples_dir: Path = SAMPLE_SCANS_DIR,
    manifest_path: Path = SAMPLES_MANIFEST_PATH,
) -> List[SampleScanItem]:
    items: List[SampleScanItem] = []
    seen_filenames = set()

    if manifest_path.is_file():
        try:
            raw_list = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw_list, list):
                for entry in raw_list:
                    fname = str(entry.get("filename", "")).strip()
                    if not fname or not (samples_dir / fname).is_file():
                        continue
                    seen_filenames.add(fname)
                    sample_id = str(entry.get("id") or Path(fname).stem)
                    items.append(
                        SampleScanItem(
                            id=sample_id,
                            filename=fname,
                            title=str(entry.get("title") or sample_id.replace("_", " ").title()),
                            ground_truth=entry.get("ground_truth"),
                            calibrated_prior=entry.get("calibrated_prior"),
                        )
                    )
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    if samples_dir.is_dir():
        for file_path in sorted(samples_dir.iterdir()):
            if (
                file_path.is_file()
                and file_path.suffix.lower() in ALLOWED_EXTENSIONS
                and file_path.name not in seen_filenames
            ):
                stem = file_path.stem
                items.append(
                    SampleScanItem(
                        id=stem,
                        filename=file_path.name,
                        title=stem.replace("_", " ").title(),
                    )
                )

    return items


def _analyze_bytes(image_bytes: bytes, filename: str) -> AnalyzeResponse:
    bundle = ModelManager.instance().get_bundle()
    try:
        cam_result = run_gradcam_inference(image_bytes=image_bytes, bundle=bundle)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    decision = evaluate_decision_boundary(cam_result.calibrated_prior)
    return AnalyzeResponse(
        scan_id=f"SCAN-{uuid.uuid4().hex[:8].upper()}",
        filename=filename,
        dimensions=cam_result.dimensions,
        raw_logit=cam_result.raw_logit,
        raw_prob=cam_result.raw_prob,
        temperature=cam_result.temperature,
        calibrated_prior=cam_result.calibrated_prior,
        is_trained_weights=cam_result.is_trained_weights,
        initial_decision=decision.zone,
        decision_label=decision.label,
        original_b64=cam_result.original_b64,
        heatmap_b64=cam_result.heatmap_b64,
        overlay_b64=cam_result.overlay_b64,
        latency_ms=cam_result.latency_ms,
    )


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    bundle = ModelManager.instance().get_bundle()
    return HealthResponse(
        status="ready",
        model_name=bundle.model_name,
        target_layer=bundle.target_layer,
        is_trained_weights=bundle.is_trained_weights,
        temperature=bundle.temperature,
        prior_bounds=bundle.prior_bounds,
        uncertainty_band=(UNCERTAINTY_LOW, UNCERTAINTY_HIGH),
        decision_boundary=DECISION_BOUNDARY,
        evidence_catalog=get_evidence_catalog_items(),
    )


@router.get("/samples", response_model=SamplesListResponse)
def list_samples() -> SamplesListResponse:
    return SamplesListResponse(samples=_discover_sample_scans())


@router.post("/samples/{sample_id}/analyze", response_model=AnalyzeResponse)
def analyze_sample_scan(sample_id: str) -> AnalyzeResponse:
    samples = _discover_sample_scans()
    matched = next((s for s in samples if s.id == sample_id or s.filename == sample_id), None)
    if matched is None:
        raise HTTPException(status_code=404, detail=f"Sample scan '{sample_id}' not found.")

    sample_path = SAMPLE_SCANS_DIR / matched.filename
    if not sample_path.is_file():
        raise HTTPException(status_code=404, detail=f"Sample file '{matched.filename}' is missing on disk.")

    image_bytes = sample_path.read_bytes()
    return _analyze_bytes(image_bytes=image_bytes, filename=matched.filename)


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_scan(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    sample_query_id: Optional[str] = Query(default=None, alias="sample_id"),
) -> AnalyzeResponse:
    chosen_sample = sample_id or sample_query_id
    if chosen_sample and file is None:
        return analyze_sample_scan(chosen_sample)

    if file is None:
        raise HTTPException(status_code=400, detail="No X-ray image file provided.")

    filename = file.filename or "uploaded_scan.png"
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{suffix}'. Allowed formats: JPEG, PNG.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="Uploaded file exceeds 15 MB size limit.")

    return _analyze_bytes(image_bytes=image_bytes, filename=filename)


@router.post("/bayes/update", response_model=BayesUpdateResponse)
def update_bayesian_posterior(payload: BayesUpdateRequest) -> BayesUpdateResponse:
    try:
        return sequential_bayesian_update(
            prior=payload.prior,
            evidence_states=payload.evidence_states,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/bias/evaluate", response_model=BiasEvaluateResponse)
def evaluate_bias(payload: BiasEvaluateRequest) -> BiasEvaluateResponse:
    try:
        return evaluate_cognitive_bias(
            prior=payload.prior,
            evidence_states=payload.evidence_states,
            human_probability=payload.human_probability,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
