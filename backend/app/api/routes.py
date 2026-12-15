from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app import config
from app.config import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_EXTENSIONS,
    CLINICAL_DISCLAIMER,
    MAX_UPLOAD_SIZE_BYTES,
    SAMPLE_SCANS_DIR,
    SAMPLES_MANIFEST_PATH,
    UPLOAD_READ_CHUNK_BYTES,
)
from app.core.bayesian_engine import (
    evaluate_cognitive_bias,
    get_evidence_catalog_items,
    sequential_bayesian_update,
)
from app.core.decision_logic import evaluate_decision_boundary, get_decision_thresholds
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
                    p_e0 = entry.get("p_h_given_e0", entry.get("calibrated_prior"))
                    items.append(
                        SampleScanItem(
                            id=sample_id,
                            filename=fname,
                            title=str(entry.get("title") or sample_id.replace("_", " ").title()),
                            ground_truth=entry.get("ground_truth"),
                            p_h_given_e0=p_e0,
                            calibrated_prior=p_e0,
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


async def _read_upload_bounded(
    file: UploadFile,
    max_bytes: int = MAX_UPLOAD_SIZE_BYTES,
    chunk_size: int = UPLOAD_READ_CHUNK_BYTES,
) -> bytes:
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file exceeds {max_bytes // (1024 * 1024)} MB size limit.",
        )

    buffer = bytearray()
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"Uploaded file exceeds {max_bytes // (1024 * 1024)} MB size limit.",
            )
    return bytes(buffer)


def _analyze_bytes(image_bytes: bytes, filename: str) -> AnalyzeResponse:
    bundle = ModelManager.instance().get_bundle()
    if not bundle.is_trained_weights:
        raise HTTPException(
            status_code=503,
            detail=(
                bundle.load_error
                or "Diagnostic inference unavailable: trained pneumonia weights are missing or failed to load."
            ),
        )

    try:
        cam_result = run_gradcam_inference(image_bytes=image_bytes, bundle=bundle)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    decision = evaluate_decision_boundary(cam_result.p_h_given_e0)
    return AnalyzeResponse(
        scan_id=f"SCAN-{uuid.uuid4().hex[:8].upper()}",
        filename=filename,
        dimensions=cam_result.dimensions,
        raw_logit=cam_result.raw_logit,
        raw_prob=cam_result.raw_prob,
        temperature=cam_result.temperature,
        p_h_given_e0=cam_result.p_h_given_e0,
        calibrated_prior=cam_result.p_h_given_e0,
        is_trained_weights=cam_result.is_trained_weights,
        initial_decision=decision.zone,
        decision_label=decision.label,
        disclaimer=CLINICAL_DISCLAIMER,
        original_b64=cam_result.original_b64,
        heatmap_b64=cam_result.heatmap_b64,
        overlay_b64=cam_result.overlay_b64,
        latency_ms=cam_result.latency_ms,
    )


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    bundle = ModelManager.instance().get_bundle()
    threshold, low, high = get_decision_thresholds()
    loss_costs = (
        {
            "false_alarm": float(config.LOSS_COST_FALSE_ALARM),
            "miss": float(config.LOSS_COST_MISS),
        }
        if config.DECISION_MODE == "loss"
        else None
    )
    return HealthResponse(
        status="ready" if bundle.is_trained_weights else "unavailable",
        model_name=bundle.model_name,
        target_layer=bundle.target_layer,
        is_trained_weights=bundle.is_trained_weights,
        temperature=bundle.temperature,
        prior_bounds=bundle.prior_bounds,
        uncertainty_band=(round(low, 6), round(high, 6)),
        decision_boundary=round(threshold, 6),
        decision_mode=config.DECISION_MODE,
        loss_costs=loss_costs,
        disclaimer=CLINICAL_DISCLAIMER,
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
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
) -> AnalyzeResponse:
    if sample_id and file is None:
        return await run_in_threadpool(analyze_sample_scan, sample_id)

    if file is None:
        raise HTTPException(status_code=400, detail="No X-ray image file provided.")

    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            # Allow modest multipart boundary overhead on top of MAX_UPLOAD_SIZE_BYTES.
            if int(content_length_hdr) > MAX_UPLOAD_SIZE_BYTES + 1024 * 1024:
                raise HTTPException(status_code=400, detail="Uploaded file exceeds 15 MB size limit.")
        except ValueError:
            pass

    filename = file.filename or "uploaded_scan.png"
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{suffix}'. Allowed formats: JPEG, PNG.",
        )

    raw_content_type = (file.content_type or "").split(";")[0].strip().lower()
    if not raw_content_type or raw_content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported content type '{file.content_type}'. "
                "Allowed content types: image/jpeg, image/png."
            ),
        )

    image_bytes = await _read_upload_bounded(file, max_bytes=MAX_UPLOAD_SIZE_BYTES)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return await run_in_threadpool(_analyze_bytes, image_bytes, filename)


@router.post("/bayes/update", response_model=BayesUpdateResponse)
def update_bayesian_posterior(payload: BayesUpdateRequest) -> BayesUpdateResponse:
    assert payload.p_h_given_e0 is not None
    try:
        return sequential_bayesian_update(
            prior=payload.p_h_given_e0,
            evidence_states=payload.evidence_states,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/bias/evaluate", response_model=BiasEvaluateResponse)
def evaluate_bias(payload: BiasEvaluateRequest) -> BiasEvaluateResponse:
    assert payload.p_h_given_e0 is not None
    try:
        return evaluate_cognitive_bias(
            prior=payload.p_h_given_e0,
            evidence_states=payload.evidence_states,
            human_probability=payload.human_probability,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
