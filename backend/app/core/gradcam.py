from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from app.config import INPUT_IMAGE_SIZE
from app.core.model_loader import (
    EVAL_TRANSFORM,
    LoadedModelBundle,
    calibrate_logit_to_image_posterior,
)


@dataclass(frozen=True)
class GradCAMResult:
    raw_logit: float
    raw_prob: float
    p_h_given_e0: float
    temperature: float
    is_trained_weights: bool
    dimensions: Tuple[int, int]
    original_b64: str
    heatmap_b64: str
    overlay_b64: str
    latency_ms: float

    @property
    def calibrated_prior(self) -> float:
        return self.p_h_given_e0


def _encode_png_base64(image_array: np.ndarray) -> str:
    pil_mode = "RGBA" if image_array.ndim == 3 and image_array.shape[2] == 4 else "RGB"
    pil_img = Image.fromarray(image_array, mode=pil_mode)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG", optimize=True)
    b64_str = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64_str}"


def validate_chest_xray_ood(rgb: Image.Image) -> None:
    """
    Lightweight out-of-distribution guard rejecting obvious non-radiographs
    (saturated natural photos, screenshots/documents, blank frames, extreme strips).
    """
    width, height = rgb.size
    aspect_ratio = width / max(height, 1)
    if aspect_ratio < 0.45 or aspect_ratio > 2.2:
        raise ValueError(
            f"Input rejected — not a chest X-ray (aspect ratio {aspect_ratio:.2f} outside radiograph range)."
        )

    probe = rgb.resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(probe, dtype=np.float32)

    # Radiographs are grayscale or near-monochrome; natural photos have strong RGB spread.
    channel_spread = arr.max(axis=2) - arr.min(axis=2)
    mean_spread = float(channel_spread.mean())
    chromatic_fraction = float(np.mean(channel_spread > 30.0))
    if mean_spread > 15.0 or chromatic_fraction > 0.08:
        raise ValueError(
            "Input rejected — not a chest X-ray (color saturation exceeds monochrome radiograph limits)."
        )

    gray = arr.mean(axis=2)
    gray_std = float(gray.std())
    p5, p95 = np.percentile(gray, [5, 95])
    if gray_std < 12.0 or float(p95 - p5) < 35.0:
        raise ValueError(
            "Input rejected — not a chest X-ray (insufficient radiographic contrast)."
        )

    white_fraction = float(np.mean(gray > 240.0))
    gray_mean = float(gray.mean())
    if white_fraction > 0.60 or gray_mean > 220.0:
        raise ValueError(
            "Input rejected — not a chest X-ray (bright document-like background detected)."
        )


def decode_and_validate_image(image_bytes: bytes) -> Image.Image:
    if not image_bytes or len(image_bytes) < 16:
        raise ValueError("Uploaded file is empty or too small to be a valid image.")
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()
        img = Image.open(io.BytesIO(image_bytes))
        rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Corrupted or unsupported image file. Please provide a valid JPEG or PNG scan.") from exc

    width, height = rgb.size
    if width < 16 or height < 16:
        raise ValueError(f"Image dimensions ({width}x{height}) are too small for chest X-ray analysis.")

    validate_chest_xray_ood(rgb)
    return rgb


def run_gradcam_inference(
    image_bytes: bytes,
    bundle: LoadedModelBundle,
) -> GradCAMResult:
    if not bundle.is_trained_weights:
        raise RuntimeError(
            bundle.load_error
            or "Refusing to run inference: trained pneumonia model weights are not loaded."
        )

    t0 = time.perf_counter()
    rgb_original = decode_and_validate_image(image_bytes)
    target_w, target_h = INPUT_IMAGE_SIZE
    rgb_resized = rgb_original.resize((target_w, target_h), Image.Resampling.BILINEAR)
    orig_np = np.asarray(rgb_resized, dtype=np.uint8)

    model: nn.Module = bundle.model

    # Serialize forward/backward passes and hook registration on the singleton model
    # to prevent concurrent thread-pool requests from racing or crashing PyTorch autograd.
    with bundle.inference_lock:
        model.eval()
        activations: List[torch.Tensor] = []
        gradients: List[torch.Tensor] = []

        target_layer = model.features.denseblock4
        fwd_handle = target_layer.register_forward_hook(
            lambda _module, _inp, out: activations.append(out.detach())
        )
        bwd_handle = target_layer.register_full_backward_hook(
            lambda _module, _grad_in, grad_out: gradients.append(grad_out[0].detach())
        )

        try:
            with torch.enable_grad():
                input_tensor = EVAL_TRANSFORM(rgb_resized).unsqueeze(0).to(bundle.device)
                input_tensor.requires_grad_(True)
                model.zero_grad()
                logit_tensor = model(input_tensor)
                logit_tensor.backward()

            raw_logit = float(logit_tensor.detach().cpu().item())

            if not activations or not gradients:
                raise RuntimeError(
                    "Failed to capture Grad-CAM activations or gradients from features.denseblock4."
                )

            fmap = activations[0][0].clone()
            grad = gradients[0][0].clone()
        finally:
            fwd_handle.remove()
            bwd_handle.remove()

    weights = torch.mean(grad, dim=(1, 2), keepdim=True)
    cam = torch.sum(weights * fmap, dim=0)
    cam = F.relu(cam).cpu().numpy()

    cam_min = float(cam.min())
    cam_max = float(cam.max())
    if cam_max - cam_min > 1e-8:
        cam_norm = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam, dtype=np.float32)

    cam_resized = cv2.resize(
        cam_norm.astype(np.float32),
        (target_w, target_h),
        interpolation=cv2.INTER_CUBIC,
    )
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    heatmap_uint8 = np.uint8(255.0 * cam_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    alpha_channel = np.uint8(np.clip(0.20 + 0.80 * (cam_resized ** 0.75), 0.0, 1.0) * 255.0)
    heatmap_rgba = np.dstack([heatmap_rgb, alpha_channel])

    overlay_rgb = cv2.addWeighted(orig_np, 0.58, heatmap_rgb, 0.42, 0)

    raw_prob, p_h_given_e0 = calibrate_logit_to_image_posterior(
        raw_logit=raw_logit,
        temperature=bundle.temperature,
        prior_bounds=bundle.prior_bounds,
    )

    latency_ms = (time.perf_counter() - t0) * 1000.0

    return GradCAMResult(
        raw_logit=round(raw_logit, 6),
        raw_prob=round(raw_prob, 6),
        p_h_given_e0=round(p_h_given_e0, 6),
        temperature=round(bundle.temperature, 4),
        is_trained_weights=bundle.is_trained_weights,
        dimensions=(target_w, target_h),
        original_b64=_encode_png_base64(orig_np),
        heatmap_b64=_encode_png_base64(heatmap_rgba),
        overlay_b64=_encode_png_base64(overlay_rgb),
        latency_ms=round(latency_ms, 2),
    )
