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
from app.core.model_loader import EVAL_TRANSFORM, LoadedModelBundle, calibrate_logit_to_prior


@dataclass(frozen=True)
class GradCAMResult:
    raw_logit: float
    raw_prob: float
    calibrated_prior: float
    temperature: float
    is_trained_weights: bool
    dimensions: Tuple[int, int]
    original_b64: str
    heatmap_b64: str
    overlay_b64: str
    latency_ms: float


def _encode_png_base64(image_array: np.ndarray) -> str:
    pil_mode = "RGBA" if image_array.ndim == 3 and image_array.shape[2] == 4 else "RGB"
    pil_img = Image.fromarray(image_array, mode=pil_mode)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG", optimize=True)
    b64_str = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64_str}"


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
    return rgb


def run_gradcam_inference(
    image_bytes: bytes,
    bundle: LoadedModelBundle,
) -> GradCAMResult:
    t0 = time.perf_counter()
    rgb_original = decode_and_validate_image(image_bytes)
    target_w, target_h = INPUT_IMAGE_SIZE
    rgb_resized = rgb_original.resize((target_w, target_h), Image.Resampling.BILINEAR)
    orig_np = np.asarray(rgb_resized, dtype=np.uint8)

    model: nn.Module = bundle.model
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
            raise RuntimeError("Failed to capture Grad-CAM activations or gradients from features.denseblock4.")

        fmap = activations[0][0]
        grad = gradients[0][0]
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

        raw_prob, calibrated_prior = calibrate_logit_to_prior(
            raw_logit=raw_logit,
            temperature=bundle.temperature,
            prior_bounds=bundle.prior_bounds,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return GradCAMResult(
            raw_logit=round(raw_logit, 6),
            raw_prob=round(raw_prob, 6),
            calibrated_prior=round(calibrated_prior, 6),
            temperature=round(bundle.temperature, 4),
            is_trained_weights=bundle.is_trained_weights,
            dimensions=(target_w, target_h),
            original_b64=_encode_png_base64(orig_np),
            heatmap_b64=_encode_png_base64(heatmap_rgba),
            overlay_b64=_encode_png_base64(overlay_rgb),
            latency_ms=round(latency_ms, 2),
        )
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
