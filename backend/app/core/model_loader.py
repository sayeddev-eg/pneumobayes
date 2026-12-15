from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from app import config
from app.config import (
    DEFAULT_TEMPERATURE,
    INPUT_IMAGE_SIZE,
    MODEL_NAME,
    PRIOR_MAX,
    PRIOR_MIN,
    TARGET_LAYER,
)

logger = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(INPUT_IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def build_densenet121(use_imagenet_weights: bool = False) -> nn.Module:
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if use_imagenet_weights else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 1),
    )
    return model


@dataclass
class LoadedModelBundle:
    model: nn.Module
    device: torch.device
    is_trained_weights: bool
    temperature: float
    prior_bounds: Tuple[float, float]
    model_name: str = MODEL_NAME
    target_layer: str = TARGET_LAYER
    load_error: Optional[str] = None
    inference_lock: threading.Lock = field(default_factory=threading.Lock)


class ModelManager:
    _instance: Optional["ModelManager"] = None
    _instance_lock: threading.Lock = threading.Lock()

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self._bundle: Optional[LoadedModelBundle] = None
        self._loaded_mtime: Optional[float] = None
        self._loaded_path: Optional[Path] = None
        self._lock = threading.Lock()

    @classmethod
    def instance(cls) -> "ModelManager":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _read_metadata(self, meta_path: Path) -> Tuple[float, Tuple[float, float]]:
        temperature = DEFAULT_TEMPERATURE
        prior_bounds = (PRIOR_MIN, PRIOR_MAX)
        if meta_path.is_file():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                temperature = max(float(data.get("temperature", DEFAULT_TEMPERATURE)), 1e-3)
                bounds = data.get("prior_bounds", [PRIOR_MIN, PRIOR_MAX])
                if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                    prior_bounds = (float(bounds[0]), float(bounds[1]))
            except (ValueError, OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to parse model metadata at %s: %s", meta_path, exc)
        return temperature, prior_bounds

    def _build_untrained_bundle(
        self,
        temperature: float,
        prior_bounds: Tuple[float, float],
        error_message: str,
    ) -> LoadedModelBundle:
        logger.critical("Trained weights unavailable: %s", error_message)
        model = build_densenet121(use_imagenet_weights=False)
        model.to(self.device)
        model.eval()
        self._loaded_mtime = None
        self._bundle = LoadedModelBundle(
            model=model,
            device=self.device,
            is_trained_weights=False,
            temperature=temperature,
            prior_bounds=prior_bounds,
            load_error=error_message,
        )
        return self._bundle

    def load(
        self,
        weights_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
    ) -> LoadedModelBundle:
        resolved_weights = weights_path if weights_path is not None else config.WEIGHTS_PATH
        resolved_meta = meta_path if meta_path is not None else config.MODEL_META_PATH
        with self._lock:
            temperature, prior_bounds = self._read_metadata(resolved_meta)
            self._loaded_path = resolved_weights

            if not resolved_weights.is_file():
                return self._build_untrained_bundle(
                    temperature=temperature,
                    prior_bounds=prior_bounds,
                    error_message=f"Trained model weights not found at '{resolved_weights}'.",
                )

            try:
                model = build_densenet121(use_imagenet_weights=False)
                checkpoint = torch.load(resolved_weights, map_location=self.device, weights_only=True)
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                    state_dict = checkpoint["model_state_dict"]
                elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                    state_dict = checkpoint["state_dict"]
                else:
                    state_dict = checkpoint
                model.load_state_dict(state_dict, strict=True)
                model.to(self.device)
                model.eval()
            except Exception as exc:
                return self._build_untrained_bundle(
                    temperature=temperature,
                    prior_bounds=prior_bounds,
                    error_message=f"Failed to load trained weights from '{resolved_weights}': {exc}",
                )

            self._loaded_mtime = resolved_weights.stat().st_mtime
            self._bundle = LoadedModelBundle(
                model=model,
                device=self.device,
                is_trained_weights=True,
                temperature=temperature,
                prior_bounds=prior_bounds,
                load_error=None,
            )
            return self._bundle

    def get_bundle(
        self,
        weights_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
    ) -> LoadedModelBundle:
        resolved_weights = weights_path if weights_path is not None else config.WEIGHTS_PATH
        resolved_meta = meta_path if meta_path is not None else config.MODEL_META_PATH
        with self._lock:
            needs_reload = self._bundle is None or self._loaded_path != resolved_weights
            if not needs_reload and self._bundle is not None:
                if resolved_weights.is_file():
                    current_mtime = resolved_weights.stat().st_mtime
                    if not self._bundle.is_trained_weights or self._loaded_mtime != current_mtime:
                        needs_reload = True
                elif self._bundle.is_trained_weights:
                    needs_reload = True

        if needs_reload:
            return self.load(weights_path=resolved_weights, meta_path=resolved_meta)
        assert self._bundle is not None
        return self._bundle


def calibrate_logit_to_image_posterior(
    raw_logit: float,
    temperature: float = DEFAULT_TEMPERATURE,
    prior_bounds: Tuple[float, float] = (PRIOR_MIN, PRIOR_MAX),
) -> Tuple[float, float]:
    """Convert raw CNN logit to calibrated P(H | E0) clamped to prior_bounds."""
    raw_prob = float(1.0 / (1.0 + np.exp(-raw_logit)))
    safe_temp = max(float(temperature), 1e-3)
    scaled_prob = float(1.0 / (1.0 + np.exp(-(raw_logit / safe_temp))))
    low, high = prior_bounds
    p_h_given_e0 = float(np.clip(scaled_prob, low, high))
    return raw_prob, p_h_given_e0


# Backwards-compatible alias
calibrate_logit_to_prior = calibrate_logit_to_image_posterior
