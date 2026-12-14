from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from app.config import (
    DEFAULT_TEMPERATURE,
    INPUT_IMAGE_SIZE,
    MODEL_META_PATH,
    MODEL_NAME,
    PRIOR_MAX,
    PRIOR_MIN,
    TARGET_LAYER,
    WEIGHTS_PATH,
)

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


class ModelManager:
    _instance: Optional["ModelManager"] = None

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self._bundle: Optional[LoadedModelBundle] = None
        self._loaded_mtime: Optional[float] = None

    @classmethod
    def instance(cls) -> "ModelManager":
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
            except (ValueError, OSError, json.JSONDecodeError):
                pass
        return temperature, prior_bounds

    def load(
        self,
        weights_path: Path = WEIGHTS_PATH,
        meta_path: Path = MODEL_META_PATH,
    ) -> LoadedModelBundle:
        temperature, prior_bounds = self._read_metadata(meta_path)

        if weights_path.is_file():
            model = build_densenet121(use_imagenet_weights=False)
            checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
            self._loaded_mtime = weights_path.stat().st_mtime
            self._bundle = LoadedModelBundle(
                model=model,
                device=self.device,
                is_trained_weights=True,
                temperature=temperature,
                prior_bounds=prior_bounds,
            )
            return self._bundle

        try:
            model = build_densenet121(use_imagenet_weights=True)
        except Exception:
            model = build_densenet121(use_imagenet_weights=False)

        torch.manual_seed(42)
        nn.init.xavier_uniform_(model.classifier[1].weight)
        nn.init.zeros_(model.classifier[1].bias)
        model.to(self.device)
        model.eval()
        self._loaded_mtime = None
        self._bundle = LoadedModelBundle(
            model=model,
            device=self.device,
            is_trained_weights=False,
            temperature=temperature,
            prior_bounds=prior_bounds,
        )
        return self._bundle

    def get_bundle(
        self,
        weights_path: Path = WEIGHTS_PATH,
        meta_path: Path = MODEL_META_PATH,
    ) -> LoadedModelBundle:
        if self._bundle is None:
            return self.load(weights_path=weights_path, meta_path=meta_path)
        if weights_path.is_file():
            current_mtime = weights_path.stat().st_mtime
            if not self._bundle.is_trained_weights or self._loaded_mtime != current_mtime:
                return self.load(weights_path=weights_path, meta_path=meta_path)
        return self._bundle


def calibrate_logit_to_prior(
    raw_logit: float,
    temperature: float = DEFAULT_TEMPERATURE,
    prior_bounds: Tuple[float, float] = (PRIOR_MIN, PRIOR_MAX),
) -> Tuple[float, float]:
    raw_prob = float(1.0 / (1.0 + np.exp(-raw_logit)))
    safe_temp = max(float(temperature), 1e-3)
    scaled_prob = float(1.0 / (1.0 + np.exp(-(raw_logit / safe_temp))))
    low, high = prior_bounds
    calibrated_prior = float(np.clip(scaled_prob, low, high))
    return raw_prob, calibrated_prior
