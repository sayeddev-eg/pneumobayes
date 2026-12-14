from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class CalibrationReport:
    temperature: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (probs >= low) & (probs <= high if i == n_bins - 1 else probs < high)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(labels[in_bin])
            avg_confidence_in_bin = np.mean(probs[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    return float(np.mean((probs - labels) ** 2))


def calibrate_logit(
    logit: float | np.ndarray,
    temperature: float = 1.0,
    prior_bounds: Tuple[float, float] = (0.05, 0.95),
) -> Tuple[float | np.ndarray, float | np.ndarray]:
    safe_temp = max(float(temperature), 1e-3)
    scaled_logit = np.asarray(logit, dtype=np.float64) / safe_temp
    scaled_prob = 1.0 / (1.0 + np.exp(-scaled_logit))
    low, high = prior_bounds
    clipped_prior = np.clip(scaled_prob, low, high)
    if np.ndim(logit) == 0:
        return float(scaled_prob), float(clipped_prior)
    return scaled_prob, clipped_prior


class TemperatureScaler(nn.Module):
    def __init__(self, init_temperature: float = 1.5) -> None:
        super().__init__()
        init_log_t = float(np.log(max(init_temperature, 1e-2)))
        self.log_temperature = nn.Parameter(torch.tensor([init_log_t], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).detach().cpu().item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(min=0.05, max=20.0)
        return logits / temp

    def fit(
        self,
        val_logits: np.ndarray | torch.Tensor,
        val_labels: np.ndarray | torch.Tensor,
        max_iter: int = 100,
    ) -> CalibrationReport:
        device = self.log_temperature.device
        logits_t = torch.as_tensor(val_logits, dtype=torch.float32, device=device).view(-1, 1)
        labels_t = torch.as_tensor(val_labels, dtype=torch.float32, device=device).view(-1, 1)

        criterion = nn.BCEWithLogitsLoss()
        with torch.no_grad():
            nll_before = float(criterion(logits_t, labels_t).item())
            probs_before = torch.sigmoid(logits_t).cpu().numpy().ravel()

        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            scaled = self.forward(logits_t)
            loss = criterion(scaled, labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)

        with torch.no_grad():
            scaled_logits = self.forward(logits_t)
            nll_after = float(criterion(scaled_logits, labels_t).item())
            probs_after = torch.sigmoid(scaled_logits).cpu().numpy().ravel()

        labels_np = labels_t.cpu().numpy().ravel()

        return CalibrationReport(
            temperature=round(self.temperature, 4),
            nll_before=round(nll_before, 4),
            nll_after=round(nll_after, 4),
            ece_before=round(expected_calibration_error(probs_before, labels_np), 4),
            ece_after=round(expected_calibration_error(probs_after, labels_np), 4),
            brier_before=round(brier_score(probs_before, labels_np), 4),
            brier_after=round(brier_score(probs_after, labels_np), 4),
        )
