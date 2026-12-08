"""Detector interface and label/score conventions shared by training and inference."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class DetectorOutput:
    """Differentiable predictions; positive score_logit means more bona fide."""

    logits: torch.Tensor
    bonafide_probability: torch.Tensor
    spoof_probability: torch.Tensor
    score_logit: torch.Tensor


class BaseDetector(nn.Module, ABC):
    """Forward returns (batch, 2) logits: class 0=bona fide, class 1=spoof.

    ``predict`` derives probabilities without changing training/eval or gradient
    state. Inference callers explicitly use ``eval`` and ``inference_mode``;
    Grad-CAM callers use ``eval`` with gradients enabled.
    """

    model_id: str
    supports_gradcam = False

    @abstractmethod
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return unnormalized two-class logits from shared 16 kHz audio."""

    def predict(self, waveform: torch.Tensor) -> DetectorOutput:
        logits = self(waveform)
        probabilities = logits.float().softmax(dim=-1)
        return DetectorOutput(
            logits, probabilities[:, 0], probabilities[:, 1], logits[:, 0] - logits[:, 1]
        )

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Return the architecture's last spatial convolution for gradient hooks."""
        raise NotImplementedError(f"{self.model_id} uses timeline explanations, not Grad-CAM.")
