"""Compact LCNN with Max-Feature-Map (MFM) activations.

Reference: Lavrentyeva et al., 'Audio Replay Attack Detection with Deep Learning
Frameworks', Interspeech 2017, doi:10.21437/Interspeech.2017-360.
This implementation uses adaptive pooling to support variable time lengths.
"""

import torch
from torch import nn

from voxguard.features import LFCC, MFCC

from .base import BaseDetector


class MaxFeatureMap(nn.Module):
    """Pairwise channel competition; the output has half as many channels."""

    def forward(self, x):
        if x.shape[1] % 2:
            raise ValueError("Max-Feature-Map requires an even number of channels.")
        left, right = x.chunk(2, dim=1)
        return torch.maximum(left, right)


class LCNN(BaseDetector):
    """A matched MFCC/LFCC baseline with a reusable convolutional hook point."""

    supports_gradcam = True

    def __init__(
        self, feature_type="lfcc", channels=(16, 32, 64), dropout=0.3, feature_kwargs=None
    ):
        super().__init__()
        if feature_type not in {"mfcc", "lfcc"}:
            raise ValueError("LCNN feature type must be 'mfcc' or 'lfcc'.")
        if len(channels) != 3 or any(c < 1 for c in channels):
            raise ValueError("LCNN requires three positive channel widths.")
        self.model_id = f"{feature_type}_lcnn"
        self.feature_extractor = (MFCC if feature_type == "mfcc" else LFCC)(
            **(feature_kwargs or {})
        )
        layers = []
        input_channels = 1
        for width in channels:
            layers.extend(
                [
                    nn.Conv2d(input_channels, width * 2, 3, padding=1),
                    MaxFeatureMap(),
                    nn.MaxPool2d(2, ceil_mode=True),
                ]
            )
            input_channels = width
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((2, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels[-1] * 8, 2)
        )

    @property
    def gradcam_target_layer(self):
        return self.encoder[-3]

    def forward_features(self, features):
        """Classify (batch, cepstra, frames) or (batch, 1, cepstra, frames)."""
        if features.ndim == 3:
            features = features.unsqueeze(1)
        if features.ndim != 4 or features.shape[1] != 1:
            raise ValueError("LCNN features require shape (batch, 1, cepstra, frames).")
        return self.classifier(self.pool(self.encoder(features)))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.forward_features(self.feature_extractor(waveform))
