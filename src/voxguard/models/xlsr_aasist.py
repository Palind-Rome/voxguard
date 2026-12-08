"""XLS-R with a compact heterogeneous spectro-temporal graph backend.

References: Jung et al., AASIST, ICASSP 2022, arXiv:2110.01200;
Tak et al., SSL anti-spoofing, Odyssey 2022, doi:10.21437/Odyssey.2022-16;
Babu et al., XLS-R, Interspeech 2022, doi:10.21437/Interspeech.2022-143.
This independently implemented adaptation uses latent-channel/time graphs,
typed pairwise attention, master nodes, graph pooling and competitive readout.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from voxguard.features.spectrogram import batch_waveform

from .base import BaseDetector


class TypedGraphAttention(nn.Module):
    """Type-specific projections and pair-product attention for S/T/master nodes."""

    def __init__(self, dimension, dropout=.1):
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(dimension, dimension) for _ in range(3))
        self.edge_weights = nn.Parameter(torch.empty(3, 3, dimension))
        nn.init.xavier_uniform_(self.edge_weights)
        self.message = nn.Linear(dimension, dimension)
        self.residual = nn.Linear(dimension, dimension)
        self.norm = nn.LayerNorm(dimension)
        self.dropout = nn.Dropout(dropout)

    def forward(self, spectral, temporal, master):
        groups = (spectral, temporal, master)
        projected = [layer(group) for layer, group in zip(self.projections, groups)]
        nodes = torch.cat(projected, dim=1)
        types = torch.cat([torch.full((group.shape[1],), i, device=nodes.device, dtype=torch.long)
                           for i, group in enumerate(groups)])
        pair = nodes[:, :, None] * nodes[:, None, :]
        weights = self.edge_weights[types[:, None], types[None, :]]
        logits = F.leaky_relu((pair * weights).sum(-1), .2) / math.sqrt(nodes.shape[-1])
        attention = logits.float().softmax(dim=-1).to(nodes.dtype)
        update = self.message(attention @ nodes)
        output = self.norm(self.residual(torch.cat(groups, dim=1)) + self.dropout(F.selu(update)))
        return torch.split(output, [g.shape[1] for g in groups], dim=1)


class GraphPool(nn.Module):
    """Learn a gated node score and retain the strongest half of each graph."""

    def __init__(self, dimension, ratio=.5):
        super().__init__()
        self.score = nn.Linear(dimension, 1)
        self.ratio = ratio

    def forward(self, nodes):
        score = self.score(nodes).sigmoid()
        count = max(1, math.ceil(nodes.shape[1] * self.ratio))
        indices = score.squeeze(-1).topk(count, dim=1).indices
        return torch.gather(nodes * score, 1, indices[..., None].expand(-1, -1, nodes.shape[-1]))


class GraphBranch(nn.Module):
    def __init__(self, dimension, dropout):
        super().__init__()
        self.master = nn.Parameter(torch.randn(1, 1, dimension) * .02)
        self.first = TypedGraphAttention(dimension, dropout)
        self.spectral_pool, self.temporal_pool = GraphPool(dimension), GraphPool(dimension)
        self.second = TypedGraphAttention(dimension, dropout)

    def forward(self, spectral, temporal):
        master = self.master.expand(spectral.shape[0], -1, -1)
        spectral, temporal, master = self.first(spectral, temporal, master)
        spectral, temporal, master = self.second(
            self.spectral_pool(spectral), self.temporal_pool(temporal), master)
        return torch.cat((spectral.abs().amax(1), spectral.mean(1), temporal.abs().amax(1),
                          temporal.mean(1), master[:, 0]), dim=-1)


class XLSRAASIST(BaseDetector):
    """A pretrained XLS-R frontend plus an independently trained AASIST-style head.

    `backbone` injection is for offline tests; production uses Hugging Face.
    `pretrained=False` requires the serialized backbone config and never downloads.
    """

    model_id = "xlsr_aasist"

    def __init__(self, backbone_name="facebook/wav2vec2-xls-r-300m", revision="main",
                 pretrained=True, backbone_config=None, backbone=None, hidden_size=None,
                 graph_dimension=64, latent_bins=16, temporal_bins=50, dropout=.2,
                 freeze_backbone=False, freeze_feature_encoder=True, gradient_checkpointing=True):
        super().__init__()
        if min(graph_dimension, latent_bins, temporal_bins) < 1:
            raise ValueError("Graph dimensions and node counts must be positive.")
        if backbone is None:
            try:
                from transformers import Wav2Vec2Config, Wav2Vec2Model
            except ImportError as exc:
                raise ImportError("Install VoxGuard with the [ssl] extra for XLS-R.") from exc
            if pretrained:
                backbone = Wav2Vec2Model.from_pretrained(backbone_name, revision=revision,
                                                       attn_implementation="eager")
            else:
                if backbone_config is None:
                    raise ValueError("Offline checkpoint restoration requires backbone_config.")
                config = Wav2Vec2Config.from_dict(backbone_config)
                config._attn_implementation = "eager"
                backbone = Wav2Vec2Model(config)
        self.backbone = backbone
        width = hidden_size or getattr(getattr(backbone, "config", None), "hidden_size", None)
        if width is None:
            raise ValueError("Supply the SSL backbone hidden size.")
        self.frozen_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        elif freeze_feature_encoder and hasattr(backbone, "freeze_feature_encoder"):
            backbone.freeze_feature_encoder()
        if gradient_checkpointing and not freeze_backbone and hasattr(backbone, "gradient_checkpointing_enable"):
            backbone.gradient_checkpointing_enable()
        self.projection = nn.Linear(width, 128)
        self.encoder = nn.Sequential(nn.Conv2d(1, graph_dimension, 3, padding=1),
                                     nn.GroupNorm(1, graph_dimension), nn.SELU(),
                                     nn.Conv2d(graph_dimension, graph_dimension, 3, padding=1),
                                     nn.GroupNorm(1, graph_dimension), nn.SELU())
        self.pool = nn.AdaptiveAvgPool2d((latent_bins, temporal_bins))
        self.spectral_position = nn.Parameter(torch.randn(1, latent_bins, graph_dimension)*.02)
        self.temporal_position = nn.Parameter(torch.randn(1, temporal_bins, graph_dimension)*.02)
        self.branches = nn.ModuleList(GraphBranch(graph_dimension, dropout) for _ in range(2))
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(graph_dimension*5, 2))
        resolved_revision = getattr(getattr(backbone, "config", None), "_commit_hash", None) or revision
        self._kwargs = dict(backbone_name=backbone_name, revision=resolved_revision, hidden_size=width,
                            graph_dimension=graph_dimension, latent_bins=latent_bins,
                            temporal_bins=temporal_bins, dropout=dropout,
                            freeze_backbone=freeze_backbone,
                            freeze_feature_encoder=freeze_feature_encoder,
                            gradient_checkpointing=gradient_checkpointing)

    def checkpoint_kwargs(self):
        if not hasattr(self.backbone, "config"):
            raise ValueError("Checkpoint publication requires a serializable backbone configuration.")
        return {**copy.deepcopy(self._kwargs), "pretrained": False,
                "backbone_config": self.backbone.config.to_dict()}

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_backbone:
            self.backbone.eval()
        return self

    def forward(self, waveform):
        waveform = batch_waveform(waveform).float()
        if waveform.shape[-1] < 400:
            raise ValueError("XLS-R requires at least 400 samples of 16 kHz audio.")
        # Match the zero-mean/unit-variance normalization of the XLS-R feature extractor.
        waveform = (waveform - waveform.mean(-1, keepdim=True)) / torch.sqrt(
            waveform.var(-1, keepdim=True, unbiased=False) + 1e-7)
        if self.frozen_backbone:
            with torch.no_grad():
                hidden = self.backbone(waveform).last_hidden_state
        else:
            hidden = self.backbone(waveform).last_hidden_state
        features = self.projection(hidden).transpose(1, 2)[:, None]
        encoded = self.pool(self.encoder(features))
        spectral = encoded.abs().amax(-1).transpose(1, 2) + self.spectral_position
        temporal = encoded.abs().amax(-2).transpose(1, 2) + self.temporal_position
        pooled = torch.maximum(self.branches[0](spectral, temporal),
                               self.branches[1](spectral, temporal))
        return self.classifier(pooled)
