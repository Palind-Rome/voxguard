"""Offline SSL shape, gradient, freezing and serialized configuration checks."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.evaluate import load_detector
from voxguard.models import build_model
from voxguard.models.xlsr_aasist import TypedGraphAttention


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1, 16)
        self.dropout = nn.Dropout(.5)
        self.config = SimpleNamespace(hidden_size=16)

    def forward(self, x):
        hidden = self.projection(x[:, ::320, None])
        return SimpleNamespace(last_hidden_state=self.dropout(hidden))


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("frozen", [False, True])
def test_mock_backbone_gradients(frozen):
    backbone = TinyBackbone()
    model = build_model("xlsr_aasist", backbone=backbone, graph_dimension=8,
                        latent_bins=4, temporal_bins=8, freeze_backbone=frozen)
    model.train()
    assert backbone.training is not frozen
    output = model(torch.randn(2, 64000))
    assert output.shape == (2, 2)
    output.square().mean().backward()
    assert torch.isfinite(output).all()
    assert model.branches[0].first.edge_weights.grad.abs().sum() > 0
    assert (backbone.projection.weight.grad is None) == frozen


def test_typed_graph_shapes_and_gradients():
    layer = TypedGraphAttention(8)
    groups = [torch.randn(2, size, 8, requires_grad=True) for size in (4, 5, 1)]
    outputs = layer(*groups)
    assert [x.shape for x in outputs] == [x.shape for x in groups]
    sum(x.square().sum() for x in outputs).backward()
    assert all(group.grad is not None for group in groups)


def test_real_tiny_hf_backbone_checkpoint_without_network(tmp_path):
    transformers = pytest.importorskip("transformers")
    config = transformers.Wav2Vec2Config(hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32, conv_dim=(8, 8, 8),
            conv_stride=(5, 4, 4), conv_kernel=(10, 3, 3), num_conv_pos_embedding_groups=2,
            num_conv_pos_embeddings=16, mask_time_prob=0., mask_feature_prob=0.,
            layerdrop=0.)
    model = build_model("xlsr_aasist", pretrained=False, backbone_config=config.to_dict(),
                        graph_dimension=8, latent_bins=4, temporal_bins=8,
                        gradient_checkpointing=False).eval()
    audio = torch.randn(1, 1600)
    before = model(audio)
    checkpoint = tmp_path / "test_only.pth"
    torch.save({"model_id": model.model_id, "model_kwargs": model.checkpoint_kwargs(),
                "model_state_dict": model.state_dict(), "epoch": 0}, checkpoint)
    restored, _ = load_detector(checkpoint)
    torch.testing.assert_close(restored(audio), before)
