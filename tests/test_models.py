"""Pure CPU detector contracts and meaningful gradient/hook regression tests."""

import pytest
import torch

from voxguard.models import MODEL_IDS, MaxFeatureMap, build_model


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("model_id", MODEL_IDS[:3])
def test_full_window_logits_probabilities_and_input_gradient(model_id):
    torch.manual_seed(42)
    model = build_model(model_id).eval()
    audio = torch.randn(2, 64000, requires_grad=True)
    result = model.predict(audio)
    assert result.logits.shape == (2, 2)
    torch.testing.assert_close(
        result.spoof_probability + result.bonafide_probability, torch.ones(2)
    )
    torch.testing.assert_close(result.score_logit, result.logits[:, 0] - result.logits[:, 1])
    assert ((result.spoof_probability >= 0) & (result.spoof_probability <= 1)).all()
    result.logits[:, 1].sum().backward()
    assert audio.grad is not None and torch.isfinite(audio.grad).all()
    assert audio.grad.abs().sum() > 0


@pytest.mark.parametrize("model_id", ["mfcc_lcnn", "lfcc_lcnn"])
def test_lcnn_target_layer_exposes_activation_and_gradient(model_id):
    model = build_model(model_id).eval()
    activations, gradients = [], []

    def save(module, inputs, output):
        activations.append(output)
        output.register_hook(gradients.append)

    handle = model.gradcam_target_layer.register_forward_hook(save)
    model(torch.randn(1, 64000))[:, 1].sum().backward()
    handle.remove()
    assert activations[0].ndim == 4
    assert gradients[0].shape == activations[0].shape
    assert gradients[0].abs().sum() > 0


def test_mfm_channel_competition():
    x = torch.tensor([[[[1.0]], [[4.0]], [[3.0]], [[2.0]]]])
    torch.testing.assert_close(MaxFeatureMap()(x).flatten(), torch.tensor([3.0, 4.0]))
    with pytest.raises(ValueError):
        MaxFeatureMap()(torch.ones(1, 3, 2, 2))


def test_registry_explicit_errors():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("invalid")
    with pytest.raises(NotImplementedError, match="issue #9"):
        build_model("xlsr_aasist")
    with pytest.raises(NotImplementedError, match="timeline"):
        build_model("rawnet2").gradcam_target_layer


@pytest.mark.parametrize("model_id", MODEL_IDS[:3])
def test_checkpoint_roundtrip(tmp_path, model_id):
    model = build_model(model_id).eval()
    audio = torch.randn(1, 64000)
    before = model(audio)
    path = tmp_path / "checkpoint.pt"
    torch.save(model.state_dict(), path)
    restored = build_model(model_id).eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(restored(audio), before)
