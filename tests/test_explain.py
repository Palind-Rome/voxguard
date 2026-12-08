"""CPU contract tests with synthetic signals, independent of trained checkpoints."""

import base64
import io
import math

import pytest
import torch
from PIL import Image

from voxguard.explain import explain_lcnn, spoof_timeline, summarize_bands
from voxguard.inference.schemas import GradCam, Timeline
from voxguard.models import build_model
from voxguard.models.base import BaseDetector

RATE = 16_000


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_acoustic_energy_is_independent_of_class_attribution():
    hz = torch.tensor([0, 1000, 3999, 4000, 6050, 8000])
    power = torch.zeros(6, 2)
    power[1, 0], power[3, 1], power[-1, 0] = 6, 3, 1
    evidence = torch.zeros_like(power)
    evidence[4, 0] = 1
    result = summarize_bands(power, hz, evidence)
    assert result["peak_freq_band_hz"] == (6000, 6500)
    assert result["low_freq_energy_ratio"] == pytest.approx(0.6)
    assert result["high_freq_energy_ratio"] == pytest.approx(0.4)
    assert summarize_bands(power, hz)["peak_freq_band_hz"] == (1000, 1500)
    power.zero_()
    power[-1, :] = 1
    assert summarize_bands(power, hz)["peak_freq_band_hz"] == (7500, 8000)
    assert summarize_bands(power, hz, torch.zeros_like(power))["peak_freq_band_hz"] == (0, 0)


def test_silent_signal_has_no_peak():
    result = summarize_bands(torch.zeros(2, 3), torch.tensor([0, 8000]))
    assert result["peak_freq_band_hz"] == (0, 0)
    assert result["low_freq_energy_ratio"] == result["high_freq_energy_ratio"] == 0.5
    assert "silen" in result["summary"].lower()


def png_size(uri):
    prefix, data = uri.split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
        image.load()
        assert image.format == "PNG"
        assert image.convert("L").getextrema()[0] < image.convert("L").getextrema()[1]
        return image.size


@pytest.mark.parametrize("model_id", ["lfcc_lcnn", "mfcc_lcnn"])
def test_gradcam_uses_spoof_class_gradient_without_changing_the_model(model_id):
    # These untrained weights exercise the gradient path, not detection accuracy.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = build_model(model_id, channels=(2, 3, 4)).train()
    model.encoder.eval()
    with torch.no_grad():
        classifier = model.classifier[-1]
        classifier.weight[0].zero_()
        classifier.weight[1].fill_(0.125)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    model.requires_grad_(False)
    states = [m.training for m in model.modules()]
    gradients = []

    def observe(_module, _inputs, activation):
        activation.register_hook(lambda gradient: gradients.append(gradient.detach().clone()))

    target = model.gradcam_target_layer
    handle = target.register_forward_hook(observe)
    try:
        original_hooks = tuple(target._forward_hooks)
        t = torch.arange(RATE, dtype=torch.float32) / RATE
        audio = 0.3 * torch.sin(2 * math.pi * 6200 * t)
        with torch.inference_mode():
            result = explain_lcnn(model, audio)
        assert tuple(target._forward_hooks) == original_hooks
    finally:
        handle.remove()

    assert any(g.ndim == 4 and torch.isfinite(g).all() and g.max() > 0 for g in gradients)
    assert [m.training for m in model.modules()] == states
    for parameter in model.parameters():
        assert not parameter.requires_grad
        torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))

    assert isinstance(result, GradCam) and result.model_id == model_id
    assert result.high_freq_energy_ratio > 0.98
    assert result.high_freq_energy_ratio + result.low_freq_energy_ratio == pytest.approx(1)
    sizes = [png_size(uri) for uri in (
        result.lfcc_gradcam_base64, result.lfcc_spectrogram_base64, result.mfcc_spectrogram_base64,
    )]
    assert len(set(sizes)) == 1
    assert min(sizes[0]) >= 128
    assert result.lfcc_gradcam_base64 != result.lfcc_spectrogram_base64


def test_bias_only_spoof_score_does_not_generate_false_frequency_evidence():
    model = build_model("lfcc_lcnn", channels=(2, 3, 4)).eval()
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([-10.0, 10.0]))
    t = torch.arange(RATE, dtype=torch.float32) / RATE
    result = explain_lcnn(model, torch.sin(2 * math.pi * 6000 * t))
    assert result.high_freq_energy_ratio > 0.98
    assert result.peak_freq_band_hz == (0, 0)


class AmplitudeDetector(BaseDetector):
    """Controlled decision boundary at mean absolute amplitude 0.4."""

    model_id = "rawnet2"

    def forward(self, waveform):
        assert not self.training and not torch.is_grad_enabled()
        assert waveform.shape[1] == 4 * RATE
        logit = 20 * (waveform.abs().mean(dim=1) - 0.4)
        return torch.stack([torch.zeros_like(logit), logit], dim=1)


def test_timeline_localizes_a_known_alteration_and_clips_the_last_window():
    model = AmplitudeDetector().eval()
    audio = torch.zeros(7 * RATE + RATE // 4)
    audio[2 * RATE:4 * RATE] = 0.8
    result = spoof_timeline(model, audio)
    assert isinstance(result, Timeline) and result.model_id == model.model_id
    assert result.window_sec == 2 and result.hop_sec == 0.5
    assert [s.start_sec for s in result.segments] == pytest.approx(
        [i / 2 for i in range(12)]
    )
    assert result.segments[-1].end_sec == 7.25
    for seg in result.segments:
        clip = audio[round(seg.start_sec * RATE):round(seg.end_sec * RATE)]
        expected = torch.sigmoid(20 * (clip.abs().mean() - 0.4)).item()
        assert seg.spoof_probability == pytest.approx(expected, abs=1e-6)
    assert len(result.flagged_intervals) == 1
    hit = result.flagged_intervals[0]
    assert abs(hit.start_sec - 2) <= result.hop_sec
    assert abs(hit.end_sec - 4) <= result.hop_sec
    assert hit.peak_spoof_probability == max(s.spoof_probability for s in result.segments)
    assert result == spoof_timeline(model, audio, batch_size=1)


def test_smoothing_rejects_an_isolated_spike_without_altering_raw_scores():
    audio = torch.zeros(3 * RATE)
    audio[RATE:2 * RATE] = 0.45
    result = spoof_timeline(AmplitudeDetector().eval(), audio, window_sec=1, hop_sec=1)
    assert result.segments[1].spoof_probability > 0.7
    assert result.flagged_intervals == []


def test_short_timeline_excludes_repeat_padding_and_requires_eval():
    audio = torch.tensor([0.8])
    model = AmplitudeDetector()
    with pytest.raises(ValueError, match="eval"):
        spoof_timeline(model, audio)
    assert model.training
    result = spoof_timeline(model.eval(), audio)
    assert len(result.segments) == len(result.flagged_intervals) == 1
    for part in (result.segments[0], result.flagged_intervals[0]):
        assert (part.start_sec, part.end_sec) == pytest.approx((0, 1 / RATE))
