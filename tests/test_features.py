"""CPU feature tests covering reference DCT, filter spacing, gradients, and bands."""

import numpy as np
import pytest
import torch
from scipy.fft import dct

from voxguard.features import LFCC, MFCC, MelSpectrogram, Spectrogram


@pytest.mark.parametrize("extractor", [LFCC, MFCC])
def test_cepstra_match_reference_dct_and_shapes(extractor):
    torch.manual_seed(3)
    waveform = torch.randn(2, 64000)
    model = extractor(include_deltas=False)
    bands = model.log_filterbank(waveform)
    expected = dct(bands.numpy(), type=2, axis=1, norm="ortho")[:, :20]
    np.testing.assert_allclose(model(waveform).numpy(), expected, rtol=1e-4, atol=2e-4)
    assert extractor()(waveform).shape == (2, 60, 401)


def test_linear_band_resolution_and_high_frequency_support():
    linear, mel = LFCC(), MFCC()
    spacing = linear.filter_centers_hz.diff()
    torch.testing.assert_close(spacing, spacing.mean().expand_as(spacing), atol=1e-3, rtol=0)
    assert not torch.allclose(mel.filter_centers_hz.diff(), spacing)
    assert (linear.filter_centers_hz >= 4000).sum() > (mel.filter_centers_hz >= 4000).sum()
    time = torch.arange(16000) / 16000
    wave = torch.sin(2 * torch.pi * 6500 * time)
    bands = linear.log_filterbank(wave).exp().mean(dim=-1)[0]
    assert linear.filter_centers_hz[bands.argmax()].item() == pytest.approx(6500, abs=150)


@pytest.mark.parametrize("extractor", [LFCC, MFCC, Spectrogram, MelSpectrogram])
def test_silence_short_inputs_and_gradients(extractor):
    model = extractor()
    assert torch.isfinite(model(torch.zeros(1, 1))).all()
    waveform = torch.randn(1, 2048, requires_grad=True)
    model(waveform).square().mean().backward()
    assert waveform.grad is not None and torch.isfinite(waveform.grad).all()
    assert waveform.grad.abs().sum() > 0


def test_linear_spectrogram_frequency_axis():
    model = Spectrogram(preemphasis=0)
    wave = torch.sin(2 * torch.pi * 1000 * torch.arange(16000) / 16000)
    power = model(wave).mean(-1)[0]
    assert model.frequencies_hz[power.argmax()].item() == 1000
    assert model.frequencies_hz[-1] == 8000


def test_feature_validation():
    with pytest.raises(ValueError):
        MFCC(n_coefficients=61)
    with pytest.raises(ValueError):
        LFCC(sample_rate=8000)
    for audio in [
        torch.zeros(0),
        torch.zeros(2, 2, 10),
        torch.ones(10, dtype=torch.int64),
        torch.tensor([float("nan")]),
    ]:
        with pytest.raises(ValueError):
            LFCC()(audio)
