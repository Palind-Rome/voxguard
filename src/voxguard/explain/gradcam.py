"""Spoof-class LCNN Grad-CAM with a separate, physically anchored frequency axis."""

from contextlib import ExitStack
from copy import deepcopy

import torch
from torch.nn import functional as F

from voxguard.data import SAMPLE_RATE, WINDOW_SAMPLES, fixed_window
from voxguard.features.spectrogram import triangular_filterbank
from voxguard.inference.schemas import GradCam
from voxguard.models.lcnn import LCNN

from .forensics import summarize_bands
from .plots import render_spectrum


def _class_evidence(model, waveform):
    # The small baseline is copied so temporary hooks and eval mode never alter
    # another request's detector, including concurrent training-mode callers.
    detector = deepcopy(model).eval().requires_grad_(False)
    param = next(detector.parameters())
    audio = waveform.to(param.device).detach().clone().requires_grad_()
    captured = {}

    def capture(name):
        def save(_module, _inputs, output):
            captured[name] = output

        return save

    frontend = detector.feature_extractor.spectrogram
    with ExitStack() as hooks:
        for name, layer in (("power", frontend), ("conv", detector.gradcam_target_layer)):
            hooks.callback(layer.register_forward_hook(capture(name)).remove)
        with torch.autocast(
            param.device.type,
            dtype=param.dtype if param.is_floating_point() else None,
            enabled=param.dtype in (torch.float16, torch.bfloat16),
        ):
            logits = detector(audio)
        conv, power = captured["conv"], captured["power"]
        conv_grad, power_grad = torch.autograd.grad(logits[0, 1], (conv, power))

    # Last-convolution rows are pooled cepstral indices. Collapse that axis;
    # only time can be carried forward as a physical coordinate from this map.
    activation = (conv_grad.float().mean((-2, -1), keepdim=True) * conv.detach().float()).sum(1)
    temporal = activation.relu().mean(1, keepdim=True)
    temporal = F.interpolate(temporal, size=power.shape[-1], mode="linear", align_corners=False)
    power = power.detach()
    # Locally positive logit contributions of actual FFT power bins retain Hz.
    # Bias-only predictions and absent positive CAMs yield zero joint evidence.
    attribution = (power * power_grad).clamp_min(0) * temporal
    return power[0].cpu(), attribution[0].cpu()


def _comparison_spectra(power, extractor):
    """Use the native filterbank plus a scale-matched comparison on the same FFT."""
    native = extractor.scale
    other = "linear" if native == "mel" else "mel"
    centers = extractor.filter_centers_hz.detach().cpu().float()
    positions = torch.log1p(centers.double() / 700) if native == "mel" else centers.double()
    step = (positions[-1] - positions[0]) / (len(centers) - 1)
    edges = torch.stack((positions[0] - step, positions[-1] + step))
    limits = 700 * torch.expm1(edges) if native == "mel" else edges
    lower, upper = limits.clamp(0, SAMPLE_RATE / 2).tolist()
    spectra = {native: (extractor.filterbank.detach().cpu().float() @ power, centers)}
    n_fft = extractor.spectrogram.n_fft
    try:
        other_bank, other_hz = triangular_filterbank(
            SAMPLE_RATE, n_fft, len(centers), other, lower, upper
        )
        comparison = other_bank @ power
    except ValueError as exc:
        if "FFT resolution" not in str(exc):
            raise
        # A bank feasible on one scale can have unresolved bins on the other.
        # Keep these bands empty, exactly as a triangular filter sampled at the
        # original FFT frequencies dictates; never synthesize extra resolution.
        if other == "mel":
            ends = torch.log1p(torch.tensor([lower, upper]) / 700)
            grid = 700 * torch.expm1(torch.linspace(*ends, len(centers) + 2))
        else:
            grid = torch.linspace(lower, upper, len(centers) + 2)
        hz = extractor.spectrogram.frequencies_hz.detach().cpu().float()
        rise = (hz - grid[:-2, None]) / (grid[1:-1, None] - grid[:-2, None])
        fall = (grid[2:, None] - hz) / (grid[2:, None] - grid[1:-1, None])
        comparison, other_hz = torch.minimum(rise, fall).clamp_min(0) @ power, grid[1:-1]
    spectra[other] = (comparison, other_hz)
    return spectra, (lower, upper)


def explain_lcnn(model: LCNN, waveform: torch.Tensor) -> GradCam:
    """Explain one 16 kHz clip using the same 4 s center crop or repeat pad as inference.

    The heatmap combines last-convolution temporal Grad-CAM with the positive
    gradient-times-input of the spoof logit on the pre-DCT FFT power grid. The
    two comparison spectra share the model's STFT and contain genuine filterbank
    energies. The heatmap is relative to this clip; it is not a probability.
    """
    if not isinstance(model, LCNN):
        raise ValueError("Grad-CAM requires an MFCC or LFCC LCNN detector.")
    if not isinstance(waveform, torch.Tensor):
        raise ValueError("Supply a floating-point mono waveform.")
    if waveform.ndim in (2, 3) and all(n == 1 for n in waveform.shape[:-1]):
        waveform = waveform.reshape(-1)
    length = waveform.numel()
    with torch.inference_mode(False), torch.enable_grad():
        audio = fixed_window(waveform.detach())
        power, evidence = _class_evidence(model, audio)

    front = model.feature_extractor.spectrogram
    frequencies = torch.fft.rfftfreq(front.n_fft, 1 / SAMPLE_RATE)
    summary = summarize_bands(power, frequencies, evidence)
    spectra, limits = _comparison_spectra(power, model.feature_extractor)
    reference = max(v.max().item() for v, _ in spectra.values())
    start = max(0, (length - WINDOW_SAMPLES) // 2) / SAMPLE_RATE
    if length < WINDOW_SAMPLES:
        annotation = f"4 s model window | repeat-padded from {length / SAMPLE_RATE:.3g} s"
    elif length > WINDOW_SAMPLES:
        annotation = "4 s center crop | original recording time"
    else:
        annotation = "4 s model window | original recording time"
    axes = dict(start=start, hop=front.hop_length / SAMPLE_RATE, annotation=annotation)

    def comparison(scale, title):
        values, hz = spectra[scale]
        return render_spectrum(
            values,
            hz,
            title=title,
            reference=reference,
            mel_axis=scale == "mel",
            limits=limits,
            **axes,
        )

    label = model.model_id.split("_")[0].upper()
    return GradCam(
        model_id=model.model_id,
        lfcc_gradcam_base64=render_spectrum(
            power,
            frequencies,
            title=f"{label} + LCNN | Spoof-class Grad-CAM",
            reference=power.max().item(),
            evidence=evidence,
            **axes,
        ),
        mfcc_spectrogram_base64=comparison("mel", "Mel filterbank | Pre-DCT power"),
        lfcc_spectrogram_base64=comparison("linear", "Linear filterbank | Pre-DCT power"),
        **summary,
    )
