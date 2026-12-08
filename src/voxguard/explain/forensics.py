"""Summarize spectral energy and class-specific evidence on a physical frequency axis."""

import torch


def summarize_bands(
    power: torch.Tensor,
    frequencies_hz: torch.Tensor,
    attribution: torch.Tensor | None = None,
) -> dict:
    """Measure the 4 kHz split and find the strongest contiguous 500 Hz band.

    Each row represents power in a physical frequency bin before the DCT.
    Ratios always describe acoustic energy. If supplied, positive spoof-class
    attribution selects the peak band independently of the energy split.
    Silence has neutral ratios and no peak. (0, 0) denotes absent evidence.
    """
    power = torch.as_tensor(power).detach()
    hz = torch.as_tensor(frequencies_hz, device=power.device).detach()
    if power.ndim != 2 or not power.numel() or hz.ndim != 1 or hz.numel() != power.shape[0]:
        raise ValueError(
            "Supply a nonempty frequency-by-time power matrix and one Hz value per row."
        )
    if (
        not torch.isfinite(hz).all()
        or (hz < 0).any()
        or (hz > 8000).any()
        or (hz.diff() <= 0).any()
    ):
        raise ValueError("Frequency coordinates must increase strictly within 0–8000 Hz.")
    if not torch.isfinite(power).all() or (power < 0).any():
        raise ValueError("Spectral power must be finite and nonnegative.")
    energy = power.sum(dim=1, dtype=torch.float64)
    evidence = energy
    if attribution is not None:
        attribution = torch.as_tensor(attribution, device=power.device).detach()
        if (
            attribution.shape != power.shape
            or not torch.isfinite(attribution).all()
            or (attribution < 0).any()
        ):
            raise ValueError("Attribution must be finite, nonnegative and match the power matrix.")
        evidence = attribution.sum(dim=1, dtype=torch.float64)

    total = energy.sum().item()
    high = (energy[hz >= 4000].sum().item() / total) if total else 0.5
    peak = (0, 0)
    if not total:
        summary = "Silent input. The neutral energy split indicates no measurable signal."
    elif not evidence.any():
        summary = "No positive spoof-class attribution was observed."
    else:
        # Include the Nyquist bin in the last interval, 7500–8000 Hz.
        groups = (hz / 500).long().clamp(max=15)
        totals = energy.new_zeros(16).scatter_add_(0, groups, evidence)
        lower = int(totals.argmax()) * 500
        peak = (lower, lower + 500)
        quantity = (
            "positive spoof-class attribution" if attribution is not None else "spectral energy"
        )
        summary = f"The strongest {quantity} is in the {peak[0]:,}–{peak[1]:,} Hz band."
    if total:
        summary += f" The 4–8 kHz band contains {high:.1%} of the measured spectral energy."
    return {
        "peak_freq_band_hz": peak,
        "low_freq_energy_ratio": 1.0 - high,
        "high_freq_energy_ratio": high,
        "summary": summary,
    }
