"""Localize high-risk portions of an utterance using a real detector's window scores."""

from itertools import chain, islice

import torch

from voxguard.data.audio import fixed_window, sliding_windows
from voxguard.inference.schemas import FlaggedInterval, Segment, Timeline
from voxguard.models.base import BaseDetector


def _flagged_intervals(segments: list[Segment], threshold: float) -> list[FlaggedInterval]:
    centers = [(seg.start_sec + seg.end_sec) / 2 for seg in segments]
    edges = [0.0]
    edges.extend((left + right) / 2 for left, right in zip(centers, centers[1:]))
    edges.append(segments[-1].end_sec)
    probabilities = [seg.spoof_probability for seg in segments]
    neighbors = [probabilities[0], *probabilities, probabilities[-1]]
    intervals = []
    for i, probability in enumerate(probabilities):
        smoothed = (neighbors[i] + 2 * probability + neighbors[i + 2]) / 4
        if smoothed < threshold:
            continue
        if intervals and intervals[-1].end_sec == edges[i]:
            intervals[-1].end_sec = edges[i + 1]
            intervals[-1].peak_spoof_probability = max(
                intervals[-1].peak_spoof_probability, probability
            )
        else:
            intervals.append(
                FlaggedInterval(
                    start_sec=edges[i], end_sec=edges[i + 1], peak_spoof_probability=probability
                )
            )
    return intervals


def _window_probabilities(model: BaseDetector, clips: torch.Tensor) -> torch.Tensor:
    reference = next(chain(model.parameters(), model.buffers()), None)
    if reference is not None:
        dtype = reference.dtype if reference.is_floating_point() else clips.dtype
        clips = clips.to(device=reference.device, dtype=dtype)
    probabilities = model.predict(clips).spoof_probability
    if probabilities.shape != (len(clips),):
        raise ValueError("The detector must return one spoof probability per window.")
    return probabilities.cpu()


@torch.inference_mode()
def spoof_timeline(
    model: BaseDetector,
    waveform: torch.Tensor,
    *,
    window_sec: float = 2.0,
    hop_sec: float = 0.5,
    threshold: float = 0.5,
    batch_size: int = 4,
    corroborate_with: BaseDetector | None = None,
) -> Timeline:
    """Score sliding windows of a finite mono 16 kHz waveform with an eval-mode detector.

    Each window's genuine samples go through the same four-second center crop or
    repeat padding as a training example. Segment times exclude padding. Window
    probabilities are recorded unchanged. When RawNet2 corroborates LFCC,
    the score is the lower of their two spoof probabilities on that window.
    A three-point (1, 2, 1)/4 smoother
    with replicated endpoints is used only when thresholding flagged intervals.

    Each score represents the time nearest its window center, up to the midpoint
    between adjacent centers. Contiguous flagged regions are merged and report
    the largest raw score in the region. Boundaries estimate the location of a
    change on the hop grid; overlapping windows limit localization precision.
    """
    detectors = (model,) if corroborate_with is None else (model, corroborate_with)
    if any(module.training for detector in detectors for module in detector.modules()):
        raise ValueError("Call model.eval() before computing a spoof timeline.")
    if corroborate_with is not None and (
        model.model_id != "lfcc_lcnn" or corroborate_with.model_id != "rawnet2"
    ):
        raise ValueError("The consensus timeline requires LFCC + LCNN corroborated by RawNet2.")
    if not 0 <= threshold <= 1:
        raise ValueError("The spoof threshold must be a probability between 0 and 1.")
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError("Timeline batch size must be an integer from 1 to 32.")

    windows = sliding_windows(waveform, window_sec=window_sec, hop_sec=hop_sec)
    segments = []
    while batch := list(islice(windows, batch_size)):
        clips = torch.stack([fixed_window(win.waveform[: win.valid_samples]) for win in batch])
        scores = _window_probabilities(model, clips)
        if corroborate_with is not None:
            scores = torch.minimum(scores, _window_probabilities(corroborate_with, clips))
        for window, probability in zip(batch, scores.tolist()):
            segments.append(
                Segment(
                    start_sec=window.start_sec,
                    end_sec=window.end_sec,
                    spoof_probability=probability,
                )
            )

    return Timeline(
        model_id=model.model_id if corroborate_with is None else "lfcc_rawnet2_consensus",
        window_sec=window_sec,
        hop_sec=hop_sec,
        segments=segments,
        flagged_intervals=_flagged_intervals(segments, threshold),
    )
