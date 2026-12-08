"""Deterministic signal-derived demo fixtures; no trained detector is used."""

import base64
import io
import math
import wave
from functools import lru_cache
from statistics import NormalDist
from typing import get_args

import numpy as np
import torch

from voxguard.data import SAMPLE_RATE, apply_distortion, fixed_window, sliding_windows

from .mock_plots import benchmark_png, gradcam, spectrum
from .schemas import (
    MODEL_NAMES,
    AnalysisResponse,
    AudioMeta,
    BenchmarkResponse,
    BenchmarkRow,
    CorpusRow,
    Distortion,
    Explainability,
    Figures,
    FlaggedInterval,
    ModelInfo,
    ModelResult,
    RobustnessRow,
    Segment,
    Timeline,
    Verdict,
)

LATENCIES = dict(zip(MODEL_NAMES, [8.4, 10.2, 19.1, 96.0]))
EER = dict(zip(MODEL_NAMES, [11.2, 7.4, 5.8, 3.2]))


def _wav_url(audio):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def _risk(power):
    # Identify high-band energy in individual sampled frames to preserve short insertions.
    frame_energy = power.sum(axis=0)
    active = frame_energy > max(frame_energy.max() * 1e-5, 1e-12)
    if not active.any():
        return 0.0
    ratios = power[64:, active].sum(axis=0) / frame_energy[active]
    return float(np.quantile(ratios, 0.9))


def _timeline(audio, model):
    duration = len(audio) / SAMPLE_RATE
    segments, intervals = [], []
    for window in sliding_windows(audio):
        mid = window.valid_samples // 2
        start = max(0, mid - SAMPLE_RATE // 4)
        stop = min(window.valid_samples, mid + SAMPLE_RATE // 4)
        central = window.waveform[start:stop].numpy()
        p = round(0.08 + 0.89 * math.sqrt(_risk(spectrum(central))), 4)
        segments.append(
            Segment(start_sec=window.start_sec, end_sec=window.end_sec, spoof_probability=p)
        )
        if p >= 0.5:
            left = 0.0 if window.start_sec == 0 else window.start_sec + start / SAMPLE_RATE
            right = (
                duration if window.end_sec == duration else window.start_sec + stop / SAMPLE_RATE
            )
            if intervals and left <= intervals[-1].end_sec:
                intervals[-1].end_sec = right
                intervals[-1].peak_spoof_probability = max(intervals[-1].peak_spoof_probability, p)
            else:
                intervals.append(
                    FlaggedInterval(start_sec=left, end_sec=right, peak_spoof_probability=p)
                )
    return Timeline(
        model_id=model, window_sec=2, hop_sec=0.5, flagged_intervals=intervals, segments=segments
    )


def _benchmark_row(key, eer):
    separation = -2 * NormalDist().inv_cdf(eer / 100)
    return BenchmarkRow(
        model_id=key,
        display_name=MODEL_NAMES[key],
        eer_pct=round(eer, 2),
        auc_roc=round(NormalDist().cdf(separation / math.sqrt(2)), 4),
        min_tdcf=round(min(1, eer / 45), 4),
        latency_ms=LATENCIES[key],
    )


class MockEngine:
    device = "cpu"

    def models(self):
        return [
            ModelInfo(
                model_id=k,
                display_name=v,
                supports_gradcam=k.endswith("lcnn"),
                checkpoint_loaded=False,
            )
            for k, v in MODEL_NAMES.items()
        ]

    def analyze(
        self, audio, filename, models, distortion, snr_db, include_gradcam, include_timeline
    ):
        waveform = apply_distortion(torch.from_numpy(audio), distortion, snr_db=snr_db)
        processed = waveform.numpy()
        duration = len(processed) / SAMPLE_RATE
        evidence = math.sqrt(_risk(spectrum(fixed_window(waveform).numpy())))
        scores = []
        for key in models:
            index = list(MODEL_NAMES).index(key)
            # Vary sensitivity to high-band artifacts across the four illustrative detectors.
            p = round(0.09 + 0.02 * index + (0.45 + 0.12 * index) * evidence, 4)
            scores.append(
                ModelResult(
                    model_id=key,
                    display_name=MODEL_NAMES[key],
                    label="spoof" if p >= 0.5 else "bonafide",
                    spoof_probability=p,
                    bonafide_probability=round(1 - p, 4),
                    score_logit=round(math.log((1 - p) / p), 4),
                    latency_ms=LATENCIES[key],
                    mode="mock",
                )
            )
        primary = next(s for key in reversed(MODEL_NAMES) for s in scores if s.model_id == key)
        p = primary.spoof_probability
        return AnalysisResponse(
            audio_meta=AudioMeta(
                filename=filename,
                sample_rate=SAMPLE_RATE,
                duration_sec=duration,
                distortion_applied=distortion,
                processed_audio_base64=_wav_url(processed),
            ),
            verdict=Verdict(
                primary_model_id=primary.model_id,
                label=primary.label,
                threshold=0.5,
                spoof_probability=p,
                bonafide_probability=primary.bonafide_probability,
                risk_level="high" if p >= 0.75 else "medium" if p >= 0.4 else "low",
            ),
            model_results=scores,
            explainability=Explainability(
                gradcam=gradcam(
                    spectrum(processed),
                    duration,
                    "lfcc_lcnn" if "lfcc_lcnn" in models else "mfcc_lcnn",
                )
                if include_gradcam and any(k.endswith("lcnn") for k in models)
                else None,
                timeline=_timeline(
                    waveform, "lfcc_lcnn" if "lfcc_lcnn" in models else primary.model_id
                )
                if include_timeline
                else None,
            ),
        )

    def benchmarks(self):
        datasets = ["asvspoof2019_eval", "in_the_wild", "modern_tts"]
        distortions = list(get_args(Distortion))
        return BenchmarkResponse(
            mode="mock",
            datasets=datasets,
            distortions=distortions,
            in_domain_table=[_benchmark_row(k, eer) for k, eer in EER.items()],
            cross_corpus_table=[
                CorpusRow(dataset=dataset, **_benchmark_row(k, eer * factor).model_dump())
                for dataset, factor in zip(datasets[1:], [1.6, 1.8])
                for k, eer in EER.items()
            ],
            robustness_table=[
                RobustnessRow(distortion=dist, **_benchmark_row(k, eer * factor).model_dump())
                for dist, factor in zip(distortions, [1, 1.2, 1.7, 1.1, 1.45])
                for k, eer in EER.items()
            ],
            figures=Figures(
                det_curve="/api/benchmarks/figures/det_curve.png",
                roc_curve="/api/benchmarks/figures/roc_curve.png",
                robustness_bars="/api/benchmarks/figures/robustness_degradation.png",
            ),
        )

    @lru_cache(maxsize=3)
    def figure(self, name: str) -> bytes:
        return benchmark_png(name, self.benchmarks())
