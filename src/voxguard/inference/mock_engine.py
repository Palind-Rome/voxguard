"""Deterministic signal-derived demo fixtures; no trained detector is used."""

import base64
import hashlib
import io
import math
import wave
from functools import lru_cache
from statistics import NormalDist
from typing import get_args

import av
import numpy as np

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

RATE = 16000
LATENCIES = dict(zip(MODEL_NAMES, [8.4, 10.2, 19.1, 96.0]))
EER = dict(zip(MODEL_NAMES, [11.2, 7.4, 5.8, 3.2]))


def _wav_url(audio):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def _mp3_roundtrip(audio):
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp3") as output:
        stream = output.add_stream("libmp3lame", rate=RATE)
        stream.layout = "mono"
        stream.bit_rate = 64000
        frame = av.AudioFrame.from_ndarray(audio[None, :], format="fltp", layout="mono")
        frame.sample_rate = RATE
        for packet in stream.encode(frame):
            output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    buffer.seek(0)
    with av.open(buffer) as source:
        samples = np.concatenate([f.to_ndarray().ravel() for f in source.decode(audio=0)])
    return np.pad(samples[: len(audio)], (0, max(0, len(audio) - len(samples))))


def _distort(audio, distortion, snr_db):
    if distortion == "telephony_8k":
        # Apply an anti-aliasing filter before decimation, then interpolate back to 16 kHz.
        taps = np.arange(-32, 33)
        kernel = np.sinc(0.475 * taps) * np.hamming(len(taps))
        filtered = np.convolve(np.pad(audio, 32, mode="edge"), kernel / kernel.sum(), mode="valid")
        return np.interp(np.arange(len(audio)), np.arange(0, len(audio), 2), filtered[::2])
    if distortion == "mp3_64k":
        return _mp3_roundtrip(audio)
    if distortion.startswith("noise_"):
        level = snr_db if snr_db is not None else (20 if distortion == "noise_20db" else 10)
        rng = np.random.default_rng(
            int.from_bytes(hashlib.blake2b(audio, digest_size=8).digest(), "big")
        )
        amplitude = np.sqrt(np.mean(np.square(audio, dtype=np.float64))) * 10 ** (-level / 20)
        return np.clip(audio + amplitude * rng.standard_normal(len(audio)), -1, 1)
    return audio


def _risk(power):
    # Identify high-band energy in individual sampled frames to preserve short insertions.
    frame_energy = power.sum(axis=0)
    active = frame_energy > max(frame_energy.max() * 1e-5, 1e-12)
    if not active.any():
        return 0.0
    ratios = power[64:, active].sum(axis=0) / frame_energy[active]
    return float(np.quantile(ratios, 0.9))


def _timeline(audio, model):
    duration = len(audio) / RATE
    starts = list(range(0, max(1, len(audio) - 2 * RATE + 1), RATE // 2))
    tail = max(0, len(audio) - 2 * RATE)
    if starts[-1] != tail:
        starts.append(tail)
    segments, intervals = [], []
    for start in starts:
        end = min(start + 2 * RATE, len(audio))
        mid = (start + end) // 2
        central = audio[max(start, mid - RATE // 4) : min(end, mid + RATE // 4)]
        p = round(0.08 + 0.89 * math.sqrt(_risk(spectrum(central))), 4)
        segments.append(Segment(start_sec=start / RATE, end_sec=end / RATE, spoof_probability=p))
        if p >= 0.5:
            left = 0.0 if start == starts[0] else (mid - RATE // 4) / RATE
            right = duration if start == starts[-1] else (mid + RATE // 4) / RATE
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
        processed = _distort(audio, distortion, snr_db)
        duration = len(processed) / RATE
        power = spectrum(processed)
        evidence = math.sqrt(_risk(power))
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
                sample_rate=RATE,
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
                    power, duration, "lfcc_lcnn" if "lfcc_lcnn" in models else "mfcc_lcnn"
                )
                if include_gradcam and any(k.endswith("lcnn") for k in models)
                else None,
                timeline=_timeline(
                    processed, "lfcc_lcnn" if "lfcc_lcnn" in models else primary.model_id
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
