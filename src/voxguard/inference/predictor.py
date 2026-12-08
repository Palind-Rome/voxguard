"""Select the inference runtime and expose the same contract in both modes."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, get_args

import numpy as np

from .mock_engine import MockEngine
from .schemas import (
    MODEL_NAMES,
    AnalysisResponse,
    BenchmarkResponse,
    Distortion,
    ModelId,
    ModelInfo,
)


class InferenceEngine(Protocol):
    device: str

    def models(self) -> list[ModelInfo]: ...

    def analyze(
        self,
        audio: np.ndarray,
        filename: str,
        models: list[ModelId],
        distortion: Distortion,
        snr_db: float | None,
        include_gradcam: bool,
        include_timeline: bool,
    ) -> AnalysisResponse: ...


def _load_live_engine() -> InferenceEngine:
    try:
        from .live_engine import LiveEngine
    except ModuleNotFoundError as exc:
        if exc.name == f"{__package__}.live_engine":
            raise RuntimeError(
                "Live inference requires the trained model backend and its checkpoints. "
                "Install them or select VOXGUARD_MODE=mock for the simulated demo."
            ) from exc
        raise RuntimeError(f"Missing live inference dependency: {exc.name}.") from exc
    return LiveEngine()


class Predictor:
    def __init__(
        self,
        mode: str | None = None,
        *,
        live_factory: Callable[[], InferenceEngine] | None = None,
        benchmark_dir: Path | None = None,
    ):
        self.mode = os.getenv("VOXGUARD_MODE", "mock") if mode is None else mode
        if self.mode not in {"mock", "live"}:
            raise ValueError("VOXGUARD_MODE must be 'mock' or 'live'.")
        self.engine = MockEngine() if self.mode == "mock" else (live_factory or _load_live_engine)()
        self.device = self.engine.device
        self.benchmark_dir = (
            benchmark_dir or Path(__file__).resolve().parents[3] / "experiments/outputs"
        )

    def models(self) -> list[ModelInfo]:
        return self.engine.models()

    def analyze(
        self,
        audio: np.ndarray,
        filename: str,
        models: list[ModelId] | None = None,
        distortion: Distortion = "none",
        snr_db: float | None = None,
        include_gradcam: bool = True,
        include_timeline: bool = True,
    ) -> AnalysisResponse:
        models = list(MODEL_NAMES) if models is None else models
        if (
            not models
            or any(k not in MODEL_NAMES for k in models)
            or len(set(models)) != len(models)
        ):
            raise ValueError("Select one or more distinct supported detector IDs.")
        if distortion not in get_args(Distortion):
            raise ValueError("Unsupported audio distortion.")
        if snr_db is not None and not 5 <= snr_db <= 30:
            raise ValueError("Noise SNR must be between 5 and 30 dB.")
        if snr_db is not None and distortion not in {"noise_10db", "noise_20db"}:
            raise ValueError("Custom SNR requires a noise distortion.")
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
            raise ValueError("Expected a nonempty mono waveform with finite samples.")
        return self.engine.analyze(
            audio, filename, models, distortion, snr_db, include_gradcam, include_timeline
        )

    def benchmarks(self) -> BenchmarkResponse:
        if self.mode == "mock":
            return self.engine.benchmarks()
        summary = self.benchmark_dir / "benchmark_summary.json"
        if not summary.is_file():
            raise FileNotFoundError("Live benchmark results have not been published.")
        result = BenchmarkResponse.model_validate_json(summary.read_bytes())
        if result.mode != "live":
            raise ValueError("The published summary must contain live benchmark measurements.")
        return result

    def figure(self, name: str) -> bytes:
        if self.mode == "mock":
            return self.engine.figure(name)
        if name not in {"det_curve.png", "roc_curve.png", "robustness_degradation.png", "cross_corpus_eer.png"}:
            raise FileNotFoundError("Unknown benchmark figure.")
        return (self.benchmark_dir / "figures" / name).read_bytes()
