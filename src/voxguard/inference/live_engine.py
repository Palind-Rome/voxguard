"""Request-time inference with the published detectors and their native explanations."""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from experiments.evaluate import file_sha256, load_detector, synchronize
from voxguard.data import WINDOW_SAMPLES, apply_distortion, fixed_window
from voxguard.explain import explain_lcnn, spoof_timeline
from voxguard.models.base import BaseDetector

from .results import audio_meta, primary_verdict
from .schemas import (
    MODEL_NAMES,
    AnalysisResponse,
    Distortion,
    Explainability,
    ModelId,
    ModelInfo,
    ModelResult,
)

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS_MANIFEST = ROOT / "training" / "weights_manifest.json"


def _verified(path: Path, digest: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing live detector artifact: {path}. Download the published weights."
        )
    if file_sha256(path) != digest:
        raise ValueError(f"Live detector SHA-256 mismatch: {path}")
    return path


def _onnx_runtime():
    try:
        import onnxruntime
    except ImportError as exc:
        raise RuntimeError("Install ONNX Runtime for the selected live inference runtime.") from exc
    return onnxruntime


def _resolve_device(device: str, runtime: str) -> str:
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("VOXGUARD_DEVICE must be auto, cpu or cuda.")
    if device == "cpu":
        return device
    if not torch.cuda.is_available():
        if device == "cuda":
            raise RuntimeError("CUDA was selected but PyTorch has no available CUDA device.")
        return "cpu"
    if (
        runtime == "onnx"
        and "CUDAExecutionProvider" not in _onnx_runtime().get_available_providers()
    ):
        if device == "cuda":
            raise RuntimeError("ONNX Runtime does not have the requested CUDAExecutionProvider.")
        return "cpu"
    return "cuda"


class _OnnxDetector(BaseDetector):
    """Adapt the published batch-one graph to both single clips and window batches."""

    def __init__(self, model_id: ModelId, path: Path, device: str):
        super().__init__()
        ort = _onnx_runtime()
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"ONNX Runtime does not have the requested {provider}.")
        self.model_id = model_id
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(torch.get_num_threads(), 4)
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"ONNX Runtime could not initialize {provider}.")

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        clips = waveform.detach().cpu().float().numpy()
        logits = [self.session.run(["logits"], {"waveform": clip[None]})[0] for clip in clips]
        return torch.from_numpy(np.concatenate(logits))


class LiveEngine:
    """Load, verify and warm up four detectors once per service process."""

    def __init__(self, *, weights_dir=None, device=None, runtime=None):
        weights_dir = Path(weights_dir or os.getenv("VOXGUARD_WEIGHTS_DIR", ROOT / "checkpoints"))
        runtime = runtime or os.getenv("VOXGUARD_RUNTIME", "torch")
        if runtime not in {"torch", "onnx"}:
            raise ValueError("VOXGUARD_RUNTIME must be torch or onnx.")
        self.device = device = _resolve_device(
            device or os.getenv("VOXGUARD_DEVICE", "auto"), runtime
        )
        self.detectors: dict[ModelId, BaseDetector] = {}
        self.attribution_models: dict[ModelId, BaseDetector] = {}
        entries = json.loads(WEIGHTS_MANIFEST.read_text(encoding="utf-8"))["models"]
        for key in MODEL_NAMES:
            entry = entries[key]
            folder = weights_dir / key
            use_onnx = runtime == "onnx" and key != "xlsr_aasist"
            if not use_onnx or key.endswith("_lcnn"):
                path = _verified(folder / "best.pth", entry["sha256"])
                native = load_detector(path, device, mmap=True)[0]
                if native.model_id != key:
                    raise ValueError(f"Expected {key} in {path}, found {native.model_id}.")
                if device == "cuda" and key == "xlsr_aasist":
                    native.half()
                self.detectors[key] = native
                if native.supports_gradcam:
                    self.attribution_models[key] = native
            if use_onnx:
                path = _verified(folder / "model.onnx", entry["onnx_sha256"])
                self.detectors[key] = _OnnxDetector(key, path, device).eval()

        # Exercise the actual device and artifact before declaring the API ready.
        probe = torch.zeros(1, WINDOW_SAMPLES)
        for key in self.detectors:
            self._score(key, probe)

    def models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                model_id=key,
                display_name=name,
                supports_gradcam=key in self.attribution_models,
                checkpoint_loaded=True,
            )
            for key, name in MODEL_NAMES.items()
        ]

    @torch.inference_mode()
    def _score(self, key: ModelId, clip: torch.Tensor) -> ModelResult:
        detector = self.detectors[key]
        device = "cpu" if isinstance(detector, _OnnxDetector) else self.device
        clip = clip.to(device)
        synchronize(self.device)
        start = time.perf_counter()
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = detector(clip).float()
        synchronize(self.device)
        elapsed = (time.perf_counter() - start) * 1000
        if logits.shape != (1, 2) or not torch.isfinite(logits).all():
            raise ValueError(f"{key} must produce two finite class logits per clip.")
        bona, spoof = logits.softmax(-1)[0].tolist()
        return ModelResult(
            model_id=key,
            display_name=MODEL_NAMES[key],
            mode="live",
            label="spoof" if spoof >= 0.5 else "bonafide",
            bonafide_probability=bona,
            spoof_probability=spoof,
            score_logit=(logits[0, 0] - logits[0, 1]).item(),
            latency_ms=elapsed,
        )

    def analyze(
        self,
        audio: np.ndarray,
        filename: str,
        models: list[ModelId],
        distortion: Distortion,
        snr_db: float | None,
        include_gradcam: bool,
        include_timeline: bool,
    ) -> AnalysisResponse:
        waveform = apply_distortion(torch.from_numpy(audio), distortion, snr_db=snr_db)
        clip = fixed_window(waveform)[None]
        results = [self._score(key, clip) for key in models]
        verdict = primary_verdict(results)
        gradcam_model = next((key for key in ("lfcc_lcnn", "mfcc_lcnn") if key in models), None)
        gradcam = (
            explain_lcnn(self.attribution_models[gradcam_model], waveform)
            if include_gradcam and gradcam_model
            else None
        )
        timeline = None
        if include_timeline:
            timeline_key = "lfcc_lcnn" if "lfcc_lcnn" in models else verdict.primary_model_id
            corroborator = (
                self.detectors["rawnet2"]
                if timeline_key == "lfcc_lcnn" and "rawnet2" in models
                else None
            )
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
                timeline = spoof_timeline(
                    self.detectors[timeline_key], waveform, corroborate_with=corroborator
                )
        return AnalysisResponse(
            audio_meta=audio_meta(waveform.numpy(), filename, distortion),
            verdict=verdict,
            model_results=results,
            explainability=Explainability(gradcam=gradcam, timeline=timeline),
        )
