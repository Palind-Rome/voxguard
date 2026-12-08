"""Routes shared by the local demo and API clients."""

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel

from voxguard.inference.predictor import Predictor
from voxguard.inference.schemas import (
    MODEL_NAMES,
    AnalysisResponse,
    BenchmarkResponse,
    Distortion,
    Mode,
    ModelInfo,
)

from .audio import MAX_AUDIO_BYTES, Sample, decode_audio, list_samples, read_sample


class HealthResponse(BaseModel):
    status: str
    mode: Mode
    device: str


class ModelsResponse(BaseModel):
    mode: Mode
    models: list[ModelInfo]


class SamplesResponse(BaseModel):
    mode: Mode
    samples: list[Sample]


def create_router(predictor: Predictor) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/health", response_model=HealthResponse)
    def health():
        return {"status": "ok", "mode": predictor.mode, "device": predictor.device}

    @router.get("/models", response_model=ModelsResponse)
    def models():
        return {"mode": predictor.mode, "models": predictor.models()}

    @router.get("/samples", response_model=SamplesResponse)
    def samples():
        return {"mode": predictor.mode, "samples": list_samples(predictor.mode)}

    @router.get("/samples/{sample_id}/audio")
    def sample_audio(sample_id: str):
        _, data, media_type = read_sample(predictor.mode, sample_id)
        return Response(content=data, media_type=media_type)

    @router.get("/benchmarks", response_model=BenchmarkResponse)
    def benchmarks():
        try:
            return predictor.benchmarks()
        except FileNotFoundError as error:
            raise HTTPException(503, "Live benchmark results have not been published.") from error

    @router.get("/benchmarks/figures/{filename}")
    def benchmark_figure(filename: str):
        if filename not in {"det_curve.png", "roc_curve.png", "robustness_degradation.png"}:
            raise HTTPException(404, "Benchmark figure not found.")
        try:
            data = predictor.figure(filename)
        except (KeyError, FileNotFoundError) as error:
            raise HTTPException(404, "Benchmark figure not found.") from error
        return Response(content=data, media_type="image/png")

    @router.post("/analyze", response_model=AnalysisResponse)
    def analyze(
        file: Annotated[UploadFile | None, File()] = None,
        sample_id: Annotated[str | None, Form()] = None,
        models: Annotated[str, Form()] = ",".join(MODEL_NAMES),
        distortion: Annotated[Distortion, Form()] = "none",
        snr_db: Annotated[float | None, Form(ge=5, le=30)] = None,
        include_gradcam: Annotated[bool, Form()] = True,
        include_timeline: Annotated[bool, Form()] = True,
    ):
        selected = [model.strip() for model in models.split(",")]
        if any(model not in MODEL_NAMES for model in selected):
            raise HTTPException(422, "Select one or more supported model IDs.")
        if len(selected) != len(set(selected)):
            raise HTTPException(422, "Select each model ID only once.")
        if snr_db is not None and not distortion.startswith("noise_"):
            raise HTTPException(422, "Custom SNR requires a noise distortion.")
        if file is not None:
            filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
            data = file.file.read(MAX_AUDIO_BYTES + 1)
        elif sample_id:
            filename, data, _ = read_sample(predictor.mode, sample_id)
        else:
            raise HTTPException(422, "Supply an audio file or a sample_id.")
        return predictor.analyze(
            audio=decode_audio(data, filename),
            filename=filename,
            models=selected,
            distortion=distortion,
            snr_db=snr_db,
            include_gradcam=include_gradcam,
            include_timeline=include_timeline,
        )

    return router
