"""Shared response models for inference engines and HTTP routes."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

ModelId = Literal["mfcc_lcnn", "lfcc_lcnn", "rawnet2", "xlsr_aasist"]
Distortion = Literal["none", "mp3_64k", "telephony_8k", "noise_20db", "noise_10db"]
Mode = Literal["mock", "live"]
Label = Literal["bonafide", "spoof"]
Probability = Annotated[float, Field(ge=0, le=1)]
MODEL_NAMES: dict[ModelId, str] = {
    "mfcc_lcnn": "MFCC + LCNN",
    "lfcc_lcnn": "LFCC + LCNN",
    "rawnet2": "RawNet2",
    "xlsr_aasist": "XLS-R 300M + AASIST",
}


class ModelInfo(BaseModel):
    model_id: ModelId
    display_name: str
    supports_gradcam: bool
    checkpoint_loaded: bool


class AudioMeta(BaseModel):
    filename: str
    sample_rate: int = Field(gt=0)
    duration_sec: float = Field(gt=0)
    distortion_applied: Distortion
    processed_audio_base64: str


class Probabilities(BaseModel):
    label: Label
    spoof_probability: Probability
    bonafide_probability: Probability


class Verdict(Probabilities):
    primary_model_id: ModelId
    threshold: Probability
    risk_level: Literal["low", "medium", "high"]


class ModelResult(Probabilities):
    model_id: ModelId
    display_name: str
    score_logit: float
    latency_ms: float = Field(ge=0)
    mode: Mode


class GradCam(BaseModel):
    model_id: ModelId
    lfcc_gradcam_base64: str
    mfcc_spectrogram_base64: str
    lfcc_spectrogram_base64: str
    peak_freq_band_hz: tuple[int, int]
    low_freq_energy_ratio: Probability
    high_freq_energy_ratio: Probability
    summary: str


class Segment(BaseModel):
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    spoof_probability: Probability


class FlaggedInterval(BaseModel):
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    peak_spoof_probability: Probability


class Timeline(BaseModel):
    model_id: ModelId | Literal["lfcc_rawnet2_consensus"]
    window_sec: float
    hop_sec: float
    flagged_intervals: list[FlaggedInterval]
    segments: list[Segment]


class Explainability(BaseModel):
    gradcam: GradCam | None
    timeline: Timeline | None


class AnalysisResponse(BaseModel):
    audio_meta: AudioMeta
    verdict: Verdict
    model_results: list[ModelResult]
    explainability: Explainability


class BenchmarkRow(BaseModel):
    model_id: ModelId
    display_name: str
    eer_pct: float = Field(ge=0, le=100)
    min_tdcf: float | None = Field(ge=0)
    auc_roc: Probability
    latency_ms: float = Field(ge=0)


class CorpusRow(BenchmarkRow):
    dataset: str


class RobustnessRow(BenchmarkRow):
    distortion: Distortion
    dataset: str | None = None


class Figures(BaseModel):
    det_curve: str | None = None
    roc_curve: str | None = None
    robustness_bars: str | None = None
    cross_corpus: str | None = None


class BenchmarkResponse(BaseModel):
    mode: Mode
    datasets: list[str]
    distortions: list[Distortion]
    in_domain_table: list[BenchmarkRow]
    cross_corpus_table: list[CorpusRow]
    robustness_table: list[RobustnessRow]
    figures: Figures
