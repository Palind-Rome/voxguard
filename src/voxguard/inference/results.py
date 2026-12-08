"""Build the playable waveform and primary verdict shared by both API modes."""

import base64
import io
import wave

import numpy as np

from voxguard.data import SAMPLE_RATE

from .schemas import MODEL_NAMES, AudioMeta, Distortion, ModelResult, Verdict


def audio_meta(processed: np.ndarray, filename: str, distortion: Distortion) -> AudioMeta:
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(processed, -1, 1) * 32767).astype("<i2").tobytes())
    url = "data:audio/wav;base64," + base64.b64encode(output.getvalue()).decode("ascii")
    return AudioMeta(
        filename=filename,
        sample_rate=SAMPLE_RATE,
        duration_sec=len(processed) / SAMPLE_RATE,
        distortion_applied=distortion,
        processed_audio_base64=url,
    )


def primary_verdict(results: list[ModelResult]) -> Verdict:
    by_id = {row.model_id: row for row in results}
    primary = next(by_id[key] for key in reversed(MODEL_NAMES) if key in by_id)
    probability = primary.spoof_probability
    return Verdict(
        primary_model_id=primary.model_id,
        label=primary.label,
        threshold=0.5,
        bonafide_probability=primary.bonafide_probability,
        spoof_probability=probability,
        risk_level="high" if probability >= 0.75 else "medium" if probability >= 0.4 else "low",
    )
