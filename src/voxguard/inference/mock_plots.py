"""Small CPU-rendered illustrations for the explicitly marked mock demo."""

import base64
import io
from statistics import NormalDist

import numpy as np
from PIL import Image, ImageDraw

from .schemas import BenchmarkResponse, GradCam

COLORS = ["#2688e2", "#de791f", "#9d61b8", "#24866b"]


def png(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG", compress_level=1)
    return output.getvalue()


def spectrum(audio: np.ndarray) -> np.ndarray:
    """Sample at most 220 short-time spectra, irrespective of clip length."""
    size = 256
    padded = np.pad(audio, (0, max(0, size - len(audio))))
    starts = np.linspace(0, len(padded) - size, min(220, 1 + len(audio) // 80), dtype=int)
    frames = padded[starts[:, None] + np.arange(size)] * np.hanning(size)
    return (np.abs(np.fft.rfft(frames, axis=1)) ** 2).T


def _spectral_png(values, title, duration, mel_scale=False):
    db = 10 * np.log10(np.maximum(values, 1e-12))
    intensity = np.clip(1 + (db - db.max()) / 65, 0, 1) if values.max() > 0 else db * 0
    levels = np.linspace(0, 1, 5)
    palette = [(12, 21, 42), (38, 46, 102), (132, 53, 130), (225, 108, 77), (252, 225, 129)]
    pixels = np.stack([np.interp(intensity, levels, c) for c in zip(*palette)], axis=-1)
    field = Image.fromarray(np.flipud(pixels.astype("uint8"))).resize((370, 130))
    canvas = Image.new("RGB", (440, 202), "#f4f7fa")
    canvas.paste(field, (48, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), title, fill="#15253b")
    for khz in [0, 2, 4, 6, 8]:
        fraction = np.log1p(khz / 0.7) / np.log1p(8 / 0.7) if mel_scale else khz / 8
        y = round(153 - 125 * fraction)
        draw.text((10, y - 3), f"{khz} kHz", fill="#26394a")
    draw.text((48, 160), "0", fill="#26394a")
    draw.text((410, 160), f"{duration:.2f}", anchor="ra", fill="#26394a")
    draw.text((207, 180), "Time [s]", anchor="ma", fill="#26394a")
    return "data:image/png;base64," + base64.b64encode(png(canvas)).decode("ascii")


def gradcam(power: np.ndarray, duration: float, model_id: str) -> GradCam:
    # Both spectral views come from the input. The overlay is a mock activation map.
    bands = power.sum(axis=1)
    high = round(float(bands[64:].sum() / max(bands.sum(), 1e-12)), 4)
    strongest = int(np.argmax(bands)) * 62.5
    peak = (max(0, int(strongest - 250)), min(8000, int(strongest + 250)))
    mel_grid = np.geomspace(700, 8700, len(bands)) - 700
    mel = power[np.rint(mel_grid / 62.5).astype(int)]
    frequency = np.arange(len(bands)) * 62.5
    if model_id == "lfcc_lcnn":
        emphasis = (0.06 + 0.94 * frequency / 8000) ** 3
        title = "Mock LFCC activation | linear frequency"
    else:
        emphasis = np.log1p(frequency / 700) / np.log1p(8000 / 700)
        title = "Mock MFCC activation | linear frequency"
    return GradCam(
        model_id=model_id,
        lfcc_gradcam_base64=_spectral_png(power * emphasis[:, None], title, duration),
        mfcc_spectrogram_base64=_spectral_png(
            mel, "Mock MFCC input | Mel frequency", duration, True
        ),
        lfcc_spectrogram_base64=_spectral_png(
            power, "Mock LFCC input | linear frequency", duration
        ),
        peak_freq_band_hz=peak,
        high_freq_energy_ratio=high,
        low_freq_energy_ratio=round(1 - high, 4),
        summary=f"Mock illustration: {high:.0%} of sampled spectral energy falls in the 4-8 kHz band.",
    )


def benchmark_png(name: str, data: BenchmarkResponse) -> bytes:
    """Draw illustrative ROC/DET curves and robustness bars from the mock table."""
    titles = {
        "det_curve.png": "Detection error tradeoff",
        "roc_curve.png": "Receiver operating characteristic",
        "robustness_degradation.png": "Equal error rate by channel",
    }
    if name not in titles:
        raise FileNotFoundError("Unknown benchmark figure.")
    canvas = Image.new("RGB", (720, 340), "#f4f7fa")
    draw = ImageDraw.Draw(canvas)
    ink = "#15253b"
    draw.text((28, 13), f"{titles[name]}   |   MOCK DATA", fill=ink)
    left, right, top, bottom = 65, 650, 59, 252
    for i in range(5):
        y = bottom - (bottom - top) * i / 4
        draw.line((left, y, right, y), fill="#c8d3dd")
    draw.line((left, top, left, bottom, right, bottom), fill=ink, width=2)
    for i, row in enumerate(data.in_domain_table):
        draw.text((34 + i * 170, 310), row.display_name, fill=COLORS[i])
    if name == "robustness_degradation.png":
        draw.text((10, 38), "EER [%]", fill=ink)
        ceiling = max(5, np.ceil(max(row.eer_pct for row in data.robustness_table) / 4) * 4)
        for i in range(5):
            draw.text((25, bottom - (bottom - top) * i / 4 - 5), f"{ceiling * i / 4:g}", fill=ink)
        for i, dist in enumerate(data.distortions):
            x = left + 12 + i * 116
            draw.text((x, bottom + 7), dist, fill=ink)
            for j, row in enumerate(r for r in data.robustness_table if r.distortion == dist):
                offset = x + j * 20
                y = bottom - (bottom - top) * row.eer_pct / ceiling
                draw.rectangle((offset, y, offset + 15, bottom - 1), fill=COLORS[j])
    else:
        nd = NormalDist()
        roc = name == "roc_curve.png"
        draw.text((12, 38), "True positive [%]" if roc else "Miss [%]", fill=ink)
        draw.text((300, 283), "False positive [%]" if roc else "False alarm [%]", fill=ink)
        ticks = [0, 25, 50, 75, 100] if roc else [0.1, 1, 10, 50, 90]

        def axis(p):
            return p if roc else (nd.inv_cdf(p) + 3.1) / 4.4

        for tick in ticks:
            pos = axis(tick / 100)
            draw.text((left + (right - left) * pos, bottom + 5), str(tick), fill=ink, anchor="ma")
            draw.text(
                (left - 6, bottom - (bottom - top) * pos - 5), str(tick), fill=ink, anchor="ra"
            )
        for i, row in enumerate(data.in_domain_table):
            separation = -2 * nd.inv_cdf(row.eer_pct / 100)
            points = []
            for z in np.linspace(-4, 4, 240):
                fpr = nd.cdf(z)
                tpr = nd.cdf(z + separation)
                x, y = axis(fpr), axis(tpr if roc else 1 - tpr)
                if 0 <= x <= 1 and 0 <= y <= 1:
                    points.append((left + (right - left) * x, bottom - (bottom - top) * y))
            draw.line(points, fill=COLORS[i], width=3)
    return png(canvas)
