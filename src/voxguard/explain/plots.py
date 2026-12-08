"""Bounded-size raster plots for the live acoustic lens."""

import base64
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 768, 384
LEFT, TOP, RIGHT, BOTTOM = 80, 80, 740, 274
SPECTRAL = [(18, 25, 49), (41, 58, 110), (33, 116, 142), (78, 184, 157), (249, 231, 126)]
THERMAL = [(252, 178, 71), (254, 115, 47), (249, 46, 32)]


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow 10.0 offers only the unscaled bitmap default.
            return ImageFont.load_default()


def _palette(values, colors):
    levels = np.linspace(0, 1, len(colors))
    return np.stack([np.interp(values, levels, channel) for channel in zip(*colors)], axis=-1)


def render_spectrum(
    power,
    frequencies,
    *,
    title,
    reference,
    start,
    hop,
    annotation,
    mel_axis=False,
    evidence=None,
    limits=(0, 8000),
):
    """Draw physical Hz vs. seconds, a shared 60 dB scale, or a class overlay."""
    ink, muted = "#152741", "#354d61"
    width, height = RIGHT - LEFT, BOTTOM - TOP
    y = np.linspace(1, 0, height)
    hz = 700 * np.expm1(y * np.log1p(8000 / 700)) if mel_axis else 8000 * y
    bins = frequencies.numpy()
    rows = np.interp(hz, bins, np.arange(len(bins))).round().astype(int)
    times = np.linspace(0, 4, width)
    frames = np.minimum(np.rint(times / hop).astype(int), power.shape[-1] - 1)
    grid = np.ix_(rows, frames)
    db = 10 * np.log10(np.maximum(power.numpy()[grid] / max(reference, 1e-30), 1e-12))
    intensity = np.clip((db + 60) / 60, 0, 1)
    legend_min, legend_max = "-60 dB", "0 dB"
    colors = SPECTRAL
    if evidence is None:
        field = _palette(intensity, colors)
        field[(hz < limits[0]) | (hz > limits[1])] = SPECTRAL[0]
        legend = "Power relative to reference"
    else:
        values = evidence.numpy()
        peak = values.max()
        # Keep narrow attributions visible when several bins or frames share a
        # pixel. Nearest-neighbor display alone can entirely omit a sharp peak.
        sampled = values[grid]
        pixel_rows = np.rint((1 - bins / 8000) * (height - 1)).astype(int)
        pixel_cols = np.rint(np.arange(values.shape[1]) * hop / 4 * (width - 1))
        pixel_cols = pixel_cols.clip(0, width - 1).astype(int)
        np.maximum.at(sampled, (pixel_rows[:, None], pixel_cols), values)
        relative = sampled / peak if peak > 0 else np.zeros_like(intensity)
        base = _palette(intensity, [(14, 25, 39), (126, 146, 158)])
        field = base * (1 - relative[..., None]) + _palette(relative, THERMAL) * relative[..., None]
        colors = [(14, 25, 39), THERMAL[-1]]
        legend = (
            "Relative positive spoof attribution" if peak > 0 else "No positive spoof attribution"
        )
        legend_min, legend_max = "0", "1"

    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#f4f7fa")
    canvas.paste(Image.fromarray(field.astype("uint8")), (LEFT, TOP))
    draw = ImageDraw.Draw(canvas)
    heading, normal, small = _font(22), _font(15), _font(13)
    draw.text((22, 10), title, font=heading, fill=ink)
    draw.text((23, 42), annotation, font=normal, fill=muted)
    draw.text((LEFT, TOP - 17), "Frequency [kHz]", font=small, fill=muted)
    for khz in (0, 2, 4, 6, 8):
        fraction = np.log1p(khz / 0.7) / np.log1p(8 / 0.7) if mel_axis else khz / 8
        pos = BOTTOM - round(fraction * height)
        draw.line((LEFT - 4, pos, LEFT - 1, pos), fill=ink)
        draw.text((LEFT - 8, pos), str(khz), anchor="rm", font=small, fill=ink)
    for second in range(5):
        pos = LEFT + round(second / 4 * (width - 1))
        draw.line((pos, BOTTOM, pos, BOTTOM + 4), fill=ink)
        draw.text((pos, BOTTOM + 6), f"{start + second:.2f}", anchor="ma", font=small, fill=ink)
    draw.text(((LEFT + RIGHT) // 2, 304), "Time [s]", anchor="ma", font=normal, fill=ink)
    draw.line((LEFT, 332, RIGHT, 332), fill="#c4d0d9")
    draw.text((LEFT, 347), legend, font=normal, fill=ink)
    ramp = np.tile(np.linspace(0, 1, 130), (11, 1))
    canvas.paste(Image.fromarray(_palette(ramp, colors).astype("uint8")), (535, 352))
    draw.text((528, 347), legend_min, anchor="ra", font=small, fill=ink)
    draw.text((671, 347), legend_max, font=small, fill=ink)
    stream = io.BytesIO()
    canvas.save(stream, "PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
