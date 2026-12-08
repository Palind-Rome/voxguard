"""Export a fixed 4 s, batch-one waveform detector and verify ONNX Runtime parity."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.evaluate import file_sha256, load_detector
from voxguard.models.lcnn import LCNN
from voxguard.models.rawnet2 import RawNet2


class ExportCepstra(nn.Module):
    """The shared STFT/DCT mathematics expressed with real ONNX operators."""

    def __init__(self, frontend):
        super().__init__()
        spectrum = frontend.spectrogram
        self.n_fft, self.hop = spectrum.n_fft, spectrum.hop_length
        self.preemphasis, self.include_deltas = spectrum.preemphasis, frontend.include_deltas
        time = torch.arange(self.n_fft, dtype=torch.float64)
        freq = torch.arange(self.n_fft // 2 + 1, dtype=torch.float64)[:, None]
        phase = 2 * math.pi * freq * time / self.n_fft
        left = (self.n_fft - spectrum.win_length) // 2
        window = F.pad(spectrum.window.double(), (left, self.n_fft-spectrum.win_length-left))
        self.register_buffer("real_kernel", (phase.cos() * window).float()[:, None])
        self.register_buffer("imag_kernel", (-phase.sin() * window).float()[:, None])
        self.register_buffer("filterbank", frontend.filterbank.detach().clone())
        self.register_buffer("dct", frontend.dct.detach().clone())

    @staticmethod
    def delta(x):
        padded = F.pad(x, (2, 2), mode="replicate")
        length = x.shape[-1]
        return sum(padded[..., i:i+length] * weight for i, weight in enumerate(
            [-.2, -.1, 0., .1, .2]))

    def forward(self, waveform):
        x = torch.cat((waveform[:, :1], waveform[:, 1:] -
                       self.preemphasis * waveform[:, :-1]), dim=1)
        x = F.pad(x[:, None], (self.n_fft // 2, self.n_fft // 2))
        real = F.conv1d(x, self.real_kernel, stride=self.hop)
        imag = F.conv1d(x, self.imag_kernel, stride=self.hop)
        bands = (self.filterbank @ (real.square() + imag.square())).clamp_min(1e-10).log()
        static = self.dct @ bands
        if not self.include_deltas:
            return static
        first = self.delta(static)
        return torch.cat((static, first, self.delta(first)), dim=1)


class ExportAdaptivePool(nn.Module):
    """Exact fixed-shape adaptive averaging, including nondivisible pooling bins."""

    def __init__(self, shape, output=(2, 4)):
        super().__init__()
        self.shape, self.output = shape, output

    def forward(self, x):
        rows = []
        height, width = self.shape
        for i in range(self.output[0]):
            cells = []
            for j in range(self.output[1]):
                part = x[..., math.floor(i*height/self.output[0]):math.ceil((i+1)*height/self.output[0]),
                         math.floor(j*width/self.output[1]):math.ceil((j+1)*width/self.output[1])]
                cells.append(part.mean(dim=(-2, -1), keepdim=True))
            rows.append(torch.cat(cells, dim=-1))
        return torch.cat(rows, dim=-2)


class FrozenSinc(nn.Module):
    """Materialize learned cutoff filters once for deployment."""

    def __init__(self, sinc):
        super().__init__()
        self.kernel_size = sinc.kernel_size
        low = (sinc.low_hz.detach().abs() + 20).clamp(max=7900)[:, None]
        high = (low + sinc.band_hz.detach().abs()[:, None] + 20).clamp(max=7999)
        kernel = 2*high*torch.sinc(2*high*sinc.time) - 2*low*torch.sinc(2*low*sinc.time)
        kernel = kernel / (2*(high-low)) * sinc.window
        self.register_buffer("kernel", kernel[:, None])

    def forward(self, waveform):
        return F.conv1d(waveform, self.kernel, stride=3, padding=self.kernel_size // 2)


def prepare_export(model):
    model = copy.deepcopy(model).cpu().float().eval()
    if isinstance(model, LCNN):
        model.feature_extractor = ExportCepstra(model.feature_extractor)
        with torch.no_grad():
            shape = model.encoder(model.feature_extractor(torch.zeros(1, 64000))[:, None]).shape[-2:]
        model.pool = ExportAdaptivePool(tuple(shape))
    elif isinstance(model, RawNet2):
        model.sinc = FrozenSinc(model.sinc)
    else:
        raise ValueError("ONNX export currently supports MFCC/LFCC+LCNN and RawNet2.")
    return model


def export_checkpoint(checkpoint, output, *, atol=1e-3):
    import onnx
    import onnxruntime as ort

    original, metadata = load_detector(checkpoint)
    model = prepare_export(original)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_name(output.stem + ".verifying.onnx")
    rng = torch.Generator().manual_seed(42)
    probes = [torch.randn(1, 64000, generator=rng)*.1, torch.zeros(1, 64000),
              torch.sin(torch.arange(64000)[None]*2*math.pi*440/16000)*.2]
    try:
        with torch.no_grad():
            torch.onnx.export(model, probes[0], str(staged), input_names=["waveform"],
                              output_names=["logits"], opset_version=17, dynamo=False)
        onnx.checker.check_model(str(staged))
        session = ort.InferenceSession(str(staged), providers=["CPUExecutionProvider"])
        max_error = 0.
        with torch.no_grad():
            for probe in probes:
                expected = original(probe).numpy()
                actual = session.run(["logits"], {"waveform": probe.numpy()})[0]
                error = float(np.max(np.abs(actual - expected)))
                max_error = max(max_error, error)
                np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    report = {"model_id": metadata["model_id"], "checkpoint_sha256": file_sha256(checkpoint),
              "onnx_sha256": file_sha256(output), "input_shape": [1, 64000],
              "sample_rate": 16000, "output_labels": ["bonafide", "spoof"],
              "atol": atol, "rtol": 0, "max_abs_error": max_error, "probes": len(probes)}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(export_checkpoint(args.checkpoint, args.output), indent=2))


if __name__ == "__main__":
    main()
