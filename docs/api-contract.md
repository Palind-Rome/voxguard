# VoxGuard Unified Inference & Explainability Contract (v1.0)

All inference calls (`src/voxguard/inference/`), FastAPI routes (`backend/`), and React frontend components (`web/`) share this JSON schema. This enables Track 3 (`@Aphrody-Dy`) to build the full Liquid Glass Demo in deterministic `mock` mode from Day 1 and switch seamlessly to `live` trained weights with zero frontend refactoring.

---

## 1. Standard Model Keys

| `model_id` | Display Name | Supports Grad-CAM | Typical 4 s Latency (GPU FP16) |
| --- | --- | --- | --- |
| `mfcc_lcnn` | MFCC + LCNN | Yes | ~8–15 ms |
| `lfcc_lcnn` | LFCC + LCNN | Yes | ~8–15 ms |
| `rawnet2` | RawNet2 | No (uses timeline) | ~15–25 ms |
| `xlsr_aasist` | XLS-R 300M + AASIST | No (uses timeline) | ~60–140 ms |

---

## 2. Endpoints Summary

| Method & Path | Purpose |
| --- | --- |
| `GET /api/health` | Service health, active runtime mode (`mock` or `live`), GPU/device info |
| `GET /api/models` | List available detectors, loaded checkpoint status, and capabilities |
| `GET /api/samples` | List curated defense audio presets (metadata + audio URL + optional ground-truth partial-spoof intervals) |
| `GET /api/samples/{sample_id}/audio` | Stream raw preset WAV/MP3 audio for playback and Wavesurfer rendering |
| `POST /api/analyze` | Analyze uploaded audio (or `sample_id`) with selected `models[]`, optional `distortion`, `include_gradcam`, `include_timeline` |
| `GET /api/benchmarks` | Serve precomputed evaluation summary (`experiments/outputs/benchmark_summary.json`) for the Benchmark Dashboard |

---

## 3. Core Prediction Response (`POST /api/analyze`)

`GET /api/health` returns `status`, `mode`, and `device`. The models and
samples endpoints wrap their lists as `{"mode": "...", "models": [...]}` and
`{"mode": "...", "samples": [...]}`. Each model lists its `model_id`,
`display_name`, `supports_gradcam`, and `checkpoint_loaded`. Each sample
lists its `id`, `title`, `description`, optional `duration_sec`, `audio_url`,
and `ground_truth_intervals` (start and end times in seconds).

The server reports request processing time in the `X-Processing-Time-Ms`
response header. Model latencies in mock mode are illustrative. The local
browser client can read this header across ports on localhost.

Request (`multipart/form-data`):
- `file`: Optional audio file (`wav`, `flac`, `mp3`, `webm`, `ogg`)
- `sample_id`: Optional preset ID from `GET /api/samples` (used if `file` is omitted)
- `models`: Comma-separated model keys (default: `mfcc_lcnn,lfcc_lcnn,rawnet2,xlsr_aasist`)
- `distortion`: One of `none`, `mp3_64k`, `telephony_8k`, `noise_20db`, `noise_10db` (default: `none`)
- `snr_db`: Optional custom noise SNR in dB (`5`–`30`) for `noise_10db` or `noise_20db`
- `include_gradcam`: Boolean (default: `true`)
- `include_timeline`: Boolean (default: `true`)

When both input sources are supplied, the uploaded file takes precedence.
The service accepts clips up to 20 MiB and 120 seconds, decodes the first audio
track to 16 kHz mono, and returns the processed playback audio as a WAV data URI.
An unknown preset returns 404, an oversized clip returns 413, an unsupported
extension returns 415, and an unreadable or empty audio track returns 422.
Source rates up to 192 kHz are supported, subject to a maximum reduced
resampling factor of 32,000. The decoder averages channels before applying
the same polyphase resampler used by the training pipeline.

Response (`200 OK`, `application/json`):

```json
{
  "audio_meta": {
    "filename": "sample_partial_spoof.wav",
    "sample_rate": 16000,
    "duration_sec": 7.80,
    "distortion_applied": "none",
    "processed_audio_base64": "data:audio/wav;base64,..."
  },
  "verdict": {
    "primary_model_id": "xlsr_aasist",
    "label": "spoof",
    "spoof_probability": 0.964,
    "bonafide_probability": 0.036,
    "threshold": 0.5,
    "risk_level": "high"
  },
  "model_results": [
    {
      "model_id": "mfcc_lcnn",
      "display_name": "MFCC + LCNN",
      "label": "bonafide",
      "spoof_probability": 0.312,
      "bonafide_probability": 0.688,
      "score_logit": 0.79,
      "latency_ms": 11.4,
      "mode": "live"
    },
    {
      "model_id": "lfcc_lcnn",
      "display_name": "LFCC + LCNN",
      "label": "spoof",
      "spoof_probability": 0.941,
      "bonafide_probability": 0.059,
      "score_logit": -2.77,
      "latency_ms": 12.1,
      "mode": "live"
    }
  ],
  "explainability": {
    "gradcam": {
      "model_id": "lfcc_lcnn",
      "lfcc_gradcam_base64": "data:image/png;base64,...",
      "mfcc_spectrogram_base64": "data:image/png;base64,...",
      "lfcc_spectrogram_base64": "data:image/png;base64,...",
      "peak_freq_band_hz": [4400, 7600],
      "low_freq_energy_ratio": 0.28,
      "high_freq_energy_ratio": 0.72,
      "summary": "Concentrated vocoder artifacts detected in 4.4-7.6 kHz linear band."
    },
    "timeline": {
      "model_id": "lfcc_lcnn",
      "window_sec": 2.0,
      "hop_sec": 0.5,
      "flagged_intervals": [
        { "start_sec": 2.5, "end_sec": 4.5, "peak_spoof_probability": 0.94 }
      ],
      "segments": [
        { "start_sec": 0.0, "end_sec": 2.0, "spoof_probability": 0.09 },
        { "start_sec": 2.5, "end_sec": 4.5, "spoof_probability": 0.94 }
      ]
    }
  }
}
```

---

### Interpreting live explanations

Given an evaluation-mode detector and a mono 16 kHz waveform, the Python
functions `voxguard.explain.explain_lcnn` and `voxguard.explain.spoof_timeline`
return the `gradcam` and `timeline` objects above. Use trained weights for
scientific interpretation. Mock responses retain their explicit mode label.

The two energy ratios summarize measured spectral power. The peak band is the
500 Hz interval with the most positive spoof-class evidence. A peak of
`[0, 0]` denotes no measurable evidence. Silence returns neutral ratios of
0.5 and a diagnostic explaining that convention. The Grad-CAM plot separates
the temporal contribution of the final convolution from frequency contributions
on the pre-DCT spectrum. Filterbank plots use physical frequency coordinates.
The temporal weighting uses the spoof-logit gradients at the final convolution
as in [Selvaraju et al., ICCV 2017](https://arxiv.org/abs/1610.02391).

Timeline segments report raw window probabilities. The interval boundaries are
estimated from adjacent window centers after smoothing; the last timestamp is
clipped to the original recording. Interpret a flagged interval as a region for
listening and inspection.

In live mode, selecting both `lfcc_lcnn` and `rawnet2` enables a conservative
localization view. Its `timeline.model_id` is `lfcc_rawnet2_consensus`. For each
window, `spoof_probability` is the lower of the two detectors' spoof probabilities.
The existing temporal smoother and 0.5 threshold operate on those values. A
high score therefore requires both the cepstral and waveform detectors to agree.
This score can miss an insertion when either detector gives it little weight.
To inspect either detector independently, request its model ID alone. The
whole-clip verdict and the four model-arena scores keep their existing meanings.

## 4. Benchmark Dashboard Response (`GET /api/benchmarks`)

`min_tdcf` is nullable when the dataset has no corresponding reference ASV
operating-point error rates. Such rows include `tdcf_status` in the exported
summary. EER and AUC remain available. Benchmark figure files live under
`experiments/outputs/figures/` and use the URLs shown below.

Backed by `experiments/outputs/benchmark_summary.json` (or deterministic placeholder in `mock` mode):

The evaluator publishes the figures available for the selected datasets and
conditions. A partial run may omit a figure or return its URL as null. The
optional `cross_corpus` figure is served at
`/api/benchmarks/figures/cross_corpus_eer.png`. Robustness rows can include
a `dataset` identifier. A null `min_tdcf` denotes an unavailable measurement.

```json
{
  "mode": "live",
  "datasets": ["asvspoof2019_eval", "in_the_wild", "modern_tts"],
  "distortions": ["none", "mp3_64k", "telephony_8k", "noise_20db", "noise_10db"],
  "in_domain_table": [
    {
      "model_id": "lfcc_lcnn",
      "display_name": "LFCC + LCNN",
      "eer_pct": 3.45,
      "min_tdcf": 0.089,
      "auc_roc": 0.992,
      "latency_ms": 12.1
    }
  ],
  "cross_corpus_table": [],
  "robustness_table": [],
  "figures": {
    "det_curve": "/api/benchmarks/figures/det_curve.png",
    "roc_curve": "/api/benchmarks/figures/roc_curve.png",
    "robustness_bars": "/api/benchmarks/figures/robustness_degradation.png"
  }
}
```
