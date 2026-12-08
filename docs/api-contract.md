# VoxGuard Unified Inference & Explainability Contract (v0.1 Draft)

All inference calls (`src/voxguard/inference/`), backend API endpoints (`backend/`), and demo UI components share this schema so model development and demo development can proceed in parallel using deterministic `mock` mode before real weights are trained.

---

## 1. Standard Model Keys

| `model_id` | Display Name | Supports Grad-CAM |
| --- | --- | --- |
| `mfcc_lcnn` | MFCC + LCNN | Yes |
| `lfcc_lcnn` | LFCC + LCNN | Yes |
| `rawnet2` | RawNet2 | No (uses timeline) |
| `xlsr_aasist` | XLS-R 300M + AASIST | No (uses timeline / attention) |

---

## 2. Core Prediction Response (`POST /api/analyze`)

```json
{
  "audio_meta": {
    "filename": "sample_ai_cosyvoice.wav",
    "sample_rate": 16000,
    "duration_sec": 5.42,
    "distortion_applied": "none"
  },
  "verdict": {
    "label": "spoof",
    "spoof_probability": 0.964,
    "bonafide_probability": 0.036,
    "threshold": 0.5,
    "risk_level": "high"
  },
  "model_results": [
    {
      "model_id": "lfcc_lcnn",
      "display_name": "LFCC + LCNN",
      "label": "spoof",
      "spoof_probability": 0.941,
      "bonafide_probability": 0.059,
      "score_logit": -2.77,
      "latency_ms": 14.2,
      "mode": "live"
    }
  ],
  "explainability": {
    "gradcam": {
      "model_id": "lfcc_lcnn",
      "image_base64": "data:image/png;base64,...",
      "peak_freq_band_hz": [4200, 7600],
      "high_freq_anomaly_ratio": 0.72
    },
    "timeline": {
      "window_sec": 2.0,
      "hop_sec": 0.5,
      "segments": [
        { "start_sec": 0.0, "end_sec": 2.0, "spoof_probability": 0.12 },
        { "start_sec": 0.5, "end_sec": 2.5, "spoof_probability": 0.89 }
      ]
    },
    "spectrogram_base64": "data:image/png;base64,..."
  }
}
```

---

## 3. Distortion Options (`distortion` parameter)

- `none`: Original 16 kHz mono audio
- `mp3_64k`: MP3 compression at 64 kbps
- `telephony_8k`: Band-limited 8 kHz downsampling and resampling to 16 kHz
- `noise_20db`: Additive background noise at 20 dB SNR
- `noise_10db`: Additive background noise at 10 dB SNR
