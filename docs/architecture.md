# VoxGuard System Architecture (Draft)

> This document defines the core architecture, module boundaries, and pipeline contracts for **VoxGuard**. Details of the demo frontend stack and compute allocation will be finalized during team planning before Wave 1 issues begin.

---

## 1. End-to-End Pipeline

```mermaid
flowchart TB
    subgraph Input["Audio Input Sources"]
        I1["Upload WAV / FLAC / MP3"]
        I2["Live Microphone Recording"]
        I3["Curated Defense Presets<br/>(Real / Modern TTS / Partial Spoof / Distorted)"]
    end

    subgraph Pre["Unified Audio Preprocessing (src/voxguard/data)"]
        P1["Resample to 16 kHz Mono"]
        P2["4 s Fixed Window (Crop / Repeat-Pad)<br/>or Sliding Windows (2 s / 0.5 s hop)"]
        P3["Optional Live Channel Distortion Lab<br/>(MP3 64 kbps / 8 kHz Telephony / 10-20 dB Noise)"]
    end

    subgraph Models["Progressive 4-Model Suite (src/voxguard/features & models)"]
        M1["MFCC + LCNN<br/>(Traditional Baseline)"]
        M2["LFCC + LCNN<br/>(4-8 kHz Linear High-Freq)"]
        M3["RawNet2<br/>(End-to-End SincConv + ResBlock + GRU)"]
        M4["Wav2Vec 2.0 (XLS-R 300M) + AASIST<br/>(Self-Supervised Main Model)"]
    end

    subgraph Explain["Explainability & Forensics (src/voxguard/explain)"]
        E1["LCNN Grad-CAM Spectrogram Heatmap"]
        E2["Sliding-Window Risk Timeline<br/>(Partial-Spoof Localization)"]
        E3["Low vs. High Band (0-4 vs. 4-8 kHz) Energy Diagnostics"]
    end

    subgraph Demo["Interactive Defense Demo (backend / web or app)"]
        D1["Single-Clip Forensic Workbench"]
        D2["Multi-Model Arena (4-Model Side-by-Side)"]
        D3["Live Channel Robustness Stress Lab"]
        D4["Benchmark Dashboard (DET / ROC / Cross-Corpus)"]
    end

    Input --> Pre
    Pre --> Models
    Models --> Explain
    Models --> Demo
    Explain --> Demo
```

---

## 2. Progressive Four-Model Comparison Design

| Stage | Model Key | Input Representation | Role in Study |
| --- | --- | --- | --- |
| 1 | `mfcc_lcnn` | Mel-scaled Cepstral Coefficients | Traditional ASR-oriented baseline (compresses 4–8 kHz high frequencies) |
| 2 | `lfcc_lcnn` | Linear-scaled Cepstral Coefficients | Validates high-frequency linear resolution for vocoder artifact detection |
| 3 | `rawnet2` | Raw 16 kHz waveform (64,000 samples) | End-to-end learnable SincConv waveform baseline |
| 4 | `xlsr_aasist` | XLS-R 300M / WavLM SSL embeddings + AASIST graph attention | Primary cross-corpus & distortion-robust detector |

---

## 3. Evaluation Matrix

- **In-Domain**: ASVspoof 2019 LA (Train / Dev / Eval) -> `EER (%)`, `min t-DCF`, `AUC-ROC`, 4 s inference latency (`ms`).
- **Cross-Corpus Generalization**:
  - In-the-Wild Audio Deepfake subset
  - Custom Modern TTS/VC set (50–100 utterances from Edge-TTS, CosyVoice, GPT-SoVITS)
- **Channel Robustness Stress Test**:
  - MP3 compression (64 kbps)
  - 8 kHz telephony downsampling + upsampling back to 16 kHz
  - Additive background noise at 20 dB and 10 dB SNR
