# VoxGuard System Architecture

> **VoxGuard: An Explainable Audio Deepfake Detection System Combining High-Frequency Acoustic Artifacts and Self-Supervised Speech Representations**

This document defines the finalized architecture, module boundaries, compute plan, and delivery rules for the 3-person team (`@Palind-Rome`, `@jyybacpg`, `@Aphrody-Dy`).

---

## 1. End-to-End Pipeline

```mermaid
flowchart TB
    subgraph Input["Audio Input Sources"]
        I1["Upload WAV / FLAC / MP3"]
        I2["Live Browser Microphone Recording"]
        I3["Curated Defense Presets<br/>(Real / Modern TTS / Partial Spoof / Distorted)"]
    end

    subgraph Pre["Unified Audio Preprocessing (src/voxguard/data)"]
        P1["Resample to 16 kHz Mono (Dynamic Path Loader)"]
        P2["4 s Fixed Window (Crop / Repeat-Pad)<br/>or Sliding Windows (2.0 s window / 0.5 s hop)"]
        P3["Channel Distortion Transforms<br/>(MP3 64 kbps / 8 kHz Telephony / 20 dB & 10 dB Noise)"]
    end

    subgraph Models["Progressive 4-Model Suite (src/voxguard/features & models)"]
        M1["MFCC + LCNN<br/>(Traditional Cepstral Baseline)"]
        M2["LFCC + LCNN<br/>(4-8 kHz Linear High-Freq Baseline)"]
        M3["RawNet2<br/>(End-to-End SincConv + ResBlock + GRU)"]
        M4["Wav2Vec 2.0 (XLS-R 300M) + AASIST<br/>(Self-Supervised Main Detector)"]
    end

    subgraph Explain["Explainability & Forensics (src/voxguard/explain)"]
        E1["LCNN Grad-CAM Spectrogram Heatmap"]
        E2["Sliding-Window Risk Timeline<br/>(Partial-Spoof Localization)"]
        E3["Mel vs. Linear & 0-4 vs. 4-8 kHz Energy Forensics"]
    end

    subgraph Demo["Interactive Forensic Studio (FastAPI + React + Liquid Glass)"]
        D1["Real vs. AI Live Recorder & Verdict HUD"]
        D2["4-Model Progressive Arena (Side-by-Side)"]
        D3["Wavesurfer Waveform + Click-to-Seek Spoof Timeline"]
        D4["High-Frequency Grad-CAM & Band Lens"]
        D5["Live Distortion Stress Lab & Benchmark Dashboard"]
    end

    Input --> Pre
    Pre --> Models
    Models --> Explain
    Models --> Demo
    Explain --> Demo
```

---

## 2. Progressive Four-Model Comparison Design

| Stage | Model Key | Input Representation | Compute Plan (Lab A100-SXM4-80GB, `bf16`) | Role in Study |
| --- | --- | --- | --- | --- |
| 1 | `mfcc_lcnn` | Mel-scaled Cepstral Coefficients | Lab A100-80GB (`bs=128`, `bf16`, ~3–5 min) | Traditional ASR-oriented baseline (compresses 4–8 kHz) |
| 2 | `lfcc_lcnn` | Linear-scaled Cepstral Coefficients | Lab A100-80GB (`bs=128`, `bf16`, ~3–5 min) | Preserves 4–8 kHz linear resolution for vocoder artifacts |
| 3 | `rawnet2` | Raw 16 kHz waveform (64,000 samples) | Lab A100-80GB (`bs=64`, `bf16`, ~10–15 min) | End-to-end learnable SincConv waveform baseline |
| 4 | `xlsr_aasist` | XLS-R 300M SSL features + AASIST graph attention | Lab A100-80GB (`bs=32–64`, `bf16`, ~35–60 min) | Primary cross-corpus & distortion-robust detector |

> All training and evaluation scripts must support `--amp-dtype bf16|fp16|fp32` and strictly respect `CUDA_VISIBLE_DEVICES` for single-GPU isolation on shared lab nodes. GPU training & full-corpus benchmarking (`#8`, `#9`, `#11`) are executed by `@Palind-Rome` on the lab A100-80GB node once code PRs merge to `main`.

---

## 3. Interactive Forensic Demo Architecture

- **Backend (`backend/`)**: Python FastAPI serving `src/voxguard/inference/` in dual mode (`VOXGUARD_MODE=mock` for Day-1 frontend development and CI; `VOXGUARD_MODE=live` for real PyTorch/ONNX inference with startup warm-up).
- **Frontend (`web/`)**: React + TypeScript + Vite + Tailwind CSS + [`bilalgursen/liquid-glass`](https://github.com/bilalgursen/liquid-glass) WebGL2 refracting controls (with automatic CSS fallback), strictly **100% English UI copy**.
  - `liquid-glass` refracting surfaces are reserved for interactive controls (model pills, record/analyze triggers, distortion switches, SNR slider, floating verdict HUD).
  - Scientific visualizations (Spectrograms, Grad-CAM overlays, Wavesurfer waveform + risk timeline, DET/ROC charts) render on high-contrast, crisp surfaces for projector legibility.
- **Single-Command Launch**: `npm run build` compiles static assets into `web/dist/`, which FastAPI mounts and serves directly so evaluators only need Python (`python scripts/run_demo.py`) without installing Node.js.

---

## 4. Evaluation Matrix

- **In-Domain**: ASVspoof 2019 LA (Train / Dev / Eval) -> `EER (%)`, `min t-DCF`, `AUC-ROC`, 4 s inference latency (`ms`).
- **Cross-Corpus Generalization**:
  - In-the-Wild Audio Deepfake subset
  - Curated Modern TTS/VC test set (50–100 clips from Edge-TTS, CosyVoice, GPT-SoVITS)
- **Channel Robustness Stress Test**:
  - MP3 compression (`64 kbps`)
  - Telephony band-limiting (`8 kHz` downsampling and upsampling to `16 kHz`)
  - Additive background noise at `20 dB` and `10 dB` SNR

---

## 5. Team Ownership & Clean Submission Policy

| Member | Track | Owned Directories |
| --- | --- | --- |
| `@jyybacpg` | Audio Pipeline, Modern TTS/Partial-Spoof Data, Features & 4-Model Training, Benchmarks & Report Ch.1/2/4 | `src/voxguard/data/`, `src/voxguard/features/`, `src/voxguard/models/`, `training/`, `experiments/`, `samples/` |
| `@Aphrody-Dy` | Explainability Forensics, Unified Inference API, FastAPI Backend, Liquid Glass Demo UI, Report Ch.3/5, Packaging & Defense Slides | `src/voxguard/explain/`, `src/voxguard/inference/`, `backend/`, `web/`, `scripts/package_submission.sh`, `docs/slides/` |
| `@Palind-Rome` | Project Coordinator, Architecture & Repository Maintainer | `docs/architecture.md`, `docs/api-contract.md`, CI/CD & Final Review |

**Course Submission Compliance (Prof. Ying Shen)**:
- Final Canvas archive (`ID_name_project.zip`) is built by `scripts/package_submission.sh`, which excludes internal Chinese workflow files (`AGENTS.md`, `CONTRIBUTING.md`, `docs/workflow.md`, `.github/`, `.agents/`, `.githooks/`) and runs an automated CJK character audit across all included code, docs, and UI assets to guarantee **100% English compliance**.
