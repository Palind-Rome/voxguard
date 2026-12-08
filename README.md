# VoxGuard

> **VoxGuard: An Explainable Audio Deepfake Detection System Combining High-Frequency Acoustic Artifacts and Self-Supervised Speech Representations**

[![CI](https://github.com/Palind-Rome/voxguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Palind-Rome/voxguard/actions/workflows/ci.yml)

---

## Overview

Modern neural text-to-speech (TTS) and voice cloning systems (e.g., CosyVoice, GPT-SoVITS, Edge-TTS) generate speech that is increasingly indistinguishable from bona fide human voices, posing severe risks to voice authentication and telecom security. **VoxGuard** is an end-to-end, explainable audio deepfake detection system designed to answer not only **"Is this audio fake?"**, but also **"Which frequency bands and time segments triggered the alarm, and how robust is the verdict under real-world channel distortions?"**

### Key Capabilities

1. **Progressive Four-Model Benchmark**:
   - `MFCC + LCNN`: Traditional cepstral baseline.
   - `LFCC + LCNN`: High-frequency linear filterbank baseline preserving 4–8 kHz vocoder artifacts.
   - `RawNet2`: End-to-end raw-waveform architecture (`SincConv + ResBlock + GRU`).
   - `Wav2Vec 2.0 (XLS-R 300M) / WavLM + AASIST`: Self-supervised front-end with spectro-temporal graph attention backend.
2. **Cross-Corpus Generalization & Distortion Stress Testing**:
   - In-domain evaluation on **ASVspoof 2019 LA** (`EER`, `min t-DCF`, `AUC-ROC`, latency in ms).
   - Cross-corpus evaluation on **In-the-Wild Audio Deepfake** and a curated modern TTS/VC test set.
   - Real-world channel robustness under MP3 64 kbps compression, 8 kHz telephony downsampling, and 10 dB / 20 dB additive background noise.
3. **Visual Explainability & Interactive Defense Demo**:
   - **Grad-CAM Spectrogram Heatmap** highlighting anomalous time-frequency regions (especially high-frequency vocoder artifacts).
   - **Sliding-Window Risk Timeline** pinpointing partially spoofed segments within long utterances.
   - Interactive web demo supporting file upload, live microphone recording, side-by-side model comparison, distortion stress testing, and curated Real vs. AI presets.

---

## Repository Structure

```text
voxguard/
├── .agents/skills/voxguard-issue-workflow/  # AI Agent issue-driven workflow skill
├── .githooks/                               # Conventional Commits hook
├── .github/                                 # Issue/PR templates, labels, and path-filtered CI
├── src/voxguard/
│   ├── data/                                # 16 kHz mono 4 s audio loader & distortion transforms
│   ├── features/                            # MFCC, LFCC (4-8 kHz linear), and STFT extractors
│   ├── models/                              # LCNN, RawNet2, SSL + AASIST, and model registry
│   ├── explain/                             # Grad-CAM heatmaps & sliding-window risk timeline
│   └── inference/                           # Unified PyTorch/ONNX/Mock predictor & latency timer
├── training/                                # Training configs, AMP FP16 trainer, ONNX exporter
├── experiments/                             # EER / min t-DCF / AUC evaluation & plotting scripts
├── backend/                                 # Inference & demo API server (live / mock modes)
├── web/                                     # Interactive frontend demo (if decoupled UI is enabled)
├── samples/                                 # Lightweight curated demo clips (Real vs. AI)
├── tests/                                   # CPU-friendly pytest unit tests
├── docs/                                    # Architecture, API contract, workflow, report & slides
├── scripts/                                 # Workflow CLI and clean packaging scripts
├── AGENTS.md                                # AI Agent collaboration guidelines
├── CONTRIBUTING.md                          # Contributor onboarding guide
├── Makefile                                 # Common dev, check, and workflow shortcuts
└── pyproject.toml                           # Python packaging, Ruff, and PyTorch/pytest config
```

---

## Quick Start

### 1. Clone and Initialize Hooks

```bash
git clone https://github.com/Palind-Rome/voxguard.git
cd voxguard
make setup
```

### 2. Create Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### 3. Run Local Checks

```bash
make check-docs
make check-python
```

### 4. Start the inference API

From the repository root with the virtual environment active, run:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [the interactive API documentation](http://127.0.0.1:8000/docs) to try the
endpoints. The default `mock` mode needs no checkpoints. Scores, explanations,
presets and benchmark figures in this mode are synthetic demonstration data.

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/samples
curl -F "file=@clip.wav" -F "models=lfcc_lcnn,xlsr_aasist" http://127.0.0.1:8000/api/analyze
```

Set `VOXGUARD_MODE=live` to require a trained inference backend. Startup fails
with an English diagnostic if the live engine or its checkpoints are unavailable.

### 5. Open the Acoustic Forensics Studio

Keep the API running on port 8000. In a second terminal with Node.js 20.19+
or a current LTS release, start the development UI:

```bash
cd web
npm ci
npm run dev
```

Open the local address printed by Vite (normally `http://localhost:5173`).
Choose a preset, drop an audio file, or grant microphone access on localhost
to record a clip. The verdict shows the active inference mode. Interactive
controls use WebGL2 when available and CSS glass styling otherwise.
Run `make check-web` from the repository root to typecheck and build the studio.

---

## Team & Ownership

| Member | Track | Core Modules |
| --- | --- | --- |
| `@jyybacpg` | Audio Pipeline, Modern TTS/Partial-Spoof Data, Features & 4-Model Training, Benchmarks & Report Ch.1/2/4 | `src/voxguard/data/`, `features/`, `models/`, `training/`, `experiments/`, `samples/` |
| `@Aphrody-Dy` | Explainability Core, Unified Inference Engine, FastAPI Backend, Liquid Glass Demo UI, Report Ch.3/5 & Slides | `src/voxguard/explain/`, `inference/`, `backend/`, `web/`, `docs/slides/` |
| `@Palind-Rome` | Architecture, Workflow Infrastructure & Project Coordination | `docs/architecture.md`, `docs/api-contract.md` |

- Architecture & JSON contract: [docs/architecture.md](docs/architecture.md) and [docs/api-contract.md](docs/api-contract.md)
- Interactive Demo Stack: FastAPI + React + Vite + Tailwind CSS + [`bilalgursen/liquid-glass`](https://github.com/bilalgursen/liquid-glass) (pre-built static bundle served directly by FastAPI for single-command Python launch)
