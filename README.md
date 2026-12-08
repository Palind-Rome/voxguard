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

### 1. Get the source

```bash
git clone https://github.com/Palind-Rome/voxguard.git
cd voxguard
```

### 2. Install the Python environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ssl]"
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.
Run the following commands from the repository root. For CUDA inference, install a
CUDA-enabled PyTorch build compatible with the local driver.

### 3. Download the trained detectors

```bash
python -m training.download_weights --manifest training/weights_manifest.json
```

The downloader fetches four checkpoints from the pinned Hugging Face release,
verifies their SHA-256 digests, and reuses verified files in `checkpoints/`.
The largest download is the 1.26 GB XLS-R model. A verified installation can
run offline. [Published checkpoints and model card](https://huggingface.co/Palind/voxguard-weights)

### 4. Open the Acoustic Forensics Studio

```bash
python scripts/run_demo.py
```

The launcher verifies and warms up all four detectors before serving requests.
Open the [Studio](http://127.0.0.1:8000/) or [API explorer](http://127.0.0.1:8000/docs).
FastAPI serves the bundled interface, eleven curated audio presets and the
published benchmark on the same port. Select a preset, drop a file or allow
microphone access on localhost. `make demo` starts the same application.

```bash
curl http://127.0.0.1:8000/api/health
curl -F "sample_id=partial_clause_splice" http://127.0.0.1:8000/api/analyze
```

`--mode mock` starts a clearly labelled synthetic demonstration without
checkpoints. `--port` changes the listening port. Live inference selects CUDA
when available and otherwise uses CPU. Set `VOXGUARD_DEVICE=cpu` to force CPU,
or `VOXGUARD_WEIGHTS_DIR` to use a different checkpoint directory.
For ONNX baseline inference, add `--include-onnx` to the download command,
install `onnxruntime` (CPU) or `onnxruntime-gpu` (CUDA) and set
`VOXGUARD_RUNTIME=onnx`. XLS-R and LCNN gradient attribution use PyTorch.

To measure the warmed PyTorch engine on a presentation GPU, run
`python -m scripts.measure_demo --device cuda`. It reports median and p95
forward latency per detector for 20 passes on one four-second clip.

### 5. Develop and test

Install contributor dependencies to run the Python suite. For frontend work,
keep FastAPI on port 8000 and use Node.js 20.19+ to run the Vite server.

```bash
python -m pip install -e ".[dev,evaluation]"
python -m pytest -q
cd web
npm ci
npm run dev
```

Run `make check-web` from the repository root to typecheck and build `web/dist/`.
After UI changes, run `npm run bundle:demo` in `web/` to refresh the bundled
Python-only interface under `backend/static/`.

---

## Team & Ownership

| Member | Track | Core Modules |
| --- | --- | --- |
| `@jyybacpg` | Audio Pipeline, Modern TTS/Partial-Spoof Data, Features & 4-Model Training, Benchmarks & Report Ch.1/2/4 | `src/voxguard/data/`, `features/`, `models/`, `training/`, `experiments/`, `samples/` |
| `@Aphrody-Dy` | Explainability Core, Unified Inference Engine, FastAPI Backend, Liquid Glass Demo UI, Report Ch.3/5 & Slides | `src/voxguard/explain/`, `inference/`, `backend/`, `web/`, `docs/slides/` |
| `@Palind-Rome` | Architecture, Workflow Infrastructure & Project Coordination | `docs/architecture.md`, `docs/api-contract.md` |

- Architecture & JSON contract: [docs/architecture.md](docs/architecture.md) and [docs/api-contract.md](docs/api-contract.md)
- Interactive Demo Stack: FastAPI + React + Vite + Tailwind CSS + [`bilalgursen/liquid-glass`](https://github.com/bilalgursen/liquid-glass) (pre-built static bundle served directly by FastAPI for single-command Python launch)
