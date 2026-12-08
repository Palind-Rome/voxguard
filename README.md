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
   - `XLS-R 300M + AASIST`: Self-supervised speech encoder with a spectro-temporal graph attention backend.
2. **Cross-Corpus Generalization & Distortion Stress Testing**:
   - In-domain evaluation on **ASVspoof 2019 LA** (`EER`, `min t-DCF`, `AUC-ROC`, latency in ms).
   - Cross-corpus evaluation on **In-the-Wild Audio Deepfake** and a balanced set of Azure TTS and held-out LibriSpeech recordings.
   - Real-world channel robustness under MP3 64 kbps compression, 8 kHz telephony downsampling, and 10 dB / 20 dB additive background noise.
3. **Visual Explainability & Interactive Defense Demo**:
   - **Grad-CAM Spectrogram Heatmap** highlighting anomalous time-frequency regions (especially high-frequency vocoder artifacts).
   - **Sliding-window risk timeline** with a playable estimated interval wherever the selected detectors flag local evidence.
   - Interactive web demo supporting file upload, live microphone recording, side-by-side model comparison, distortion stress testing, and curated Real vs. AI presets.

---

## Repository Structure

```text
voxguard/
├── src/voxguard/
│   ├── data/                                # 16 kHz mono 4 s audio loader & distortion transforms
│   ├── features/                            # MFCC, LFCC (4-8 kHz linear), and STFT extractors
│   ├── models/                              # LCNN, RawNet2, SSL + AASIST, and model registry
│   ├── explain/                             # Grad-CAM heatmaps & sliding-window risk timeline
│   └── inference/                           # Unified PyTorch/ONNX/Mock predictor & latency timer
├── training/                                # Training configs, AMP FP16 trainer, ONNX exporter
├── experiments/                             # EER / min t-DCF / AUC evaluation & plotting scripts
├── backend/                                 # Inference & demo API server (live / mock modes)
├── web/                                     # Frontend source; backend/static holds the built Studio
├── samples/                                 # Lightweight curated demo clips (Real vs. AI)
├── tests/                                   # CPU-friendly pytest unit tests
├── docs/                                    # Architecture, API contract and course deliverables
├── scripts/                                 # Demo launcher, latency measurement and submission packager
├── Makefile                                 # Development and verification commands
└── pyproject.toml                           # Python packaging, Ruff, and PyTorch/pytest config
```

---

## Quick Start

### 1. Get the source

Extract the Canvas ZIP to an empty directory and open a terminal in the directory
containing this README. To work from the Git repository instead, run

```bash
git clone https://github.com/Palind-Rome/voxguard.git
cd voxguard
```

### 2. Install the Python environment

Use Python 3.10 or newer. For a clean reproduction including the test suite,
install the development and evaluation extras in the new environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,evaluation]"
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.
Run the following commands from the repository root. For CUDA inference, install a
CUDA-enabled PyTorch build compatible with the local driver. A demo-only
environment can use `python -m pip install -e ".[ssl]"`.

### 3. Download the trained detectors

```bash
python -m training.download_weights --manifest training/weights_manifest.json
```

The downloader fetches four checkpoints from the pinned Hugging Face release,
verifies their SHA-256 digests, and reuses verified files in `checkpoints/`.
The largest download is the 1.26 GB XLS-R model. A verified installation can
run offline. [Published checkpoints and model card](https://huggingface.co/Palind/voxguard-weights)

To reuse an existing download, set `VOXGUARD_WEIGHTS_DIR` to the directory
containing the four model folders and pass the same path as `--output-dir` to
the download command. The downloader still verifies every checkpoint.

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

Stop the server with Ctrl+C or open a second terminal in the same environment.
Run the CPU tests from the directory containing this README.

```bash
python -m pytest -q
```

For frontend development, keep FastAPI on port 8000 and use Node.js 20.19+
to run the Vite server.

```bash
cd web
npm ci
npm run dev
```

Run `make check-web` from the repository root to typecheck and build `web/dist/`.
After UI changes, run `npm run bundle:demo` in `web/` to refresh the bundled
Python-only interface under `backend/static/`.

## Train the detectors

Install the training extras. Place the official ASVspoof 2019 LA splits and
protocols under one directory and substitute its path below. Each command writes
to its own training directory so reruns do not replace the released checkpoints.

```bash
python -m pip install -e ".[training,evaluation,ssl]"
python -m training.train --config training/configs/mfcc_lcnn.yaml --data-dir /data/LA --output-dir runs/mfcc_lcnn
python -m training.train --config training/configs/lfcc_lcnn.yaml --data-dir /data/LA --output-dir runs/lfcc_lcnn
python -m training.train --config training/configs/rawnet2.yaml --data-dir /data/LA --output-dir runs/rawnet2
python -m training.train --config training/configs/xlsr_aasist.yaml --data-dir /data/LA --output-dir runs/xlsr_aasist
```

The supplied configurations use seed 42. Training selects `best.pth` by
development-set EER. XLS-R training downloads the pretrained backbone on its
first run. See the [training guide](training/README.md) for GPU memory settings,
resume options and ONNX export, and the [data guide](src/voxguard/data/README.md)
for the directory and label conventions.

## Reproduce the evaluation

The released dashboard reads the measured EER, AUC, min t-DCF where available,
and four-second forward latency from the [benchmark summary](experiments/outputs/benchmark_summary.json).
The full evaluation uses four detectors across five LA conditions and two
cross-corpus tests. Print the plan before running it on your local corpora.

```bash
python -m experiments.run_full_benchmark --plan
python -m experiments.run_full_benchmark --checkpoint-dir checkpoints \
  --la-root /data/LA --wild-root /data/in-the-wild \
  --modern-root /data/modern_eval --modern-manifest /data/modern_eval/manifest.csv \
  --asv-rates /data/la_reference_asv_rates.json --device cuda --output-dir runs/evaluation
```

The commands above use Bash line continuations. In PowerShell, place the
benchmark command on one line. The raw corpora and reference ASV rates are
external inputs. Measured GPU forward times in the released report use
an A100 in FP32. RTX 4060 FP16 latency remains unmeasured.
See the [evaluation guide](experiments/README.md) for input schemas and outputs.

## Course submission

Read the [final PDF](docs/report/VoxGuard_Final_Report.pdf) or the
[combined Markdown report](docs/report/VoxGuard_Final_Report.md). To rebuild
both from the five chapter sources, install Pandoc and XeLaTeX and run
`python docs/report/build_report.py`.

For the five-minute defense, open the [PowerPoint deck](docs/slides/VoxGuard_Defense.pptx)
or its [PDF edition](docs/slides/VoxGuard_Defense.pdf). The
[presenter script](docs/slides/demo_script.md) includes the three speaking roles,
the live controls and the rehearsal checklist.

From a Git checkout with Bash, install the PDF audit dependency and create a
local submission ZIP using your student ID and English or romanized name.
The output directory is optional. Stage new deliverables before packaging.

```bash
python -m pip install -e ".[packaging]"
bash scripts/package_submission.sh 12345678 LiMing .local/submission
```

The archive contains the source, Python-served Studio, curated recordings and
published results. The packager audits the contents for CJK text and leaves
checkpoints, datasets and internal collaboration files outside the ZIP.

---

## Team & Ownership

| Member | Track | Core Modules |
| --- | --- | --- |
| `@jyybacpg` | Audio Pipeline, Modern TTS/Partial-Spoof Data, Features & 4-Model Training, Benchmarks & Report Ch.1/2/4 | `src/voxguard/data/`, `features/`, `models/`, `training/`, `experiments/`, `samples/` |
| `@Aphrody-Dy` | Explainability Core, Unified Inference Engine, FastAPI Backend, Liquid Glass Demo UI, Report Ch.3/5 & Slides | `src/voxguard/explain/`, `inference/`, `backend/`, `web/`, `docs/slides/` |
| `@Palind-Rome` | Architecture, Workflow Infrastructure & Project Coordination | `docs/architecture.md`, `docs/api-contract.md` |

- Architecture & JSON contract: [docs/architecture.md](docs/architecture.md) and [docs/api-contract.md](docs/api-contract.md)
- Interactive Demo Stack: FastAPI + React + Vite + Tailwind CSS + [`bilalgursen/liquid-glass`](https://github.com/bilalgursen/liquid-glass) (pre-built static bundle served directly by FastAPI for single-command Python launch)
