# Chapter 4: Performance Evaluation

## 4.1 Experimental Setup and Evaluation Protocol

All four detectors were trained on the official **ASVspoof 2019 Logical Access (LA)** training split (`25,380` utterances) and selected by lowest Equal Error Rate (EER) on the disjoint development split (`24,844` utterances) using a single `NVIDIA A100-SXM4-80GB` GPU with fixed random seed `42` and `bfloat16` mixed precision. Training used seeded random 4-second crops (`64,000` samples at 16 kHz mono), whereas validation and all benchmark evaluations used deterministic center-cropped / repeat-padded 4-second windows via the shared `src/voxguard/data/` pipeline. Optimizer states were stripped from the released checkpoints after verifying `0.0` maximum logit difference via `load_detector(..., weights_only=True)`.

Evaluation spans **28 measured experimental cells** (4 models × 7 conditions) executed in `float32` on the same A100 GPU (`seed=42`):
- **In-domain benchmark**: ASVspoof 2019 LA Eval (`71,237` utterances covering unseen spoofing attacks `A07–A19`). In addition to EER (%) and AUC-ROC, we compute the official 2019 legacy normalized **min t-DCF** using reference ASV error rates extracted from the official `tDCF_python_v2` evaluation package (`ASV EER = 2.4578%`, `Pfa_asv = 0.02460`, `Pmiss_asv = 0.02458`, `Pmiss_spoof_asv = 0.23935`).
- **Cross-corpus generalization**:
  1. **In-the-Wild Audio Deepfake** (`31,779` unconstrained celebrity/politician recordings across diverse acoustic environments).
  2. **Modern Azure TTS + Held-Out Human** (`120` balanced utterances: `60` Microsoft Azure Speech neural TTS clips from `eastasia` across `en-US-JennyNeural`, `en-US-GuyNeural`, and `en-US-AriaNeural` paired with `60` bona fide recordings across `17` speakers from OpenSLR LibriSpeech `test-clean`, strictly disjoint from ASVspoof 2019 LA / VCTK). Because all three synthetic voices belong to a single commercial synthesis family, this split specifically evaluates generalization to modern Azure neural TTS.
- **Channel distortion stress tests** (applied to the full 71,237-utterance ASVspoof 2019 LA Eval set prior to windowing): `MP3 64 kbps`, `8 kHz telephony` downsampling/upsampling, `20 dB SNR` additive white noise, and `10 dB SNR` additive white noise (seeded per trial as `seed + index` for paired comparison across models).
- **Inference latency**: Batch-size-1 FP32 forward pass on GPU-resident 4-second tensors averaged over 20 timed runs after 5 warm-up passes with CUDA synchronization.

---

## 4.2 Development Convergence and In-Domain Performance (ASVspoof 2019 LA)

Table 4.1 summarizes validation convergence, in-domain ASVspoof 2019 LA Eval performance, model footprint, and 4-second inference latency across all four detectors.

**Table 4.1: In-Domain ASVspoof 2019 LA Performance and Efficiency (Eval: 71,237 trials)**

| Model | Best Epoch | Dev EER (%) | Eval EER (%) | Eval Balanced Err (%) | Eval min t-DCF | Eval AUC-ROC | 4 s Latency (ms) | Weights Size (`best.pth`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MFCC + LCNN` | 22 | 4.66 | 13.28 | 12.60 | 0.3128 | 0.9434 | 1.12 | 0.25 MB |
| `LFCC + LCNN` | 16 | 0.06 | 10.47 | 10.41 | 0.2821 | 0.9615 | 1.14 | 0.25 MB |
| `RawNet2` | 25 | 0.31 | **9.06** | 8.94 | 0.2423 | **0.9681** | 2.95 | 0.81 MB |
| `XLS-R 300M + AASIST` | 8 | **0.02** | 11.96 | **6.19** | **0.1266** | 0.8861 | 21.86 | 1204.45 MB |

![DET curves on ASVspoof 2019 LA Eval](../../experiments/outputs/figures/det_curve.png)

![ROC curves on ASVspoof 2019 LA Eval](../../experiments/outputs/figures/roc_curve.png)

**Key In-Domain Findings:**
1. **Direct Validation of the High-Frequency Linear-Resolution Hypothesis (`MFCC` vs. `LFCC`)**: Holding the LCNN architecture, parameter count (0.25 MB), optimizer, and seed completely identical, switching from Mel-scaled filterbanks (`MFCC`) to linear-scaled filterbanks (`LFCC`) reduces Dev EER by **74×** (from `4.66%` to `0.06%`) and lowers unseen-attack Eval EER by **2.81 percentage points** (`13.28%` → `10.47%`), while improving min t-DCF (`0.3128` → `0.2821`) and AUC-ROC (`0.9434` → `0.9615`) at essentially identical latency (`1.12` vs. `1.14 ms`).
2. **End-to-End Waveform Advantage (`RawNet2`)**: Operating directly on raw waveforms via learnable SincConv filters further reduces Eval EER to `9.06%` (`min t-DCF = 0.2423`, `AUC = 0.9681`) at `2.95 ms` per 4 s utterance.
3. **Self-Supervised Tandem Detection Power and Score Saturation (`XLS-R 300M + AASIST`)**: `XLS-R 300M + AASIST` achieves the lowest Dev EER (`0.02%`), the lowest Eval balanced error (`6.19%`), and by far the strongest tandem detection cost (**`min t-DCF = 0.1266`**, a **59.5% relative reduction** over `MFCC + LCNN` and **47.8%** over `RawNet2`). As visible in the DET curve, however, its clean Eval EER (`11.96%`) is artificially elevated by a sharp vertical cliff near `logit ≈ 5.98` caused by label-smoothing (`0.05`) saturation on clean studio bona fide scores, where tied upper-bound scores compress the strict tie-aware EER operating point despite an extremely low false rejection rate (`FRR < 0.05%`) at the t-DCF operating point.

---

## 4.3 Cross-Corpus Generalization (In-the-Wild & Modern Azure TTS)

Table 4.2 evaluates zero-shot transfer without fine-tuning on both unconstrained real-world audio (`In-the-Wild`) and modern commercial neural TTS (`Modern Azure TTS`).

**Table 4.2: Zero-Shot Cross-Corpus Generalization (EER % and AUC-ROC)**

| Model | ASVspoof 2019 Eval EER (%) | In-the-Wild (31,779) EER (%) | In-the-Wild AUC-ROC | Modern Azure TTS (120) EER (%) | Modern Azure TTS AUC-ROC |
| --- | :---: | :---: | :---: | :---: | :---: |
| `MFCC + LCNN` | 13.28 | 47.01 | 0.5462 | 53.33 | 0.4225 |
| `LFCC + LCNN` | 10.47 | 49.21 | 0.4766 | **0.00** | **1.0000** |
| `RawNet2` | **9.06** | 50.74 | 0.4692 | 13.33 | 0.9361 |
| `XLS-R 300M + AASIST` | 11.96 (`min t-DCF 0.1266`) | **6.35** | **0.9816** | 3.33 | 0.9808 |

![Cross-corpus EER comparison across ASVspoof 2019 LA Eval, In-the-Wild, and Modern Azure TTS](../../experiments/outputs/figures/cross_corpus_eer.png)

**Key Cross-Corpus Findings:**
1. **Decisive Self-Supervised Dominance on Unconstrained Wild Audio**: On the 31,779-clip Fraunhofer **In-the-Wild** benchmark, all three models trained from scratch on clean ASVspoof 2019 LA (`MFCC + LCNN`, `LFCC + LCNN`, and `RawNet2`) collapse to near-random guessing (`47.01%–50.74% EER`). In stark contrast, **`XLS-R 300M + AASIST` achieves `6.35% EER` (`AUC-ROC = 0.9816`)**, confirming that large-scale multilingual self-supervised pretraining provides acoustic invariance to unseen speakers, microphones, reverberation, and recording conditions that small supervised models cannot learn from clean VCTK data alone.
2. **Complementary High-Frequency Strength on Clean Modern Azure TTS**: On the clean 16 kHz `Modern Azure TTS` benchmark, `MFCC + LCNN` fails (`53.33% EER`), whereas `LFCC + LCNN` achieves **`0.00% EER` (`AUC = 1.0000`)** and `XLS-R 300M + AASIST` achieves **`3.33% EER` (`AUC = 0.9808`, balanced error `2.50%`)**. This contrast illustrates why VoxGuard combines both perspectives: clean high-frequency linear artifacts sharply separate modern neural vocoders from bona fide studio speech, while self-supervised representations prevent collapse under wild domain shift.

---

## 4.4 Channel Distortion Robustness Stress Test

Table 4.3 measures degradation across four realistic channel impairments applied to all `71,237` ASVspoof 2019 LA Eval recordings.

**Table 4.3: Channel Robustness on ASVspoof 2019 LA Eval (EER % / min t-DCF)**

| Model | Clean (`none`) | MP3 64 kbps (`mp3_64k`) | 8 kHz Telephony (`telephony_8k`) | Noise 20 dB (`noise_20db`) | Noise 10 dB (`noise_10db`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `MFCC + LCNN` | 13.28 / 0.3128 | 15.15 / 0.2832 | 37.13 / 0.9989 | 49.33 / 0.9827 | 46.46 / 0.9494 |
| `LFCC + LCNN` | 10.47 / 0.2821 | 70.62 / 0.9970 | 53.68 / 0.9952 | 47.79 / 0.8822 | 49.26 / 0.9339 |
| `RawNet2` | **9.06** / 0.2423 | 14.82 / 0.4911 | 11.62 / 0.3787 | **29.73** / 0.6747 | **29.83** / 0.8362 |
| `XLS-R 300M + AASIST` | 11.96 / **0.1266** | **1.08 / 0.0349** | **2.99 / 0.0641** | 44.48 / **0.4857** | 55.71 / **0.6321** |

![Channel distortion EER degradation curves across all four models](../../experiments/outputs/figures/robustness_degradation.png)

**Key Robustness Findings:**
1. **Physical Vulnerability of High-Frequency Cues Under Codec & Telephony Loss**: `LFCC + LCNN` degrades dramatically under `mp3_64k` (`10.47%` → `70.62% EER`) and `telephony_8k` (`53.68% EER`). This behavior is directly explained by signal-processing physics: both 64 kbps MP3 psychoacoustic truncation and 8 kHz Nyquist band-limiting aggressively attenuate or remove the 4–8 kHz band on which LFCC relies.
2. **Self-Supervised Resilience to Compression and Telephony**: Conversely, **`XLS-R 300M + AASIST`** thrives under lossy compression and narrowband telephony, reaching **`1.08% EER` (`min t-DCF = 0.0349`, `AUC = 0.9939`)** under `mp3_64k` and **`2.99% EER` (`min t-DCF = 0.0641`, `AUC = 0.9724`)** under `telephony_8k`. Perturbing the clean studio waveforms also breaks the clean-score logit saturation tie, exposing the model's strong underlying sub-3% EER discrimination in the 0–4 kHz speech band.
3. **Unseen Additive Noise Remains a Shared Bottleneck Without Noise Augmentation**: Because all four models were trained strictly on clean ASVspoof 2019 LA without additive noise augmentation (such as RawBoost or MUSAN mixing), `20 dB` and `10 dB` white noise severely degrade every detector. `RawNet2` retains the lowest noisy EER (`29.73%` / `29.83%`), while `XLS-R 300M + AASIST` maintains the lowest noisy `min t-DCF` (`0.4857` / `0.6321`). This finding directly motivates integrating noise/codec data augmentation into future training pipelines (discussed in Chapter 5).

---

## 4.5 Efficiency and Deployment Trade-Offs

- **Lightweight Edge / Fast Attribution Path (`MFCC/LFCC + LCNN`, `RawNet2`)**: All three lightweight models occupy under `1 MB` per checkpoint (`0.25–0.81 MB`), run in **`1.1–3.0 ms`** per 4 s audio clip on GPU, and export cleanly to ONNX Runtime with maximum absolute logit discrepancy well below `1e-3` (`8.58e-6`, `3.68e-4`, and `1.43e-6`, respectively). Moreover, `LFCC + LCNN` enables real-time Grad-CAM spectrogram attribution in the interactive forensics studio.
- **High-Generalization Primary Path (`XLS-R 300M + AASIST`)**: Requires `1.20 GB` on disk and `21.86 ms` per 4 s GPU forward pass (~45× real-time on A100), delivering the decisive cross-corpus (`6.35% EER` on In-the-Wild) and codec/telephony robustness (`1.08%` / `2.99% EER`) required for real-world defense. Pairing `LFCC + LCNN` (fast high-frequency visual forensics) with `XLS-R 300M + AASIST` (robust cross-corpus verdict) gives VoxGuard both millisecond interactivity and strong generalization.
