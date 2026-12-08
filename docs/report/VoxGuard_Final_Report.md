# VoxGuard

An Explainable Audio Deepfake Detection System Combining High-Frequency Acoustic Artifacts and Self-Supervised Speech Representations

**Abstract.** Four detectors share a 16 kHz input pipeline. Two compare linear and Mel filterbanks under the same convolutional classifier. RawNet2 learns from waveforms, and XLS-R with AASIST uses pretrained speech representations. Experiments compare detection errors, tandem cost and latency on clean, out-of-domain and distorted speech. Two annotated splices illustrate how frequency attribution and local risk scores complement an utterance-level verdict.

## Contents

- [Chapter 1: Problem Statement](#chapter-1-problem-statement)
- [Chapter 2: Literature Survey](#chapter-2-literature-survey)
- [Chapter 3: System Architecture and Functionality](#chapter-3-system-architecture-and-functionality)
- [Chapter 4: Performance Evaluation](#chapter-4-performance-evaluation)
- [Chapter 5: Advantages, Disadvantages and Future Work](#chapter-5-advantages-disadvantages-and-future-work)

# Chapter 1: Problem Statement

## 1.1 Background and Motivation

Rapid advances in neural speech synthesis—spanning neural text-to-speech (TTS), zero-shot voice conversion (VC), and flow-matching acoustic models—have made synthetic human speech increasingly difficult to distinguish from bona fide recordings by ear. While these technologies benefit accessibility, dubbing, and human-computer interaction, they also introduce severe security threats to automatic speaker verification (ASV), voice banking, telephone authentication, and public-media integrity. High-profile voice-cloning fraud incidents demonstrate that even a few seconds of reference audio are sufficient to synthesize convincing impersonations.

From a speech-processing perspective, spoofing countermeasures (CMs) aim to separate genuine human utterances (*bona fide*) from synthetically generated or manipulated speech (*spoof*). However, building a detector that works reliably outside a single laboratory benchmark remains an open engineering challenge.

## 1.2 Core Technical Challenges

VoxGuard directly targets four tightly coupled limitations of conventional audio deepfake detection systems:

1. **Loss of High-Frequency Vocoder Artifacts in Standard ASR Features**:
   Classic speech recognition front-ends such as Mel-Frequency Cepstral Coefficients (MFCC) allocate dense filterbank resolution to low frequencies (below 4 kHz) where human phonetic formants dominate, while aggressively compressing the 4–8 kHz region. Yet neural vocoders and waveform reconstruction pipelines frequently leave subtle phase discontinuities, spectral smoothing, and harmonic aliasing artifacts precisely in the upper 4–8 kHz band.

2. **Cross-Corpus Generalization Failure on Modern and In-the-Wild Speech**:
   Models that achieve low Equal Error Rate (EER) on clean, studio-recorded benchmark splits such as ASVspoof 2019 Logical Access (LA) often degrade sharply when confronted with unseen neural synthesizers (e.g., commercial cloud neural TTS) or unconstrained *in-the-wild* recordings collected from podcasts, interviews, and social media with diverse microphones and acoustic environments.

3. **Vulnerability to Real-World Channel Distortions**:
   Deployed speech security systems rarely receive lossless 16 kHz studio audio. Telephony networks band-limit signals to 8 kHz (erasing the 4–8 kHz band altogether), messaging platforms apply lossy compression (e.g., 64 kbps MP3), and realistic environments introduce additive background noise (10–20 dB SNR). A practical countermeasure must be stress-tested systematically across these degradations rather than evaluated solely on clean recordings.

4. **Lack of Visual Explainability and Partial-Spoof Localization**:
   Most research classifiers output a single opaque scalar probability per utterance. In real forensic and fraud-review scenarios—particularly **partial spoofs**, where an attacker splices a short synthetic phrase (such as an altered payment amount, age, or date) into an otherwise genuine human sentence—human analysts need actionable evidence answering *which frequency regions* and *which exact time intervals* triggered the alert.

## 1.3 Project Objectives

To address these four challenges in a unified, reproducible system, **VoxGuard** sets out to achieve the following goals:

- **Progressive Four-Model Comparative Study**: Implement, train, and benchmark four architecturally progressive detectors under a strictly shared 16 kHz preprocessing pipeline on ASVspoof 2019 LA: `MFCC + LCNN`, `LFCC + LCNN`, `RawNet2`, and `Wav2Vec 2.0 (XLS-R 300M) + AASIST`.
- **Comprehensive In-Domain, Cross-Corpus, and Channel-Robustness Evaluation**: Quantify performance using official ASVspoof metrics (`EER`, legacy 2019 `min t-DCF`, `AUC-ROC`, and 4-second single-utterance inference latency) across ASVspoof 2019 LA Eval, four controlled channel distortions (`MP3 64 kbps`, `8 kHz telephony`, `20 dB` and `10 dB` additive noise), the Fraunhofer In-the-Wild benchmark, and a newly curated Azure neural TTS plus held-out human evaluation corpus.
- **Forensic Explainability**: Combine LCNN Grad-CAM spectrogram attribution, low- vs. high-frequency (0–4 kHz vs. 4–8 kHz) energy diagnostics, and sliding-window temporal risk scoring to localize partial-spoof insertions.
- **Interactive Defense-Ready Studio**: Deliver a live, reproducible web workbench supporting audio upload, live microphone capture, curated real/AI/partial-spoof presets, side-by-side four-model comparison, interactive distortion testing, and benchmark visualization.

# Chapter 2: Literature Survey

## 2.1 Acoustic Front-Ends: From Mel-Scale to Linear High-Frequency Features

Standard speech pipelines transform time-domain waveforms into short-time spectral representations via framing, windowing, and the Short-Time Fourier Transform (STFT), followed by perceptually motivated filterbank projection and Discrete Cosine Transform (DCT) decorrelation to obtain Mel-Frequency Cepstral Coefficients (MFCC) [Davis & Mermelstein, 1980].

Because human auditory perception exhibits quasi-logarithmic frequency sensitivity, the Mel scale provides fine resolution below 1 kHz and progressively broader triangular filters toward the Nyquist limit (8 kHz at a 16 kHz sampling rate). While optimal for phonetic transcription and speaker-independent ASR, this compression obscures fine-grained high-frequency spectral artifacts generated by neural vocoders and waveform upsamplers. Consequently, the anti-spoofing literature introduced **Linear-Frequency Cepstral Coefficients (LFCC)** [Sahidullah et al., 2015], which replace Mel-spaced filterbanks with linearly spaced triangular filters across the full 0–8 kHz spectrum. Retaining uniform linear resolution in the 4–8 kHz band has repeatedly proven effective at exposing neural synthesis traces that are invisible in standard MFCC features.

## 2.2 Evolution of Audio Anti-Spoofing Benchmarks

Systematic progress in audio deepfake detection has been anchored by the **ASVspoof** challenge series:

- **ASVspoof 2019 Logical Access (LA)** [Wang et al., 2020] established the modern benchmark for TTS and VC spoofing detection, providing clean 16 kHz FLAC recordings partitioned into disjoint speaker sets (`train`: 25,380 utterances across 6 known attacks `A01–A06`; `dev`: 24,844 utterances; `eval`: 71,237 utterances spanning 13 largely unseen attacks `A07–A19`). Crucially, ASVspoof 2019 introduced the **tandem Detection Cost Function (min t-DCF)** [Kinnunen et al., 2018] alongside Equal Error Rate (EER) to evaluate countermeasures in tandem with an Automatic Speaker Verification (ASV) system.
- **ASVspoof 2021** [Yamagishi et al., 2021] demonstrated that clean-trained countermeasures suffer substantial performance degradation under real telephony codecs (e.g., narrowband 8 kHz transmission) and lossy compression (MP3, AAC), motivating explicit channel-robustness stress testing.
- **In-the-Wild Audio Deepfake** [Müller et al., 2022] collected 37.9 hours of real and spoofed public speech from 58 celebrities and politicians under realistic background noise, reverberation, and recording heterogeneity, revealing a wide generalization gap between laboratory LA scores and real-world deployment.
- **PartialSpoof** [Zhang et al., 2021] highlighted that real attackers frequently splice short synthetic segments into genuine recordings rather than synthesizing entire utterances, driving research into segment-level and sliding-window localization.

## 2.3 Deep Learning Architectures for Spoofing Detection

Existing countermeasures fall into three major architectural paradigms, which directly inspire VoxGuard's four-stage progressive design:

### 2.3.1 Spectral CNN Classifiers (LCNN)
Light Convolutional Neural Networks (**LCNN**) [Wu et al., 2018; Lavrentyeva et al., 2019] became a canonical spectral baseline in ASVspoof 2019 by replacing ReLU with **Max-Feature-Map (MFM)** competitive activation. MFM splits feature channels in half and takes element-wise maxima across paired feature maps, acting as a built-in feature selector that suppresses noisy activations while keeping parameter counts below 0.5 M. Combined with LFCC, LCNN achieves strong in-domain accuracy at millisecond-level inference latency and naturally supports gradient-based spatial attribution (Grad-CAM).

### 2.3.2 End-to-End Raw-Waveform Models (RawNet2 & AASIST)
To avoid discarding phase information during STFT magnitude extraction, **RawNet2** [Tak et al., 2021] operates directly on 16 kHz raw waveforms using learnable **SincConv** band-pass filters [Ravanelli & Bengio, 2018], residual blocks with Feature Map Scaling (FMS), and a Gated Recurrent Unit (GRU) temporal aggregator. Building further on raw-waveform front-ends, **AASIST** (*Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks*) [Jung et al., 2022] models heterogeneous interactions across spectral and temporal graph nodes using graph attention layers and readout pooling, achieving strong generalization across unseen synthesis algorithms.

### 2.3.3 Self-Supervised Speech Representations (Wav2Vec 2.0 XLS-R + AASIST)
Self-supervised learning (SSL) speech encoders pretrained via contrastive or masked prediction on massive unlabeled multilingual corpora—most notably **Wav2Vec 2.0 XLS-R (300M)** [Babu et al., 2022] (pretrained on 436,000 hours of speech across 128 languages) and **WavLM** [Chen et al., 2022]—learn rich phonetic, prosodic, and acoustic representations that transfer robustly across recording conditions. Tak et al. [2022] demonstrated that fine-tuning an XLS-R 300M front-end jointly with an AASIST graph-attention backend yields dramatic EER reductions on both ASVspoof 2021 LA/DF and cross-corpus benchmarks.

## 2.4 Explainable Acoustic Forensics

In security-critical audio forensics, model interpretability is essential for human-in-the-loop verification. **Grad-CAM** [Selvaraju et al., 2017] computes gradient-weighted spatial activation maps over the final convolutional feature map of spectral CNNs (such as LFCC-LCNN), visualizing which time-frequency regions contribute most strongly to a `spoof` decision. Complementing spectral heatmaps, **sliding-window temporal scoring** evaluates overlapping sub-utterance windows (e.g., 2.0 s windows at 0.5 s hop) to produce an interpretable risk timeline capable of pinpointing spliced words inside longer bona fide speech. VoxGuard integrates both mechanisms alongside 0–4 kHz vs. 4–8 kHz band-energy diagnostics so users can inspect *what*, *where in frequency*, and *when in time* a spoofing artifact occurs.

## References

1. S. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 28, no. 4, pp. 357–366, 1980.
2. M. Sahidullah, T. Kinnunen, and C. Hanilçi, "A comparison of features for synthetic speech detection," in *Proc. Interspeech*, 2015, pp. 2087–2091.
3. T. Kinnunen et al., "t-DCF: A detection cost function for the tandem assessment of spoofing countermeasures and automatic speaker verification," in *Proc. Odyssey*, 2018.
4. X. Wu, R. He, Z. Sun, and T. Tan, "A light CNN for deep face representation with noisy labels," *IEEE TIFS*, 2018; adapted to anti-spoofing by G. Lavrentyeva et al., "STC antispoofing systems for the ASVspoof2019 challenge," in *Proc. Interspeech*, 2019.
5. X. Wang et al., "ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech," *Computer Speech & Language*, vol. 64, 2020.
6. J. Yamagishi et al., "ASVspoof 2021: Accelerating progress in spoofed and deepfake speech detection," in *Proc. ASVspoof 2021 Workshop*, 2021.
7. H. Tak, J. Patino, M. Todisco, A. Nautsch, N. Evans, and A. Larcher, "End-to-end anti-spoofing with RawNet2," in *Proc. ICASSP*, 2021, pp. 6369–6373.
8. J.-w. Jung et al., "AASIST: Audio anti-spoofing using integrated spectro-temporal graph attention networks," in *Proc. ICASSP*, 2022, pp. 6367–6371.
9. A. Babu et al., "XLS-R: Self-supervised cross-lingual speech representation learning at scale," in *Proc. Interspeech*, 2022.
10. H. Tak, M. Todisco, X. Wang, J.-w. Jung, J. Yamagishi, and N. Evans, "Automatic speaker verification spoofing and deepfake detection using Wav2Vec 2.0 and data augmentation," in *Proc. Odyssey*, 2022.
11. N. M. Müller, P. Czempin, F. Dieckmann, A. Froghyar, and K. Böttinger, "Does audio deepfake detection generalize?," in *Proc. Interspeech*, 2022.
12. L. Zhang, X. Wang, E. Cooper, J. Yamagishi, J. Patino, and N. Evans, "An initial investigation for detecting partially spoofed audio," in *Proc. Interspeech*, 2021.
13. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. ICCV*, 2017.

# Chapter 3: System Architecture and Functionality

## 3.1 From a recording to a model input

VoxGuard produces two decisions at different time scales. The recording-level verdict summarizes the four-second segment presented to the primary detector. The timeline scores overlapping windows across the complete recording. Both start from the same decoded signal, so a reader can listen to an interval in the Studio and relate its timestamps to the original utterance.

The FastAPI service accepts a file upload, a browser recording or a preset identified in the sample manifest. It decodes audio into floating-point samples, averages channels to mono and resamples to 16 kHz. Decoding preserves the recording's level. The dataset loader reads individual audio files on demand during training and evaluation. A shared windowing function takes 64,000 samples from the center for evaluation or repeats a shorter utterance from its beginning until the window is full. Training uses a seeded random crop for longer utterances.

When a user selects a distortion, the service transforms the complete waveform before extracting any windows. The telephone condition resamples to 8 kHz and back to 16 kHz. The MP3 condition performs a 64 kbps encode/decode round trip. The noise conditions add seeded Gaussian noise scaled to the signal power at the chosen signal-to-noise ratio. The response includes a playable copy of the processed recording. Changing the condition starts a new analysis of the source audio, which allows the user to compare channels without accumulating earlier transformations.

## 3.2 Four detectors with a common scoring interface

The two cepstral detectors share a light convolutional neural network (LCNN). Their front ends use a 512-point Fourier transform, a 20 ms Hann window and a 10 ms hop. Sixty triangular filters span the available 0–8 kHz range. A discrete cosine transform of the log filterbank energies yields 20 cepstral coefficients. Appending their first and second temporal differences gives 60 features per frame. MFCC spaces the filters on the Mel scale. LFCC spaces them uniformly in hertz, allocating more filters to the upper part of the spectrum. In each LCNN block, paired convolutional channels compete elementwise through a maximum operation before spatial pooling. Adaptive average pooling gives the classifier a fixed-size input.

RawNet2 learns its frequency selectivity from the waveform. Each first-layer filter has trainable cutoff frequencies that define a band-pass sinc kernel. Residual convolutional blocks pool over time and weight channels using summaries of their activations. A gated recurrent unit reads the resulting sequence. Its last output supplies the representation for the two-class classifier. This branch provides a comparison with the fixed acoustic transforms used by the LCNNs.

The fourth detector normalizes each input window and passes it through a pretrained Wav2Vec 2.0 XLS-R 300M speech encoder. The AASIST-style backend projects the hidden sequence and builds nodes along two axes: learned feature channels and time. Two graph-attention branches aggregate information within and across node types using a master node and learned pooling. The classifier combines the branch summaries by an elementwise maximum. Channel nodes describe learned dimensions, so an individual graph node has no direct frequency label in hertz.

All four detectors return logits for bona fide speech and spoofed speech, in that order. The Studio displays the spoof-class softmax probability and labels a score of at least 0.5 as spoof. The signed score used by the benchmark subtracts the spoof logit from the bona fide logit. Higher values therefore favor genuine speech. When all four detectors run, XLS-R supplies the recording-level verdict. The model comparison panel retains the other three predictions and their measured forward times.

## 3.3 Frequency attribution and time localization

For a selected LCNN, Grad-CAM differentiates the spoof logit with respect to the final convolution. Its activation map supplies temporal weights. To place the evidence on a physical frequency axis, the implementation combines these weights with positive gradient-times-input contributions at the Fourier power bins, before the cepstral transform. The display pairs this attribution with Mel and linear filterbank spectra of the same audio. It also reports the fraction of measured energy in 0–4 and 4–8 kHz. Energy measures signal power. Attribution describes the sensitivity of the selected model's score.

The timeline uses two-second windows starting every half second. Each window uses the same four-second model input rule. Its timestamps cover only the original samples. When LFCC and RawNet2 are both selected, each window takes the lower of their two spoof probabilities. A three-point smoother weights the current score twice as strongly as either neighbor. The service thresholds the smoothed score at 0.5 and merges adjoining positive regions, placing internal boundaries halfway between neighboring window centers. The chart retains the original window scores, labels their source and lets the user seek to each flagged interval. The detector receives only audio when scoring. Reference intervals are attached separately to the annotated presets.

## 3.4 Training, release and interactive deployment

Training used the ASVspoof 2019 LA training partition with seed 42 and BF16 mixed precision on an NVIDIA A100-SXM4-80GB. Development EER selected the checkpoint for each detector. The release manifest records a SHA-256 digest for each published artifact. At live startup the service verifies the selected files, reconstructs the models and exercises each with one four-second input. PyTorch supports CUDA mixed precision and CPU inference. Fixed-size ONNX exports cover the three smaller detectors. Their LCNN checkpoints remain available for gradient-based explanations.

After dependency installation and weight download, one Python command starts FastAPI and serves the bundled React Liquid Glass interface on the same port. The Studio presents recording and upload controls, preset playback, model comparisons, a spectrogram lens, a risk timeline and channel controls. A separate dashboard reads the published benchmark tables and curves. Their corpus-level metrics stay fixed as the user changes the current recording. An explicitly labeled mock mode provides deterministic examples for interface testing on machines without the trained weights.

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

**Table 4.1.** In-Domain ASVspoof 2019 LA Performance and Efficiency (Eval: 71,237 trials)

| Model | Best Epoch | Dev EER (%) | Eval EER (%) | Eval Balanced Err (%) | Eval min t-DCF | Eval AUC-ROC | 4 s Latency (ms) | Weights Size (`best.pth`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MFCC + LCNN` | 22 | 4.66 | 13.28 | 12.60 | 0.3128 | 0.9434 | 1.12 | 0.25 MB |
| `LFCC + LCNN` | 16 | 0.06 | 10.47 | 10.41 | 0.2821 | 0.9615 | 1.14 | 0.25 MB |
| `RawNet2` | 25 | 0.31 | **9.06** | 8.94 | 0.2423 | **0.9681** | 2.95 | 0.81 MB |
| `XLS-R 300M + AASIST` | 8 | **0.02** | 11.96 | **6.19** | **0.1266** | 0.8861 | 21.86 | 1204.45 MB |

![Figure 4.1. DET curves on ASVspoof 2019 LA Eval](../../experiments/outputs/figures/det_curve.png)

![Figure 4.2. ROC curves on ASVspoof 2019 LA Eval](../../experiments/outputs/figures/roc_curve.png)

**Key In-Domain Findings:**
1. **Direct Validation of the High-Frequency Linear-Resolution Hypothesis (`MFCC` vs. `LFCC`)**: Holding the LCNN architecture, checkpoint size (0.25 MB), optimizer, and seed completely identical, switching from Mel-scaled filterbanks (`MFCC`) to linear-scaled filterbanks (`LFCC`) reduces Dev EER by **4.60 percentage points** (from `4.66%` to `0.06%`) and lowers unseen-attack Eval EER by **2.81 percentage points** (`13.28%` → `10.47%`), while improving min t-DCF (`0.3128` → `0.2821`) and AUC-ROC (`0.9434` → `0.9615`) at essentially identical latency (`1.12` vs. `1.14 ms`).
2. **End-to-End Waveform Advantage (`RawNet2`)**: Operating directly on raw waveforms via learnable SincConv filters further reduces Eval EER to `9.06%` (`min t-DCF = 0.2423`, `AUC = 0.9681`) at `2.95 ms` per 4 s utterance.
3. **Self-Supervised Tandem Detection Power and Score Saturation (`XLS-R 300M + AASIST`)**: `XLS-R 300M + AASIST` achieves the lowest Dev EER (`0.02%`), the lowest Eval balanced error (`6.19%`), and by far the strongest tandem detection cost (**`min t-DCF = 0.1266`**, a **59.5% relative reduction** over `MFCC + LCNN` and **47.8%** over `RawNet2`). As visible in the DET curve, however, its clean Eval EER (`11.96%`) occurs on a steep section of the DET curve. Tied scores move together in the EER calculation. The minimum t-DCF selects a different operating point and gives a different model ranking. Establishing the effect of label smoothing would require a matched training ablation.

---

## 4.3 Cross-Corpus Generalization (In-the-Wild & Modern Azure TTS)

Table 4.2 evaluates zero-shot transfer without fine-tuning on both unconstrained real-world audio (`In-the-Wild`) and modern commercial neural TTS (`Modern Azure TTS`).

**Table 4.2.** Zero-Shot Cross-Corpus Generalization (EER % and AUC-ROC)

| Model | ASVspoof 2019 Eval EER (%) | In-the-Wild (31,779) EER (%) | In-the-Wild AUC-ROC | Modern Azure TTS (120) EER (%) | Modern Azure TTS AUC-ROC |
| --- | :---: | :---: | :---: | :---: | :---: |
| `MFCC + LCNN` | 13.28 | 47.01 | 0.5462 | 53.33 | 0.4225 |
| `LFCC + LCNN` | 10.47 | 49.21 | 0.4766 | **0.00** | **1.0000** |
| `RawNet2` | **9.06** | 50.74 | 0.4692 | 13.33 | 0.9361 |
| `XLS-R 300M + AASIST` | 11.96 (`min t-DCF 0.1266`) | **6.35** | **0.9816** | 3.33 | 0.9808 |

![Figure 4.3. Cross-corpus EER comparison across ASVspoof 2019 LA Eval, In-the-Wild, and Modern Azure TTS](../../experiments/outputs/figures/cross_corpus_eer.png)

**Key Cross-Corpus Findings:**
1. **Decisive Self-Supervised Dominance on Unconstrained Wild Audio**: On the 31,779-clip Fraunhofer **In-the-Wild** benchmark, all three models trained from scratch on clean ASVspoof 2019 LA (`MFCC + LCNN`, `LFCC + LCNN`, and `RawNet2`) collapse to near-random guessing (`47.01%–50.74% EER`). In stark contrast, **`XLS-R 300M + AASIST` achieves `6.35% EER` (`AUC-ROC = 0.9816`)**, confirming that large-scale multilingual self-supervised pretraining provides acoustic invariance to unseen speakers, microphones, reverberation, and recording conditions that small supervised models cannot learn from clean VCTK data alone.
2. **Complementary High-Frequency Strength on Clean Modern Azure TTS**: On the clean 16 kHz `Modern Azure TTS` benchmark, `MFCC + LCNN` fails (`53.33% EER`), whereas `LFCC + LCNN` achieves **`0.00% EER` (`AUC = 1.0000`)** and `XLS-R 300M + AASIST` achieves **`3.33% EER` (`AUC = 0.9808`, balanced error `2.50%`)**. This contrast illustrates why VoxGuard combines both perspectives: clean high-frequency linear artifacts sharply separate modern neural vocoders from bona fide studio speech, while self-supervised representations prevent collapse under wild domain shift.

---

## 4.4 Channel Distortion Robustness Stress Test

Table 4.3 measures degradation across four realistic channel impairments applied to all `71,237` ASVspoof 2019 LA Eval recordings.

**Table 4.3.** Channel Robustness on ASVspoof 2019 LA Eval (EER % / min t-DCF)

| Model | Clean (`none`) | MP3 64 kbps (`mp3_64k`) | 8 kHz Telephony (`telephony_8k`) | Noise 20 dB (`noise_20db`) | Noise 10 dB (`noise_10db`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `MFCC + LCNN` | 13.28 / 0.3128 | 15.15 / 0.2832 | 37.13 / 0.9989 | 49.33 / 0.9827 | 46.46 / 0.9494 |
| `LFCC + LCNN` | 10.47 / 0.2821 | 70.62 / 0.9970 | 53.68 / 0.9952 | 47.79 / 0.8822 | 49.26 / 0.9339 |
| `RawNet2` | **9.06** / 0.2423 | 14.82 / 0.4911 | 11.62 / 0.3787 | **29.73** / 0.6747 | **29.83** / 0.8362 |
| `XLS-R 300M + AASIST` | 11.96 / **0.1266** | **1.08 / 0.0349** | **2.99 / 0.0641** | 44.48 / **0.4857** | 55.71 / **0.6321** |

![Figure 4.4. Channel distortion EER degradation curves across all four models](../../experiments/outputs/figures/robustness_degradation.png)

**Key Robustness Findings:**
1. **Physical Vulnerability of High-Frequency Cues Under Codec & Telephony Loss**: `LFCC + LCNN` degrades dramatically under `mp3_64k` (`10.47%` → `70.62% EER`) and `telephony_8k` (`53.68% EER`). Resampling to 8 kHz limits the usable bandwidth to 4 kHz. MP3 also changes spectral detail. These results are consistent with the detector using channel-sensitive spectral cues.
2. **Self-Supervised Resilience to Compression and Telephony**: Conversely, **`XLS-R 300M + AASIST`** thrives under lossy compression and narrowband telephony, reaching **`1.08% EER` (`min t-DCF = 0.0349`, `AUC = 0.9939`)** under `mp3_64k` and **`2.99% EER` (`min t-DCF = 0.0641`, `AUC = 0.9724`)** under `telephony_8k`. Both channel transforms improved the measured EER on this split. Isolating the contributions of bandwidth, codec artifacts and the score distribution would require additional controls.
3. **Unseen Additive Noise Remains a Shared Bottleneck Without Noise Augmentation**: Because all four models were trained strictly on clean ASVspoof 2019 LA without additive noise augmentation (such as RawBoost or MUSAN mixing), `20 dB` and `10 dB` white noise severely degrade every detector. `RawNet2` retains the lowest noisy EER (`29.73%` / `29.83%`), while `XLS-R 300M + AASIST` maintains the lowest noisy `min t-DCF` (`0.4857` / `0.6321`). This finding directly motivates integrating noise/codec data augmentation into future training pipelines (discussed in Chapter 5).

---

## 4.5 Efficiency and Deployment Trade-Offs

- **Lightweight Edge / Fast Attribution Path (`MFCC/LFCC + LCNN`, `RawNet2`)**: All three lightweight models occupy under `1 MB` per checkpoint (`0.25–0.81 MB`), run in **`1.1–3.0 ms`** per 4 s audio clip on GPU, and export cleanly to ONNX Runtime with maximum absolute logit discrepancy well below `1e-3` (`8.58e-6`, `3.68e-4`, and `1.43e-6`, respectively). Moreover, `LFCC + LCNN` enables real-time Grad-CAM spectrogram attribution in the interactive forensics studio.
- **High-Generalization Primary Path (`XLS-R 300M + AASIST`)**: Requires `1.20 GB` on disk and `21.86 ms` per 4 s GPU forward pass on the A100 (batch one, FP32, forward pass only), delivering the decisive cross-corpus (`6.35% EER` on In-the-Wild) and codec/telephony robustness (`1.08%` / `2.99% EER`) required for real-world defense. Pairing `LFCC + LCNN` (fast high-frequency visual forensics) with `XLS-R 300M + AASIST` (robust cross-corpus verdict) gives VoxGuard both millisecond interactivity and strong generalization.

# Chapter 5: Advantages, Disadvantages and Future Work

## 5.1 Where the four representations help

The strongest detector depended on the recording conditions and the evaluation criterion. On clean ASVspoof 2019 LA evaluation speech, RawNet2 achieved the lowest equal error rate (9.06%). XLS-R with the AASIST-style head achieved the lowest minimum tandem detection cost (0.1266). EER compares misses and false alarms at the operating point where their rates meet. The tandem cost also accounts for the downstream speaker verifier and the specified error costs. A system designer choosing a model for speaker verification has a reason to examine both results.

The matched LCNNs make the frequency comparison relatively straightforward. Changing from Mel to linear filter spacing lowered clean evaluation EER from 13.28% to 10.47% with the same classifier design. The LFCC branch also separated the 120 clean Azure/human trials at the EER operating point. Those trials used three voices from one synthesis service and bona fide material from a different source. A larger collection with more synthesis families and matched recording conditions would help distinguish generator-related cues from corpus-related ones.

The cross-corpus result favored a different representation. XLS-R achieved 6.35% EER on In-the-Wild, where the three smaller models ranged from 47.01% to 50.74%. The Studio makes both acoustic and learned representations available for inspection. A reviewer can compare low- and high-band energy, LCNN attribution and an independent waveform-model score on the same signal. The experiments compare complete systems, so they leave the separate contributions of pretraining, model size and graph attention unresolved.

## 5.2 What localized evidence adds to a verdict

The two annotated presets contain a synthetic phrase within a longer recording. In live CPU inference, XLS-R assigned each recording a spoof probability below 0.003 and labeled both bona fide. The LFCC and RawNet2 timeline flagged a local interval in both recordings. Table 5.1 compares those intervals with the annotations. Intersection over union (IoU) divides the duration common to both intervals by the duration of their union, penalizing both missed speech and excess flagged speech.

**Table 5.1.** Live results on the two annotated splice presets.

| Preset | Annotated interval (s) | Flagged interval (s) | Interval IoU | XLS-R spoof probability |
| --- | ---: | ---: | ---: | ---: |
| Age splice | 1.575–3.365 | 1.75–3.25 | 0.838 | 0.00251 |
| Clause splice | 2.150–4.200 | 2.25–4.75 | 0.750 | 0.00242 |

For the age splice, the flag lay entirely inside the reference interval and covered 83.8% of it. For the clause splice, the flag covered 95.1% but extended 0.55 s beyond the edited phrase. Clicking either flag in the Studio started playback at its reported onset. This gives a reviewer a specific passage to inspect even when the primary verdict misses the edit. The Grad-CAM view identifies what influenced the LCNN on its own input window. It cannot establish a recording's origin or identify which synthesizer produced a phrase.

A two-second window can contain both genuine and altered speech. The 0.5 s hop and smoothing affect the reported edges, and requiring corroboration can suppress a genuine detection by one model. Shortening the hop would produce more scores and increase computation. Improving endpoint accuracy also requires testing different window lengths. A larger localization benchmark should vary edit length, edit position and recording channel, include unedited controls, and report false alarms per minute alongside interval overlap. Two selected presets establish that the review workflow functions. They provide little basis for estimating localization accuracy on a population.

## 5.3 Channel dependence and defensive evaluation

An 8 kHz telephone channel has a Nyquist frequency of 4 kHz. Upsampling its output to the detector's 16 kHz input rate cannot restore the upper band. LFCC EER rose from 10.47% on clean speech to 53.68% under this condition. The loss of available high-frequency information is consistent with the change. The experiment varies the channel across the entire signal and does not isolate a particular spectral artifact. Noise also affected the lower-frequency and learned representations. Even RawNet2, which performed best by EER under additive noise, recorded about 30% EER at both tested noise levels.

Training with channel augmentation and then evaluating on held-out microphones, noise recordings and codecs would test how much of that degradation is recoverable. A separate evaluation should assess score calibration at a threshold chosen on development data and held fixed across channels. The existing stress tests use predefined transformations applied equally to recordings. Robustness to an adaptive adversary who knows the detector remains unmeasured. A defensive evaluation should define that threat model, include independent held-out trials and report changes in false accepts and false rejects under a fixed decision policy.

## 5.4 Deployment cost and next measurements

The bundled Studio and SHA-verified weights make a single-port demonstration practical. The three small checkpoints each occupy less than 1 MiB. The XLS-R checkpoint occupies roughly 1.18 GiB and requires additional runtime memory for activations. On the A100 used for the benchmark, a warmed four-second FP32 forward pass averaged 1.12–2.95 ms for the smaller models and 21.86 ms for XLS-R. These measurements exclude decoding, timeline windows, attribution, transport and rendering. CPU live runs verified the interaction and produced Table 5.1. RTX 4060 FP16 timing remains pending.

A deployment trial on the target hardware should measure peak device memory and separate first-request latency, warmed single-window latency and end-to-end time with both explanations enabled. That breakdown would show whether smaller detectors, fewer overlapping windows or on-demand attribution offer the greatest benefit for interactive review.
