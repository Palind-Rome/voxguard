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
