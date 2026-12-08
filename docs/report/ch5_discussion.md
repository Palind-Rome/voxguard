# Chapter 5: Advantages, Disadvantages and Future Work

## 5.1 Where the four representations help

The strongest detector depended on the recording conditions and the evaluation criterion. On clean ASVspoof 2019 LA evaluation speech, RawNet2 achieved the lowest equal error rate (9.06%). XLS-R with the AASIST-style head achieved the lowest minimum tandem detection cost (0.1266). EER compares misses and false alarms at the operating point where their rates meet. The tandem cost also accounts for the downstream speaker verifier and the specified error costs. A system designer choosing a model for speaker verification has a reason to examine both results.

The matched LCNNs make the frequency comparison relatively straightforward. Changing from Mel to linear filter spacing lowered clean evaluation EER from 13.28% to 10.47% with the same classifier design. The LFCC branch also separated the 120 clean Azure/human trials at the EER operating point. Those trials used three voices from one synthesis service and bona fide material from a different source. A larger collection with more synthesis families and matched recording conditions would help distinguish generator-related cues from corpus-related ones.

The cross-corpus result favored a different representation. XLS-R achieved 6.35% EER on In-the-Wild, where the three smaller models ranged from 47.01% to 50.74%. The Studio makes both acoustic and learned representations available for inspection. A reviewer can compare low- and high-band energy, LCNN attribution and an independent waveform-model score on the same signal. The experiments compare complete systems, so they leave the separate contributions of pretraining, model size and graph attention unresolved.

## 5.2 What localized evidence adds to a verdict

The two annotated presets contain a synthetic phrase within a longer recording. In live CPU inference, XLS-R assigned each recording a spoof probability below 0.003 and labeled both bona fide. The LFCC and RawNet2 timeline flagged a local interval in both recordings. Table 5.1 compares those intervals with the annotations. Intersection over union (IoU) divides the duration common to both intervals by the duration of their union, penalizing both missed speech and excess flagged speech.

**Table 5.1. Live results on the two annotated splice presets.**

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
