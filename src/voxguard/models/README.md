# Detector interface

```python
import torch
from voxguard.models import build_model

model = build_model("lfcc_lcnn").eval()
waveforms = torch.randn(2, 64000)  # shared 16 kHz mono windows
logits = model(waveforms)         # (batch, 2), suitable for cross entropy
prediction = model.predict(waveforms)
print(prediction.spoof_probability, prediction.score_logit)
```

Class order is **0=bona fide, 1=spoof**, matching `voxguard.data`. The API score
is `logits[:, 0] - logits[:, 1]`: positive values favor bona fide speech.
`predict` retains gradients and the caller's train/eval state; deployment uses
`eval()` and `torch.inference_mode()`. Grad-CAM uses `eval()` with gradients.
Constructors build untrained architectures. Load a matching `state_dict` and
record the model configuration before interpreting scores as detector results.

## MFCC/LFCC + LCNN

Both frontends use the same 16 kHz input, 20 ms Hann window, 10 ms hop,
512-point FFT, 60 triangular filters, 20 orthonormal DCT-II coefficients,
pre-emphasis 0.97, and static/delta/delta-delta concatenation. Input
`(batch, 64000)` becomes `(batch, 60, 401)`. The frequency range is 0-8 kHz;
the experimental variable is Mel versus linear filter spacing.

The compact LCNN uses three convolution/MFM/pooling stages, adaptive average
pooling, dropout, and a two-class linear head. The last spatial convolution is
available as `model.gradcam_target_layer`. `forward_features` accepts extracted
cepstra for analyses that need gradients with respect to input features.

**Cepstral coefficient indices are not frequency bins.** Use
`feature_extractor.log_filterbank(waveforms)` with `filter_centers_hz` for band
plots, or `Spectrogram` with `frequencies_hz` for a linear Hz axis. A Grad-CAM
map on cepstra needs an explicit interpretation before labeling it in Hz.
Linear filter spacing allocates more filters to 4-8 kHz than matched Mel
spacing; discrimination gains are measured in the training/evaluation issues.

## RawNet2

The compact waveform implementation contains learnable Sinc band-pass filters,
six residual blocks with filter-wise feature-map scaling, a GRU, and a two-class
head. Defaults use 32 Sinc filters and GRU hidden size 128. Channel widths,
filter count, and kernel size are configurable and belong in saved configs.
Its reference-based architecture has its own checkpoint layout. RawNet2 uses
sliding-window explanations; requesting a Grad-CAM target raises an error.

## Registry

`MODEL_IDS` declares `mfcc_lcnn`, `lfcc_lcnn`, `rawnet2`, and `xlsr_aasist`.
The first three are available in issue #2. Building `xlsr_aasist` requires the
implementation delivered by issue #9; until then the registry raises an explicit
error. Registry construction never downloads weights or returns simulated scores.

## References

- X. Huang, A. Acero, H.-W. Hon. *Spoken Language Processing*. Prentice Hall, 2001.
- G. Lavrentyeva et al. *Audio Replay Attack Detection with Deep Learning
  Frameworks*. Interspeech 2017. https://doi.org/10.21437/Interspeech.2017-360
- X. Wang, J. Yamagishi. *A Comparative Study on Recent Neural Spoofing
  Countermeasures for Synthetic Speech Detection*. Interspeech 2021.
  https://www.isca-archive.org/interspeech_2021/wang21fa_interspeech.html
- H. Tak et al. *End-to-end anti-spoofing with RawNet2*. ICASSP 2021.
  https://arxiv.org/abs/2011.01108
- M. Ravanelli, Y. Bengio. *Speaker Recognition from Raw Waveform with SincNet*.
  SLT 2018. https://arxiv.org/abs/1808.00158
# XLS-R graph detector

`xlsr_aasist` uses the Hugging Face `facebook/wav2vec2-xls-r-300m` frontend
from Babu et al. (Interspeech 2022), following the SSL anti-spoofing direction of
Tak et al. (Odyssey 2022). Its compact graph head independently implements
the heterogeneous graph principles introduced by Jung et al. (ICASSP 2022):
type-specific spectral/temporal projections, pair-product edge attention,
master nodes, gated graph pooling, two graph branches and maximum competition.
The projected SSL channels form a latent axis; they have no physical Hz labels.

This adaptation uses 128 projected channels, a configurable 2D convolutional
encoder, a fixed latent/time node grid, LayerNorm and a five-part max/mean/master
readout. Its architecture and state keys differ from the authors' reference code.
Published AASIST performance numbers refer to their experiments; VoxGuard's
accuracy is measured after training this implementation.

References: [Jung et al.](https://arxiv.org/abs/2110.01200),
[Tak et al.](https://www.isca-archive.org/odyssey_2022/tak22_odyssey.html),
[Babu et al.](https://www.isca-archive.org/interspeech_2022/babu22_interspeech.html),
[official SSL anti-spoofing implementation](https://github.com/TakHemlata/SSL_Anti-spoofing).

