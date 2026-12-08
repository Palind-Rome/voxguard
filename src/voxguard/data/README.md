# Shared audio pipeline

All training, evaluation, and live inference should use this module. Files are
decoded on demand, downmixed by channel mean, and resampled to 16 kHz with an
anti-aliased polyphase filter. The loader returns `(waveform, sample_rate)`;
the waveform is a finite float32 mono tensor with shape `(samples,)`. It does
not silently normalize loudness, trim silence, or substitute failed inputs.

```python
from voxguard.data import load_audio, fixed_window, sliding_windows, apply_distortion

waveform, sample_rate = load_audio("recording.wav")
distorted = apply_distortion(waveform, "noise_10db", seed=42)
model_input = fixed_window(distorted)  # 64,000 samples, center crop or repeat pad
for window in sliding_windows(distorted):
    print(window.start_sec, window.end_sec, window.valid_samples)
```

Apply a channel transform to the complete recording before selecting windows.
This avoids independently changing noise or codec boundaries for each window.
The sliding iterator uses 2-second windows with a 0.5-second hop by default.
Its last window is repeat-padded when necessary; timestamps cover actual audio
only. It stops after the first window reaching the end of the source.

`ASVspoof2019LA(root, split)` reads the official five-column LA CM protocol.
`root` contains `ASVspoof2019_LA_cm_protocols/` and the split audio directories.
Use `protocol_path` and `audio_dir` overrides for other mounted layouts.
`InTheWildDataset(root)` reads `meta.csv` (or `metadata.csv`) with the official
`file,speaker,label` columns. Labels are **bonafide=0, spoof=1**. Dataset records
hold paths, never entire decoded corpora; missing audio fails on access.

Dataset items contain `waveform`, `label`, `sample_rate`, `utterance_id`, `path`,
`speaker_id`, and `attack_id`. For training, use `crop="random", seed=42` and
call `set_epoch(epoch)` before each epoch. Recreate workers each epoch (the
default `persistent_workers=False`) so worker copies see the updated epoch.
Dataset transforms are optional waveform callables; their randomness is the
caller's responsibility.

Transforms preserve sample count and do not mutate inputs:

- `noise_20db` / `noise_10db`: seeded Gaussian noise at measured signal-power SNR.
  `snr_db` explicitly selects a custom noise strength. Silence stays silent.
- `telephony_8k`: anti-aliased downsampling to 8 kHz and back; this models the
  specified sampling channel, not a telephone codec or a full PSTN filter.
- `mp3_64k`: real FFmpeg/libmp3lame 64 kb/s MP3 encode/decode. Use the same
  FFmpeg build for byte-identical experiment reproduction. FFmpeg is found
  on PATH or through `imageio-ffmpeg`; encoder errors are never mocked.

SoundFile decodes supported formats directly, with FFmpeg fallback for other
formats such as browser WebM. Only mono, floating-point tensors are accepted
at tensor entry points; callers must explicitly downmix multichannel tensors.
