# Modern TTS Cross-Corpus Dataset & Provenance

## Completed Azure TTS + Held-Out Human Evaluation Set (`modern-tts-v1`)

The checked-in [`modern_tts_manifest.csv`](modern_tts_manifest.csv) now records **60 completed, SHA-256-verified** English utterances synthesized with **Microsoft Azure Speech neural TTS** (`region: eastasia`, output format `riff-16khz-16bit-mono-pcm`):

- **Synthesis family**: Azure neural TTS (single synthesis family; report results explicitly as *Azure TTS*, not multi-family TTS generalization).
- **Voices**: `en-US-JennyNeural` (20 clips), `en-US-GuyNeural` (20 clips), `en-US-AriaNeural` (20 clips), covering 20 shared English sentences (4,545 characters total).
- **Held-out human references** ([`held_out_human_manifest.csv`](held_out_human_manifest.csv)): 60 bona fide English recordings across 17 distinct speakers from **OpenSLR LibriSpeech `test-clean`** (CC BY 4.0, 16 kHz mono, 3.3–9.1 s), keeping speakers strictly disjoint from ASVspoof 2019 LA (VCTK).
- **Pending additional synthesis families**: `CosyVoice` and `GPT-SoVITS` clips are not yet included in `modern-tts-v1` and remain optional extensions via `--provider import`.

### Persistent Download & Verification

Raw corpus audio is excluded from Git and distributed via GitHub Releases:

- **Download URL**: `https://github.com/Palind-Rome/voxguard/releases/download/modern-tts-v1/voxguard-modern-tts-eval-v1.tar.gz`
- **Archive SHA-256**: `8fd1746a1d8a064f37b7e2c62383e862fe1d17f659a0bff0199feec8893a5e22`

Unpack into the ignored `data/` directory from the repository root:

```sh
mkdir -p data
curl -L -o data/voxguard-modern-tts-eval-v1.tar.gz \
  https://github.com/Palind-Rome/voxguard/releases/download/modern-tts-v1/voxguard-modern-tts-eval-v1.tar.gz
echo "8fd1746a1d8a064f37b7e2c62383e862fe1d17f659a0bff0199feec8893a5e22  data/voxguard-modern-tts-eval-v1.tar.gz" | sha256sum -c -
tar -xzf data/voxguard-modern-tts-eval-v1.tar.gz -C data
```

This populates:
- `data/modern_tts/` (60 verified Azure TTS 16 kHz WAVs)
- `data/held-out-human/` (60 LibriSpeech `test-clean` 16 kHz WAVs + `manifest.csv`)
- `data/modern_eval/` (120 balanced 16 kHz WAVs — 60 `spoof` + 60 `bonafide` — with `manifest.csv` ready for EER/AUC evaluation in `#11`)

---

## Re-Running Synthesis or Importing Additional Engines

Credentials are always supplied via local environment variables (`AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`) and never committed:

```sh
export AZURE_SPEECH_KEY='<set locally>'
export AZURE_SPEECH_REGION='eastasia'
python -m experiments.datasets.generate_modern_tts --dry-run
python -m experiments.datasets.generate_modern_tts
```

Successful rows (`status=ready`) are verified by SHA-256 and skipped on reruns.

To import additional `CosyVoice` or `GPT-SoVITS` clips later, append pending rows with `generator=cosyvoice` or `gpt_sovits`, exact model/source provenance, and relative WAV paths, then run:

```sh
python -m experiments.datasets.generate_modern_tts --provider import \
  --source-dir /data/generated-other-engines
python -m experiments.datasets.prepare_modern_evaluation \
  --human-root data/held-out-human \
  --human-manifest data/held-out-human/manifest.csv \
  --output-dir data/modern_eval
```
