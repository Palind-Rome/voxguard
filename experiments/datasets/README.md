# Modern TTS data handoff

The checked-in `modern_tts_manifest.csv` is a **pending generation plan**, with
60 English utterances: the same 20 texts spoken by three Azure neural voices.
No generated audio or completed corpus is claimed. Voice diversity measures
variation within Azure; it does not establish generalization across synthesis
families. Additional CosyVoice/GPT-SoVITS outputs can be imported with their own
generator and source fields.

From the repository root, use the configured Speech resource's region and key:

```powershell
$env:AZURE_SPEECH_KEY='<set locally>'
$env:AZURE_SPEECH_REGION='eastus'
python -m experiments.datasets.generate_modern_tts --dry-run
python -m experiments.datasets.generate_modern_tts --limit 1
python -m experiments.datasets.generate_modern_tts
```

The dry run reports 60 requests / 4,545 text characters for the supplied plan and
performs no API call. Check the first generated clip, then run the remaining
pending trials. Requests use the [Azure Speech REST API](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/rest-text-to-speech)
and `riff-16khz-16bit-mono-pcm`. Credentials stay in environment variables; logs
and CSV record file IDs, source, voice, text, UTC creation time and SHA-256.
Successful rows become `ready`; reruns verify and skip them. HTTP failures stop
the run with the completed rows preserved. Use a voice available in your region;
edit a pending row if that resource uses a different supported voice.

For other engines, add pending rows with `generator=cosyvoice` or `gpt_sovits`,
the exact source/model reference and relative WAV path, then run:

```sh
python -m experiments.datasets.generate_modern_tts --provider import \
  --source-dir /data/generated-other-engines
```

To compute EER/AUC, combine synthetic clips with **held-out human speech**:

```sh
python -m experiments.datasets.prepare_modern_evaluation \
  --human-root /data/held-out-human --human-manifest /data/held-out-human/manifest.csv
```

The human CSV requires `file,label,speaker`, with `label=bonafide`. Choose human
recordings with language, duration and recording conditions close to the synthetic
trials, and keep human speakers disjoint from model training. The preparation tool
checks labels/checksums, converts to common 16 kHz mono and writes
`data/modern_eval/manifest.csv`. A spoof-only dataset supports attack acceptance
rates at a frozen Dev threshold; it cannot define EER or AUC on its own.

Commit the completed metadata/checksums after generation. Keep corpus audio in
ignored `data/` and share it with a persistent dataset link plus checksum.
