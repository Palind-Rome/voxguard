# Curated demonstration audio

The source audio is provided by the dataset teammate. Copy
`samples/sample_spec.example.json` to a local specification, supply the human and
synthetic sources and measure both human replacement intervals. The example's
null timestamps require real annotations before execution.

```sh
python -m samples.build_samples --spec .local/sample_spec.json --output-dir samples
```

The builder requires 8-12 entries, at least two human clips and two partial splices,
and a WAV budget below 15 MB. It writes mono PCM16 WAV at 16 kHz and a manifest
with hashes, source provenance, durations and exact inserted intervals. Partial
examples must last 6-10 s. A 10 ms crossfade stays inside the inserted span, so
`ground_truth_spoof_intervals` covers all modified samples. Replacement length can
differ from the removed human span; the output annotation uses the inserted length.

For the payment/date examples, record a complete human sentence and synthesize
only the replacement amount/date. Cut the synthetic clip at word boundaries,
mark the human word interval, then listen for intelligibility and natural joins.
After listening, set `listening_review` to `passed` in the local specification and
rebuild. The default review status is `pending`.

The eight-entry example uses Azure TTS, two human recordings, two partial splices
and two channel distortions. CosyVoice/GPT-SoVITS can extend the pack to 10-12 clips
when available. The manifest keeps the actual generator identity for every clip.
