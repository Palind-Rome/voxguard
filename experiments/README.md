# Evaluation

Run commands from the repository root after `pip install -e ".[evaluation]"`.

```sh
python -m experiments.evaluate --checkpoint checkpoints/lfcc_lcnn/best.pth \
  --dataset asvspoof2019_eval --data-dir /data/LA --device cuda \
  --asv-rates /data/la_reference_asv_rates.json --output experiments/outputs/raw/lfcc_eval.json
python -m experiments.plot_results experiments/outputs/raw/lfcc_eval.json
```

The evaluator decodes lazily, applies channels to each full recording, then uses
the shared 16 kHz mono center-cropped/repeat-padded 4 s window. Each raw result
contains trial IDs, labels, bona fide scores, seed, precision, hardware, checkpoint
hash and timing. CSV exports contain one row per trial. Noise uses `seed + index`
so runs compare the same noise realization across models.

Scores are `logits[:, 0] - logits[:, 1]`; high scores support bona fide speech.
Labels are bona fide `0`, spoof `1`. EER is linearly interpolated between DET
operating points. Equal scores move together, making results independent of trial
order; this differs from the official script's per-trial ordering for exact ties.
The reported threshold is the nearest empirical EER threshold. `best_threshold`
minimizes balanced error on the evaluated split and is a diagnostic value.
Select deployment thresholds on Dev, then freeze them before Eval/cross-corpus tests.

min t-DCF follows the **2019 legacy** formula from the
[official ASVspoof evaluation package](https://github.com/asvspoof-challenge/2021/blob/main/eval-package/archived-package-stage-1/LA/package-stage-1/eval_metrics.py)
(`compute_tDCF_legacy`), using priors `.9405/.0095/.05` and costs `1/10/1/10`.
Supply a JSON object with `pfa`, `pmiss`, `pmiss_spoof` measured on the corresponding
reference ASV trials at a fixed ASV operating point. Without reference rates,
`min_tdcf` is JSON `null` and `tdcf_status` records the missing input. Cross-corpus
results generally report EER/AUC because their reference ASV trials are unavailable.

Latency measures batch-one FP32 forwards on device-resident 4 s inputs, after five
warmups and with CUDA synchronization. Mean, median and 95th percentile exclude
decoding, host transfer and explainability. Compare hardware and precision alongside
timings; these measurements differ from end-to-end API latency.

Plots use English labels and 300 DPI PNG output. The dashboard summary follows
`docs/api-contract.md`, includes measured cells only and carries checkpoint hashes.
The plotting tool rejects mock-mode inputs and duplicate experiment cells. Raw
score arrays stay in the ignored `outputs/raw/` directory; generated summary/tables/
figures may be committed after the full benchmark has run.

## Full matrix execution

```sh
python -m experiments.run_full_benchmark --plan
python -m experiments.run_full_benchmark --checkpoint-dir checkpoints \
  --la-root /data/LA --wild-root /data/in-the-wild \
  --modern-root data/modern_eval --modern-manifest data/modern_eval/manifest.csv \
  --asv-rates /data/la_reference_asv_rates.json --device cuda --batch-size 16
```

The plan prints 28 cells without data, weights or GPU work: four models, five
ASVspoof conditions and two clean cross-corpus tests. Execution requires all four
trained checkpoints and both classes in every corpus. Metadata-only preflight
checks all corpus paths before inference. Pending synthesis rows and changed
audio checksums are rejected. Per-cell JSON/CSV is written under `outputs/raw/`;
the completed run builds dashboard JSON, CSV tables and 300 DPI figures. An
existing run requires a new output directory or explicit `--overwrite`.

The GPU teammate executes this command after #8/#9 training and #25 data
preparation. Publish the measured summary/tables/figures with `run_config.json`;
keep corpus audio, large checkpoints and trial-level raw files outside Git.
