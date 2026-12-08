# Local GPU handoff

Install the PyTorch build for your GPU, then install the project from the repository root:

```sh
pip install -e ".[training,evaluation]"
export VOXGUARD_DATA_DIR=/large-disk/ASVspoof2019/LA
export HF_HOME=/large-disk/huggingface
export CUDA_VISIBLE_DEVICES=0
python -m training.train --config training/configs/mfcc_lcnn.yaml --amp-dtype bf16
python -m training.train --config training/configs/lfcc_lcnn.yaml --amp-dtype bf16
python -m training.train --config training/configs/rawnet2.yaml --amp-dtype bf16
```

The LA root contains the official train/dev/eval folders and CM protocols described
in `src/voxguard/data/README.md`. Data paths are lazy; audio is decoded per item.
Use `--data-dir` / `VOXGUARD_DATA_DIR` and `--output-dir` / `VOXGUARD_OUTPUT_DIR`
to keep corpora and outputs on a large disk. GPU selection follows
`CUDA_VISIBLE_DEVICES`; the trainer uses its visible `cuda` device.

On PowerShell, assign environment variables with `$env:VOXGUARD_DATA_DIR='D:/data/LA'`
and `$env:CUDA_VISIBLE_DEVICES='0'` before the same Python commands. A100 runs
should start with `bf16`. Use `fp16` on compatible consumer GPUs or `fp32` for
CPU debugging. Tune batch size in a copied YAML for available memory; increase
`gradient_accumulation` to preserve the intended effective batch size.

Start with `--debug-fraction 0.05 --output-dir checkpoints/debug-lfcc`. The debug
subset is seeded and stratified on both train and Dev. Use the full configuration
for report results. MFCC/LFCC defaults match every hyperparameter except the
frequency scale. The LFCC comparison tests a hypothesis; its outcome comes from
the measured results.

Training uses seeded random 4 s crops; Dev uses center crops with repeat-padding.
Class weights come from training labels only. AdamW, cosine decay, gradient
clipping, AMP scaling for FP16 and Dev EER early stopping are configured in YAML.
Validation uses FP32. Worker processes are recreated each epoch so they receive
the current crop epoch. Checkpoints include optimizer/scheduler/scaler state,
PyTorch CPU/CUDA, Python and NumPy RNG states, exact configuration and architecture
metadata. NumPy restoration preserves the SSL frontend's SpecAugment sequence.

Each output directory contains `config.json`, `history.jsonl`, `best.pth` (lowest
Dev EER) and `last.pth`. Resume an interrupted run with its **original configuration**:

```sh
python -m training.train --config training/configs/lfcc_lcnn.yaml \
  --resume checkpoints/lfcc_lcnn/last.pth
python -m training.export_onnx --checkpoint checkpoints/lfcc_lcnn/best.pth \
  --output checkpoints/lfcc_lcnn/model.onnx
```

The ONNX input is float32 `waveform` with shape `[1, 64000]`, output `logits` is
`[1, 2]` in bona fide/spoof order. Apply the shared 16 kHz mono windowing before
calling it. The exporter expresses STFT as real convolutions, materializes learned
Sinc filters and uses fixed-shape adaptive pooling. These preserve the trained
model's preprocessing mathematics. It checks random, silent and tonal waveforms
against the original PyTorch model with `atol=1e-3, rtol=0`. Export is published only
after ONNX checker and ONNX Runtime pass; the adjacent JSON records hashes and
the maximum absolute logit error. XLS-R export uses its PyTorch checkpoint.

The automated CPU suite trains tiny test models on temporary synthetic signals
and checks all three ONNX exports. Full ASVspoof training, quality comparisons,
GPU timings and trained-weight publication are executed by the GPU teammate.
Keep checkpoints out of Git and publish the validated weight hashes/download URLs
after training.

For the main SSL model, install `pip install -e ".[training,evaluation,ssl]"`, set
`HF_HOME` to the large disk, then run:

```sh
python -m training.train --config training/configs/xlsr_aasist.yaml --amp-dtype bf16
```

The initial run downloads XLS-R's pretrained backbone. The convolutional feature
encoder is frozen, Transformer layers are fine-tuned with a separate learning
rate, and gradient checkpointing reduces activation memory. `freeze_backbone:
true` in a copied configuration enables a lower-memory frozen-SSL experiment.
Choose a smaller batch with accumulation for an 8 GB GPU; the supplied batch of
32 targets the teammate's A100. Record the chosen configuration with the results.
The checkpoint embeds the exact backbone configuration and resolved Hub revision,
so evaluation/restoration uses `pretrained=False` and needs no backbone download.

After publishing the four trained checkpoints, copy
`training/weights_manifest.example.json` to `training/weights_manifest.json` and
fill each HTTPS URL and lowercase SHA-256. Compute hashes with
`sha256sum checkpoints/*/best.pth` on Linux or `Get-FileHash` on PowerShell.
Then users can run:

```sh
python -m training.download_weights --manifest training/weights_manifest.json
```

The example manifest explicitly records pending publication. The downloader
rejects missing URLs/hashes, verifies streamed bytes before atomic replacement,
and reuses already verified files. No weight URL is fabricated.
