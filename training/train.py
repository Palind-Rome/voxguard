"""Train locally: python -m training.train --config training/configs/lfcc_lcnn.yaml."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from experiments.evaluate import evaluate, load_detector
from experiments.metrics import summarize
from voxguard.data import ASVspoof2019LA, AudioDataset
from voxguard.models import build_model


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def capture_rng_state():
    """Serialize every RNG used by dropout, SSL SpecAugment and worker seeding."""
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "numpy": {"algorithm": algorithm, "keys": keys.tolist(), "position": position,
                      "has_gauss": has_gauss, "cached_gaussian": cached},
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng_state(state, device):
    torch.set_rng_state(state["torch"].cpu())
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy["algorithm"], np.array(numpy["keys"], dtype=np.uint32),
                         numpy["position"], numpy["has_gauss"], numpy["cached_gaussian"]))
    if torch.device(device).type == "cuda":
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def stratified_subset(dataset, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError("Debug fraction must be in (0, 1].")
    rng = np.random.default_rng(seed)
    records = []
    for label in (0, 1):
        group = [r for r in dataset.records if r.label == label]
        if not group:
            raise ValueError("Training and validation require both classes.")
        indices = rng.permutation(len(group))[:max(1, math.ceil(len(group) * fraction))]
        records.extend(group[i] for i in indices)
    return AudioDataset(records, crop=dataset.crop, seed=seed)


def amp_settings(device, dtype):
    if dtype not in {"bf16", "fp16", "fp32"}:
        raise ValueError("AMP dtype must be bf16, fp16 or fp32.")
    device = torch.device(device)
    if device.type != "cuda" and dtype != "fp32":
        raise ValueError("Select --amp-dtype fp32 for CPU training.")
    if dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support BF16; select fp16 or fp32.")
    return dtype != "fp32", torch.bfloat16 if dtype == "bf16" else torch.float16


def optimizer_for(model, config):
    lr = config["learning_rate"]
    backbone = getattr(model, "backbone", None)
    backbone_ids = {id(p) for p in backbone.parameters()} if backbone else set()
    groups = [{"params": [p for p in model.parameters() if p.requires_grad
                           and id(p) not in backbone_ids], "lr": lr}]
    if backbone:
        parameters = [p for p in backbone.parameters() if p.requires_grad]
        if parameters:
            groups.append({"params": parameters, "lr": config.get("backbone_learning_rate", lr)})
    return torch.optim.AdamW(groups, weight_decay=config.get("weight_decay", .0001))


def save_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(config, *, train_dataset=None, dev_dataset=None, resume=None):
    """Run epochs; dependency injection supports small, offline CPU integration tests."""
    config = copy.deepcopy(config)
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = torch.device(config.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu --amp-dtype fp32 for debugging.")
    enabled, amp_dtype = amp_settings(device, config.get("amp_dtype", "bf16"))
    epochs = int(config["epochs"])
    if epochs < 1 or config["batch_size"] < 1 or config.get("gradient_accumulation", 1) < 1:
        raise ValueError("Epochs, batch size and accumulation must be positive.")
    if train_dataset is None:
        train_dataset = ASVspoof2019LA(config["data_dir"], "train", crop="random", seed=seed)
    if dev_dataset is None:
        dev_dataset = ASVspoof2019LA(config["data_dir"], "dev", crop="center", seed=seed)
    fraction = config.get("debug_fraction", 1.)
    train_dataset = stratified_subset(train_dataset, fraction, seed)
    dev_dataset = stratified_subset(dev_dataset, fraction, seed)
    overlap = {r.utterance_id for r in train_dataset.records} & {
        r.utterance_id for r in dev_dataset.records}
    if overlap:
        raise ValueError("Train/Dev utterance IDs overlap; use official disjoint splits.")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "history.jsonl").exists() and not resume:
        raise FileExistsError("Output contains an existing run; use --resume or a new output directory.")
    workers = int(config.get("workers", 0))
    model_kwargs = config.get("model_kwargs", {})
    start_epoch, best_eer, bad_epochs = 0, float("inf"), 0
    if resume:
        model, restored = load_detector(resume, device)
        if (restored["model_id"] != config["model_id"] or restored["config"] != config):
            raise ValueError("Resume requires the original model and training configuration.")
        start_epoch = restored["epoch"] + 1
        best_eer, bad_epochs = restored["best_dev_eer_pct"], restored["bad_epochs"]
    else:
        model = build_model(config["model_id"], **model_kwargs).to(device)
    optimizer = optimizer_for(model, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=enabled and amp_dtype == torch.float16)
    if resume:
        optimizer.load_state_dict(restored["optimizer_state_dict"])
        scheduler.load_state_dict(restored["scheduler_state_dict"])
        scaler.load_state_dict(restored["scaler_state_dict"])
        restore_rng_state(restored["rng_state"], device)
    labels = torch.tensor([r.label for r in train_dataset.records])
    counts = torch.bincount(labels, minlength=2).float()
    weights = (len(labels) / (2 * counts)).to(device) if config.get("weighted_ce", True) else None
    criterion = nn.CrossEntropyLoss(weight=weights,
                                    label_smoothing=config.get("label_smoothing", 0.))
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for epoch in range(start_epoch, epochs):
        start = time.perf_counter()
        train_dataset.set_epoch(epoch)
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True,
                            num_workers=workers, worker_init_fn=seed_worker, generator=generator,
                            persistent_workers=False, pin_memory=device.type == "cuda")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total, n_seen = 0., 0
        accumulation = config.get("gradient_accumulation", 1)
        for step, batch in enumerate(loader):
            waveform, target = batch["waveform"].to(device), batch["label"].to(device)
            # Normalize the last partial accumulation group by its actual number of batches.
            group_size = min(accumulation, len(loader) - (step // accumulation) * accumulation)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=enabled):
                loss = criterion(model(waveform), target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, step {step}.")
            scaler.scale(loss / group_size).backward()
            if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.get("gradient_clip", 5.))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_total += float(loss.detach()) * len(target)
            n_seen += len(target)
        dev_labels, scores, _ = evaluate(model, dev_dataset, device=device,
                                         batch_size=config["batch_size"], workers=workers)
        metrics = summarize(dev_labels, scores)
        improved = metrics["eer_pct"] < best_eer
        best_eer = min(best_eer, metrics["eer_pct"])
        bad_epochs = 0 if improved else bad_epochs + 1
        scheduler.step()
        row = {"epoch": epoch, "train_loss": loss_total/n_seen, **metrics,
               "best_dev_eer_pct": best_eer, "epoch_sec": time.perf_counter() - start,
               "device": str(device), "hardware": hardware, "amp_dtype": config["amp_dtype"],
               "seed": seed, "n_train": len(train_dataset), "n_dev": len(dev_dataset),
               "learning_rates": scheduler.get_last_lr(), "debug_fraction": fraction}
        checkpoint_kwargs = model.checkpoint_kwargs() if hasattr(model, "checkpoint_kwargs") else model_kwargs
        state = {"format_version": 2, "model_id": config["model_id"],
                 "model_kwargs": checkpoint_kwargs, "model_state_dict": model.state_dict(),
                 "epoch": epoch, "config": config, "best_dev_eer_pct": best_eer,
                 "bad_epochs": bad_epochs, "dev_metrics": metrics,
                 "optimizer_state_dict": optimizer.state_dict(),
                 "scheduler_state_dict": scheduler.state_dict(),
                 "scaler_state_dict": scaler.state_dict(), "rng_state": capture_rng_state()}
        save_checkpoint(output / "last.pth", state)
        if improved:
            save_checkpoint(output / "best.pth", state)
        with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
        if bad_epochs >= config.get("patience", 8):
            break
    return output / "best.pth"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", default=os.getenv("VOXGUARD_DATA_DIR"))
    parser.add_argument("--output-dir", default=os.getenv("VOXGUARD_OUTPUT_DIR"))
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", help="Device within CUDA_VISIBLE_DEVICES, e.g. cuda or cpu.")
    parser.add_argument("--debug-fraction", type=float, help="Use 0.05 for a stratified 5%% debug run.")
    parser.add_argument("--resume", help="Resume last.pth with the original configuration.")
    args = parser.parse_args()
    with Path(args.config).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for key in ("data_dir", "output_dir", "amp_dtype", "device", "debug_fraction"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if not config.get("data_dir"):
        parser.error("Supply --data-dir or VOXGUARD_DATA_DIR with the ASVspoof LA root.")
    train(config, resume=args.resume)


if __name__ == "__main__":
    main()
