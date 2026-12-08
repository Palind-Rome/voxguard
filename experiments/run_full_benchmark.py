"""Run the four-detector benchmark matrix using trained weights and real corpora."""

import argparse
import json
from pathlib import Path

import torch

from voxguard.data import DISTORTIONS, ASVspoof2019LA, InTheWildDataset
from voxguard.models.registry import MODEL_IDS

from .evaluate import manifest_dataset, run_evaluation
from .metrics import ASVErrorRates
from .plot_results import build_summary


def benchmark_matrix():
    """Four detectors x (five LA conditions plus two clean cross-corpus conditions)."""
    return [{"model_id": model_id, "dataset": dataset, "distortion": distortion}
            for model_id in MODEL_IDS
            for dataset in ("asvspoof2019_eval", "in_the_wild", "modern_tts")
            for distortion in (DISTORTIONS if dataset == "asvspoof2019_eval" else ["none"])]


def run_full_benchmark(config, *, dataset_factory=None, evaluator=run_evaluation):
    """Fail preflight before inference if any checkpoint or corpus is unavailable."""
    checkpoints = {model: Path(config["checkpoint_dir"]) / model / "best.pth" for model in MODEL_IDS}
    for model, path in checkpoints.items():
        if not path.is_file():
            raise FileNotFoundError(f"Train/download {model} before running the benchmark: {path}")
    if dataset_factory is None:
        datasets = {"asvspoof2019_eval": ASVspoof2019LA(config["la_root"], "eval"),
                    "in_the_wild": InTheWildDataset(config["wild_root"]),
                    "modern_tts": manifest_dataset(config["modern_root"], config["modern_manifest"])}
    else:
        datasets = dataset_factory()
    for name in ("asvspoof2019_eval", "in_the_wild", "modern_tts"):
        if name not in datasets or {r.label for r in datasets[name].records} != {0, 1}:
            raise ValueError(f"The {name} evaluation corpus requires both bonafide and spoof trials.")
        ids = [r.utterance_id for r in datasets[name].records]
        if len(ids) != len(set(ids)):
            raise ValueError(f"The {name} corpus contains duplicate utterance IDs.")
        for record in datasets[name].records:
            if not record.path.is_file():
                raise FileNotFoundError(f"Missing {name} audio: {record.path}")
    output = Path(config.get("output_dir", "experiments/outputs"))
    matrix = benchmark_matrix()
    paths = [output / "raw" / f'{cell["model_id"]}__{cell["dataset"]}__{cell["distortion"]}.json'
             for cell in matrix]
    if not config.get("overwrite", False) and any(path.exists() for path in paths):
        raise FileExistsError("Result cells already exist; choose a new output directory or --overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    asv = ASVErrorRates(**config["asv_rates"]) if config.get("asv_rates") else None
    results = []
    for cell, path in zip(matrix, paths):
        print(f'Evaluating {cell["model_id"]}: {cell["dataset"]} / {cell["distortion"]}', flush=True)
        result = evaluator(checkpoint=checkpoints[cell["model_id"]],
                           dataset=datasets[cell["dataset"]], dataset_name=cell["dataset"],
                           output=path, distortion=cell["distortion"], seed=config.get("seed", 42),
                           device=config.get("device", "cuda"), batch_size=config.get("batch_size", 16),
                           workers=config.get("workers", 4),
                           asv=asv if cell["dataset"] == "asvspoof2019_eval" else None)
        results.append(result)
    return build_summary(results, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print the matrix without loading data/weights.")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--la-root")
    parser.add_argument("--wild-root")
    parser.add_argument("--modern-root", default="data/modern_eval")
    parser.add_argument("--modern-manifest", default="data/modern_eval/manifest.csv")
    parser.add_argument("--asv-rates", help="Reference ASV error-rate JSON for ASVspoof 2019 min t-DCF.")
    parser.add_argument("--output-dir", default="experiments/outputs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(benchmark_matrix(), indent=2))
        return
    if not args.la_root or not args.wild_root:
        parser.error("--la-root and --wild-root are required for execution.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu for CPU execution.")
    config = vars(args)
    config.pop("plan")
    config["asv_rates"] = json.loads(Path(args.asv_rates).read_text()) if args.asv_rates else None
    run_full_benchmark(config)


if __name__ == "__main__":
    main()
