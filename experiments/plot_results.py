"""Render measured result files: python -m experiments.plot_results --help."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtri

from voxguard.data import DISTORTIONS

from .metrics import det_curve, summarize


def build_summary(results, output_dir):
    """Validate provenance, recompute metrics and write dashboard tables/300 DPI figures."""
    if not results:
        raise ValueError("At least one measured result is required.")
    output = Path(output_dir)
    figures = output / "figures"
    tables = output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    rows, keys = [], set()
    for result in results:
        if result.get("mode") != "live" or len(result.get("checkpoint_sha256", "")) != 64:
            raise ValueError("Every result must be live and identify its checkpoint SHA-256.")
        key = (result["model_id"], result["dataset"], result["distortion"])
        if key in keys:
            raise ValueError(f"Duplicate result cell: {key}")
        keys.add(key)
        from .metrics import ASVErrorRates

        asv = ASVErrorRates(**result["asv_error_rates"]) if result.get("asv_error_rates") else None
        computed = summarize(result["labels"], result["scores"], asv)
        row = {name: result[name] for name in (
            "model_id", "display_name", "dataset", "distortion", "latency_ms",
            "checkpoint_sha256", "device", "precision", "n_trials",
        )}
        row.update(computed)
        rows.append(row)
    clean = [r for r in results if r["dataset"] == "asvspoof2019_eval"
             and r["distortion"] == "none"]
    figure_paths = {}
    for kind in ("det", "roc"):
        if not clean:
            continue
        fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
        for result in clean:
            frr, far, _ = det_curve(result["labels"], result["scores"])
            if kind == "det":
                ax.plot(ndtri(np.clip(far, 1e-4, 1-1e-4)),
                        ndtri(np.clip(frr, 1e-4, 1-1e-4)), label=result["display_name"])
            else:
                ax.plot(far[::-1], 1-frr[::-1], label=result["display_name"])
        if kind == "det":
            ticks = np.array([0.1, 1, 5, 20, 50, 80, 95, 99])
            ax.set_xticks(ndtri(ticks/100), [f"{x:g}" for x in ticks])
            ax.set_yticks(ndtri(ticks/100), [f"{x:g}" for x in ticks])
            ax.set(xlabel="False acceptance rate (%)", ylabel="False rejection rate (%)")
        else:
            ax.set(xlabel="False acceptance rate", ylabel="True acceptance rate",
                   xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.25)
        ax.legend()
        name = f"{kind}_curve.png"
        fig.savefig(figures / name, dpi=300)
        plt.close(fig)
        figure_paths[f"{kind}_curve"] = f"/api/benchmarks/figures/{name}"
    cross = [r for r in rows if r["distortion"] == "none"]
    if cross:
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        ax.bar(range(len(cross)), [r["eer_pct"] for r in cross])
        ax.set_xticks(range(len(cross)), [f'{r["display_name"]}\n{r["dataset"]}' for r in cross],
                      rotation=30, ha="right")
        ax.set_ylabel("Equal error rate (%)")
        fig.savefig(figures / "cross_corpus_eer.png", dpi=300)
        plt.close(fig)
        figure_paths["cross_corpus"] = "/api/benchmarks/figures/cross_corpus_eer.png"
    robust = [r for r in rows if r["dataset"] == "asvspoof2019_eval"]
    if any(r["distortion"] != "none" for r in robust):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for model in sorted({r["model_id"] for r in robust}):
            selected = {r["distortion"]: r for r in robust if r["model_id"] == model}
            ax.plot(range(len(DISTORTIONS)),
                    [selected[d]["eer_pct"] if d in selected else np.nan for d in DISTORTIONS],
                    marker="o", label=next(iter(selected.values()))["display_name"])
        ax.set_xticks(range(len(DISTORTIONS)), DISTORTIONS, rotation=20)
        ax.set_ylabel("Equal error rate (%)")
        ax.legend()
        ax.grid(alpha=.25)
        fig.savefig(figures / "robustness_degradation.png", dpi=300)
        plt.close(fig)
        figure_paths["robustness_bars"] = "/api/benchmarks/figures/robustness_degradation.png"
    summary = {
        "mode": "live", "datasets": sorted({r["dataset"] for r in rows}),
        "distortions": [d for d in DISTORTIONS if any(r["distortion"] == d for r in rows)],
        "in_domain_table": [r for r in rows if r["dataset"] == "asvspoof2019_eval"
                            and r["distortion"] == "none"],
        "cross_corpus_table": [r for r in rows if r["dataset"] != "asvspoof2019_eval"
                               and r["distortion"] == "none"],
        "robustness_table": [r for r in rows if r["distortion"] != "none"],
        "figures": figure_paths,
    }
    (output / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    for key in ("in_domain_table", "cross_corpus_table", "robustness_table"):
        with (tables / f"{key}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(summary[key])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", help="JSON files from experiments.evaluate.")
    parser.add_argument("--output-dir", default="experiments/outputs")
    args = parser.parse_args()
    build_summary([json.loads(Path(p).read_text(encoding="utf-8")) for p in args.results],
                  args.output_dir)


if __name__ == "__main__":
    main()
