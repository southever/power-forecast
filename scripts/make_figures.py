"""Generate the three quantitative figures from frozen Phase 4 CSV files."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, default=Path("results/2026-08-28-results-paper/frozen"))
    parser.add_argument("--output", type=Path, default=Path("results/2026-08-28-results-paper/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(args.frozen / "final_metrics.csv")
    roc_data = pd.read_csv(args.frozen / "roc_predictions.csv")
    differences = pd.read_csv(args.frozen / "descriptive_differences.csv")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    pivot = metrics.set_index("model")[["accuracy", "f1", "roc_auc"]]
    ax = pivot.plot.bar(figsize=(7.2, 4.2), color=["#4472C4", "#ED7D31", "#70AD47"])
    ax.set_ylabel("Score"); ax.set_xlabel(""); ax.set_ylim(0, 0.7); ax.legend(ncol=3, loc="upper center")
    ax.tick_params(axis="x", rotation=0); ax.grid(axis="y", alpha=.25)
    plt.tight_layout(); plt.savefig(args.output / "metric_comparison.pdf"); plt.savefig(args.output / "metric_comparison.png", dpi=220); plt.close()

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for model in ["M2-RF", "M2-ARF", "M3-RF", "M3-ARF"]:
        fpr, tpr, _ = roc_curve(roc_data.price_direction, roc_data[f"{model}_probability"])
        auc = float(metrics.loc[metrics.model == model, "roc_auc"].iloc[0])
        ax.plot(fpr, tpr, label=f"{model} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1)); ax.legend(fontsize=8); ax.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(args.output / "roc_curves.pdf"); plt.savefig(args.output / "roc_curves.png", dpi=220); plt.close()

    selected = differences[differences.comparison.isin(["M3-RF - M2-RF", "M3-ARF - M2-ARF"])]
    plot = selected.pivot(index="metric", columns="comparison", values="difference")
    ax = plot.plot.bar(figsize=(6.5, 4.0), color=["#5B9BD5", "#FFC000"])
    ax.axhline(0, color="black", lw=1); ax.set_ylabel("Difference (M3 − M2)"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=0); ax.grid(axis="y", alpha=.25); ax.legend(title="")
    plt.tight_layout(); plt.savefig(args.output / "m3_m2_differences.pdf"); plt.savefig(args.output / "m3_m2_differences.png", dpi=220); plt.close()


if __name__ == "__main__":
    main()
