"""Plot posterior continuation loss and held-out terminal-history score losses."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    with (args.run / "training.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    steps_per_epoch = cfg["steps_per_epoch"]
    epochs = len(rows) // steps_per_epoch
    loss = np.array([float(row["loss"]) for row in rows[: epochs * steps_per_epoch]])
    epoch_loss = loss.reshape(epochs, steps_per_epoch).mean(1)
    validation = json.loads((args.run / "validation.json").read_text())
    val_epochs = np.array([row["step"] / steps_per_epoch for row in validation])
    assert np.isfinite(epoch_loss).all()
    window = min(10, epochs)
    smooth = np.convolve(epoch_loss, np.ones(window) / window, mode="valid")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    axes[0].plot(
        np.arange(1, epochs + 1), epoch_loss, color="#0072B2", alpha=0.3, lw=0.9,
        label=f"Epoch mean ({steps_per_epoch} updates)",
    )
    axes[0].plot(
        np.arange(window, epochs + 1), smooth, color="#0072B2", lw=2,
        label=f"{window}-epoch moving average",
    )
    axes[0].set(title="Training: mixed history lengths", ylabel="Denoising score loss")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    summary = {
        "epochs": epochs,
        "updates": epochs * steps_per_epoch,
        "first_10_epoch_mean_training_loss": float(epoch_loss[:10].mean()),
        "last_10_epoch_mean_training_loss": float(epoch_loss[-10:].mean()),
    }
    for ax, name, title, color in zip(
        axes[1:], ("policy", "random"),
        ("Held-out: learned-policy histories", "Held-out: random histories"),
        ("#0072B2", "#D55E00"),
    ):
        values = np.array([row[f"{name}_full_score_loss"] for row in validation])
        assert np.isfinite(values).all()
        reduction = 100 * (1 - values[-1] / values[0])
        ax.plot(val_epochs, values, color=color, lw=1.7, marker="o", markersize=2.5)
        ax.axhline(values[0], color=".55", linestyle="--", lw=1, label="Before continuation")
        ax.set(title=title, ylabel="Score loss at 57 readings")
        ax.text(
            0.98, 0.88, f"{values[0]:.4f} → {values[-1]:.4f}\n{reduction:.2f}% lower",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        summary[name] = {
            "initial_full_history_score_loss": float(values[0]),
            "final_full_history_score_loss": float(values[-1]),
            "reduction_percent": float(reduction),
        }
    for ax in axes:
        ax.set(xlabel="Additional posterior epoch", xlim=(0, epochs))
        ax.grid(alpha=0.18)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Posterior continuation · {epochs} epochs / {epochs * steps_per_epoch:,} updates\n"
        "Training: 50% learned-policy and 50% random histories · lower loss is better",
        fontsize=13,
    )
    fig.supxlabel("Validation uses fixed held-out fields and noise, with four flow-bridge draws per field.", fontsize=9)
    fig.savefig(args.run / "loss_curve.png", dpi=180)
    fig.savefig(args.run / "loss_curve.pdf")
    plt.close(fig)
    (args.run / "loss_curve_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
