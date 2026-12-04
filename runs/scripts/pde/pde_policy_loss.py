"""Plot a snapshot of PDE policy training loss and fixed validation utility."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    baseline = json.loads((args.run / "validation_baselines.json").read_text())
    text = (args.run / "training.csv").read_text()
    # The trainer may be writing while we read; discard any unfinished last row.
    text = text[: text.rfind("\n") + 1]
    rows = list(csv.DictReader(io.StringIO(text)))
    per_epoch = cfg["steps_per_epoch"]
    complete_epochs = len(rows) // per_epoch
    loss = np.array([float(row["loss"]) for row in rows[: complete_epochs * per_epoch]])
    epoch_loss = loss.reshape(complete_epochs, per_epoch).mean(1)
    assert np.isfinite(epoch_loss).all()
    epochs = np.arange(1, complete_epochs + 1)
    validation = [row for row in rows if row["validation_utility"]]
    val_epochs = [0.0] + [int(row["step"]) / per_epoch for row in validation]
    # A newly initialized policy makes no movement and equals the stationary baseline.
    val_utility = [baseline["stationary"]["utility"]] + [
        float(row["validation_utility"]) for row in validation
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), constrained_layout=True)
    axes[0].plot(
        epochs, epoch_loss, color="#0072B2", alpha=0.35, lw=0.9, label="Epoch mean (50 updates)"
    )
    window = min(10, complete_epochs)
    smooth = np.convolve(epoch_loss, np.ones(window) / window, mode="valid")
    axes[0].plot(
        epochs[window - 1 :], smooth, color="#D55E00", lw=2, label=f"{window}-epoch moving average"
    )
    axes[0].set(
        xlabel="Epoch",
        ylabel="Training loss (lower is better)",
        title="Terminal divergence objective",
    )
    axes[0].legend()
    axes[1].plot(val_epochs, val_utility, color="#0072B2", lw=1.5, label="Learned policy")
    axes[1].axhline(
        baseline["random"]["utility"], color="#D55E00", ls="--", label="Random movements"
    )
    axes[1].axhline(
        baseline["stationary"]["utility"], color=".4", ls=":", label="Stationary sensors"
    )
    axes[1].set(
        xlabel="Epoch",
        ylabel="Validation utility (higher is better)",
        title="Fixed held-out fields, noise and trace probes",
    )
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.15)
        axis.set_xlim(0, complete_epochs)
    fig.suptitle(f"Full PDE policy run — through epoch {complete_epochs}/{cfg['epochs']}")
    fig.savefig(args.run / "loss_curve.png", dpi=170)
    fig.savefig(args.run / "loss_curve.pdf")
    plt.close(fig)
    summary = {
        "epoch": complete_epochs,
        "planned_epochs": cfg["epochs"],
        "updates": complete_epochs * per_epoch,
        "last_epoch_mean_loss": float(epoch_loss[-1]),
        "last_moving_average_loss": float(smooth[-1]),
        "latest_validation_utility": val_utility[-1],
        "random_validation_utility": baseline["random"]["utility"],
        "stationary_validation_utility": baseline["stationary"]["utility"],
    }
    (args.run / "loss_curve_snapshot.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
