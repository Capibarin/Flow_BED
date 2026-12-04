"""Figures of runs/scripts/evaluation/eval_flow_stages.py: how the J-bound of one fixed policy's rollouts behaves over
the stages of flow training.

(a) EIG estimates against the flow's training epoch (log axis): the J-bound with the learned prior network and with
    the analytic prior field, the plug-in eig_j, eig_div and Barber-Agakov; the sPCE (dashed) and sNMC (dotted) values
    of every L are horizontal lines, since they do not depend on the flow: the EIG of the designs lies between them.
(b), (c) the integrands J(tau) of the two J-bounds over flow time, one curve per checkpoint (colour = epoch); their
    averages over tau are the values in (a).

    python runs/scripts/figures/flow_stages_figures.py outputs/pk_flow_stages
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CURVES = {  # stages.csv column -> label
    "j_bound": "J-bound (learned prior)",
    "j_bound_gaussian": "J-bound (analytic prior)",
    "eig_j": r"plug-in $\omega\|w\|^2$",
    "eig_div": "divergence",
    "ba": "Barber-Agakov",
}


def read(path: Path) -> list[dict[str, float]]:
    with open(path) as f:
        return [{k: float(v) for k, v in row.items() if k != "checkpoint"} for row in csv.DictReader(f)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path, help="--out directory of eval_flow_stages.py")
    parser.add_argument("--out", type=Path, default=None, help="figure file (default: <directory>/flow_stages.pdf)")
    args = parser.parse_args()
    stages = read(args.directory / "stages.csv")
    refs = read(args.directory / "references.csv")
    j_tau = read(args.directory / "j_tau.csv")
    epochs = [r["epoch"] for r in stages]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axes[0]
    for key, label in CURVES.items():
        ax.plot(epochs, [r[key] for r in stages], marker="o", ms=3, label=label)
    greys = plt.cm.Greys([0.4 + 0.5 * i / max(len(refs) - 1, 1) for i in range(len(refs))])
    for ref, colour in zip(refs, greys, strict=True):
        ax.axhline(ref["spce"], ls="--", lw=1, color=colour, label=f"sPCE, L={int(ref['L'])}")
        ax.axhline(ref["snmc"], ls=":", lw=1, color=colour, label=f"sNMC, L={int(ref['L'])}")
    ax.set_xscale("log")
    ax.set_xlabel("flow training epoch (guidance)")
    ax.set_ylabel("EIG estimate [nats]")
    ax.set_title("(a) EIG estimates over flow training")
    ax.legend(fontsize=7, ncol=2)

    cmap = plt.cm.viridis
    for ax, key, title in ((axes[1], "j_learned", "(b) J(τ), learned prior"),
                           (axes[2], "j_gaussian", "(c) J(τ), analytic prior")):
        for i, epoch in enumerate(epochs):
            rows = [r for r in j_tau if r["epoch"] == epoch]
            ax.plot([r["tau"] for r in rows], [r[key] for r in rows], color=cmap(i / max(len(epochs) - 1, 1)),
                    label=f"epoch {int(epoch)}")
        ax.set_xlabel("flow time τ")
        ax.set_ylabel("J(τ) [nats]")
        ax.set_title(title)
    axes[2].legend(fontsize=7)

    fig.tight_layout()
    out = args.out or args.directory / "flow_stages.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
