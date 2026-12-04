"""Lower bounds on the EIG of one fixed policy's designs over the stages of flow training, against the flow-free
sPCE (lower) and sNMC (upper) references for each number of contrastive samples L
(output of runs/scripts/evaluation/eval_flow_stages.py).

Left: all stages. Right: the late stages, zoomed in on the reference bracket, with a key of the references and their values.
The J-bound is drawn with the learned prior network (line) and with the analytic N(0, I) prior field (open markers);
the divergence estimate -E[div w] (no bound: it can lie on either side of the EIG) is shown for comparison.

    python runs/scripts/figures/flow_stages_bounds.py outputs/pk_flow_stages
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 (validated: worst CVD ΔE 12.6)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def read(path: Path) -> list[dict[str, float]]:
    with open(path) as f:
        return [{k: float(v) for k, v in row.items() if k != "checkpoint"} for row in csv.DictReader(f)]


def style(ax) -> None:
    ax.set_xscale("log")
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT, labelsize=9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path, help="--out directory of eval_flow_stages.py")
    parser.add_argument("--zoom-from", type=float, default=150, help="first epoch of the zoomed panel")
    parser.add_argument("--out", type=Path, default=None, help="figure file (default: <directory>/flow_stages_bounds.pdf)")
    args = parser.parse_args()
    stages = read(args.directory / "stages.csv")
    refs = sorted(read(args.directory / "references.csv"), key=lambda r: r["L"])
    epochs = [r["epoch"] for r in stages]
    # references: darker = more contrastive samples (tighter)
    shades = [plt.cm.Greys(0.35 + 0.55 * i / max(len(refs) - 1, 1)) for i in range(len(refs))]
    tightest = refs[-1]

    fig, (full, zoom) = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
    late = [r for r in stages if r["epoch"] >= args.zoom_from]
    zoom_x = (args.zoom_from / 1.15, epochs[-1] * 1.25)  # data range of the zoomed panel; labels to the right of it
    for ax, rows, (x0, x1) in ((full, stages, (epochs[0] / 1.3, epochs[-1] * 1.3)), (zoom, late, zoom_x)):
        style(ax)
        ax.fill_between([x0, x1], tightest["spce"], tightest["snmc"], color=GRID, alpha=0.6, lw=0, zorder=0)
        for ref, shade in zip(refs, shades, strict=True):
            ax.hlines(ref["spce"], x0, x1, color=shade, ls=(0, (5, 3)), lw=1.1, zorder=1)
            ax.hlines(ref["snmc"], x0, x1, color=shade, ls=(0, (1, 2)), lw=1.3, zorder=1)
        x = [r["epoch"] for r in rows]
        ax.plot(x, [r["eig_div"] for r in rows], color=AQUA, lw=1.6, ls=(0, (6, 2, 1.5, 2)), marker="s", ms=4,
                mec="white", mew=0.8, zorder=2, label="divergence −E[div w] (not a bound)")
        ax.plot(x, [r["ba"] for r in rows], color=ORANGE, lw=2, marker="o", ms=4.5, zorder=3,
                mec="white", mew=1, label="Barber–Agakov")
        ax.plot(x, [r["j_bound"] for r in rows], color=BLUE, lw=2, marker="o", ms=4.5, zorder=4,
                mec="white", mew=1, label="J-bound (learned prior)")
        ax.plot(x, [r["j_bound_gaussian"] for r in rows], ls="none", marker="o", ms=8, mfc="none",
                mec=BLUE, mew=1.1, zorder=5, label="J-bound (analytic prior)")
        ax.set_xlabel("flow training epoch", color=TEXT, fontsize=10)
    full.set_xlim(epochs[0] / 1.3, epochs[-1] * 1.3)

    full.set_ylabel("EIG estimate [nats]", color=TEXT, fontsize=10)
    full.set_title("All stages", color=TEXT, fontsize=11, loc="left")
    full.xaxis.set_major_locator(FixedLocator([1, 10, 100]))
    full.set_xticklabels(["1", "10", "100"])
    full.xaxis.set_minor_locator(NullLocator())

    values = [v for r in late for v in (r["j_bound"], r["ba"], r["j_bound_gaussian"], r["eig_div"])]
    values += [v for r in refs for v in (r["spce"], r["snmc"])]
    pad = 0.04 * (max(values) - min(values))
    zoom.set_ylim(min(values) - pad, max(values) + pad)
    zoom.set_xlim(*zoom_x)
    ticks = [e for e in epochs if e >= args.zoom_from]
    zoom.xaxis.set_major_locator(FixedLocator(ticks))
    zoom.set_xticklabels([f"{int(e)}" for e in ticks])
    zoom.xaxis.set_minor_locator(NullLocator())
    zoom.set_title(f"Epochs ≥ {int(args.zoom_from)}, against the sPCE / sNMC references", color=TEXT, fontsize=11,
                   loc="left")
    # key of the references right of the panel, in the order of their values (top = largest)
    entries = sorted([(r["snmc"], "sNMC", r, shade) for r, shade in zip(refs, shades, strict=True)]
                     + [(r["spce"], "sPCE", r, shade) for r, shade in zip(refs, shades, strict=True)],
                     key=lambda e: -e[0])
    key_handles = [plt.Line2D([], [], color=shade, lw=1.3, ls=(0, (1, 2)) if kind == "sNMC" else (0, (5, 3)))
                   for _, kind, _, shade in entries]
    key_labels = [f"{kind}  L = {int(r['L']):>5d}   {value:.3f}" for value, kind, r, _ in entries]
    zoom.legend(key_handles, key_labels, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5,
                frameon=False, labelcolor=TEXT, handlelength=2.6, prop={"family": "monospace", "size": 7.5},
                title="references [nats]", title_fontsize=8)
    # reference keys for the left panel
    handles, labels = full.get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=TEXT_2, ls=(0, (5, 3)), lw=1.1),
                plt.Line2D([], [], color=TEXT_2, ls=(0, (1, 2)), lw=1.3),
                plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.6, lw=0)]
    labels += ["sPCE (lower), darker = larger L", "sNMC (upper), darker = larger L",
               f"EIG bracket, L={int(tightest['L'])}"]
    full.legend(handles, labels, loc="lower right", fontsize=8, frameon=False, labelcolor=TEXT)

    fig.tight_layout()
    out = args.out or args.directory / "flow_stages_bounds.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"saved {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
