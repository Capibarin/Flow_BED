"""Plot spatial coverage of fresh random four-stage PDE sensor trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from flow_bed.simulators import InversePDE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("outputs/inverse_pde/sensor_coverage_50"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    # Only geometry/actions are needed; no concentration trajectories are solved.
    sim = InversePDE(mesh_resolution=4)
    torch.manual_seed(args.seed)
    displacements = sim.sample_displacements(args.trajectories)
    positions = sim.sensor_positions(displacements).numpy()
    initial = sim.initial_sensors.numpy()
    paths = np.concatenate(
        [np.broadcast_to(initial, (args.trajectories, 1, 3, 2)), positions], axis=1
    )
    bounds = sim.displacement_bounds.numpy().reshape(3, 2)
    low, high = initial - sim.n_stages * bounds, initial + sim.n_stages * bounds
    assert np.all(np.abs(np.diff(paths, axis=1)) <= bounds + 2e-7)
    assert np.all((positions >= low - 2e-7) & (positions <= high + 2e-7))
    for x0, x1, y0, y1 in sim.buildings:
        assert not np.any(
            (positions[..., 0] > x0)
            & (positions[..., 0] < x1)
            & (positions[..., 1] > y0)
            & (positions[..., 1] < y1)
        )

    colors = ["#0072B2", "#D55E00", "#009E73"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), constrained_layout=True)
    for axis in axes:
        for x0, x1, y0, y1 in sim.buildings:
            axis.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    facecolor=".75",
                    edgecolor=".4",
                    hatch="///",
                    zorder=4,
                )
            )
        for sensor, color in enumerate(colors):
            axis.add_patch(
                Rectangle(
                    low[sensor],
                    *(high[sensor] - low[sensor]),
                    fill=False,
                    edgecolor=color,
                    linestyle="--",
                    linewidth=1.3,
                    zorder=5,
                )
            )
        axis.scatter(
            initial[:, 0],
            initial[:, 1],
            marker="*",
            s=180,
            c=colors,
            edgecolors="black",
            linewidths=0.7,
            zorder=8,
        )
        axis.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="x", ylabel="y")
        axis.set_aspect("equal")
        axis.set_xticks(np.arange(0, 1.01, 0.2))
        axis.set_yticks(np.arange(0, 1.01, 0.2))

    for sensor, color in enumerate(colors):
        axes[0].add_collection(
            LineCollection(paths[:, :, sensor], colors=color, linewidths=0.7, alpha=0.18, zorder=2)
        )
        xy = positions[:, :, sensor].reshape(-1, 2)
        axes[0].scatter(
            xy[:, 0], xy[:, 1], color=color, s=11, alpha=0.55, edgecolors="none", zorder=3
        )
    axes[0].set_title(
        f"{args.trajectories} random trajectories per sensor\nDots: placements; faint lines: consecutive moves"
    )
    axes[0].grid(alpha=0.12)
    points = positions.reshape(-1, 2)
    counts, xedges, yedges = np.histogram2d(
        points[:, 0], points[:, 1], bins=50, range=[[0, 1], [0, 1]]
    )
    assert counts.sum() == args.trajectories * sim.n_stages * sim.n_sensors
    heatmap = axes[1].pcolormesh(
        xedges,
        yedges,
        np.ma.masked_equal(counts.T, 0),
        cmap="magma_r",
        norm=LogNorm(vmin=1, vmax=max(2, counts.max())),
        shading="flat",
        rasterized=True,
    )
    fig.colorbar(
        heatmap, ax=axes[1], label="Placements per 0.02 × 0.02 cell (log scale)", shrink=0.8
    )
    axes[1].set_title(
        f"Spatial visit counts: {len(points)} stage placements\nEach sensor position counted once per stage"
    )
    handles = [
        Line2D([0], [0], color=c, marker="o", markersize=4, lw=1.5, label=f"Sensor {s + 1}")
        for s, c in enumerate(colors)
    ]
    handles += [
        Line2D(
            [0],
            [0],
            color="none",
            marker="*",
            markerfacecolor=".6",
            markeredgecolor="black",
            markersize=11,
            label="Fixed initial positions",
        ),
        Line2D([0], [0], color=".3", ls="--", lw=1.3, label="Permissible regions"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False)
    fig.suptitle(
        f"Sensor-location coverage under the uniform random movement policy · seed {args.seed}"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "coverage.png", dpi=180)
    fig.savefig(args.out / "coverage.pdf")
    plt.close(fig)
    np.savez_compressed(
        args.out / "trajectories.npz",
        initial_positions=initial,
        displacements=displacements.numpy(),
        positions=positions,
        paths=paths,
        visit_counts=counts,
        x_edges=xedges,
        y_edges=yedges,
    )
    metadata = {
        "seed": args.seed,
        "trajectories": args.trajectories,
        "sensors": sim.n_sensors,
        "moves_per_sensor": sim.n_stages,
        "stage_placements": len(points),
        "initial_positions": initial.tolist(),
        "per_stage_displacement_bounds": bounds.tolist(),
        "policy": "independent uniform bounded displacement components",
        "density_weighting": "one count per (trajectory, stage, sensor); repeated readings within a stage are not counted again",
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"Saved {args.trajectories} trajectories / {len(points)} stage placements to {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
