"""Plot four fresh prior fields and their learned, observation-driven sensor paths."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from flow_bed.models.pde_policy import PDEPolicy
from flow_bed.pipeline.pde_policy import load_pde_flow, rollout_pde

COLORS = ("#0072B2", "#D55E00", "#009E73")


def decorate_domain(ax, buildings, initial, bounds, *, regions=True):
    for x0, x1, y0, y1 in buildings:
        ax.add_patch(
            Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                facecolor="#d5d8dd", edgecolor="#656d78", hatch="///", zorder=4,
            )
        )
    if regions:
        for origin, radius, color in zip(initial, bounds, COLORS):
            ax.add_patch(
                Rectangle(
                    origin - radius, *(2 * radius), fill=False,
                    edgecolor=color, linestyle="--", linewidth=0.9, alpha=0.5,
                )
            )
    ax.set(xlim=(-0.025, 1.025), ylim=(-0.025, 1.025), xlabel="x", ylabel="y")
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.spines[["top", "right"]].set_visible(False)


def draw_sensor_paths(ax, paths):
    """Draw one episode with the same colors, starts, arrows and stage labels."""
    label_offsets = (
        ((10, -11), (-13, 11), (0, 13), (14, 0)),
        ((8, 13), (13, 2), (0, -14), (-13, 5)),
        ((-7, -14), (0, 16), (14, -12), (-13, 17)),
    )
    for sensor, color in enumerate(COLORS):
        xy = paths[:, sensor]
        ax.plot(
            xy[:, 0], xy[:, 1], color=color, linewidth=2.2, zorder=6,
            path_effects=[patheffects.withStroke(linewidth=3.8, foreground="white")],
        )
        for start, stop in pairwise(xy):
            if np.linalg.norm(stop - start) > 0.025:
                mid = start + 0.6 * (stop - start)
                ax.annotate(
                    "", xy=mid, xytext=mid - 0.12 * (stop - start),
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4},
                    zorder=7,
                )
        ax.scatter(
            xy[0, 0], xy[0, 1], marker="*", s=190, color=color,
            edgecolor="black", linewidth=0.8, zorder=10,
        )
        for stage, point in enumerate(xy[1:], 1):
            ax.scatter(*point, s=30, color=color, edgecolor="white", linewidth=0.7, zorder=8)
            ax.annotate(
                str(stage), xy=point, xytext=label_offsets[sensor][stage - 1],
                textcoords="offset points", color=color, weight="bold", fontsize=8,
                ha="center", va="center", zorder=11,
                bbox={"boxstyle": "circle,pad=0.16", "fc": "white", "ec": color, "lw": 0.7},
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6},
            )


def plot_examples(out, arrays, metadata):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.facecolor": "white"})
    initial = arrays["initial_positions"]
    bounds = arrays["per_stage_displacement_bounds"] * 4
    paths = arrays["paths"]
    fields = arrays["m"]
    triangulation = mtri.Triangulation(*arrays["points"], arrays["triangles"].T)
    cmap = LinearSegmentedColormap.from_list("field_gray", ["#ffffff", "#a5afbc"])
    norm = Normalize(float(fields.min()), float(fields.max()))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 11), layout="constrained")
    for case, ax in enumerate(axes.flat):
        field = ax.tripcolor(
            triangulation, fields[case], shading="gouraud", cmap=cmap, norm=norm,
            rasterized=True,
        )
        decorate_domain(ax, metadata["buildings"], initial, bounds)
        draw_sensor_paths(ax, paths[case])
        ax.set_title(f"Example {case + 1}: independent prior field", loc="left", pad=9)
    fig.colorbar(field, ax=axes, label="True prior field m(x), shared scale", shrink=0.76, pad=0.02)
    handles = [
        Line2D([0], [0], color=color, marker="o", linewidth=2, label=f"Sensor {i + 1}")
        for i, color in enumerate(COLORS)
    ]
    handles += [
        Line2D([0], [0], color="none", marker="*", markerfacecolor=".5",
               markeredgecolor="black", markersize=12, label="Start"),
        Line2D([0], [0], color=".5", linestyle="--", label="Reachable regions"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False)
    policy_label = "Validation-best policy" if metadata.get("policy_selection") == "validation-best" else "Policy"
    fig.suptitle(
        "Learned sensor movements on four different prior samples\n"
        f"{policy_label}: epoch {metadata['epoch']} / {metadata['step']:,} updates · "
        "exploration off · 1–4 mark successive placements",
        fontsize=14,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"four_examples.{suffix}", dpi=180)
    plt.close(fig)

    # Shared axes make even small differences between the four paths visible.
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.5), layout="constrained")
    styles = ("-", "--", "-.", ":")
    markers = ("o", "s", "^", "D")
    for sensor, ax in enumerate(axes):
        decorate_domain(ax, metadata["buildings"], initial, bounds, regions=False)
        for case, (style, marker) in enumerate(zip(styles, markers)):
            xy = paths[case, :, sensor]
            ax.plot(
                xy[:, 0], xy[:, 1], color=COLORS[sensor], linestyle=style,
                marker=marker, markersize=5, markerfacecolor="white", linewidth=1.5,
                label=f"Example {case + 1}", alpha=0.85,
            )
        ax.scatter(*initial[sensor], marker="*", s=140, color=COLORS[sensor], ec="black", zorder=8)
        low = np.minimum(paths[:, :, sensor].min((0, 1)), initial[sensor]) - 0.035
        high = np.maximum(paths[:, :, sensor].max((0, 1)), initial[sensor]) + 0.035
        span = float((high - low).max())
        low = np.clip((low + high) / 2 - span / 2, 0, 1 - span)
        high = low + span
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_title(f"Sensor {sensor + 1}", loc="left")
        ax.grid(alpha=0.15)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("Zoomed comparison of the four paths, one panel per sensor", fontsize=13)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"path_overlay.{suffix}", dpi=180)
    plt.close(fig)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    source = Path(cfg["flow_ckpt"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != cfg["flow_sha256"]:
        raise ValueError("The frozen posterior differs from the policy training checkpoint")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    sim, _, _, guidance = load_pde_flow(source, cfg["device"])
    policy = PDEPolicy(guidance.encoder, sim, cfg["policy_hidden_dims"], cfg["activation"])
    policy.to(cfg["device"]).eval()
    policy.net.load_state_dict(saved["policy"])
    torch.manual_seed(args.seed)
    theta = sim.sample_prior(4, cfg["device"])
    rollout = rollout_pde(sim, guidance.encoder, theta, policy, action_noise_std=0.0)
    assert torch.isfinite(rollout.observations).all()
    torch.testing.assert_close(rollout.positions, sim.sensor_positions(rollout.actions))
    initial = sim.initial_sensors.cpu().numpy()
    positions = rollout.positions.cpu().numpy()
    paths = np.concatenate([np.broadcast_to(initial, (4, 1, 3, 2)), positions], axis=1)
    pairwise = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    arrays = {
        "m": theta.cpu().numpy(),
        "initial_concentration": theta.square().cpu().numpy(),
        "points": sim.mesh.p,
        "triangles": sim.mesh.t,
        "initial_positions": initial,
        "per_stage_displacement_bounds": sim.displacement_bounds.numpy().reshape(3, 2),
        "positions": positions,
        "paths": paths,
        "actions": rollout.actions.cpu().numpy(),
        "designs": rollout.designs.cpu().numpy(),
        "observations": rollout.observations.cpu().numpy(),
        "noise_reference": rollout.noise_reference.cpu().numpy(),
    }
    metadata = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "flow_checkpoint": str(source),
        "step": saved["step"],
        "epoch": saved["epoch"],
        "policy_selection": "validation-best" if checkpoint.stem.endswith("_best") else "final",
        "seed": args.seed,
        "cases": 4,
        "selection": "first four independent prior draws; no filtering",
        "action_noise_std": 0.0,
        "observation_noise": "training convention: 1% of fixed initial-site reference",
        "background": "true sampled parameter m(x); initial concentration is m(x)^2",
        "stage_first_observation_times": [0.4, 0.8, 1.2, 1.6],
        "buildings": [list(building) for building in sim.buildings],
        "max_pairwise_position_distance_by_stage_and_sensor": pairwise.max((0, 1)).tolist(),
        "mean_action_std_across_four_fields_by_stage": rollout.actions.std(0).mean(-1).cpu().tolist(),
    }
    out = checkpoint.parent / "policy_examples"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "examples.npz", **arrays)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    plot_examples(out, arrays, metadata)
    print(json.dumps(metadata, indent=2), flush=True)
    print(f"Saved figures and raw trajectories to {out}", flush=True)


if __name__ == "__main__":
    main()
