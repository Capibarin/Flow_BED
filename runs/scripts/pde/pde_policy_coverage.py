"""Overlay saved policy paths with posterior intervals, truth coverage and flow."""

from __future__ import annotations

import argparse
import hashlib
import json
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
from matplotlib.patches import Patch
from pde_policy_examples import COLORS, decorate_domain, draw_sensor_paths

from flow_bed.models import PosteriorSampler
from flow_bed.pipeline.pde_policy import load_pde_flow


def velocity_values(sim, points):
    interpolate = sim.velocity_basis.interpolator(sim.velocity)
    return np.concatenate(
        [interpolate(points[start:start + 64].T).T for start in range(0, len(points), 64)]
    )


def plot_coverage(out, arrays, summary):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.facecolor": "white"})
    tri = mtri.Triangulation(*arrays["points"], arrays["triangles"].T)
    width = arrays["upper"] - arrays["lower"]
    # A muted heatmap keeps the sensor colors and missed-interval hatching legible.
    cmap = LinearSegmentedColormap.from_list("uncertainty", ["#fffdf5", "#d1c5ea", "#51406f"])
    norm = Normalize(float(width.min()), float(width.max()))
    initial = arrays["initial_positions"]
    bounds = arrays["per_stage_displacement_bounds"] * 4
    grid_xy, grid_v = arrays["flow_points"], arrays["flow_velocity"]
    grid_v = grid_v / np.linalg.norm(grid_v, axis=1, keepdims=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 12), layout="constrained")
    for case, ax in enumerate(axes.flat):
        image = ax.tripcolor(
            tri, width[case], shading="gouraud", cmap=cmap, norm=norm, rasterized=True,
        )
        missed = ax.tricontourf(
            tri, (~arrays["covered"][case]).astype(float), levels=[0.5, 1.5],
            colors="none", hatches=["////"], zorder=2,
        )
        missed.set_edgecolor("#bd3754")
        missed.set_linewidth(0)
        decorate_domain(ax, summary["buildings"], initial, bounds)
        flow = ax.quiver(
            grid_xy[:, 0], grid_xy[:, 1], grid_v[:, 0], grid_v[:, 1],
            color="#293746", angles="xy", scale_units="xy", scale=33,
            width=0.002, alpha=0.60, zorder=3, pivot="mid",
        )
        flow.set_path_effects([patheffects.withStroke(linewidth=0.6, foreground="white")])
        draw_sensor_paths(ax, arrays["paths"][case])
        coverage = summary["cases"][case]["area_weighted_truth_inside_90pct_interval"]
        ax.set_title(
            f"Example {case + 1}\nTrue field inside 90% interval: {coverage:.1%} of domain",
            loc="left", pad=9,
        )
    fig.colorbar(
        image, ax=axes, label="Width of pointwise 90% credible interval for m(x)",
        shrink=0.75, pad=0.02,
    )
    handles = [
        Line2D([0], [0], color=color, lw=2, label=f"Sensor {i + 1}")
        for i, color in enumerate(COLORS)
    ]
    handles.extend([
        Line2D([0], [0], color="none", marker="*", markerfacecolor=".5",
               markeredgecolor="black", markersize=12, label="Start; 1–4 are successive moves"),
        Line2D([0], [0], color="#293746", marker=">", lw=1, label="Steady flow direction"),
        Patch(facecolor="none", edgecolor="#bd3754", hatch="////", label="True field outside 90% interval"),
    ])
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.suptitle(
        "Learned policy paths over posterior uncertainty and truth coverage\n"
        f"After all 57 readings · {summary['posterior_draws']:,} posterior draws per example · "
        "arrows show flow direction, not speed",
        fontsize=14,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"posterior_coverage.{suffix}", dpi=180)
    plt.close(fig)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1024)
    args = parser.parse_args()
    out = args.examples.resolve()
    metadata = json.loads((out / "metadata.json").read_text())
    saved_policy = torch.load(metadata["checkpoint"], map_location="cpu", weights_only=False)
    cfg = saved_policy["config"]
    source = Path(cfg["flow_ckpt"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != cfg["flow_sha256"]:
        raise ValueError("Posterior checkpoint no longer matches the policy")
    if hashlib.sha256(Path(metadata["checkpoint"]).read_bytes()).hexdigest() != metadata["checkpoint_sha256"]:
        raise ValueError("Policy checkpoint no longer matches the saved examples")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    sim, ae, prior, guidance = load_pde_flow(source, cfg["device"])
    with np.load(out / "examples.npz") as saved:
        arrays = dict(saved)
    designs = torch.as_tensor(arrays["designs"], device=cfg["device"])
    observations = torch.as_tensor(arrays["observations"], device=cfg["device"])
    history = guidance.encoder(observations, designs)
    sampler = PosteriorSampler(prior, guidance, solver="rk4", n_steps=64).to(cfg["device"]).eval()
    torch.manual_seed(20261119)
    print(f"Drawing {args.samples} posterior fields for each saved history...", flush=True)
    latent = sampler.sample(args.samples, history)
    draws = ae.decode(latent)
    assert torch.isfinite(draws).all()
    interval = draws.quantile(torch.tensor([0.05, 0.95], device=draws.device), dim=1)
    arrays.update(
        mean=draws.mean(1).cpu().numpy(), std=draws.std(1).cpu().numpy(),
        lower=interval[0].cpu().numpy(), upper=interval[1].cpu().numpy(),
        latent_draws=latent.cpu().numpy(),
    )
    arrays["covered"] = (arrays["m"] >= arrays["lower"]) & (arrays["m"] <= arrays["upper"])
    weights = np.asarray(sim.mass_matrix.sum(axis=1)).ravel()
    area = weights.sum()
    case_metrics = []
    for case in range(len(arrays["m"])):
        error = arrays["mean"][case] - arrays["m"][case]
        case_metrics.append({
            "example": case + 1,
            "area_weighted_truth_inside_90pct_interval": float(arrays["covered"][case] @ weights / area),
            "field_rmse": float(np.sqrt(error @ (sim.mass_matrix @ error) / area)),
            "area_weighted_mean_90pct_interval_width": float((arrays["upper"][case] - arrays["lower"][case]) @ weights / area),
        })

    coordinates = np.linspace(0.035, 0.965, 18)
    grid = np.stack(np.meshgrid(coordinates, coordinates), axis=-1).reshape(-1, 2)
    valid = np.ones(len(grid), dtype=bool)
    for x0, x1, y0, y1 in sim.buildings:
        valid &= ~((grid[:, 0] >= x0) & (grid[:, 0] <= x1) & (grid[:, 1] >= y0) & (grid[:, 1] <= y1))
    grid = grid[valid]
    grid_velocity = velocity_values(sim, grid)
    moving = np.linalg.norm(grid_velocity, axis=1) > 1e-5
    arrays["flow_points"], arrays["flow_velocity"] = grid[moving], grid_velocity[moving]
    paths = arrays["paths"]
    moves = np.diff(paths, axis=1)
    midpoints = (paths[:, 1:] + paths[:, :-1]) / 2
    velocity = velocity_values(sim, midpoints.reshape(-1, 2)).reshape(moves.shape)
    cosine = (moves * velocity).sum(-1) / (
        np.linalg.norm(moves, axis=-1) * np.linalg.norm(velocity, axis=-1)
    )
    assert np.isfinite(cosine).all()
    arrays["movement_flow_cosine_at_midpoint"] = cosine
    summary = {
        "policy_checkpoint": metadata["checkpoint"],
        "posterior_checkpoint": str(source),
        "posterior_sha256": cfg["flow_sha256"],
        "posterior_draws": args.samples,
        "rk4_steps": 64,
        "posterior_sampling_seed": 20261119,
        "conditioning": "exact saved designs and observations; all 57 readings",
        "coverage_definition": "fraction of domain where the true m lies in the pointwise 5th–95th percentile interval, weighted by lumped FE mass",
        "coverage_limitation": "four spatial examples; not an ensemble calibration estimate",
        "buildings": metadata["buildings"],
        "cases": case_metrics,
        "flow_comparison": {
            "definition": "cosine of sensor displacement and velocity at the segment midpoint; negative means upstream component",
            "upstream_moves": int((cosine < 0).sum()),
            "moves": int(cosine.size),
            "upstream_moves_per_sensor": (cosine < 0).sum((0, 1)).tolist(),
            "cosines_by_example_stage_sensor": cosine.tolist(),
        },
    }
    np.savez_compressed(out / "posterior_coverage.npz", **arrays)
    (out / "posterior_coverage_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_coverage(out, arrays, summary)
    print(json.dumps({"cases": case_metrics, "upstream_moves": summary["flow_comparison"]["upstream_moves"], "moves": cosine.size}, indent=2), flush=True)
    print(f"Saved posterior coverage overlay to {out / 'posterior_coverage.png'}", flush=True)


if __name__ == "__main__":
    main()
