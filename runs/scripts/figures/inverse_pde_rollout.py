"""Simulate one prior draw and save concentration snapshots, animation, and raw data.

python runs/scripts/figures/inverse_pde_rollout.py --mesh paper --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
from matplotlib import patheffects
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from flow_bed.simulators import InversePDE


def decorate_domain(ax, sim):
    for xmin, xmax, ymin, ymax in sim.buildings:
        ax.add_patch(
            Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                facecolor="#f1f3f5",
                edgecolor="#636b74",
                linewidth=0.8,
            )
        )
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])


def plot_velocity(sim, out):
    """Evaluate the P2 velocity and display speed, directions, and streamlines."""
    coordinates = np.linspace(0, 1, 101)
    xx, yy = np.meshgrid(coordinates, coordinates)
    solid = np.zeros_like(xx, dtype=bool)
    for xmin, xmax, ymin, ymax in sim.buildings:
        solid |= (
            (xx >= xmin - 1e-12)
            & (xx <= xmax + 1e-12)
            & (yy >= ymin - 1e-12)
            & (yy <= ymax + 1e-12)
        )
    points = np.stack((xx[~solid], yy[~solid]))
    interpolate = sim.velocity_basis.interpolator(sim.velocity)
    # Bounded chunks avoid the point finder's large intermediate arrays.
    values = np.concatenate(
        [interpolate(points[:, start : start + 64]) for start in range(0, points.shape[1], 64)],
        axis=1,
    )
    if not np.isfinite(values).all():
        raise RuntimeError("Velocity interpolation returned nonfinite values")
    velocity = np.full((2, *xx.shape), np.nan)
    velocity[:, ~solid] = values
    vx, vy = np.ma.masked_invalid(velocity)
    speed = np.ma.sqrt(vx**2 + vy**2)
    norm = Normalize(0, float(speed.max()))
    np.savez_compressed(
        out / "velocity.npz",
        x=coordinates,
        y=coordinates,
        vx=velocity[0],
        vy=velocity[1],
        speed=speed.filled(np.nan),
        points=sim.mesh.p,
        triangles=sim.mesh.t,
        coefficients=sim.velocity,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7), layout="constrained")
    heatmap = axes[0].pcolormesh(
        xx,
        yy,
        speed,
        cmap="viridis",
        norm=norm,
        shading="auto",
        rasterized=True,
    )
    step = (slice(None, None, 5), slice(None, None, 5))
    magnitude = np.ma.maximum(speed[step], 1e-12)
    arrows = axes[0].quiver(
        xx[step],
        yy[step],
        vx[step] / magnitude,
        vy[step] / magnitude,
        color="white",
        angles="xy",
        scale_units="xy",
        scale=28,
        pivot="mid",
        width=0.0034,
    )
    arrows.set_path_effects([patheffects.withStroke(linewidth=0.7, foreground="#17232d")])
    axes[0].set_title("Speed and direction\nEqual-length arrows show direction")
    axes[1].streamplot(
        coordinates,
        coordinates,
        vx,
        vy,
        color=speed,
        cmap="viridis",
        norm=norm,
        density=1.5,
        linewidth=1.4,
        arrowsize=1.1,
    )
    axes[1].set_title("Streamlines\nArrows follow the steady flow")
    axes[1].set_facecolor("#eef0f3")
    for ax in axes:
        decorate_domain(ax, sim)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(heatmap, ax=axes, label="Speed |v(x)|", shrink=0.85, pad=0.02)
    fig.suptitle(
        "Velocity driving contaminant transport\n"
        f"Steady Navier–Stokes · Re = {sim.reynolds:g} · {sim.mesh_type} mesh",
        fontsize=15,
    )
    fig.savefig(out / "velocity.png", dpi=180)
    fig.savefig(out / "velocity.pdf")
    plt.close(fig)
    print(f"Velocity map saved; sampled maximum speed = {float(speed.max()):.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=["structured", "paper"], default="paper")
    parser.add_argument("--mesh-resolution", type=int, default=20)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--velocity-only", action="store_true", help="Plot only the steady velocity"
    )
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("outputs/inverse_pde") / f"{args.mesh}_seed{args.seed}"
    args.out.mkdir(parents=True, exist_ok=True)

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    sim = InversePDE(mesh=args.mesh, mesh_resolution=args.mesh_resolution, dt=args.dt)
    plot_velocity(sim, args.out)
    if args.velocity_only:
        return
    with torch.no_grad():
        theta = sim.sample_prior(1)
        states = sim.solve(theta)[0].cpu().numpy()
    times = sim.times.cpu().numpy()
    if not np.isfinite(states).all():
        raise RuntimeError("The trajectory contains nonfinite concentrations")
    weights = np.asarray(sim.mass_matrix.sum(axis=1)).ravel()
    total_mass = states @ weights
    relative_mass_drift = np.max(np.abs(total_mass - total_mass[0])) / abs(total_mass[0])
    if relative_mass_drift > 1e-6:
        raise RuntimeError(f"Unexpected relative mass drift: {relative_mass_drift:g}")
    metadata = {
        "seed": args.seed,
        "mesh": args.mesh,
        "vertices": int(sim.dim),
        "triangles": int(sim.mesh.nelements),
        "dt": sim.dt,
        "diffusivity": sim.diffusivity,
        "reynolds": sim.reynolds,
        "flow_direction": sim.flow_direction,
        "stabilization": sim.stabilization,
        "prior_mean": sim.prior_mean,
        "gamma": sim.gamma,
        "delta": sim.delta,
        "concentration_min": float(states.min()),
        "concentration_max": float(states.max()),
        "relative_mass_drift": float(relative_mass_drift),
    }
    np.savez_compressed(
        args.out / "trajectory.npz",
        times=times,
        concentration=states,
        m=theta[0].cpu().numpy(),
        points=sim.mesh.p,
        triangles=sim.mesh.t,
        total_mass=total_mass,
    )
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    triangulation = mtri.Triangulation(*sim.mesh.p, triangles=sim.mesh.t.T)
    norm = Normalize(vmin=min(0.0, float(states.min())), vmax=float(states.max()))
    requested = np.array([0.0, 0.2, 0.4, 0.8, 1.2, 1.6, 2.4, 4.0])
    indices = np.abs(times[:, None] - requested).argmin(axis=0)
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.7), layout="constrained")
    for ax, index in zip(axes.flat, indices):
        field = ax.tripcolor(
            triangulation,
            states[index],
            shading="gouraud",
            cmap="viridis",
            norm=norm,
            rasterized=True,
        )
        decorate_domain(ax, sim)
        ax.set_title(f"t = {times[index]:.1f}" + ("  (initial)" if index == 0 else ""))
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(field, ax=axes, label="Concentration u(t, x)", shrink=0.85, pad=0.02)
    fig.suptitle(
        "Contaminant transport: one initial field drawn from the prior\n"
        f"{args.mesh.capitalize()} mesh · {sim.dim:,} vertices · seed {args.seed} · "
        f"dt = {sim.dt:g} · diffusivity = {sim.diffusivity:g}",
        fontsize=15,
    )
    fig.savefig(args.out / "snapshots.png", dpi=180)
    fig.savefig(args.out / "snapshots.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 6), layout="constrained")
    field = ax.tripcolor(
        triangulation,
        states[0],
        shading="gouraud",
        cmap="viridis",
        norm=norm,
        rasterized=True,
    )
    decorate_domain(ax, sim)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = ax.set_title("Concentration at t = 0.0")
    fig.colorbar(field, ax=ax, label="Concentration u(t, x)", shrink=0.85)
    fig.suptitle(f"Contaminant transport · {args.mesh} mesh · seed {args.seed}", fontsize=13)

    def update(index):
        field.set_array(states[index])
        title.set_text(f"Concentration at t = {times[index]:.1f}")
        return field, title

    # Briefly hold the first and last states while preserving the simulation times.
    frame_indices = [0] * 4 + list(range(len(times))) + [len(times) - 1] * 8
    animation = FuncAnimation(fig, update, frames=frame_indices, interval=150, blit=False)
    animation.save(args.out / "concentration.gif", writer=PillowWriter(fps=7), dpi=100)
    plt.close(fig)
    print(json.dumps(metadata, indent=2))
    print(f"Saved snapshots, animation, and trajectory to {args.out.resolve()}")


if __name__ == "__main__":
    main()
