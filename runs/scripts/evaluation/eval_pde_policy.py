"""Paired fresh-field comparison of a learned PDE movement policy and baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

from flow_bed.models import PosteriorSampler
from flow_bed.models.pde_policy import PDEPolicy
from flow_bed.pipeline.latent import mass_tensor
from flow_bed.pipeline.pde_policy import (
    divergence_loss,
    initial_noise_reference,
    load_pde_flow,
    rollout_pde,
)


@torch.no_grad()
def evaluate(path, cases=64, samples=128, seed=20261117):
    started = time.perf_counter()
    saved = torch.load(path, map_location="cpu")
    cfg = saved["config"]
    source = Path(cfg["flow_ckpt"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != cfg["flow_sha256"]:
        raise ValueError("The frozen flow checkpoint has changed since policy training")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(seed)
    device = cfg["device"]
    sim, ae, prior, guidance = load_pde_flow(source, device)
    best = PDEPolicy(guidance.encoder, sim, cfg["policy_hidden_dims"], cfg["activation"]).to(device)
    best.net.load_state_dict(saved["policy"])
    best.net.eval()
    final_saved = torch.load(path.with_name("policy.pt"), map_location="cpu")
    final = PDEPolicy(guidance.encoder, sim, cfg["policy_hidden_dims"], cfg["activation"]).to(
        device
    )
    final.net.load_state_dict(final_saved["policy"])
    final.net.eval()
    theta = sim.sample_prior(cases, device)
    states = sim.solve(theta)
    reference = initial_noise_reference(sim, theta, states)
    noise = torch.randn(cases, 57, 1, device=device)
    random_actions = sim.sample_displacements(cases, device)
    latent = ae.encode(theta)
    tau = torch.rand(cases, device=device)
    base = torch.randn_like(latent)
    probes = torch.randn(16, *latent.shape, device=device)
    mass = mass_tensor(sim, device)
    area = mass.values().sum()
    weights = torch.sparse.sum(mass, 1).to_dense() / area
    sampler = PosteriorSampler(prior, guidance, solver="rk4", n_steps=64).to(device).eval()
    results, arrays = {}, {"truth": theta.cpu().numpy()}
    for name, candidate, actions in (
        ("random", None, random_actions),
        ("stationary", None, torch.zeros_like(random_actions)),
        ("policy_best", best, None),
        ("policy_final", final, None),
    ):
        rollout = rollout_pde(
            sim,
            guidance.encoder,
            theta,
            candidate,
            states=states,
            noise_reference=reference,
            noise=noise,
            actions=actions,
        )
        history = rollout.histories[-1]
        utilities = -divergence_loss(
            guidance, latent, history, tau, base, probes, create_graph=False
        )
        x = tau[:, None] * latent + prior.lambda_t(tau)[:, None] * base
        lam, lam_sp = prior.lambda_t(tau)[:, None], prior.lambda_sp_t(tau)[:, None]
        c = lam.square() - lam_sp * tau[:, None]
        target = tau[:, None] * (latent + lam_sp / lam * base) - x
        score_loss = (
            (c * prior(x, tau)[1] + tau[:, None] * guidance(x, tau, history) - target)
            .square()
            .mean()
        )
        # The same Gaussian ODE starts are used for every design strategy.
        torch.manual_seed(seed + 1)
        draws_z = sampler.sample(samples, history)
        draws = ae.decode(draws_z)
        mean, std = draws.mean(1), draws.std(1)
        error = mean - theta
        mse = (error * torch.sparse.mm(mass, error.T).T).sum(-1) / area
        interval = draws.quantile(torch.tensor([0.05, 0.95], device=device), dim=1)
        coverage = (((theta >= interval[0]) & (theta <= interval[1])).float() * weights).sum(-1)
        noiseless = sim.observe(theta, rollout.designs, states=states)
        ratio = noiseless.abs().amax((1, 2)) / reference
        predictions = []
        flat = draws.reshape(-1, sim.dim)
        designs = rollout.designs.repeat_interleave(samples, 0)
        for i in range(0, len(flat), 256):
            predictions.append(sim.observe(flat[i : i + 256], designs[i : i + 256]))
        prediction = torch.cat(predictions).reshape(cases, samples, 57, 1).mean(1)
        results[name] = {
            "divergence_utility": utilities.mean().item(),
            "score_loss": score_loss.item(),
            "field_mse": mse.mean().item(),
            "field_rmse": mse.mean().sqrt().item(),
            "field_nodal_90pct_coverage": coverage.mean().item(),
            "sensor_reconstruction_rmse": (prediction - noiseless).square().mean().sqrt().item(),
            "path_to_initial_noise_reference_median_ratio": ratio.median().item(),
            "action_std_across_fields_by_stage": rollout.actions.std(0).mean(-1).cpu().tolist(),
        }
        for key, value in {
            "mean": mean,
            "std": std,
            "mse": mse,
            "positions": rollout.positions,
            "actions": rollout.actions,
            "designs": rollout.designs,
            "observations": rollout.observations,
            "utilities": utilities,
        }.items():
            arrays[f"{name}_{key}"] = value.cpu().numpy()
        print(f"[{name}] {results[name]}", flush=True)
        del draws, draws_z, predictions, flat, prediction, designs
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, cases, (10000, cases))
    baseline = arrays["random_mse"]
    for name in ("stationary", "policy_best", "policy_final"):
        difference = baseline - arrays[f"{name}_mse"]
        interval = np.quantile(difference[indices].mean(1), [0.025, 0.975])
        results[name].update(
            field_mse_reduction_vs_random=1
            - results[name]["field_mse"] / results["random"]["field_mse"],
            paired_mse_improvement_95pct_ci=interval.tolist(),
            cases_better_than_random=int((difference > 0).sum()),
        )
    summary = {
        "policy_checkpoint": str(path),
        "best_step": saved["step"],
        "final_step": final_saved["step"],
        "flow_checkpoint": str(source),
        "held_out_cases": cases,
        "posterior_samples": samples,
        "rk4_steps": 64,
        "seed": seed,
        "noise_reference": "initial sensor trajectory, shared across policies; posterior pretraining used the chosen full path",
        "results": results,
        "seconds": time.perf_counter() - started,
    }
    out = path.parent / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(out / "comparison.npz", **arrays)

    colors = ["#0072B2", "#D55E00", "#009E73"]
    initial = sim.initial_sensors.numpy()
    bounds = sim.displacement_bounds.numpy().reshape(3, 2) * sim.n_stages
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), constrained_layout=True)
    for ax, name, title in zip(
        axes,
        ("random", "policy_best"),
        ("Uniform random policy", "Learned policy (validation-best)"),
    ):
        for x0, x1, y0, y1 in sim.buildings:
            ax.add_patch(
                Rectangle((x0, y0), x1 - x0, y1 - y0, fc=".75", ec=".4", hatch="///", zorder=3)
            )
        paths = np.concatenate(
            [np.broadcast_to(initial, (cases, 1, 3, 2)), arrays[f"{name}_positions"]], axis=1
        )
        for sensor, color in enumerate(colors):
            ax.add_patch(
                Rectangle(
                    initial[sensor] - bounds[sensor],
                    *(2 * bounds[sensor]),
                    fill=False,
                    ec=color,
                    ls="--",
                    lw=1.2,
                )
            )
            ax.add_collection(
                LineCollection(paths[:50, :, sensor], colors=color, alpha=0.22, lw=0.8)
            )
            xy = arrays[f"{name}_positions"][:50, :, sensor].reshape(-1, 2)
            ax.scatter(xy[:, 0], xy[:, 1], s=10, color=color, alpha=0.55)
        ax.scatter(initial[:, 0], initial[:, 1], marker="*", s=140, c=colors, ec="black", zorder=5)
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="x", ylabel="y", title=title)
        ax.set_aspect("equal")
    fig.suptitle("First 50 held-out trajectories; stars mark fixed starting positions")
    fig.savefig(out / "sensor_paths.png", dpi=160)
    fig.savefig(out / "sensor_paths.pdf")
    plt.close(fig)
    tri = mtri.Triangulation(*sim.mesh.p, sim.mesh.t.T)
    fig, axes = plt.subplots(3, 3, figsize=(10, 9), constrained_layout=True)
    for i in range(3):
        values = [arrays["truth"][i], arrays["random_mean"][i], arrays["policy_best_mean"][i]]
        low, high = min(v.min() for v in values), max(v.max() for v in values)
        for ax, value in zip(axes[i], values):
            image = ax.tripcolor(tri, value, shading="gouraud", vmin=low, vmax=high)
            ax.set_aspect("equal")
        fig.colorbar(image, ax=axes[i], label="m")
    for ax, title in zip(
        axes[0], ["True field", "Random-design posterior mean", "Learned-design posterior mean"]
    ):
        ax.set_title(title)
    fig.savefig(out / "posterior_comparison.png", dpi=160)
    plt.close(fig)
    validation = json.loads((path.parent / "validation.json").read_text())
    baselines = json.loads((path.parent / "validation_baselines.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
    for ax, key, label in zip(
        axes, ["utility", "score_loss"], ["Frozen-flow divergence utility", "Denoising score loss"]
    ):
        ax.plot(
            [r["step"] for r in validation],
            [r[key] for r in validation],
            marker="o",
            label="Learned policy",
        )
        for name, style in [("random", "--"), ("stationary", ":")]:
            ax.axhline(baselines[name][key], ls=style, label=name)
        ax.set(xlabel="Policy update", ylabel=label)
        ax.legend()
    fig.savefig(out / "training_validation.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint)
