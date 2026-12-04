"""Fresh-field diagnostics for a trained latent PDE posterior (no retraining)."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from flow_bed.models import PosteriorSampler
from flow_bed.pipeline.builders import build_posterior_sampler, build_sim
from flow_bed.pipeline.latent import mass_tensor
from flow_bed.pipeline.training import sample_training_joint


@torch.no_grad()
def evaluate(checkpoint, out, cases=32, samples=128, steps=64, seed=20261109):
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    ck = torch.load(checkpoint, map_location="cpu")
    assert ck["epoch"] == ck["config"]["epochs"]
    for name in ("autoencoder", "prior", "guidance"):
        assert all(torch.isfinite(value).all() for value in ck[name].values())
    sim = build_sim(ck["config"])
    sim.prepare_operators("cuda")
    sampler = build_posterior_sampler(ck, sim, solver="rk4", n_steps=steps).cuda().eval()
    ae, latent_sampler = sampler.autoencoder, sampler.latent_sampler
    prior, guidance = latent_sampler.vf.prior, latent_sampler.vf.guidance
    mass = mass_tensor(sim, "cuda")
    area = mass.values().sum()
    nodal_weights = torch.sparse.sum(mass, 1).to_dense() / area

    def errors(difference):
        return (difference * torch.sparse.mm(mass, difference.T).T).sum(-1) / area

    # Aligned and shuffled histories share the same fields, bridge times and noise.
    fields, designs, outcomes = sample_training_joint(sim, 512, 57, "cuda")
    z = ae.encode(fields).repeat_interleave(4, 0)
    base = torch.randn_like(z)
    t = torch.rand(len(z), 1, device="cuda")
    lam, lam_sp = prior.lambda_t(t), prior.lambda_sp_t(t)
    path = t * z + lam * base
    target = t * (z + lam_sp / lam * base) - path
    c = lam.square() - lam_sp * t
    score = prior(path, t[:, 0])[1]
    residual = c * score - target
    prior_error = residual.square().mean().item()
    denoising = {}
    permutation = torch.randperm(len(fields), device="cuda")
    for q in (6, 12, 18, 57):
        history = guidance.encoder(outcomes[:, :q], designs[:, :q])
        aligned = guidance(path, t[:, 0], history.repeat_interleave(4, 0))
        shuffled = guidance(path, t[:, 0], history[permutation].repeat_interleave(4, 0))
        conditional = (residual + t * aligned).square().mean().item()
        denoising[q] = {
            "prior_only": prior_error,
            "conditional": conditional,
            "shuffled_histories": (residual + t * shuffled).square().mean().item(),
            "relative_improvement": 1 - conditional / prior_error,
        }

    # Independent fields; observations retain the exact full-field data generator.
    truth, eps, y = sample_training_joint(sim, cases, 57, "cuda")
    exact_readings = sim.observe(truth, eps)
    history = guidance.encoder(y, eps)
    torch.cuda.manual_seed(seed + 1)
    posterior_z = latent_sampler.sample(samples, history)
    posterior = ae.decode(posterior_z)
    prior_sampler = PosteriorSampler(prior, solver="rk4", n_steps=steps).eval()
    # Matching Gaussian starts reduce Monte Carlo noise in prior/posterior comparisons.
    torch.cuda.manual_seed(seed + 1)
    prior_z = prior_sampler.sample(cases * samples).reshape(cases, samples, -1)
    prior_fields = ae.decode(prior_z)
    mean = posterior.mean(1)
    post_error = errors(mean - truth)
    constant_error = errors(sim.prior_mean - truth)
    learned_error = errors(prior_fields.mean((0, 1))[None] - truth)
    quantiles = posterior.quantile(torch.tensor([0.05, 0.95], device="cuda"), dim=1)
    coverage = ((truth >= quantiles[0]) & (truth <= quantiles[1])).float()
    latent_quantiles = posterior_z.quantile(torch.tensor([0.05, 0.95], device="cuda"), dim=1)
    latent_truth = ae.encode(truth)
    latent_coverage = (
        (latent_truth >= latent_quantiles[0]) & (latent_truth <= latent_quantiles[1])
    ).float()

    def predictive_mean(draws):
        flat = draws.reshape(-1, sim.dim)
        locations = eps.repeat_interleave(samples, 0)
        values = torch.cat(
            [
                sim.observe(flat[i : i + 256], locations[i : i + 256])
                for i in range(0, len(flat), 256)
            ]
        )
        return values.reshape(cases, samples, 57, 1).mean(1)

    post_predictive = predictive_mean(posterior)
    prior_predictive = predictive_mean(prior_fields)
    results = {
        "checkpoint": str(checkpoint),
        "epoch": ck["epoch"],
        "seed": seed,
        "held_out_cases": cases,
        "posterior_draws_per_case": samples,
        "rk4_steps": steps,
        "denoising_cases": 512,
        "bridge_draws_per_field": 4,
        "denoising": denoising,
        "field_prior_mean_rmse": constant_error.mean().sqrt().item(),
        "field_learned_prior_mean_rmse": learned_error.mean().sqrt().item(),
        "field_posterior_mean_rmse": post_error.mean().sqrt().item(),
        "field_mse_reduction": 1 - post_error.mean().item() / constant_error.mean().item(),
        "cases_with_lower_field_mse": int((post_error < constant_error).sum()),
        "prior_predictive_mean_rmse": (prior_predictive - exact_readings)
        .square()
        .mean()
        .sqrt()
        .item(),
        "posterior_predictive_mean_rmse": (post_predictive - exact_readings)
        .square()
        .mean()
        .sqrt()
        .item(),
        "field_nodal_90pct_coverage": (coverage * nodal_weights).sum(-1).mean().item(),
        "latent_marginal_90pct_coverage": latent_coverage.mean().item(),
        "posterior_to_prior_nodal_variance_ratio": (
            (posterior.var(1) * nodal_weights).sum(-1).mean()
            / (prior_fields.var(1) * nodal_weights).sum(-1).mean()
        ).item(),
        "autoencoder_validation": ck["autoencoder_validation"],
        "coverage_note": "Marginal intervals over 32 fresh fields; this is a preliminary diagnostic, not full calibration validation.",
        "seconds": time.perf_counter() - start,
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(
        out / "samples.npz",
        truth=truth.cpu().numpy(),
        posterior_mean=mean.cpu().numpy(),
        posterior_std=posterior.std(1).cpu().numpy(),
        latent_samples=posterior_z.cpu().numpy(),
        designs=eps.cpu().numpy(),
        observations=y.cpu().numpy(),
        field_prior_mse=constant_error.cpu().numpy(),
        field_posterior_mse=post_error.cpu().numpy(),
    )

    tri = mtri.Triangulation(*sim.mesh.p, sim.mesh.t.T)
    fig, axes = plt.subplots(3, 3, figsize=(10, 9), constrained_layout=True)
    for i in range(3):
        lo = min(truth[i].min().item(), mean[i].min().item())
        hi = max(truth[i].max().item(), mean[i].max().item())
        a = axes[i, 0].tripcolor(tri, truth[i].cpu().numpy(), shading="gouraud", vmin=lo, vmax=hi)
        axes[i, 1].tripcolor(tri, mean[i].cpu().numpy(), shading="gouraud", vmin=lo, vmax=hi)
        b = axes[i, 2].tripcolor(tri, posterior[i].std(0).cpu().numpy(), shading="gouraud", vmin=0)
        fig.colorbar(a, ax=axes[i, :2], label="m")
        fig.colorbar(b, ax=axes[i, 2], label="std(m)")
        for axis in axes[i]:
            axis.set_aspect("equal")
    for axis, title in zip(
        axes[0], ["True field", "Posterior mean (57 readings)", "Posterior standard deviation"]
    ):
        axis.set_title(title)
    fig.savefig(out / "posterior_fields.png", dpi=150)
    plt.close(fig)
    rows = re.findall(
        r"\[guidance\] epoch\s+(\d+)\s+loss ([\d.]+)", (checkpoint.parent / "train.log").read_text()
    )
    epoch, loss = np.array(rows, dtype=float).T
    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    ax.plot(epoch, loss, alpha=0.35, label="Last minibatch of each epoch")
    ax.plot(epoch[9:], np.convolve(loss, np.ones(10) / 10, mode="valid"), label="10-epoch average")
    ax.set(xlabel="Posterior training epoch", ylabel="Guidance score loss")
    ax.legend()
    fig.savefig(out / "training_loss.png", dpi=150)
    plt.close(fig)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.checkpoint.parent / "evaluation")
