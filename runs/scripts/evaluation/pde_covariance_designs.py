"""Compare designs using covariance-volume contraction of the learned latent posterior.

The formula matches Eq. (32) of arXiv:2601.05868v1, but these are empirical
64-dimensional flow covariances, not the paper's physical-space Laplace
covariances. No claim of calibrated uncertainty or coordinate-invariant
non-Gaussian information gain is made by this diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flow_bed.models import PosteriorSampler
from flow_bed.models.pde_policy import PDEPolicy
from flow_bed.pipeline.latent import mass_tensor
from flow_bed.pipeline.pde_policy import initial_noise_reference, load_pde_flow, rollout_pde


def covariance_logdet(draws):
    """Unregularized unbiased sample covariance, computed/factorized in float64."""
    if draws.shape[-2] <= draws.shape[-1]:
        raise ValueError("Full covariance estimation needs more draws than latent dimensions")
    if not torch.isfinite(draws).all():
        raise ValueError("Posterior draws must be finite")
    values = draws.double()
    centered = values - values.mean(-2, keepdim=True)
    covariance = centered.transpose(-1, -2) @ centered / (draws.shape[-2] - 1)
    factor, status = torch.linalg.cholesky_ex(covariance)
    if (status != 0).any():
        raise ValueError("Sample covariance is singular; no ridge was silently added")
    return 2 * factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)


@torch.no_grad()
def sample_common_base(sampler, base, history=None):
    """Actual flow integration with identical Gaussian ODE starts for every design.

    The normal PosteriorSampler samples its Gaussian starts internally. Here its
    public vector field/NeuralODE are used directly for common-random-number
    comparisons, with the same RK4 integration as PosteriorSampler.sample.
    """
    n = len(base)
    batch = 1 if history is None else len(history)
    sampler.vf.history = None if history is None else history.repeat_interleave(n, 0)
    initial = base.repeat(batch, 1)
    times = torch.linspace(0, 1, sampler.n_steps + 1, device=base.device, dtype=base.dtype)
    _, solution = sampler.node(initial, times)
    return solution[-1].reshape(batch, n, -1)


def random_win_rates(scores):
    """Each row: learned-policy score first, followed by random-design scores."""
    return 100 * (scores[:, :1] > scores[:, 1:]).double().mean(1)


def summarize_rmse(mse):
    """Rank each learned design against random designs using true-field error."""
    values = mse.double().cpu()
    rmse = values.sqrt()
    beaten = (values[:, :1] < values[:, 1:]).sum(1)
    rows = []
    for field in range(len(values)):
        rows.append(
            {
                "field": field + 1,
                "learned_rmse": rmse[field, 0].item(),
                "random_median_rmse": rmse[field, 1:].quantile(0.5).item(),
                "random_pooled_rmse": values[field, 1:].mean().sqrt().item(),
                "random_best_rmse": rmse[field, 1:].min().item(),
                "random_worst_rmse": rmse[field, 1:].max().item(),
                "random_designs_beaten": int(beaten[field]),
                "win_rate_percent": 100 * int(beaten[field]) / (values.shape[1] - 1),
            }
        )
    return {
        "metric": "FEM mass-weighted field RMSE of the decoded posterior mean; lower is better",
        "fields": len(values),
        "random_designs_per_field": values.shape[1] - 1,
        "learned_pooled_rmse": values[:, 0].mean().sqrt().item(),
        "random_pooled_rmse": values[:, 1:].mean().sqrt().item(),
        "pooled_mse_reduction": 1 - values[:, 0].mean().item() / values[:, 1:].mean().item(),
        "random_designs_beaten_total": int(beaten.sum()),
        "total_random_designs": values[:, 1:].numel(),
        "overall_win_rate_percent": 100 * int(beaten.sum()) / values[:, 1:].numel(),
        "results": rows,
    }


def plot_rmse_comparison(mse, out):
    """Show the full random-design error distribution, including its tails."""
    out = Path(out)
    summary = summarize_rmse(mse)
    values = mse.double().cpu().sqrt().numpy()
    fields = np.arange(1, len(values) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    jitter = np.random.default_rng(42)
    for i, row in enumerate(values):
        axes[0].scatter(
            i + 1 + jitter.uniform(-0.17, 0.17, len(row) - 1),
            row[1:],
            s=7,
            color="#0072B2",
            alpha=0.18,
            edgecolors="none",
            zorder=2,
        )
    axes[0].boxplot(
        list(values[:, 1:]),
        positions=fields,
        widths=0.45,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#c6dcec", "alpha": 0.6},
        medianprops={"color": "#0072B2", "linewidth": 1.5},
    )
    axes[0].scatter(
        fields, values[:, 0], c="#D55E00", marker="*", s=170, label="Learned policy", zorder=5
    )
    axes[0].set(
        xlabel="Held-out field",
        ylabel="Field reconstruction RMSE (lower is better)",
        title="Random-design distributions and learned-policy error",
    )
    axes[0].legend()
    rates = [r["win_rate_percent"] for r in summary["results"]]
    axes[1].bar(fields, rates, color="#0072B2", alpha=0.8)
    axes[1].axhline(50, color=".4", ls="--", lw=1, label="50th percentile")
    for field, rate in zip(fields, rates):
        axes[1].text(field, rate + 2, f"{rate:g}%", ha="center", fontsize=10)
    axes[1].set(
        xlabel="Held-out field",
        ylabel="Random designs with larger RMSE (%)",
        title="Learned-policy win rate by reconstruction accuracy",
        ylim=(0, 100),
        xticks=fields,
    )
    axes[1].legend()
    fig.suptitle(
        "Same five held-out fields · 200 random designs per field · shared noise and posterior ODE starts"
    )
    fig.savefig(out / "rmse_comparison.png", dpi=170)
    fig.savefig(out / "rmse_comparison.pdf")
    plt.close(fig)
    (out / "rmse_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "rmse_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary["results"][0].keys())
        writer.writeheader()
        writer.writerows(summary["results"])
    return summary


@torch.no_grad()
def evaluate(cfg):
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(cfg["seed"])
    checkpoint_path = Path(cfg["policy_checkpoint"])
    saved = torch.load(checkpoint_path, map_location="cpu")
    policy_cfg = saved["config"]
    source = Path(policy_cfg["flow_ckpt"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != policy_cfg["flow_sha256"]:
        raise ValueError("Frozen flow differs from the one used for policy training")
    device = policy_cfg["device"]
    sim, ae, prior, guidance = load_pde_flow(source, device)
    policy = PDEPolicy(
        guidance.encoder, sim, policy_cfg["policy_hidden_dims"], policy_cfg["activation"]
    ).to(device)
    policy.net.load_state_dict(saved["policy"])
    policy.net.eval()
    with np.load(cfg["held_out_fields"]) as data:
        theta = torch.as_tensor(data["truth"][: cfg["fields"]], device=device)
    states = sim.solve(theta)
    reference = initial_noise_reference(sim, theta, states)
    noise = torch.randn(len(theta), 57, 1, device=device)
    # One observation-noise realization per field, shared by all designs.
    learned = rollout_pde(
        sim, guidance.encoder, theta, policy, states=states, noise_reference=reference, noise=noise
    )
    histories = []
    random_paths = []
    for field in range(len(theta)):
        n = cfg["random_designs"]
        actions = sim.sample_displacements(n, device)
        random = rollout_pde(
            sim,
            guidance.encoder,
            theta[field : field + 1].expand(n, -1),
            states=states[field : field + 1].expand(n, -1, -1),
            noise_reference=reference[field : field + 1].expand(n),
            noise=noise[field : field + 1].expand(n, -1, -1),
            actions=actions,
        )
        histories.append(
            torch.cat((learned.histories[-1][field : field + 1], random.histories[-1]))
        )
        random_paths.append(random.positions.cpu().numpy())
    history = torch.cat(histories)
    # Propagation is finished; density/covariance computations need only the flow.
    sim.release_operators()
    del states
    torch.cuda.empty_cache()
    base_generator = torch.Generator(device=device).manual_seed(cfg["seed"] + 100)
    base = torch.randn(cfg["posterior_samples"], prior.dim, device=device, generator=base_generator)
    prior_sampler = (
        PosteriorSampler(prior, solver="rk4", n_steps=cfg["ode_steps"]).to(device).eval()
    )
    posterior_sampler = (
        PosteriorSampler(prior, guidance, solver="rk4", n_steps=cfg["ode_steps"]).to(device).eval()
    )
    prior_draws = sample_common_base(prior_sampler, base)[0]
    sizes = [cfg["sample_count_check"], cfg["posterior_samples"]]
    prior_logdet = {n: covariance_logdet(prior_draws[:n]) for n in sizes}
    score_lists = {n: [] for n in sizes}
    field_mse = []
    mass = mass_tensor(sim, device)
    area = mass.values().sum()
    per_field = cfg["random_designs"] + 1
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for start in range(0, len(history), cfg["histories_per_batch"]):
        stop = min(start + cfg["histories_per_batch"], len(history))
        draws = sample_common_base(posterior_sampler, base, history[start:stop])
        for n in sizes:
            score_lists[n].append(0.5 * (prior_logdet[n] - covariance_logdet(draws[:, :n])))
        decoded_mean = ae.decode(draws).mean(1)
        owners = torch.arange(start, stop, device=device) // per_field
        error = decoded_mean - theta[owners]
        field_mse.append(((error * torch.sparse.mm(mass, error.T).T).sum(-1) / area).cpu())
        print(
            f"[covariance comparison] {stop}/{len(history)} histories ({time.perf_counter() - started:.0f}s)",
            flush=True,
        )
    scores = {
        n: torch.cat(values).reshape(len(theta), per_field).cpu()
        for n, values in score_lists.items()
    }
    mse = torch.cat(field_mse).reshape(len(theta), per_field)
    rates = {n: random_win_rates(values) for n, values in scores.items()}
    rows = []
    for field in range(len(theta)):
        main = scores[sizes[-1]][field]
        rows.append(
            {
                "field": field + 1,
                "learned_score": main[0].item(),
                "random_mean_score": main[1:].mean().item(),
                "random_best_score": main[1:].max().item(),
                "random_designs_beaten": int((main[0] > main[1:]).sum()),
                "win_rate_percent": rates[sizes[-1]][field].item(),
                "win_rate_half_samples_percent": rates[sizes[0]][field].item(),
                "learned_field_rmse": mse[field, 0].sqrt().item(),
                "random_field_rmse": mse[field, 1:].mean().sqrt().item(),
            }
        )
    # Numerical ODE check on the learned design and the nearest random competitor
    # for every field, using precisely the same base samples.
    indices = []
    for field in range(len(theta)):
        row = scores[sizes[-1]][field]
        nearest = int((row[1:] - row[0]).abs().argmin()) + 1
        indices.extend([field * per_field, field * per_field + nearest])
    prior_sampler.n_steps *= 2
    posterior_sampler.n_steps *= 2
    finer_prior = covariance_logdet(sample_common_base(prior_sampler, base)[0])
    finer_scores = []
    for start in range(0, len(indices), cfg["histories_per_batch"]):
        selection = indices[start : start + cfg["histories_per_batch"]]
        finer = sample_common_base(posterior_sampler, base, history[selection])
        finer_scores.append(0.5 * (finer_prior - covariance_logdet(finer)))
    finer_scores = torch.cat(finer_scores).cpu()
    coarse_scores = scores[sizes[-1]].flatten()[indices]
    coarse_gap = coarse_scores[::2] - coarse_scores[1::2]
    finer_gap = finer_scores[::2] - finer_scores[1::2]
    metadata = {
        "metric": "0.5 * (logdet learned-flow prior covariance - logdet learned-flow posterior covariance)",
        "space": "standardized learned latent coordinates",
        "latent_dim": prior.dim,
        "fields": len(theta),
        "random_designs_per_field": cfg["random_designs"],
        "posterior_samples_per_history": cfg["posterior_samples"],
        "prior_samples": cfg["posterior_samples"],
        "prior_covariance": "learned prior flow",
        "regularization": "none; float64 covariance and Cholesky",
        "common_gaussian_base_samples": True,
        "noise_reference": "fixed initial sensor trajectory",
        "ode_steps": cfg["ode_steps"],
        "rk4_doubled_steps_max_score_change": (finer_scores - coarse_scores).abs().max().item(),
        "ode_ranking_check": {
            "coarse_policy_minus_nearest_random": coarse_gap.tolist(),
            "finer_policy_minus_nearest_random": finer_gap.tolist(),
            "nearest_competitor_rankings_unchanged": bool(
                torch.equal(coarse_gap.sign(), finer_gap.sign())
            ),
            "largest_policy_minus_random_gap_change": (finer_gap - coarse_gap).abs().max().item(),
        },
        "field_source": cfg["held_out_fields"],
        "field_indices": list(range(len(theta))),
        "policy_checkpoint": str(checkpoint_path),
        "policy_step": saved["step"],
        "flow_sha256": policy_cfg["flow_sha256"],
        "seed": cfg["seed"],
        "prior_logdet_by_sample_count": {n: v.item() for n, v in prior_logdet.items()},
        "results": rows,
        "reconstruction_comparison": summarize_rmse(mse),
        "seconds": time.perf_counter() - started,
        "interpretation": "Covariance-contraction analogue in the learned 64D latent representation, not the paper's physical-space Laplace D-optimality. Existing posterior undercoverage can inflate contraction scores.",
    }
    (out / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (out / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        out / "comparison.npz",
        scores=scores[sizes[-1]].numpy(),
        scores_half_samples=scores[sizes[0]].numpy(),
        field_mse=mse.numpy(),
        truth=theta.cpu().numpy(),
        learned_positions=learned.positions.cpu().numpy(),
        random_positions=np.stack(random_paths),
        ode_check_indices=np.array(indices),
        ode_check_finer_scores=finer_scores.numpy(),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    random_values = scores[sizes[-1]][:, 1:].numpy()
    axes[0].boxplot(
        list(random_values),
        positions=np.arange(1, len(theta) + 1),
        widths=0.45,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#c6dcec"},
        medianprops={"color": "#0072B2"},
    )
    axes[0].scatter(
        np.arange(1, len(theta) + 1),
        scores[sizes[-1]][:, 0],
        c="#D55E00",
        marker="*",
        s=160,
        label="Learned policy",
        zorder=5,
    )
    axes[0].set(
        xlabel="Held-out field",
        ylabel="Latent covariance-volume score",
        title="Learned policy vs 200 random designs per field",
    )
    axes[0].legend()
    axes[1].bar(
        np.arange(1, len(theta) + 1),
        rates[sizes[-1]],
        color="#0072B2",
        alpha=0.8,
        label=f"{sizes[-1]} posterior samples",
    )
    axes[1].scatter(
        np.arange(1, len(theta) + 1),
        rates[sizes[0]],
        c="#D55E00",
        marker="x",
        s=60,
        label=f"{sizes[0]} samples (stability check)",
    )
    axes[1].set(
        xlabel="Held-out field",
        ylabel="Random designs beaten (%)",
        ylim=(0, 105),
        xticks=np.arange(1, len(theta) + 1),
        title="Win rate under the same covariance metric",
    )
    axes[1].legend()
    fig.savefig(out / "design_comparison.png", dpi=170)
    fig.savefig(out / "design_comparison.pdf")
    plt.close(fig)
    plot_rmse_comparison(mse, out)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("runs/configs/pde/design_comparison.yaml")
    )
    args = parser.parse_args()
    evaluate(yaml.safe_load(args.config.read_text()))
