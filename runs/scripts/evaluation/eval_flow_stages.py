"""One fixed policy's rollouts scored by flow checkpoints from different stages of training (e.g. save_epochs of
runs/scripts/training/train_flow.py), against references that do not depend on the flow.

The policy must have its own history encoder (own_encoder: true): its designs then do not depend on the flow, and
with a fixed seed every checkpoint sees the same theta, designs and observations (checked). Per checkpoint (the
EIG estimates of flow_bed.pipeline.policy_eval, in nats):
    j_bound            J-bound with the learned prior network in r (prior_field learned)
    j_bound_gaussian   J-bound with the analytic N(0, I) prior field (a certified lower bound when theta ~ N(0, I))
    eig_j              plug-in E[omega ||w||^2];  eig_div  -E[div w];  ba  Barber-Agakov with log q from the flow ODE
and per flow time tau of the midpoint grid the integrands J_learned(tau), J_gaussian(tau) and omega E||w||^2 (their
grid averages are the j_bound, j_bound_gaussian and eig_j values). References, once (they depend only on the rollouts
and the true likelihood): sPCE (lower) and sNMC (upper bound on the EIG of the designs) for each L of --spce-L.

Writes <out>/stages.csv (one row per checkpoint), <out>/j_tau.csv (checkpoint x tau) and <out>/references.csv
(one row per L); plot them with runs/scripts/figures/flow_stages_figures.py.

    python runs/scripts/evaluation/eval_flow_stages.py --policy checkpoints/pk_policy_q5_jbound_best.pt \
        --flows checkpoints/pk_flow_q5_ep*.pt --out outputs/pk_flow_stages
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch

from flow_bed.models import PosteriorSampler
from flow_bed.pipeline.builders import build_flow, build_sim, load_policy
from flow_bed.pipeline.policy_eval import contrastive_bounds, evaluate_policy
from flow_bed.pipeline.policy_loss import flow_time_point, j_bound_loss, j_loss, rollout

FLOW_METRICS = ["j_bound", "eig_j", "eig_div"]  # ba is computed here in chunks (the ODE solve of all rollouts at once
# does not fit in GPU memory); with exact divergences it uses no random numbers, so chunking does not change it


def load_flow(path: Path, sim, device):
    ck = torch.load(path, map_location=device)
    prior, guidance = build_flow(ck["config"], sim)
    prior.load_state_dict(ck["prior"])
    guidance.load_state_dict(ck["guidance"])
    prior.to(device).eval().requires_grad_(False)
    guidance.to(device).eval().requires_grad_(False)
    return ck, prior, guidance


def validation_rollouts(policy, guidance, sim, q: int, batch: int, seed: int, device):
    """theta, the flow's final history, designs and observations: the draws of evaluate_policy (same seed)."""
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        theta = sim.sample_prior(batch, device)
        with torch.no_grad():
            history, eps, y = rollout(policy, guidance.encoder, sim, theta, q, return_data=True)
    return theta, history, eps, y


def j_per_tau(prior, guidance, theta, history, n_tau: int, seed: int, device):
    """(tau, J_learned, J_gaussian, omega E||w||^2) on the midpoint grid, at the flow-time points of evaluate_policy."""
    rows = []
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed + 1)
        for tau in (torch.arange(n_tau, device=device) + 0.5) / n_tau:
            point = flow_time_point(prior, theta, tau.reshape(1))
            rows.append((
                tau.item(),
                -j_bound_loss(guidance, prior, point, history, prior_field="learned").item(),
                -j_bound_loss(guidance, prior, point, history, prior_field="gaussian").item(),
                -j_loss(guidance, prior, point, history).item(),
            ))
    return rows


def barber_agakov(sampler, theta, history, chunk: int) -> float:
    """E[log q(theta | h)] - E[log p(theta)] (the ba metric of evaluate_policy), in chunks of rollouts."""
    log_q = torch.cat([sampler.log_prob(t, h).detach() for t, h in zip(theta.split(chunk), history.split(chunk),
                                                                          strict=True)])
    log_p = -0.5 * (theta**2).sum(-1) - 0.5 * theta.shape[-1] * math.log(2 * math.pi)
    return (log_q - log_p).mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policy", type=Path, required=True, help="checkpoint of train_policy.py with own_encoder")
    parser.add_argument("--flows", type=Path, nargs="+", required=True, help="flow checkpoints (stages)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--batch", type=int, default=4096, help="validation rollouts")
    parser.add_argument("--n-tau", type=int, default=64, help="flow times of the midpoint grid")
    parser.add_argument("--spce-L", type=int, nargs="+", default=[500, 1000, 2000, 5000])
    parser.add_argument("--divergence", choices=["exact"], default="exact", help="exact only: ba is chunked")
    parser.add_argument("--solver", default="dopri5", help="ODE solver of ba")
    parser.add_argument("--tol", type=float, default=1e-4, help="ODE tolerance of ba")
    parser.add_argument("--ba-chunk", type=int, default=512, help="rollouts per ODE solve of ba")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    dev = torch.device(args.device)

    pk = torch.load(args.policy, map_location=dev)
    if "encoder" not in pk:
        raise SystemExit("the policy must have its own encoder (own_encoder: true), else its designs depend on the flow")
    q = pk["config"]["Q"]
    flows = sorted(args.flows, key=lambda p: torch.load(p, map_location="cpu")["epoch"])
    sim = None
    reference = None  # (theta, eps, y) of the first checkpoint
    stage_rows, tau_rows = [], []
    t0 = time.time()
    for path in flows:
        if sim is None:
            sim = build_sim(torch.load(path, map_location="cpu")["config"])
            sim.prepare(dev)
        ck, prior, guidance = load_flow(path, sim, dev)
        policy = load_policy(pk, guidance, sim).to(dev).eval().requires_grad_(False)
        theta, history, eps, y = validation_rollouts(policy, guidance, sim, q, args.batch, args.seed, dev)
        if reference is None:
            reference = (theta, eps, y)
        elif not all(torch.equal(a, b) for a, b in zip(reference, (theta, eps, y), strict=True)):
            raise SystemExit(f"{path}: the rollouts differ from the first checkpoint's (designs must not depend on it)")
        sampler = PosteriorSampler(prior, guidance, solver=args.solver, atol=args.tol, rtol=args.tol,
                                   divergence=args.divergence)
        common = {"q": q, "batch": args.batch, "n_tau": args.n_tau, "divergence": args.divergence,
                  "spce_contrastive": None, "seed": args.seed, "device": dev}
        metrics = evaluate_policy(policy, guidance, prior, sampler, sim, FLOW_METRICS, prior_field="learned", **common)
        metrics["ba"] = barber_agakov(sampler, theta, history, args.ba_chunk)
        metrics["j_bound_gaussian"] = evaluate_policy(
            policy, guidance, prior, sampler, sim, ["j_bound"], prior_field="gaussian", **common
        )["j_bound"]
        per_tau = j_per_tau(prior, guidance, theta, history, args.n_tau, args.seed, dev)
        for i, key in ((1, "j_bound"), (2, "j_bound_gaussian"), (3, "eig_j")):  # the grid averages are the metrics
            mean = sum(r[i] for r in per_tau) / len(per_tau)
            if not math.isclose(mean, metrics[key], rel_tol=1e-3, abs_tol=1e-4):
                raise SystemExit(f"{path}: per-tau {key} {mean:.5f} != {metrics[key]:.5f}")
        epoch = ck["epoch"]
        stage_rows.append({"epoch": epoch, "checkpoint": str(path), **metrics})
        tau_rows += [(epoch, *r) for r in per_tau]
        print(f"epoch {epoch:4d}  " + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items())
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    theta, eps, y = reference
    ref_rows = []
    for n in args.spce_L:
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(args.seed + 3)
            lower, upper = contrastive_bounds(sim, theta, eps, y, n)
        se = lambda v: v.std().item() / math.sqrt(len(v))
        ref_rows.append((n, lower.mean().item(), se(lower), upper.mean().item(), se(upper)))
        print(f"L {n:6d}  sPCE {ref_rows[-1][1]:.4f} ± {ref_rows[-1][2]:.4f}  "
              f"sNMC {ref_rows[-1][3]:.4f} ± {ref_rows[-1][4]:.4f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "stages.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stage_rows[0]))
        writer.writeheader()
        writer.writerows(stage_rows)
    with open(args.out / "j_tau.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "tau", "j_learned", "j_gaussian", "eig_j"])
        writer.writerows(tau_rows)
    with open(args.out / "references.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["L", "spce", "spce_se", "snmc", "snmc_se"])
        writer.writerows(ref_rows)
    print(f"wrote {args.out}/stages.csv, j_tau.csv, references.csv")


if __name__ == "__main__":
    main()
