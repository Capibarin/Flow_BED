"""Periodic policy evaluation on fixed validation rollouts (used by train_policy.py).

Every call draws the same validation set: theta, simulator noise, flow-time points and probes come from a fixed
seed inside ``torch.random.fork_rng``, so the training random stream is untouched and successive evaluations differ
only through the policy (common random numbers). The flow-time metrics, ba and spce each draw from their own seeded
stream after the rollout, so a metric's value does not depend on which other metrics are evaluated. The rollout has the full length Q. The caller chooses the metrics
(``METRICS``; all EIG estimates in nats, larger is better):

eig_div   -E[div w] averaged over n_tau flow times on the midpoint grid of [0, 1] (the divergence utility)
eig_j     E[omega_tau ||w||^2] on the same grid (the j_loss utility; plug-in, not a bound)
j_bound   E[J(tau)] on the same grid (the j_bound utility, with the training prior_field; a lower bound up to the
          learned prior's error)
ba        E[log q(theta | h)] - E[log p(theta)] with log q from the flow ODE (Barber-Agakov, log p(theta) of N(0, I);
          an ODE solve per rollout, the most expensive)
spce      sPCE lower bound with L contrastive prior samples and the simulator's true likelihood (only for simulators
          with ``log_likelihood``; at most log(L + 1))
snmc      sNMC upper bound with the same L contrastive samples and likelihood (only with ``log_likelihood``); for
          every L, spce <= EIG <= snmc, and both tighten as L grows
true_eig  the exact EIG of the rollouts' designs (only for simulators with ``analytic_eig``, the linear-Gaussian toy:
          there it is a function of the designs alone)
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from flow_bed.pipeline.policy_loss import (
    contrastive_terms,
    divergence_loss,
    flow_time_point,
    j_bound_loss,
    j_loss,
    rollout,
)

METRICS = ("eig_div", "eig_j", "j_bound", "ba", "spce", "snmc", "true_eig")
FLOW_TIME_METRICS = ("eig_div", "eig_j", "j_bound")

# training utility -> the metric that selects the best checkpoint (if evaluated)
SELECT = {"divergence": "eig_div", "j_loss": "eig_j", "j_bound": "j_bound", "density": "ba", "spce": "spce"}


@torch.no_grad()
def contrastive_bounds(
    sim, theta: Tensor, eps: Tensor, y: Tensor, n_contrastive: int, chunk: int = 2**18
) -> tuple[Tensor, Tensor]:
    """Per-rollout sPCE and sNMC (B,) each, without gradients (``policy_loss.contrastive_terms``)."""
    return contrastive_terms(sim, theta, eps, y, n_contrastive, chunk)


def evaluate_policy(
    policy,
    guidance,
    prior,
    sampler,
    sim,
    metrics: list[str],
    *,
    q: int,
    batch: int,
    n_tau: int,
    divergence: str,
    prior_field: str,
    spce_contrastive: int | None,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """The ``metrics`` (names from ``METRICS``) for ``policy``, which is unchanged (its parameters get no gradients).
    ``spce`` and ``snmc`` need ``spce_contrastive`` and a simulator with ``log_likelihood``, ``true_eig`` one with
    ``analytic_eig``."""
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}; choose from {METRICS}")
    contrastive = [m for m in ("spce", "snmc") if m in metrics]
    if contrastive and (spce_contrastive is None or not hasattr(sim, "log_likelihood")):
        raise ValueError("spce and snmc need spce_contrastive and a simulator with log_likelihood")
    if "true_eig" in metrics and not hasattr(sim, "analytic_eig"):
        raise ValueError("true_eig needs a simulator with analytic_eig")
    out: dict[str, float] = {}
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        theta = sim.sample_prior(batch, device)
        with torch.no_grad():
            history, eps, y = rollout(policy, guidance.encoder, sim, theta, q, return_data=True)
        losses = {
            "eig_div": lambda p: divergence_loss(guidance, p, history, divergence=divergence),
            "eig_j": lambda p: j_loss(guidance, prior, p, history),
            "j_bound": lambda p: j_bound_loss(guidance, prior, p, history, prior_field=prior_field),
        }
        wanted = [m for m in FLOW_TIME_METRICS if m in metrics]
        if wanted:
            torch.manual_seed(seed + 1)
            taus = (torch.arange(n_tau, device=device) + 0.5) / n_tau
            sums = dict.fromkeys(wanted, 0.0)
            for tau in taus:  # one flow time at a time (bounded memory); derivatives only in x
                point = flow_time_point(prior, theta, tau.reshape(1))
                for m in wanted:
                    sums[m] += losses[m](point).item()
            out.update({m: -s / n_tau for m, s in sums.items()})
        if "ba" in metrics:
            torch.manual_seed(seed + 2)
            log_q = sampler.log_prob(theta, history).detach()
            log_p = -0.5 * (theta**2).sum(-1) - 0.5 * theta.shape[-1] * math.log(2 * math.pi)
            out["ba"] = (log_q - log_p).mean().item()
        if "true_eig" in metrics:
            out["true_eig"] = sim.analytic_eig(eps).mean().item()
        if contrastive:
            torch.manual_seed(seed + 3)
            lower, upper = contrastive_bounds(sim, theta, eps, y, spce_contrastive)
            out.update({m: v.mean().item() for m, v in (("spce", lower), ("snmc", upper)) if m in contrastive})
    return out
