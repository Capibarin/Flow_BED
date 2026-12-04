"""Periodic policy evaluation on fixed validation rollouts (used by train_lf_policy.py).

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
true_eig  the exact EIG of the rollouts' designs (only for simulators with ``analytic_eig``, the linear-Gaussian toy:
          there it is a function of the designs alone)
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from flow_bed.pipeline.policy_loss import (
    divergence_loss,
    flow_time_point,
    j_bound_loss,
    j_loss,
    rollout,
)

METRICS = ("eig_div", "eig_j", "j_bound", "ba", "spce", "true_eig")
FLOW_TIME_METRICS = ("eig_div", "eig_j", "j_bound")

# training utility -> the metric that selects the best checkpoint (if evaluated)
SELECT = {"divergence": "eig_div", "j_loss": "eig_j", "j_bound": "j_bound", "density": "ba"}


@torch.no_grad()
def spce(sim, theta: Tensor, eps: Tensor, y: Tensor, n_contrastive: int, chunk: int = 2**18) -> float:
    """Mean sPCE over the rollouts (theta (B, d), designs eps (B, q, dx), observations y (B, q, dy))."""
    ll0 = sim.log_likelihood(theta, eps, y)  # (B,)
    lse = torch.full_like(ll0, -math.inf)  # running logsumexp over the contrastive samples
    per = max(1, chunk // len(theta))  # contrastive samples per pass
    for c0 in range(0, n_contrastive, per):
        c = min(per, n_contrastive - c0)
        th = sim.sample_prior(len(theta) * c, theta.device)
        ll = sim.log_likelihood(th, eps.repeat_interleave(c, 0), y.repeat_interleave(c, 0)).reshape(len(theta), c)
        lse = torch.logaddexp(lse, torch.logsumexp(ll, dim=1))
    return (ll0 - torch.logaddexp(lse, ll0) + math.log(n_contrastive + 1)).mean().item()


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
    ``spce`` needs ``spce_contrastive`` and a simulator with ``log_likelihood``, ``true_eig`` one with
    ``analytic_eig``."""
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}; choose from {METRICS}")
    if "spce" in metrics and (spce_contrastive is None or not hasattr(sim, "log_likelihood")):
        raise ValueError("spce needs spce_contrastive and a simulator with log_likelihood")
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
        if "spce" in metrics:
            torch.manual_seed(seed + 3)
            out["spce"] = spce(sim, theta, eps, y, spce_contrastive)
    return out
