"""Rollouts and MI bounds of iDAD on a flow_bed simulator (``flow_bed.simulators.base.Simulator``).

Designs. The design network emits unconstrained u; the simulator receives eps = to_design(u):
eps = box tanh(u / 2) if the simulator has a ``design_box`` (PK: tau = 12 (1 + eps) = 24 sigmoid(u), exactly
iDAD's transform), else eps = u; simulators with ``order_design`` (SIR) then constrain it given the previous design.
The networks see u, as in iDAD. The simulator is reparametrised, so gradients reach u through y.

Bounds (all lower bounds on the EIG of the T-step policy, larger is better; ``*_loss`` = -bound up to constants):
- InfoNCE with the separable critic's B x B scores: mean_i [S_ii - logsumexp_j S_ij] + log B (at most log B).
- NWJ: mean_i S_ii - e^{-1} mean_{i != j} exp(S_ij).
- sPCE (DAD, explicit likelihood, no critic): flow_bed's ``contrastive_terms`` with L prior contrastive samples.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from flow_bed.pipeline.policy_loss import contrastive_terms


def to_design(sim, u: Tensor) -> Tensor:
    box = getattr(sim, "design_box", None)
    return u if box is None else box * torch.tanh(u / 2)


def rollout(
    sim, design_net, theta: Tensor, T: int, random_range: float | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """T experiments on theta (B, p): (u (B, T, du), eps (B, T, de), y (B, T, dy)). ``random_range`` r: designs
    u ~ U(-r, r) instead of the design network (iDAD's critic warm-up); ``design_net`` may then be None."""
    order = getattr(sim, "order_design", None)
    us, eps, ys = [], [], []
    for _ in range(T):
        if random_range is not None:
            u = (2 * torch.rand(len(theta), sim.eps_dim, device=theta.device) - 1) * random_range
        else:
            hist_u = torch.cat(us, 1) if us else theta.new_zeros(len(theta), 0, sim.eps_dim)
            hist_y = torch.cat(ys, 1) if ys else theta.new_zeros(len(theta), 0, sim.y_dim)
            u = design_net(hist_u, hist_y)
        u = u[:, None]
        xi = to_design(sim, u)
        if order is not None:
            xi = order(xi, eps[-1] if eps else None)
        us.append(u)
        eps.append(xi)
        ys.append(sim.simulate(theta, xi))
    return torch.cat(us, 1), torch.cat(eps, 1), torch.cat(ys, 1)


def infonce(scores: Tensor) -> Tensor:
    """InfoNCE bound from B x B scores (positives on the diagonal)."""
    return (scores.diagonal() - scores.logsumexp(dim=1)).mean() + math.log(len(scores))


def nwj(scores: Tensor) -> Tensor:
    """NWJ bound from B x B scores (positives on the diagonal)."""
    b = len(scores)
    off = ~torch.eye(b, dtype=torch.bool, device=scores.device)
    return scores.diagonal().mean() - math.exp(-1) * scores[off].exp().mean()


def mi_bound(cfg: dict, sim, critic, theta: Tensor, u: Tensor, eps: Tensor, y: Tensor) -> Tensor:
    """The training bound of ``cfg["mi_estimator"]`` for the rollouts (differentiable)."""
    est = cfg["mi_estimator"]
    if est == "spce":
        return contrastive_terms(sim, theta, eps, y, cfg["spce_L"])[0].mean()
    scores = critic(theta, u, y)
    return infonce(scores) if est == "infonce" else nwj(scores)
