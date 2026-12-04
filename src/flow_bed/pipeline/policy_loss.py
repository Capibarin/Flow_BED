"""Location-finding policy losses: roll out the policy, then score its final history with one of four utilities.

All utilities target EIG = E[log p(theta | h)] - E[log p(theta)] of the whole rollout h = h_{1:q} and are minimised
by the policy:

- ``divergence_loss``: -EIG = E[div_x w(x, tau, h)] at points x = tau theta + lambda_tau theta_0 of the flow path
  (the posterior flow contracts more than the prior flow), averaged over one or more flow times tau.
- ``density_loss``: -E[log q(theta | h)] from the guided flow ODE (Barber-Agakov).
- ``j_loss``: -omega_tau E||w||^2, the plug-in estimate of the EIG rate R(tau) = omega_tau E||w*||^2 (EIG is its
  integral over tau in [0, 1]); no bound: it is too large where w overshoots w*.
- ``spce_loss``: -sPCE with L contrastive prior samples and the simulator's true likelihood (iDAD-style; only for
  simulators with ``log_likelihood``, and no flow involved): a reference for what the policy class can reach.
- ``j_bound``: -J(tau) with J = omega_tau E[2 <w, r> - ||w||^2] and the flow-matching residual r = u_tau - v_prior(x),
  a lower bound on the rate: J - R = -omega_tau E||w - w*||^2 (notes/ideas/policy_objectives.md). The prior field is
  the one the guidance was trained against ("learned"): the learned prior's velocity v_prior(x) for a guidance trained
  with the residual loss, its score form (x + c_tau s_prior) / tau for checkpoints trained with the former score loss; an error delta in it raises J
  by omega_tau E||delta||^2, so J is then no certified bound. Or, for theta ~ N(0, I), the analytic score
  s_prior = -x / (tau^2 + lambda_tau^2) ("gaussian"; x ~ N(0, (tau^2 + lambda_tau^2) I)). Up to omega_tau ||r||^2, which
  does not depend on the policy, -J is the residual loss omega_tau ||r - w||^2.

Here omega_tau = tau / c_tau and c_tau = lambda_tau^2 - tau lambda_tau lambda_tau'. Both J losses use w = c_tau h
(``guidance.w_and_h``), so omega_tau ||w||^2 = tau c_tau ||h||^2 and omega_tau <w, r> = <h, tau r> with
tau r = -c_tau theta_0 / lambda_tau + x - tau v_prior(x) (= -c_tau (theta_0 / lambda_tau + s_prior(x)) in score
form), without division by tau or c_tau.

Typical step::

    theta = sim.sample_prior(B, device)
    point = flow_time_point(prior, theta, taus)       # divergence and J only, drawn before the rollout
    history = rollout(policy, guidance.encoder, sim, theta, q)
    loss = divergence_loss(guidance, point, history, divergence="exact")
    loss = density_loss(sampler, theta, history)     # or this
    loss = j_bound_loss(guidance, prior, point, history)  # or j_loss(guidance, prior, point, history)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from flow_bed.models.flow_matching import PriorFlowModel
from flow_bed.models.history_encoder import HistoryEncoder, SelfAttentionHistoryEncoder
from flow_bed.models.policy import Policy
from flow_bed.models.posterior_sampler import (
    PosteriorSampler,
    exact_divergence,
    hutchinson_divergence,
)
from flow_bed.simulators.location_finding import LocationFinding
from flow_bed.simulators.pharmacokinetic import Pharmacokinetic
from flow_bed.simulators.sir import SIR

Encoder = HistoryEncoder | SelfAttentionHistoryEncoder


def rollout(
    policy: Policy,
    flow_encoder: Encoder,
    sim: LocationFinding | Pharmacokinetic | SIR,
    theta: Tensor,
    q: int,
    *,
    detach_policy_input: bool = False,
    return_data: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor]:
    """Run the policy for ``q`` experiments on ``theta`` (B, d) and return the flow's final history h_{1:q}.

    The history (B, out_dim) is ``flow_encoder``'s (the guidance's) summary of all q designs and observations. The
    simulator is reparametrised, so gradients reach the designs through it. If ``policy.encoder`` is not
    ``flow_encoder``, the policy reads its own history encoder (trained with it). ``detach_policy_input``: the history
    the policy reads is detached, so the loss reaches each design only through its own observation.
    Simulators with ``order_design`` (SIR) constrain each design given the previous one (increasing times); the
    previous design is detached too under ``detach_policy_input``. ``return_data``: also return the designs (B, q, dx)
    and observations (B, q, dy).
    """
    own = policy.encoder if policy.encoder is not flow_encoder else None
    # phi of every observation is computed once and stored (tokens); the stored tokens are pooled at every step
    tok_f, tok_o = [], []
    h_f = flow_encoder.pool(theta.new_zeros(len(theta), 0, flow_encoder.embed_dim))  # empty history
    h_o = own.pool(theta.new_zeros(len(theta), 0, own.embed_dim)) if own is not None else None
    order = getattr(sim, "order_design", None)
    xi = None
    designs, observations = [], []
    for _ in range(q):
        h_in = h_o if own is not None else (h_f.detach() if detach_policy_input else h_f)
        raw = policy.design(h_in)[:, None]  # next design (B, 1, dx), from the history so far
        if order is None:
            xi = raw
        else:
            xi = order(raw, None if xi is None else (xi.detach() if detach_policy_input else xi))
        y_new = sim.simulate(theta, xi)
        if return_data:
            designs.append(xi)
            observations.append(y_new)
        tok_f.append(flow_encoder.tokens(y_new, xi))
        h_f = flow_encoder.pool(torch.cat(tok_f, dim=1))
        if own is not None:
            tok_o.append(own.tokens(y_new, xi))
            h_o = own.pool(torch.cat(tok_o, dim=1))
    if return_data:
        return h_f, torch.cat(designs, dim=1), torch.cat(observations, dim=1)
    return h_f


@dataclass
class FlowTimePoint:
    """Points of the flow path: for each of n_tau flow times, one point per sample, stacked tau-major (row k B + b is
    flow time k and sample b)."""

    tau: Tensor  # (n_tau B,) flow times, each shared by the whole batch
    x: Tensor  # (n_tau B, d) tau theta + lambda_tau theta_0, requires grad
    theta0: Tensor  # (n_tau B, d) the base noise theta_0 of x
    probe: Tensor  # (n_tau B, d) Hutchinson probes

    def taus(self, batch: int) -> Tensor:
        """The n_tau flow times."""
        return self.tau[::batch]


def flow_time_point(prior: PriorFlowModel, theta: Tensor, taus: Tensor) -> FlowTimePoint:
    """Points at the flow times ``taus`` (n_tau,) for ``theta`` (B, d): every flow time gets a fresh theta_0 and
    probe per sample."""
    taus = taus.reshape(-1).to(theta.device)
    ts, xs, noises, probes = [], [], [], []
    for tau0 in taus:
        tau = tau0.expand(len(theta))
        lam = prior.lambda_t(tau)[:, None]
        noise = torch.randn_like(theta)
        ts.append(tau)
        xs.append(tau[:, None] * theta + lam * noise)
        noises.append(noise)
        probes.append(torch.randn_like(theta))
    x = torch.cat(xs).requires_grad_(True)
    return FlowTimePoint(torch.cat(ts), x, torch.cat(noises), torch.cat(probes))


def divergence_loss(guidance, point: FlowTimePoint, history: Tensor, *, divergence: str) -> Tensor:
    """E[div_x w(x, tau, h)] for the final history ``history`` (B, out_dim), averaged over the flow times of ``point``.

    All flow times are evaluated in one guidance call on the n_tau B stacked points. ``divergence``: "exact" (trace
    via d autograd calls) or "hutchinson" (one probe per point). The derivatives are kept differentiable
    (create_graph), so the loss reaches the designs through ``history``.
    """
    n_tau = len(point.x) // len(history)
    w = guidance(point.x, point.tau, history.repeat(n_tau, 1))
    if divergence == "exact":
        div = exact_divergence(w, point.x, create_graph=True)
    else:
        div = hutchinson_divergence(w, point.x, point.probe, create_graph=True)
    return div.mean()


def contrastive_terms(
    sim, theta: Tensor, eps: Tensor, y: Tensor, n_contrastive: int, chunk: int = 2**18
) -> tuple[Tensor, Tensor]:
    """Per-rollout sPCE and sNMC (B,) each, differentiable in eps and y, for rollouts theta (B, d), designs eps
    (B, q, dx), observations y (B, q, dy), with the same L = ``n_contrastive`` prior samples theta_1..L per rollout:
        sPCE = log p(h | theta_0) - log sum_{l=0..L} p(h | theta_l) + log(L + 1)    (lower bound)
        sNMC = log p(h | theta_0) - log sum_{l=1..L} p(h | theta_l) + log(L)        (upper bound)"""
    ll0 = sim.log_likelihood(theta, eps, y)  # (B,)
    lse = torch.full_like(ll0, -math.inf)  # running logsumexp over the contrastive samples
    per = max(1, chunk // len(theta))  # contrastive samples per pass
    for c0 in range(0, n_contrastive, per):
        c = min(per, n_contrastive - c0)
        th = sim.sample_prior(len(theta) * c, theta.device)
        ll = sim.log_likelihood(th, eps.repeat_interleave(c, 0), y.repeat_interleave(c, 0)).reshape(len(theta), c)
        lse = torch.logaddexp(lse, torch.logsumexp(ll, dim=1))
    lower = ll0 - torch.logaddexp(lse, ll0) + math.log(n_contrastive + 1)
    upper = ll0 - lse + math.log(n_contrastive)
    return lower, upper


def spce_loss(sim, theta: Tensor, eps: Tensor, y: Tensor, n_contrastive: int) -> Tensor:
    """-sPCE of the rollouts (theta, designs eps, observations y from ``rollout(..., return_data=True)``)."""
    return -contrastive_terms(sim, theta, eps, y, n_contrastive)[0].mean()


def density_loss(sampler: PosteriorSampler, theta: Tensor, history: Tensor) -> Tensor:
    """-E[log q(theta | h)] with log q from the guided flow ODE (``sampler``'s solver and divergence estimator)."""
    return -sampler.log_prob(theta, history).mean()


def _j_terms(guidance, prior: PriorFlowModel, point: FlowTimePoint, history: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(h, tau, c_tau) at the points of ``point`` for the final history, with w = c_tau h; tau, c_tau are (n_tau B, 1)."""
    n_tau = len(point.x) // len(history)
    _, h = guidance.w_and_h(point.x, point.tau, history.repeat(n_tau, 1))
    t = point.tau[:, None]
    c_t = prior.lambda_t(t) ** 2 - prior.lambda_sp_t(t) * t
    return h, t, c_t


def j_loss(guidance, prior: PriorFlowModel, point: FlowTimePoint, history: Tensor) -> Tensor:
    """-omega_tau E||w||^2 = -E[tau c_tau ||h||^2], averaged over the flow times of ``point`` (direct EIG-rate
    estimate, no bound)."""
    h, t, c_t = _j_terms(guidance, prior, point, history)
    return -(t * c_t * h.pow(2).sum(-1, keepdim=True)).mean()


def gaussian_prior_score(prior: PriorFlowModel, x: Tensor, tau: Tensor) -> Tensor:
    """Exact marginal score of the path for theta ~ N(0, I): x ~ N(0, (tau^2 + lambda_tau^2) I), so
    s_prior = -x / (tau^2 + lambda_tau^2); ``x`` (N, d), ``tau`` (N,)."""
    t = tau[:, None]
    return -x / (t**2 + prior.lambda_t(t) ** 2)


def j_bound_loss(
    guidance, prior: PriorFlowModel, point: FlowTimePoint, history: Tensor, *, prior_field: str = "learned"
) -> Tensor:
    """-J = -omega_tau E[2 <w, r> - ||w||^2] = E[-2 <h, tau r> + tau c_tau ||h||^2], averaged over the flow times of
    ``point`` (lower bound on the EIG rate). ``prior_field``: "learned" (the frozen prior network, in the form the
    guidance was trained against: ``guidance.prior_form``, velocity for the residual loss, score for old checkpoints) or "gaussian" (the
    analytic score for theta ~ N(0, I))."""
    h, t, c_t = _j_terms(guidance, prior, point, history)
    lam = prior.lambda_t(t)
    x = point.x.detach()
    with torch.no_grad():
        if prior_field == "gaussian":
            t_r = -c_t * (point.theta0 / lam + gaussian_prior_score(prior, x, point.tau))
        elif prior_field == "learned":
            v_prior, s_prior = prior(x, point.tau)
            if getattr(guidance, "prior_form", "score") == "velocity":
                t_r = -c_t * point.theta0 / lam + x - t * v_prior
            else:
                t_r = -c_t * (point.theta0 / lam + s_prior)
        else:
            raise ValueError(f"unknown prior_field {prior_field!r}")
    return (-2 * (h * t_r).sum(-1, keepdim=True) + t * c_t * h.pow(2).sum(-1, keepdim=True)).mean()
