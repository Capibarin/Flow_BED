"""Estimates of the information gained about a Hodgkin-Huxley cell, shared by training and evaluation.

  BA     log q(z_true | h) - log p(z_true), log q from the flow's ODE (ba_gain)
  path   our bound: E_t[t (2 (u_t - v) . h - c_t |h|^2)], t ~ U(0, 1), v the prior velocity and h the guidance's
         output (w = c_t h): the negative of the matching loss with the weight 1 / b_t = t / c_t (path_bound)
Averaged over cells, both are lower bounds on the expected information gain of the design rule that produced the
histories.
"""

from __future__ import annotations

import torch
from torch import Tensor

from flow_bed.hh.builders import log_prior_z


def matching_draws(prior, z: Tensor, M: int, gen: torch.Generator | None = None) -> dict:
    """M flow times per cell, one in each of M equal slices of (0, 1), each with its own noise sample.

    z (B, d) -> tensors of M * B rows, block m holding the B cells in order: t (M B, 1), the point x on the path, the
    regression target r = u_t - v_prior(x, t) with the learned prior velocity, c_t and the weight 1 / b_t = t / c_t.
    """
    B, dev = z.shape[0], z.device
    t = (torch.arange(M, device=dev)[:, None] + torch.rand(M, B, device=dev, generator=gen)) / M
    t = t.clamp(max=1 - 1e-6).reshape(-1, 1)
    zm = z.repeat(M, 1)
    z0 = torch.randn(zm.shape, device=dev, generator=gen)
    lam, lam_sp = prior.lambda_t(t), prior.lambda_sp_t(t)
    x = t * zm + lam * z0
    u = zm + lam_sp / lam * z0
    c = lam**2 - lam_sp * t
    with torch.no_grad():
        r = u - prior(x, t[:, 0])
    return {"t": t, "x": x, "u": u, "r": r, "c": c, "inv_b": t / c, "M": M}


@torch.no_grad()
def path_bound(prior, guidance, z: Tensor, history: Tensor, M: int = 256, exact_prior: bool = True,
               gen: torch.Generator | None = None) -> Tensor:
    """Our bound per cell (B,), in nats: z (B, d) true parameters, history (B, out) encoded histories.

    exact_prior: v is the velocity of the exact prior N(0, I), x (t + lambda lambda') / (t^2 + lambda^2); else the
    learned prior flow. The M flow times are evaluated one slice at a time.
    """
    out = torch.zeros(z.shape[0], device=z.device)
    for m in range(M):
        t = (m + torch.rand(z.shape[0], 1, device=z.device, generator=gen)) / M
        z0 = torch.randn(z.shape, device=z.device, generator=gen)
        lam, lam_sp = prior.lambda_t(t), prior.lambda_sp_t(t)
        x = t * z + lam * z0
        u = z + lam_sp / lam * z0
        c = lam**2 - lam_sp * t
        _, h = guidance.w_and_h(x, t[:, 0], history)
        v = x * (t + lam_sp) / (t**2 + lam**2) if exact_prior else prior(x, t[:, 0])
        out += (t * (2 * (u - v) * h - c * h**2)).sum(-1) / M
    return out


@torch.no_grad()
def ba_gain(sampler, z: Tensor, history: Tensor, chunk: int = 8000) -> Tensor:
    """log q(z | h) - log p(z) per cell (B,), in nats; values that are not finite count as -50."""
    out = [sampler.log_prob(z[s : s + chunk], history[s : s + chunk]) - log_prior_z(z[s : s + chunk])
           for s in range(0, z.shape[0], chunk)]
    return torch.nan_to_num(torch.cat(out), nan=-50.0, neginf=-50.0).clamp(min=-50.0)


@torch.no_grad()
def oracle_sweeps(sampler, guidance, z: Tensor, y: Tensor, eps: Tensor, Q: int) -> Tensor:
    """Greedy oracle on stored sweeps: z (n, d), y (n, S, D) network inputs, eps (n, S, 1) -> indices (n, Q).

    At each step every cell takes, among its S stored sweeps not used yet, the one that raises its own BA gain most
    under the flow. The choice uses the true parameters and the observed outcomes, which no design rule can do.
    """
    n, S = eps.shape[:2]
    rows = torch.arange(n, device=z.device)
    chosen = torch.zeros(n, 0, dtype=torch.long, device=z.device)
    avail = torch.ones(n, S, dtype=torch.bool, device=z.device)
    for q in range(1, Q + 1):
        cand = torch.arange(S, device=z.device)[None, :, None].expand(n, S, 1)
        idx = torch.cat([chosen[:, None, :].expand(n, S, q - 1), cand], dim=2).reshape(n * S, q)
        r = rows.repeat_interleave(S)[:, None]
        g = ba_gain(sampler, z.repeat_interleave(S, 0), guidance.encoder(y[r, idx], eps[r, idx]))
        best = g.reshape(n, S).masked_fill(~avail, -1e9).argmax(1)
        chosen = torch.cat([chosen, best[:, None]], dim=1)
        avail[rows, best] = False
    return chosen
