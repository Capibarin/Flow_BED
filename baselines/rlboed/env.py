"""RL-BOED's hidden-parameter MDP (Blau et al. 2022, arXiv:2202.00821, Sec. 3) on a flow_bed simulator, batched.

An episode draws theta_0 ~ prior (the true parameter) and L contrastive samples theta_1..L ~ prior, fixed for the
episode. After the design eps_t and outcome y_t ~ p(y | theta_0, eps_t), the reward is the increment of the sPCE
(paper Eq. 13):

    r_t = log p(y_t | theta_0, eps_t) - log sum_l C_t[l] + log sum_l C_{t-1}[l],   C_t[l] = prod_{k<=t} p(y_k | theta_l, eps_k)

over l = 0..L, with C_0 = 1 (so log sum_l C_0[l] = log(L + 1)). The T rewards of an episode telescope to
sPCE = log p(h | theta_0) - log sum_{l=0..L} p(h | theta_l) + log(L + 1), as in ``flow_bed``'s ``contrastive_terms``.
"""

from __future__ import annotations

import torch
from torch import Tensor


class ContrastiveEnv:
    """``B`` parallel episodes of ``sim`` with ``L`` contrastive samples each."""

    def __init__(self, sim, L: int, chunk: int = 2**21):
        self.sim, self.L, self.chunk = sim, L, chunk

    def reset(self, theta0: Tensor) -> None:
        """New episodes with true parameters ``theta0`` (B, p) and fresh contrastive samples."""
        b = len(theta0)
        self.theta0 = theta0
        self.theta = torch.cat(
            [
                theta0[:, None],
                self.sim.sample_prior(b * self.L, theta0.device).reshape(b, self.L, -1),
            ],
            1,
        )  # (B, L + 1, p); index 0 is theta0
        self.log_c = theta0.new_zeros(b, self.L + 1)
        self.t = 0

    @torch.no_grad()
    def step(self, eps: Tensor) -> tuple[Tensor, Tensor]:
        """Designs ``eps`` (B, de) -> (outcomes y (B, dy), rewards (B,))."""
        b, n = self.theta.shape[:2]
        y = self.sim.simulate(self.theta0, eps[:, None])[:, 0]  # (B, dy)
        prev = self.log_c.logsumexp(1)
        rows = max(1, self.chunk // n)
        ll = torch.empty_like(self.log_c)
        for r0 in range(0, b, rows):
            r1 = min(b, r0 + rows)
            k = (r1 - r0) * n
            ll[r0:r1] = self.sim.log_likelihood(
                self.theta[r0:r1].reshape(k, -1),
                eps[r0:r1].repeat_interleave(n, 0)[:, None],
                y[r0:r1].repeat_interleave(n, 0)[:, None],
            ).reshape(r1 - r0, n)
        self.log_c += ll
        reward = ll[:, 0] - self.log_c.logsumexp(1) + prev
        self.t += 1
        return y, reward
