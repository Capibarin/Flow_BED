"""Pharmacokinetic model (iDAD, Ivanova et al. 2021, arXiv:2111.02329, Sec. 5.2 and App. D.5; after Ryan et al.).

Parameters (k_a, k_e, V): absorption rate, elimination rate and volume, with independent log-normal priors
    log(k_a, k_e, V) ~ N((log 1, log 0.1, log 20), 0.05 I)                      (0.05 is a variance)
The flow sees the standardised log-parameters  theta = (log(k_a, k_e, V) - loc) / sqrt(0.05) ~ N(0, I).

Design: the blood-sampling time tau in (0, 24) hours after the dose. The design seen by the policy and the history
encoder is eps in (-1, 1), with tau = 12 (1 + eps) (the policy bounds it with design_bound 1, bound_type coord;
iDAD uses tau = 24 sigmoid(u)). Random designs: eps ~ U(-1, 1), i.e. tau ~ U(0, 24).

Observation (reparametrised, differentiable in eps):
    z = D_V / V * k_a / (k_a - k_e) * (exp(-k_e tau) - exp(-k_a tau)),    D_V = 400
    y = z (1 + e) + n,   e ~ N(0, 0.01),  n ~ N(0, 0.1)     i.e.  y ~ N(z, 0.01 z^2 + 0.1)
z is evaluated in a form that is also stable (and has the right limit) at k_a = k_e.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


class Pharmacokinetic:
    def __init__(
        self,
        dose_over_volume: float = 400.0,
        prior_loc: tuple[float, float, float] = (0.0, math.log(0.1), math.log(20.0)),
        prior_var: float = 0.05,
        mult_var: float = 0.01,
        add_var: float = 0.1,
        t_max: float = 24.0,
    ):
        self.dim, self.eps_dim, self.y_dim = 3, 1, 1
        self.dose_over_volume = dose_over_volume
        self.prior_loc = torch.tensor(prior_loc)
        self.prior_scale = math.sqrt(prior_var)
        self.mult_var, self.add_var, self.t_max = mult_var, add_var, t_max

    def params(self, theta: Tensor) -> Tensor:
        """Standardised theta (B, 3) -> (k_a, k_e, V) (B, 3)."""
        return torch.exp(self.prior_loc.to(theta) + self.prior_scale * theta)

    def time(self, eps: Tensor) -> Tensor:
        """Design eps in (-1, 1) -> sampling time tau in (0, t_max)."""
        return 0.5 * self.t_max * (1 + eps)

    def sample_prior(self, n: int, device=None) -> Tensor:
        """theta ~ N(0, I), shape (n, 3)."""
        return torch.randn(n, self.dim, device=device)

    def sample_design(self, n: int, n_obs: int = 1, device=None) -> Tensor:
        """Random designs eps ~ U(-1, 1) (tau ~ U(0, t_max)), shape (n, n_obs, 1)."""
        return 2 * torch.rand(n, n_obs, 1, device=device) - 1

    def mean(self, theta: Tensor, eps: Tensor) -> Tensor:
        """theta (B, 3), eps (B, n, 1) -> noise-free concentration z (B, n, 1)."""
        k_a, k_e, v = self.params(theta)[:, None, :].unbind(-1)  # each (B, 1)
        tau = self.time(eps)[..., 0]  # (B, n)
        # k_a / (k_a - k_e) (e^{-k_e tau} - e^{-k_a tau}) = k_a tau e^{-k_e tau} (1 - e^{-x}) / x,  x = (k_a - k_e) tau
        x = (k_a - k_e) * tau
        small = x.abs() < 1e-6
        ratio = torch.where(small, 1 - x / 2, -torch.expm1(-x) / torch.where(small, torch.ones_like(x), x))
        z = self.dose_over_volume / v * k_a * tau * torch.exp(-k_e * tau) * ratio
        return z[..., None]

    def log_likelihood(self, theta: Tensor, eps: Tensor, y: Tensor) -> Tensor:
        """log p(y | theta, eps) summed over observations: theta (B, 3), eps and y (B, n, 1) -> (B,)."""
        z = self.mean(theta, eps)
        var = self.mult_var * z**2 + self.add_var
        return (-0.5 * (y - z) ** 2 / var - 0.5 * torch.log(2 * math.pi * var)).sum((-2, -1))

    def simulate(self, theta: Tensor, eps: Tensor) -> Tensor:
        """theta (B, 3), eps (B, n, 1) -> y (B, n, 1)."""
        z = self.mean(theta, eps)
        return z * (1 + math.sqrt(self.mult_var) * torch.randn_like(z)) + math.sqrt(self.add_var) * torch.randn_like(z)

    def sample_joint(self, n: int, n_obs: int = 1, device=None) -> tuple[Tensor, Tensor, Tensor]:
        theta = self.sample_prior(n, device)
        eps = self.sample_design(n, n_obs, device)
        return theta, eps, self.simulate(theta, eps)
