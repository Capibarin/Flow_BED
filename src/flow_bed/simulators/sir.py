"""Stochastic SIR epidemic (iDAD, Ivanova et al. 2021, arXiv:2111.02329, Sec. 5.3 and App. D.6; their code).

Parameters: infection rate beta and recovery rate gamma, with independent log-normal priors
    log beta ~ N(log 0.5, 0.5^2),   log gamma ~ N(log 0.1, 0.5^2)
The flow sees the standardised log-parameters  theta = (log(beta, gamma) - loc) / 0.5 ~ N(0, I).

State X = (S, I) with population N = 500 and X(0) = (498, 2); the Ito SDE
    dS = -p dt - sqrt(p) dW_1,   dI = (p - r) dt + sqrt(p) dW_1 - sqrt(r) dW_2,   p = beta S I / N,  r = gamma I
is solved by Euler-Maruyama with step ``sde_dt`` (iDAD: 0.01) on [0, 100], the state clamped to [0, N] after every
step (as in iDAD), and I is stored every ``save_dt``.

Design: the measurement time tau in (0.01, 99.99) (iDAD's bounds). The design seen by the policy and the history
encoder is eps in (-1, 1), tau = t_min + (1 + eps) / 2 (t_max - t_min) (policy: design_bound 1, bound_type coord).
Policy designs are increasing in time within a rollout, as in iDAD's SIR runs: ``order_design`` turns the policy's
output a in (-1, 1) into eps_t = eps_{t-1} + (1 + a) / 2 (1 - eps_{t-1}), eps_0 = -1 (iDAD: tau_t = tau_{t-1} +
sigmoid(u) (t_max - tau_{t-1})). Random designs (flow training) are unordered, eps ~ U(-1, 1): one path is observed,
so the order of the measurements does not change the posterior. The observation is the noiseless infected count y = I(tau), linearly interpolated
between stored times; the gradient in tau is the slope of the stored path there (iDAD: nearest grid point and a
central difference).

All observations of one sample come from one path, so they are correlated given theta. As in iDAD, the paths are
pre-simulated: the simulator holds a bank of ``n_paths`` (theta, path) pairs per device (built on first use from
``seed``), ``sample_prior`` draws from the bank (the prior is the bank's empirical distribution) and ``simulate``
finds each theta's path in the bank, so theta must come from ``sample_prior`` (else ValueError). Unlike iDAD, paths
whose epidemic dies out are kept.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


class SIR:
    def __init__(
        self,
        n_paths: int = 100_000,
        sde_dt: float = 0.01,
        save_dt: float = 0.01,
        seed: int = 0,
        population: float = 500.0,
        initial_infected: float = 2.0,
        prior_loc: tuple[float, float] = (math.log(0.5), math.log(0.1)),
        prior_scale: float = 0.5,
        horizon: float = 100.0,
        t_min: float = 0.01,
        t_max: float = 99.99,
        chunk: int = 20_000,
    ):
        self.dim, self.eps_dim, self.y_dim = 2, 1, 1
        self.n_paths, self.sde_dt, self.save_dt, self.seed = n_paths, sde_dt, save_dt, seed
        self.population, self.initial_infected = population, initial_infected
        self.prior_loc, self.prior_scale = torch.tensor(prior_loc), prior_scale
        self.horizon, self.t_min, self.t_max, self.chunk = horizon, t_min, t_max, chunk
        self.save_every = round(save_dt / sde_dt)
        self.n_steps = round(horizon / sde_dt)
        if abs(self.save_every * sde_dt - save_dt) > 1e-9 or self.n_steps % self.save_every:
            raise ValueError("save_dt must be a multiple of sde_dt that divides the horizon")
        self._banks: dict[str, tuple[Tensor, Tensor, Tensor]] = {}

    def params(self, theta: Tensor) -> Tensor:
        """Standardised theta (B, 2) -> (beta, gamma) (B, 2)."""
        return torch.exp(self.prior_loc.to(theta) + self.prior_scale * theta)

    def time(self, eps: Tensor) -> Tensor:
        """Design eps in (-1, 1) -> measurement time tau in (t_min, t_max)."""
        return self.t_min + 0.5 * (1 + eps) * (self.t_max - self.t_min)

    @torch.no_grad()
    def solve(self, theta: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """Euler-Maruyama paths of I for theta (B, 2): (B, horizon / save_dt + 1), I at 0, save_dt, ..., horizon."""
        beta, gamma = self.params(theta).unbind(-1)
        n, big_n, dt = len(theta), self.population, self.sde_dt
        s = theta.new_full((n,), big_n - self.initial_infected)
        i = theta.new_full((n,), self.initial_infected)
        out = [i.clone()]
        for step in range(1, self.n_steps + 1):
            p = beta * s * i / big_n
            r = gamma * i
            dw = math.sqrt(dt) * torch.randn(n, 2, device=theta.device, dtype=theta.dtype, generator=generator)
            noise_inf = p.sqrt() * dw[:, 0]
            s, i = s - p * dt - noise_inf, i + (p - r) * dt + noise_inf - r.sqrt() * dw[:, 1]
            s, i = s.clamp(0.0, big_n), i.clamp(0.0, big_n)
            if step % self.save_every == 0:
                out.append(i.clone())
        return torch.stack(out, dim=1)

    def bank(self, device) -> tuple[Tensor, Tensor, Tensor]:
        """(theta (n_paths, 2) sorted by theta[:, 0], paths (n_paths, n_grid), sorted keys theta[:, 0]) on ``device``."""
        device = torch.device(device if device is not None else "cpu")
        key = str(device)
        if key not in self._banks:
            gen = torch.Generator(device=device).manual_seed(self.seed)
            theta = torch.randn(self.n_paths, self.dim, device=device, generator=gen)
            theta = theta[theta[:, 0].argsort()]
            paths = torch.cat([self.solve(chunk, gen) for chunk in theta.split(self.chunk)])
            self._banks[key] = (theta, paths, theta[:, 0].contiguous())
        return self._banks[key]

    def sample_prior(self, n: int, device=None) -> Tensor:
        """theta from the bank (approximately N(0, I)), shape (n, 2)."""
        theta, _, _ = self.bank(device)
        return theta[torch.randint(len(theta), (n,), device=theta.device)]

    def sample_design(self, n: int, n_obs: int = 1, device=None) -> Tensor:
        """Random designs eps ~ U(-1, 1), shape (n, n_obs, 1)."""
        return 2 * torch.rand(n, n_obs, 1, device=device) - 1

    def order_design(self, raw: Tensor, previous: Tensor | None) -> Tensor:
        """Policy output ``raw`` in (-1, 1) (B, 1, 1) -> design after ``previous`` (B, 1, 1; None at the first
        experiment): the remaining time to t_max is split by the fraction (1 + raw) / 2."""
        prev = -torch.ones_like(raw) if previous is None else previous
        return prev + 0.5 * (1 + raw) * (1 - prev)

    def path_index(self, theta: Tensor) -> Tensor:
        """Bank rows of ``theta`` (B, 2), which must come from ``sample_prior``."""
        bank_theta, _, keys = self.bank(theta.device)
        idx = torch.searchsorted(keys, theta[:, 0].detach().contiguous()).clamp_max(len(keys) - 1)
        if not torch.equal(bank_theta[idx], theta.detach()):
            raise ValueError("SIR: theta must be drawn by this simulator's sample_prior (it indexes the path bank)")
        return idx

    def simulate(self, theta: Tensor, eps: Tensor) -> Tensor:
        """theta (B, 2) from ``sample_prior``, eps (B, n, 1) -> y = I(tau) (B, n, 1) on each theta's path."""
        _, paths, _ = self.bank(theta.device)
        path = paths[self.path_index(theta)]  # (B, n_grid)
        pos = self.time(eps[..., 0]) / self.save_dt  # (B, n) in grid units
        i0 = pos.detach().floor().long().clamp(0, path.shape[1] - 2)
        frac = pos - i0
        lo, hi = path.gather(1, i0), path.gather(1, i0 + 1)
        return (lo + frac * (hi - lo))[..., None]

    def sample_joint(self, n: int, n_obs: int = 1, device=None) -> tuple[Tensor, Tensor, Tensor]:
        theta = self.sample_prior(n, device)
        eps = self.sample_design(n, n_obs, device)
        return theta, eps, self.simulate(theta, eps)
