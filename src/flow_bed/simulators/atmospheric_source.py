"""Atmospheric source inversion (I-BEDBench): a mobile sensor locates a stationary tracer source in unobserved wind.

After the mobile sensing problem of Shen and Huan (2023), with a 2-d Gaussian puff model and time-varying wind.

Parameters: source location s and release rate Q, held fixed during an episode,
    s ~ U([0, 1]^2),   Q ~ U(0.5, 1.5).
The flow sees standardised parameters theta ~ N(0, I) (3-d), with s = Phi(theta_{1:2}), Q = 0.5 + Phi(theta_3)
(Phi the standard normal CDF), which gives exactly that prior.

Wind (nuisance, drawn afresh each episode, independent of theta): prevailing wind w_bar = (0.06, 0),
    w_0 ~ N(w_bar, 0.03^2 I),   w_k = w_bar + 0.8 (w_{k-1} - w_bar) + 0.018 eps_k,   eps_k ~ N(0, I)   (stationary).
Transport: one puff of mass Q is released at the start of each unit interval; at the end of interval k the puff of
interval j <= k has centre c_jk = s + sum_{i=j..k} w_i and variance v_jk = sigma_0^2 + 2 D (k - j + 1) per axis,
sigma_0 = 0.05, D = 0.004. The reading at step k at sensor position r is
    y_k = sum_{j<=k} Q / (2 pi v_jk) exp(-|r - c_jk|^2 / (2 v_jk)) + eta_k,   eta_k ~ N(0, 0.5^2).
There is no closed-form likelihood (the wind is integrated out), so the simulator has no ``log_likelihood``.

Design rows are eps = (r_x, r_y, k / K): the sensor position where reading k is taken and its (scaled) time, with
K = ``n_steps`` = 8. The time is part of the design because the reading depends on it; histories of n readings are
always steps 1..n. Two sensor motions (``motion``):
- "free" (mode 1): the sensor may be placed anywhere at every step; positions lie in the box
  (center - half_width, center + half_width)^2, default (-0.5, 1.5)^2.
- "incremental" (mode 2): r_k = r_{k-1} + xi_k with |xi_k| <= max_step = 0.15 and r_0 = (0.75, 0.5).
``order_design`` turns the policy's raw output (its first two coordinates; the third is unused) into the next design
row from the previous one: "free" maps u -> center + half_width tanh((u - center) / half_width) per coordinate,
"incremental" maps u -> max_step tanh(|u| / max_step) u / |u| (both the identity near 0 / center). Train policies with
``design_bound: null``: the bound is applied here. Random designs (flow training): "free" positions uniform in the
box, "incremental" random walks from r_0 with steps uniform in the disc of radius max_step.

Wind within an episode. ``simulate(theta, eps)`` is called once per step by the policy rollout, so the wind must be
the same across these calls: a call whose designs start at step 1 begins new episodes (fresh wind for every row) and
stores the wind; a call starting at a later step continues the stored episodes, which needs the same theta tensor
(else ValueError). Calls with whole histories (steps 1..n) are therefore self-contained.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from flow_bed.simulators.base import Simulator

MOTIONS = ("free", "incremental")


class AtmosphericSource(Simulator):
    def __init__(
        self,
        motion: str = "incremental",
        n_steps: int = 8,
        start: tuple[float, float] = (0.75, 0.5),
        max_step: float = 0.15,
        center: float = 0.5,
        half_width: float = 1.0,
        q_range: tuple[float, float] = (0.5, 1.5),
        wind_mean: tuple[float, float] = (0.06, 0.0),
        wind_ar: float = 0.8,
        wind_innovation: float = 0.018,
        sigma0: float = 0.05,
        diffusivity: float = 0.004,
        noise: float = 0.5,
    ):
        if motion not in MOTIONS:
            raise ValueError(f"motion must be one of {MOTIONS}, not {motion!r}")
        self.dim, self.eps_dim, self.y_dim = 3, 3, 1
        self.motion, self.n_steps = motion, n_steps
        self.start = torch.tensor(start)
        self.max_step, self.center, self.half_width = max_step, center, half_width
        self.q_low, self.q_width = q_range[0], q_range[1] - q_range[0]
        self.wind_mean = torch.tensor(wind_mean)
        self.wind_ar, self.wind_innovation = wind_ar, wind_innovation
        self.wind_std = wind_innovation / math.sqrt(1 - wind_ar**2)  # stationary std of w_k (0.03)
        self.sigma0, self.diffusivity, self.noise = sigma0, diffusivity, noise
        self._episode: tuple[Tensor, Tensor] | None = None  # (theta, wind (B, K, 2)) of the current episodes

    # parameters and prior
    def params(self, theta: Tensor) -> tuple[Tensor, Tensor]:
        """Standardised theta (B, 3) -> source s (B, 2) in [0, 1]^2 and release rate Q (B,)."""
        u = 0.5 * (1 + torch.erf(theta / math.sqrt(2)))
        return u[:, :2], self.q_low + self.q_width * u[:, 2]

    def sample_prior(self, n: int, device=None) -> Tensor:
        """theta ~ N(0, I), shape (n, 3) (uniform s and Q after ``params``)."""
        return torch.randn(n, self.dim, device=device)

    def sample_wind(self, n: int, device=None, dtype=None) -> Tensor:
        """Wind trajectories (w_1, ..., w_K), shape (n, K, 2), w_0 from the stationary distribution."""
        mean = self.wind_mean.to(device=device, dtype=dtype)
        dev = torch.randn(n, 2, device=device, dtype=dtype) * self.wind_std  # w_0 - w_bar
        out = []
        for _ in range(self.n_steps):
            dev = self.wind_ar * dev + self.wind_innovation * torch.randn_like(dev)
            out.append(mean + dev)
        return torch.stack(out, dim=1)

    # designs
    def _clip_position(self, u: Tensor) -> Tensor:
        c, h = self.center, self.half_width
        return c + h * torch.tanh((u - c) / h)

    def _clip_step(self, u: Tensor) -> Tensor:
        s = self.max_step
        norm = u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return s * torch.tanh(norm / s) * u / norm

    def order_design(self, raw: Tensor, previous: Tensor | None) -> Tensor:
        """Policy output ``raw`` (B, 1, >=2) -> next design row (B, 1, 3) after ``previous`` (B, 1, 3; None at the
        first step): position from raw[..., :2] (see the module docstring) and time previous + 1 / K."""
        u = raw[..., :2]
        if previous is None:
            time = raw.new_full((*raw.shape[:-1], 1), 1 / self.n_steps)
            last = self.start.to(raw).expand_as(u)
        else:
            time = previous[..., 2:] + 1 / self.n_steps
            last = previous[..., :2]
        pos = self._clip_position(u) if self.motion == "free" else last + self._clip_step(u)
        return torch.cat([pos, time], dim=-1)

    def sample_design(self, n: int, n_obs: int = 1, device=None) -> Tensor:
        """Random design histories of steps 1..n_obs, shape (n, n_obs, 3) (see the module docstring)."""
        if n_obs > self.n_steps:
            raise ValueError(f"at most n_steps = {self.n_steps} readings per episode, not {n_obs}")
        if self.motion == "free":
            pos = self.center + self.half_width * (2 * torch.rand(n, n_obs, 2, device=device) - 1)
        else:
            radius = self.max_step * torch.rand(n, n_obs, 1, device=device).sqrt()
            angle = 2 * math.pi * torch.rand(n, n_obs, 1, device=device)
            steps = radius * torch.cat([angle.cos(), angle.sin()], dim=-1)
            pos = self.start.to(steps) + steps.cumsum(dim=1)
        time = torch.arange(1, n_obs + 1, device=device, dtype=pos.dtype) / self.n_steps
        return torch.cat([pos, time.reshape(1, -1, 1).expand(n, -1, -1)], dim=-1)

    def step_index(self, eps: Tensor) -> Tensor:
        """Design rows (B, n, 3) -> step k in 1..K (B, n), long."""
        k = torch.round(eps[..., 2].detach() * self.n_steps).long()
        if (k < 1).any() or (k > self.n_steps).any():
            raise ValueError(f"design times must be k / {self.n_steps} with k in 1..{self.n_steps}")
        return k

    # observations
    def wind_for(self, theta: Tensor, k: Tensor) -> Tensor:
        """The episodes' winds (B, K, 2): fresh if the designs start at step 1, else the stored ones of ``theta``."""
        first = k[:, 0]
        if (first == 1).all():
            wind = self.sample_wind(len(theta), theta.device, theta.dtype)
            self._episode = (theta, wind)
            return wind
        if (first == 1).any():
            raise ValueError("a batch must either start all its episodes (step 1) or continue all of them")
        if self._episode is None or not self._same(self._episode[0], theta):
            raise ValueError("continuing episodes needs the theta tensor the episodes were started with (step 1)")
        return self._episode[1]

    @staticmethod
    def _same(a: Tensor, b: Tensor) -> bool:
        return a is b or (a.shape == b.shape and a.device == b.device and a.data_ptr() == b.data_ptr())

    def concentration(self, theta: Tensor, eps: Tensor, wind: Tensor) -> Tensor:
        """Noise-free readings C_k(r_k; theta, W): theta (B, 3), eps (B, n, 3), wind (B, K, 2) -> (B, n, 1)."""
        s, q = self.params(theta)
        k = self.step_index(eps)  # (B, n)
        big_k = self.n_steps
        # puff j (1..K) at the end of step k: centre s + S_k - S_{j-1} with S_k = w_1 + ... + w_k, S_0 = 0
        cum = torch.cat([wind.new_zeros(len(wind), 1, 2), wind.cumsum(dim=1)], dim=1)  # (B, K + 1, 2): S_0..S_K
        s_k = cum.gather(1, k[..., None].expand(-1, -1, 2))  # (B, n, 2)
        centre = s[:, None, None, :] + s_k[:, :, None, :] - cum[:, None, :big_k, :]  # (B, n, K, 2)
        j = torch.arange(1, big_k + 1, device=eps.device)
        age = (k[..., None] - j + 1).to(eps.dtype)  # (B, n, K): k - j + 1, >= 1 for released puffs
        released = age > 0
        var = self.sigma0**2 + 2 * self.diffusivity * age.clamp_min(1)
        dist2 = ((eps[..., None, :2] - centre) ** 2).sum(-1)  # (B, n, K)
        puff = q[:, None, None] / (2 * math.pi * var) * torch.exp(-dist2 / (2 * var))
        return (puff * released).sum(-1, keepdim=True)

    def simulate(self, theta: Tensor, eps: Tensor) -> Tensor:
        """theta (B, 3), eps (B, n, 3) of consecutive steps -> y (B, n, 1); differentiable in the positions."""
        wind = self.wind_for(theta, self.step_index(eps))
        c = self.concentration(theta, eps, wind)
        return c + self.noise * torch.randn_like(c)
