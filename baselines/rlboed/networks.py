"""RL-BOED networks (Blau et al. 2022), ported from github.com/csiro-mlai/RL-BOED (``AdaptiveTanhGaussianPolicy``,
``AdaptiveMLPQFunction``) to plain PyTorch.

- ``HistoryEncoder``: B_t = sum_{k<=t} ENC(a_k, y_k) (paper Eq. 12), ENC an MLP (ReLU, ``encoder_sizes`` hidden,
  ``encoding_dim`` out); the padded history (N, T, da + dy) is pooled over its first ``n`` entries.
- ``TanhGaussianPolicy``: own encoder, then an emitter MLP to the mean and log-std of a Gaussian over u; the action
  is a = tanh(u) in (-1, 1)^da and the design eps = design_box * a. The log-std is clamped to
  [log_std_min, log_std_max] and starts near log(init_std).
- ``QEnsemble``: ``ens_size`` independent Q networks, each with its own encoder and an emitter MLP on
  (encoding, action) to a scalar.

The networks see the actions a (not eps) and the raw outcomes y.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def mlp(in_dim: int, hidden: list[int], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class HistoryEncoder(nn.Module):
    def __init__(self, cfg: dict, pair_dim: int):
        super().__init__()
        self.net = mlp(pair_dim, cfg["encoder_sizes"], cfg["encoding_dim"])

    def forward(self, hist: Tensor, n: Tensor | None = None) -> Tensor:
        """hist (N, K, da + dy), n (N,) number of valid entries (None = all K) -> (N, encoding_dim)."""
        enc = self.net(hist)
        if n is not None:
            enc = enc * (torch.arange(hist.shape[1], device=hist.device) < n[:, None])[..., None]
        return enc.sum(1)


class TanhGaussianPolicy(nn.Module):
    def __init__(self, cfg: dict, action_dim: int, y_dim: int):
        super().__init__()
        self.encoder = HistoryEncoder(cfg, action_dim + y_dim)
        self.emitter = mlp(cfg["encoding_dim"], cfg["emitter_sizes"], 2 * action_dim)
        with torch.no_grad():
            self.emitter[-1].bias[action_dim:] = math.log(cfg["init_std"])
        self.log_std_min, self.log_std_max = cfg["log_std_min"], cfg["log_std_max"]
        self.action_dim = action_dim

    def dist(self, hist: Tensor, n: Tensor | None = None) -> tuple[Tensor, Tensor]:
        mean, log_std = self.emitter(self.encoder(hist, n)).chunk(2, -1)
        return mean, log_std.clamp(self.log_std_min, self.log_std_max)

    def forward(
        self, hist: Tensor, n: Tensor | None = None, deterministic: bool = False
    ) -> tuple[Tensor, Tensor]:
        """(action a = tanh(u) (N, da), log pi(a) (N,)) with u reparametrised (log pi is 0 if deterministic)."""
        mean, log_std = self.dist(hist, n)
        if deterministic:
            return torch.tanh(mean), mean.new_zeros(len(mean))
        u = mean + log_std.exp() * torch.randn_like(mean)
        return torch.tanh(u), tanh_gaussian_log_prob(u, mean, log_std)


def tanh_gaussian_log_prob(u: Tensor, mean: Tensor, log_std: Tensor) -> Tensor:
    """log density of a = tanh(u), u ~ N(mean, exp(log_std)^2), summed over dimensions: (N, d) -> (N,)."""
    log_n = -0.5 * ((u - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
    log_det = 2 * (math.log(2) - u - F.softplus(-2 * u))  # log(1 - tanh(u)^2), stable
    return (log_n - log_det).sum(-1)


class QEnsemble(nn.Module):
    def __init__(self, cfg: dict, action_dim: int, y_dim: int):
        super().__init__()
        self.encoders = nn.ModuleList(
            HistoryEncoder(cfg, action_dim + y_dim) for _ in range(cfg["ens_size"])
        )
        self.emitters = nn.ModuleList(
            mlp(cfg["encoding_dim"] + action_dim, cfg["emitter_sizes"], 1)
            for _ in range(cfg["ens_size"])
        )

    def forward(self, hist: Tensor, n: Tensor | None, action: Tensor) -> Tensor:
        """Q values of all members: (ens_size, N)."""
        return torch.stack(
            [
                em(torch.cat([enc(hist, n), action], -1))[:, 0]
                for enc, em in zip(self.encoders, self.emitters, strict=True)
            ]
        )
