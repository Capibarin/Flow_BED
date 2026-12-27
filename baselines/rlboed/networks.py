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

For RL-sCEE (Blau et al. 2023, arXiv:2305.18435; ``baselines.rlboed.train_scee``):
- ``attn_heads`` in the settings puts one self-attention layer (iDAD's transformer attender, masked to the valid
  entries) between ENC and the sum (their Appendix F.1); absent or null = none, as RL-BOED.
- ``pair_dim``: the width of a history entry when it is not (action, y), e.g. the simulator's design row and y.
- ``PosteriorFlow``: the proposal q(theta | history), a conditional RealNVP on its own history encoding.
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


class MaskedAttender(nn.Module):
    """One transformer attender as in baselines.idad.networks (multi-head scaled dot product with bias-free key and
    value maps, LayerNorm(ctx + x), LayerNorm(ctx + MLP(ctx))), attending only to the valid entries."""

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        if dim % n_heads:
            raise ValueError(f"encoding dim {dim} is not a multiple of attn_heads {n_heads}")
        self.n_heads = n_heads
        self.key = nn.Linear(dim, dim, bias=False)
        self.query = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim, bias=False)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mlp = mlp(dim, [dim], dim)

    def forward(self, x: Tensor, valid: Tensor | None) -> Tensor:
        """x (N, K, dim), valid (N, K) bool or None (all) -> (N, K, dim); rows of invalid entries are meaningless."""
        b, k, d = x.shape

        def heads(z: Tensor) -> Tensor:
            return z.reshape(b, k, self.n_heads, d // self.n_heads).transpose(1, 2)

        q, key, v = heads(self.query(x)), heads(self.key(x)), heads(self.value(x))
        scores = q @ key.transpose(-1, -2) / math.sqrt(d // self.n_heads)
        if (
            valid is not None
        ):  # finite, so a history without entries gives no NaN (its output is dropped)
            scores = scores.masked_fill(~valid[:, None, None, :], -1e9)
        ctx = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(b, k, d)
        ctx = self.norm1(ctx + x)
        return self.norm2(ctx + self.mlp(ctx))


class HistoryEncoder(nn.Module):
    def __init__(self, cfg: dict, pair_dim: int):
        super().__init__()
        self.net = mlp(pair_dim, cfg["encoder_sizes"], cfg["encoding_dim"])
        heads = cfg.get("attn_heads")
        self.attention = MaskedAttender(cfg["encoding_dim"], heads) if heads else None

    def forward(self, hist: Tensor, n: Tensor | None = None) -> Tensor:
        """hist (N, K, pair_dim), n (N,) number of valid entries (None = all K) -> (N, encoding_dim)."""
        enc = self.net(hist)
        valid = None
        if n is not None:
            valid = torch.arange(hist.shape[1], device=hist.device) < n[:, None]
        if self.attention is not None and hist.shape[1] > 0:
            enc = self.attention(enc, valid)
        if valid is not None:
            enc = enc * valid[..., None]
        return enc.sum(1)


class TanhGaussianPolicy(nn.Module):
    def __init__(self, cfg: dict, action_dim: int, y_dim: int, pair_dim: int | None = None):
        super().__init__()
        self.encoder = HistoryEncoder(cfg, action_dim + y_dim if pair_dim is None else pair_dim)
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
    def __init__(self, cfg: dict, action_dim: int, y_dim: int, pair_dim: int | None = None):
        super().__init__()
        pair_dim = action_dim + y_dim if pair_dim is None else pair_dim
        self.encoders = nn.ModuleList(HistoryEncoder(cfg, pair_dim) for _ in range(cfg["ens_size"]))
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


class PosteriorFlow(nn.Module):
    """q(theta | history): a conditional RealNVP (Dinh et al. 2017) with a standard normal base, conditioned on its own
    history encoding B = sum ENC(entry). ``flow_layers`` affine couplings with alternating masks; each coupling's
    parameter map is an MLP (``flow_hidden``) of (the kept coordinates of theta, B) to a log-scale in (-2, 2) and a
    shift. The last layer of every parameter map starts at zero, so q starts as N(0, I) for every history."""

    def __init__(self, cfg: dict, theta_dim: int, pair_dim: int):
        super().__init__()
        if theta_dim < 2:
            raise ValueError("the coupling flow needs at least two parameters")
        self.encoder = HistoryEncoder(cfg, pair_dim)
        masks = torch.stack(
            [(torch.arange(theta_dim) + i) % 2 == 0 for i in range(cfg["flow_layers"])]
        )
        self.register_buffer("masks", masks.float())  # 1 = kept, 0 = transformed
        self.maps = nn.ModuleList(
            mlp(theta_dim + cfg["encoding_dim"], cfg["flow_hidden"], 2 * theta_dim)
            for _ in range(cfg["flow_layers"])
        )
        for m in self.maps:
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)

    def log_prob(self, theta: Tensor, hist: Tensor, n: Tensor | None = None) -> Tensor:
        """log q(theta | first n entries of hist): theta (N, p), hist (N, K, pair_dim), n (N,) or None -> (N,)."""
        ctx = self.encoder(hist, n)
        z, log_det = theta, theta.new_zeros(len(theta))
        for mask, net in zip(self.masks, self.maps, strict=True):
            raw_s, t = net(torch.cat([z * mask, ctx], -1)).chunk(2, -1)
            s = 2 * torch.tanh(raw_s) * (1 - mask)
            z = z * mask + (1 - mask) * (z - t) * torch.exp(-s)
            log_det = log_det - s.sum(-1)
        return -0.5 * (z**2).sum(-1) - 0.5 * z.shape[-1] * math.log(2 * math.pi) + log_det
