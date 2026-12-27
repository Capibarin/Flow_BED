"""iDAD networks (Ivanova et al. 2021, arXiv:2111.02329), ported from github.com/desi-ivanova/idad to plain PyTorch.

- ``Mlp``: Linear-ReLU stack; iDAD's ``neural.modules.Mlp`` (no batch norm).
- ``SelfAttention``: ``n_layers`` transformer attenders (multi-head scaled dot product with bias-free key and value
  maps and no output projection, then LayerNorm(ctx + x) and LayerNorm(ctx + MLP(ctx))); iDAD's ``SelfAttention``
  with ``attention="transformer"``.
- ``SetEncoder``: encodes each (design, outcome) pair, optional self-attention, sum over the history, then a head;
  iDAD's ``PermutationInvariantImplicitDAD``.
- ``DesignNetwork``: the policy. The first design is a learned vector (iDAD's ``empty_value``, initialised to 2),
  later ones are ``head(sum_t enc(u_t, y_t))``. It works on unconstrained designs u; the simulator's design is a
  fixed map of u (``baselines.idad.rollout.to_design``), and the encoders see u, as in iDAD.
- ``SeparableCritic``: U(h, theta) = <E_h(h), E_theta(theta)>, all B x B pairs of a batch (iDAD's
  ``CriticDotProd``); the off-diagonal pairs are the contrastive samples.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class Mlp(nn.Sequential):
    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int):
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, out_dim))
        super().__init__(*layers)


class TransformerAttender(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        if dim % n_heads:
            raise ValueError(f"encoding dim {dim} is not a multiple of attn_heads {n_heads}")
        self.n_heads = n_heads
        self.key = nn.Linear(dim, dim, bias=False)
        self.query = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim, bias=False)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mlp = Mlp(dim, [dim], dim)

    def forward(self, x: Tensor) -> Tensor:
        """x (B, n, dim) -> (B, n, dim)."""
        b, n, d = x.shape

        def heads(z: Tensor) -> Tensor:
            return z.reshape(b, n, self.n_heads, d // self.n_heads).transpose(1, 2)

        q, k, v = heads(self.query(x)), heads(self.key(x)), heads(self.value(x))
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // self.n_heads), dim=-1)
        ctx = (att @ v).transpose(1, 2).reshape(b, n, d)
        ctx = self.norm1(ctx + x)
        return self.norm2(ctx + self.mlp(ctx))


class SelfAttention(nn.Sequential):
    def __init__(self, dim: int, n_layers: int, n_heads: int):
        super().__init__(*[TransformerAttender(dim, n_heads) for _ in range(n_layers)])


class SetEncoder(nn.Module):
    """{(u_t, y_t)}_{t <= n} -> head(sum_t attn(enc(u_t, y_t))) (B, out_dim), for n >= 1."""

    def __init__(self, pair_encoder: Mlp, attention: SelfAttention | None, head: nn.Module):
        super().__init__()
        self.pair_encoder = pair_encoder
        self.attention = attention if attention is not None else nn.Identity()
        self.head = head

    def forward(self, u: Tensor, y: Tensor) -> Tensor:
        """u (B, n, du), y (B, n, dy) -> (B, out_dim)."""
        tokens = self.pair_encoder(torch.cat([u, y], dim=-1))
        return self.head(self.attention(tokens).sum(dim=1))


class DesignNetwork(nn.Module):
    def __init__(self, encoder: SetEncoder, design_dim: int, first_design: float = 2.0):
        super().__init__()
        self.encoder = encoder
        self.first_design = nn.Parameter(torch.full((design_dim,), first_design))

    def forward(self, u: Tensor, y: Tensor) -> Tensor:
        """History u (B, n, du), y (B, n, dy) with n >= 0 -> next unconstrained design (B, du)."""
        if u.shape[1] == 0:
            return self.first_design.expand(len(u), -1)
        return self.encoder(u, y)


class SeparableCritic(nn.Module):
    def __init__(self, history_encoder: SetEncoder, latent_encoder: Mlp):
        super().__init__()
        self.history_encoder = history_encoder
        self.latent_encoder = latent_encoder

    def forward(self, theta: Tensor, u: Tensor, y: Tensor) -> Tensor:
        """theta (B, p), history u (B, T, du), y (B, T, dy) -> scores S (B, B), S_ij = U(h_i, theta_j)."""
        return self.history_encoder(u, y) @ self.latent_encoder(theta).T


def build_design_net(cfg: dict, design_dim: int, y_dim: int) -> DesignNetwork:
    """iDAD's PK design network: pair encoder [64, hidden], emitter [hidden / 2, encoding]."""
    h, e = cfg["hidden_dim"], cfg["encoding_dim"]
    attention = (
        SelfAttention(e, cfg["attn_layers"], cfg["attn_heads"])
        if cfg["design_arch"] == "attention"
        else None
    )
    encoder = SetEncoder(
        Mlp(design_dim + y_dim, [64, h], e), attention, Mlp(e, [h // 2, e], design_dim)
    )
    # .get: checkpoints from before the setting existed used iDAD's 2
    return DesignNetwork(encoder, design_dim, cfg.get("first_design", 2.0))


def build_critic(cfg: dict, design_dim: int, y_dim: int, latent_dim: int) -> SeparableCritic:
    """iDAD's PK critic: its own pair encoder [64, hidden] with self-attention (always, as in iDAD), head
    [hidden k, hidden k / 2, hidden] with k = max(floor(log T), 1), and latent encoder [8, 64, hidden]."""
    h, e, k = cfg["hidden_dim"], cfg["encoding_dim"], max(int(math.log(cfg["T"])), 1)
    history = SetEncoder(
        Mlp(design_dim + y_dim, [64, h], e),
        SelfAttention(e, cfg["attn_layers"], cfg["attn_heads"]),
        Mlp(e, [h * k, h * k // 2, h], e),
    )
    return SeparableCritic(history, Mlp(latent_dim, [8, 64, h], e))
