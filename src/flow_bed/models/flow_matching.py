"""Flow-matching models for guided posterior sampling.

Notation
--------
theta : parameters of interest,  shape (B, d)
eps   : experimental designs,    shape (B, n, de)
y     : observations,            shape (B, n, dy)
t     : flow time in [0, 1], shape (B,); t = 0 is the Gaussian base, t = 1 is the prior p(theta).

Probability path (as in scRatio)
    theta_t = t * theta_1 + lambda_t * theta_0,   theta_0 ~ N(0, I)
    lambda_t = sqrt((1 - (1 - sigma_min) t)^2 + sigma t (1 - t)),   lambda_sp_t = lambda_t * d lambda_t / dt
    u_t      = theta_1 + lambda_sp_t / lambda_t * theta_0             (conditional target velocity)
    c_t      = lambda_t^2 - lambda_sp_t * t                           (-> 0 at t = 1; scale of the "h" output)

Guidance
    ``PriorFlowModel`` learns the prior velocity v_t. ``LikelihoodGuidanceModel`` learns the difference between
    the posterior and the prior vector fields,
        w_t(x, y, eps) = v_t(x | y, eps) - v_t(x),
    by regressing w onto  u_t - v_prior(theta_t, t)  on joint samples (theta_1, eps, y), with u_t the conditional
    target velocity above and v_prior the frozen, trained prior velocity (flow matching for the posterior field
    v_prior + w). Sampling uses  v_post = v_prior + w.

Direct posterior
    ``PosteriorFlowModel`` learns the posterior velocity v_t(x | y, eps) itself, without a prior flow, by regressing
    it onto u_t on the same joint samples.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if TYPE_CHECKING:
    from flow_bed.models.history_encoder import HistoryEncoder


def timestep_embedding(t: Tensor, dim: int, max_period: float = 1e4) -> Tensor:
    """Sinusoidal embedding of times in [0, 1]. ``t``: (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
    args = t[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


ACTIVATIONS = {"selu": nn.SELU, "silu": nn.SiLU}
LEGACY_ACTIVATION = "silu"  # checkpoints saved before the activation option: load with cfg.get("activation", this)


class MLP(nn.Sequential):
    """``activation``: "silu" (default, smooth, so divergences can be differentiated again) or "selu"."""

    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int, activation: str = "silu"):
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), ACTIVATIONS[activation]()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        super().__init__(*layers)


class PriorFlowModel(nn.Module):
    """Flow matching model for the prior p(theta): learns the velocity v_t."""

    def __init__(
        self,
        dim: int,
        hidden_dims: list[int] = (256, 256, 256),
        time_embed_dim: int = 64,
        sigma_min: float = 0.0,
        sigma: float = 0.0,
        activation: str = "silu",
    ):
        super().__init__()
        self.dim = dim
        self.time_embed_dim = time_embed_dim
        self.sigma_min = sigma_min
        self.sigma = sigma
        self.vf_net = MLP(dim + time_embed_dim, list(hidden_dims), dim, activation)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints saved when the prior had a second network: drop its weights
        for k in [k for k in state_dict if k.startswith(prefix + "score_net.")]:
            del state_dict[k]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def lambda_t(self, t: Tensor) -> Tensor:
        return torch.sqrt((1 - (1 - self.sigma_min) * t) ** 2 + self.sigma * t * (1 - t))

    def lambda_sp_t(self, t: Tensor) -> Tensor:
        """lambda_t * d lambda_t / dt."""
        return (self.sigma * (1 - 2 * t) - 2 * (1 - self.sigma_min) * (1 - (1 - self.sigma_min) * t)) / 2

    def forward(self, theta_t: Tensor, t: Tensor) -> Tensor:
        """Velocity v_t at ``theta_t`` (B, d), ``t`` (B,)."""
        h = torch.cat([theta_t, timestep_embedding(t, self.time_embed_dim)], dim=-1)
        return self.vf_net(h)

    def shared_step(self, theta1: Tensor) -> Tensor:
        theta0 = torch.randn_like(theta1)
        t = torch.rand(theta1.shape[0], 1, device=theta1.device)
        lam, lam_sp = self.lambda_t(t), self.lambda_sp_t(t)
        theta_t = t * theta1 + lam * theta0
        u_t = theta1 + lam_sp / lam * theta0
        return F.mse_loss(self(theta_t, t[:, 0]), u_t)


class LikelihoodGuidanceModel(nn.Module):
    """Learns w = v_posterior - v_prior, the difference of the two vector fields, on top of a frozen, trained prior.

    The history {(y_i, eps_i)} enters through ``encoder`` (trained jointly with the guidance network). w is
    regressed onto  u_t - v_prior(theta_t, t)  on joint samples (theta, eps, y) ~ p(theta) p(y | theta, eps) of
    shapes (B, d), (B, n, de), (B, n, dy).

    ``parametrization``: "w" - the network outputs w directly; "h" - it outputs h and w = c_t * h.
    ``loss_weight``: weight of the squared error at flow time t: "none" - 1; "t_squared" - t^2, i.e. the loss
    |t (u_t - v_prior) - c_t g|^2 for the likelihood score g = t w / c_t (= t h); "t_over_c" - t / c_t = 1 / b_t, with
    b_t the factor of the score in the velocity, v_t(x) = (x + c_t s_t(x)) / t. The last grows without bound as
    t -> 1; ``weight_cap`` limits the weight from above (None: no limit). "t_over_c_expanded" - the same weight
    written out for w = c_t h, with h the network output of the "h" parametrisation and r = u_t - v_prior:
        (t / c_t) |r - c_t h|^2 = t |r - h|^2 - t (1 - c_t) |h|^2 + t |r|^2 (1 / c_t - 1),
    without the last term, which does not depend on the network and is the only one that grows without bound as
    t -> 1 (same gradients as "t_over_c" without a cap; the loss can be negative). Needs the "h" parametrisation
    and no ``weight_cap``.
    ``flow_times``: number of flow times per history in the loss. 1 - one t ~ U(0, 1) per history; K > 1 - K flow
    times per history, one in each of the K equal slices of [0, 1), each with its own noise sample (the encoder runs
    once per history, the guidance network K times).
    ``antithetic``: every (history, flow time) is evaluated at the noise sample theta_0 and at -theta_0, and the loss
    is the mean over both (same expectation; twice the guidance evaluations). Near t = 1 the two targets' noise
    cancels.
    """

    def __init__(
        self,
        prior: PriorFlowModel,
        encoder: HistoryEncoder,
        hidden_dims: list[int] = (256, 256, 256),
        time_embed_dim: int = 64,
        parametrization: str = "w",
        activation: str = "silu",
        loss_weight: str = "none",
        weight_cap: float | None = None,
        flow_times: int = 1,
        antithetic: bool = False,
    ):
        super().__init__()
        if loss_weight not in ("none", "t_squared", "t_over_c", "t_over_c_expanded"):
            raise ValueError(f"unknown loss_weight {loss_weight!r}")
        if loss_weight == "t_over_c_expanded" and (parametrization != "h" or weight_cap is not None):
            raise ValueError("loss_weight 't_over_c_expanded' needs parametrization 'h' and no weight_cap")
        self.loss_weight = loss_weight
        self.weight_cap = weight_cap
        self.flow_times = flow_times
        self.antithetic = antithetic
        self.prior = prior.requires_grad_(False)
        self.encoder = encoder
        self.time_embed_dim = time_embed_dim
        self.parametrization = parametrization
        self.net = MLP(prior.dim + time_embed_dim + encoder.out_dim, list(hidden_dims), prior.dim, activation)

    def forward(self, theta_t: Tensor, t: Tensor, history: Tensor) -> Tensor:
        """w -> (B, d), the term added to the prior velocity; ``history`` = encoder(y, eps), shape (B, out_dim)."""
        out = self.net(torch.cat([theta_t, timestep_embedding(t, self.time_embed_dim), history], dim=-1))
        if self.parametrization == "h":
            t_ = t[:, None]
            out = (self.prior.lambda_t(t_) ** 2 - self.prior.lambda_sp_t(t_) * t_) * out
        return out

    def w_and_h(self, theta_t: Tensor, t: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        """(w, h) with w = c_t h, from one network evaluation. With the "h" parametrisation h is the network output
        (no division, also near t = 1, where c_t -> 0); with "w", h = w / c_t."""
        out = self.net(torch.cat([theta_t, timestep_embedding(t, self.time_embed_dim), history], dim=-1))
        t_ = t[:, None]
        c_t = self.prior.lambda_t(t_) ** 2 - self.prior.lambda_sp_t(t_) * t_
        return (c_t * out, out) if self.parametrization == "h" else (out, out / c_t)

    def shared_step(self, batch: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        theta1, eps, y = batch
        K, B = self.flow_times, theta1.shape[0]
        if K > 1:
            theta1 = theta1.repeat_interleave(K, 0)  # (B * K, d): each history K times
        theta0 = torch.randn_like(theta1)
        t = torch.rand(theta1.shape[0], 1, device=theta1.device)
        if K > 1:  # the k-th copy of a history gets a flow time in [k / K, (k + 1) / K), kept below 1 (lambda_1 = 0)
            t = ((torch.arange(K, device=t.device).repeat(B)[:, None] + t) / K).clamp(max=1 - 1e-6)
        if self.antithetic:  # second half: the same histories and flow times with -theta_0
            theta1, theta0, t = torch.cat([theta1, theta1]), torch.cat([theta0, -theta0]), torch.cat([t, t])
        lam, lam_sp = self.prior.lambda_t(t), self.prior.lambda_sp_t(t)
        theta_t = t * theta1 + lam * theta0
        u_t = theta1 + lam_sp / lam * theta0

        with torch.no_grad():
            v_prior = self.prior(theta_t, t[:, 0])
        history = self.encoder(y, eps)
        if K > 1:
            history = history.repeat_interleave(K, 0)
        if self.antithetic:
            history = history.repeat(2, 1)
        if self.loss_weight == "t_over_c_expanded":
            _, h = self.w_and_h(theta_t, t[:, 0], history)
            r = u_t - v_prior
            return (t * (r - h) ** 2 - t * (1 - (lam**2 - lam_sp * t)) * h**2).mean()
        w = self(theta_t, t[:, 0], history)
        if self.loss_weight == "none":
            return F.mse_loss(w, u_t - v_prior)
        weight = t**2 if self.loss_weight == "t_squared" else t / (lam**2 - lam_sp * t)  # t^2 or t / c_t, (B, 1)
        if self.weight_cap is not None:
            weight = weight.clamp(max=self.weight_cap)
        return (weight * (w - (u_t - v_prior)) ** 2).mean()


class PosteriorFlowModel(nn.Module):
    """Flow matching model for the posterior p(theta | y, eps): learns its velocity v_t(x | y, eps) directly, with no
    prior flow underneath (the counterpart of ``PriorFlowModel`` + ``LikelihoodGuidanceModel``).

    The history {(y_i, eps_i)} enters through ``encoder`` (trained jointly). v is regressed onto the conditional
    target velocity u_t on joint samples (theta, eps, y) ~ p(theta) p(y | theta, eps) of shapes (B, d), (B, n, de),
    (B, n, dy). ``forward`` has the signature of the guidance model's.

    ``parametrization``: "v" - the network outputs v directly; "c" - v = theta_t + c_t * net, which is exact at t = 1
    for any network (every velocity field of this path equals theta_t there when lambda_1 = 0).
    ``loss_weight``, ``weight_cap``: as in ``LikelihoodGuidanceModel``.
    """

    def __init__(
        self,
        dim: int,
        encoder: HistoryEncoder,
        hidden_dims: list[int] = (256, 256, 256),
        time_embed_dim: int = 64,
        sigma_min: float = 0.0,
        sigma: float = 0.0,
        parametrization: str = "v",
        activation: str = "silu",
        loss_weight: str = "none",
        weight_cap: float | None = None,
    ):
        super().__init__()
        if parametrization not in ("v", "c"):
            raise ValueError(f"unknown parametrization {parametrization!r}")
        if loss_weight not in ("none", "t_squared", "t_over_c"):
            raise ValueError(f"unknown loss_weight {loss_weight!r}")
        self.dim = dim
        self.encoder = encoder
        self.time_embed_dim = time_embed_dim
        self.sigma_min = sigma_min
        self.sigma = sigma
        self.parametrization = parametrization
        self.loss_weight = loss_weight
        self.weight_cap = weight_cap
        self.net = MLP(dim + time_embed_dim + encoder.out_dim, list(hidden_dims), dim, activation)

    lambda_t = PriorFlowModel.lambda_t
    lambda_sp_t = PriorFlowModel.lambda_sp_t

    def forward(self, theta_t: Tensor, t: Tensor, history: Tensor) -> Tensor:
        """Posterior velocity -> (B, d); ``history`` = encoder(y, eps), shape (B, out_dim)."""
        out = self.net(torch.cat([theta_t, timestep_embedding(t, self.time_embed_dim), history], dim=-1))
        if self.parametrization == "c":
            t_ = t[:, None]
            out = theta_t + (self.lambda_t(t_) ** 2 - self.lambda_sp_t(t_) * t_) * out
        return out

    def shared_step(self, batch: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        theta1, eps, y = batch
        theta0 = torch.randn_like(theta1)
        t = torch.rand(theta1.shape[0], 1, device=theta1.device)
        lam, lam_sp = self.lambda_t(t), self.lambda_sp_t(t)
        theta_t = t * theta1 + lam * theta0
        u_t = theta1 + lam_sp / lam * theta0

        v = self(theta_t, t[:, 0], self.encoder(y, eps))
        if self.loss_weight == "none":
            return F.mse_loss(v, u_t)
        weight = t**2 if self.loss_weight == "t_squared" else t / (lam**2 - lam_sp * t)  # t^2 or t / c_t, (B, 1)
        if self.weight_cap is not None:
            weight = weight.clamp(max=self.weight_cap)
        return (weight * (v - u_t) ** 2).mean()
