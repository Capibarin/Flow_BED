"""Hodgkin-Huxley builders: parameter and design transforms, data, models and checkpoints.

Parameters: z = Phi^-1(u), u the position of theta in the prior box, so the prior of z is exactly N(0, I).
Designs: the step current I in [lo, hi] uA/cm^2 (the current range of an experiment); the networks see
eps = I scaled to [-1, 1]. The range is fixed when the data are made (make_hh_data.py writes it to range.json), is
copied into every flow checkpoint ("current_range") and from there into the policies, so one experiment cannot mix
two ranges.
Observations: the 20 features of flow_bed.simulators.hh, the baseline sd as its logarithm, standardised per feature
with the mean and sd of the training set (stored in the flow checkpoint).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import Tensor

from flow_bed.models import LikelihoodGuidanceModel, PriorFlowModel
from flow_bed.models.history_encoder import HistoryEncoder, SelfAttentionHistoryEncoder
from flow_bed.simulators import hh

U_EPS = 1e-6


def _box(ref: Tensor) -> tuple[Tensor, Tensor]:
    lo = torch.tensor(hh.PRIOR_LOW, device=ref.device, dtype=ref.dtype)
    hi = torch.tensor(hh.PRIOR_HIGH, device=ref.device, dtype=ref.dtype)
    return lo, hi


def theta_to_u(theta: Tensor) -> Tensor:
    lo, hi = _box(theta)
    return (theta - lo) / (hi - lo)


def u_to_theta(u: Tensor) -> Tensor:
    lo, hi = _box(u)
    return lo + u * (hi - lo)


def theta_to_z(theta: Tensor) -> Tensor:
    return math.sqrt(2.0) * torch.erfinv(2 * theta_to_u(theta).clamp(U_EPS, 1 - U_EPS) - 1)


def z_to_u(z: Tensor) -> Tensor:
    return 0.5 * (1 + torch.erf(z / math.sqrt(2.0)))


def z_to_theta(z: Tensor) -> Tensor:
    return u_to_theta(z_to_u(z))


def log_prior_z(z: Tensor) -> Tensor:
    return -0.5 * (z**2).sum(-1) - 0.5 * z.shape[-1] * math.log(2 * math.pi)


def eps_of(I: Tensor, current_range) -> Tensor:
    """Step current -> design in [-1, 1], with a trailing feature axis."""
    lo, hi = current_range
    return ((I - 0.5 * (hi + lo)) / (0.5 * (hi - lo)))[..., None]


def current_of(u: Tensor, current_range) -> Tensor:
    """Unbounded policy output -> step current inside the range."""
    lo, hi = current_range
    return lo + (hi - lo) * torch.sigmoid(u)


class FixedDesign(torch.nn.Module):
    """A design that ignores the history: one learned current per sweep, the same for every cell.

    Stands in for a policy head in ``rollout``; ``raw`` (sweeps,) is the unbounded output, started so that the
    currents are uniform in the range.
    """

    def __init__(self, sweeps: int):
        super().__init__()
        self.raw = torch.nn.Parameter(torch.logit(torch.rand(sweeps).clamp(0.02, 0.98)))

    def forward(self, hist: Tensor, s: int) -> Tensor:
        return self.raw[s].expand(hist.shape[0], 1)


def log_features(y: Tensor) -> Tensor:
    """Raw features -> features with the logarithm of the baseline sd."""
    y = y.clone()
    y[..., hh.LOG_FEATURES] = y[..., hh.LOG_FEATURES].clamp_min(1e-6).log()
    return y


def network_input(y_raw: Tensor, cfg: dict) -> Tensor:
    """Raw features (..., 20) -> the standardised network input of the flow with config ``cfg``; non-finite values
    (cells whose simulation diverged) become 0."""
    y = log_features(y_raw.float())
    mean = torch.tensor(cfg["y_mean"], device=y.device, dtype=y.dtype)
    sd = torch.tensor(cfg["y_sd"], device=y.device, dtype=y.dtype)
    return torch.nan_to_num((y - mean) / sd, nan=0.0, posinf=0.0, neginf=0.0)


def data_range(data_dir) -> list[float]:
    """The current range the data in ``data_dir`` were simulated with."""
    with open(Path(data_dir) / "range.json") as f:
        return [float(v) for v in json.load(f)["current_range"]]


def load_split(data_dir, split: str, device, n_cells: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """(theta (N, 8), I (N, S), raw features y (N, S, 20)) of make_hh_data.py on ``device``."""
    data_dir = Path(data_dir)
    theta = torch.load(data_dir / f"{split}_theta.pt")[:n_cells].to(device)
    I = torch.load(data_dir / f"{split}_I.pt")[:n_cells].to(device)
    y = torch.load(data_dir / f"{split}_y.pt")[:n_cells].to(device)
    return theta, I, y


def build_hh_flow(cfg: dict) -> tuple[PriorFlowModel, LikelihoodGuidanceModel]:
    """Prior flow and guidance (with its history encoder) from a checkpoint config."""
    prior = PriorFlowModel(hh.DIM, hidden_dims=cfg["hidden_dims"], activation="silu")
    if cfg["encoder"] == "deepsets":
        enc = HistoryEncoder(hh.OBS_DIM, 1, cfg["enc_hidden_dims"], cfg["embed_dim"], activation="silu")
    else:
        enc = SelfAttentionHistoryEncoder(hh.OBS_DIM, 1, cfg["enc_hidden_dims"], cfg["embed_dim"], cfg["attn_layers"],
                                          cfg["attn_heads"], activation="silu", ff_dim=cfg["attn_ff_dim"])
    guidance = LikelihoodGuidanceModel(prior, enc, hidden_dims=cfg["guidance_hidden_dims"], parametrization="h",
                                       activation="silu", loss_weight=cfg.get("loss_weight", "none"),
                                       flow_times=cfg.get("flow_times", 1))
    return prior, guidance


def load_flow(path, device) -> tuple[PriorFlowModel, LikelihoodGuidanceModel, dict]:
    """Flow checkpoint of train_hh_flow.py -> (prior, guidance, config), frozen and in eval mode."""
    ck = torch.load(path, map_location=device)
    prior, guidance = build_hh_flow(ck["config"])
    prior.load_state_dict(ck["prior"])
    guidance.load_state_dict(ck["guidance"])
    return prior.to(device).eval(), guidance.to(device).eval().requires_grad_(False), ck["config"]


def rollout(nets: dict, enc, cfg: dict, theta: Tensor, sweeps: int, seed: int, fd_step: dict | None = None):
    """Roll several policies out on the same cells with the same noise, one simulator call per sweep.

    ``nets`` {name: policy head}: I_s = current_of(net(encoded history of sweeps 1..s-1)), or a FixedDesign. ``fd_step`` {name: h}
    (training): every sweep is also simulated at I_s + h and I_s - h (kept inside the range), with the noise of the
    sweep at I_s. Returns {name: dict} with
      I      [sweeps] currents (B,), with the graph of the policy head (its input, the history, carries no gradient)
      tok    [sweeps] encoder tokens (B, 1, E) of the sweeps at I_s
      tok_p, tok_m, width   (with fd_step) tokens of the shifted sweeps and the distance I+ - I- (B,)
    """
    rng, B, dev = cfg["current_range"], theta.shape[0], theta.device
    out = {k: {"I": [], "tok": [], "tok_p": [], "tok_m": [], "width": []} for k in nets}
    for s in range(sweeps):
        blocks = []
        for k, net in nets.items():
            toks = out[k]["tok"]
            hist = enc.pool(torch.cat(toks, 1) if toks else torch.zeros(B, 0, enc.embed_dim, device=dev))
            raw = net(hist, s) if isinstance(net, FixedDesign) else net(hist.detach())
            I = current_of(raw, rng)[:, 0]
            out[k]["I"].append(I)
            Id = I.detach()
            blocks.append((k, "tok", Id))
            if fd_step is not None:
                Ip, Im = (Id + fd_step[k]).clamp(max=rng[1]), (Id - fd_step[k]).clamp(min=rng[0])
                out[k]["width"].append(Ip - Im)
                blocks += [(k, "tok_p", Ip), (k, "tok_m", Im)]
        with torch.no_grad():
            n = len(blocks)
            y = hh.observe(theta.repeat(n, 1), torch.cat([b[2] for b in blocks]), seed=seed + 2 * s,
                           noise_idx=torch.arange(B, device=dev).repeat(n))
            y = network_input(y, cfg)
            for j, (k, tag, I) in enumerate(blocks):
                out[k][tag].append(enc.tokens(y[j * B : (j + 1) * B, None], eps_of(I, rng)[:, None]))
    return out


@torch.no_grad()
def continue_rollout(nets: dict, enc, cfg: dict, theta: Tensor, ro: dict, sweeps: int, seed: int) -> dict:
    """Continue the shifted sweeps of ``rollout(..., fd_step)`` to the end of the rollout, the policy reacting to them.

    For every sweep s and both shifts, the sweeps after s are chosen by the policy from the history with sweep s at
    I_s + h (I_s - h) and simulated with the noise of the unshifted rollout ``ro`` (same ``theta`` and ``seed``), one
    simulator call per sweep for all of them. Returns {name: {"tok_p": [sweeps] lists, "tok_m": ...}}: the tokens of
    the sweeps s+1.. that follow the shifted sweep s (the last list is empty).
    """
    rng, B, dev = cfg["current_range"], theta.shape[0], theta.device
    out = {k: {tag: [[] for _ in range(sweeps)] for tag in ("tok_p", "tok_m")} for k in nets}
    for s2 in range(1, sweeps):
        blocks = []
        for k, net in nets.items():
            for s in range(s2):
                for tag in ("tok_p", "tok_m"):
                    hist = enc.pool(torch.cat(ro[k]["tok"][:s] + [ro[k][tag][s]] + out[k][tag][s], 1))
                    raw = net(hist, s2) if isinstance(net, FixedDesign) else net(hist)
                    blocks.append((k, tag, s, current_of(raw, rng)[:, 0]))
        n = len(blocks)
        y = hh.observe(theta.repeat(n, 1), torch.cat([b[3] for b in blocks]), seed=seed + 2 * s2,
                       noise_idx=torch.arange(B, device=dev).repeat(n))
        y = network_input(y, cfg)
        for j, (k, tag, s, I) in enumerate(blocks):
            out[k][tag][s].append(enc.tokens(y[j * B : (j + 1) * B, None], eps_of(I, rng)[:, None]))
    return out
