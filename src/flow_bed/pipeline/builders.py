"""Simulator and posterior-flow builders, plus location-finding policy construction."""

from __future__ import annotations

from flow_bed.models import (
    DecodedPosteriorSampler,
    FieldAutoencoder,
    LikelihoodGuidanceModel,
    PosteriorSampler,
    PriorFlowModel,
)
from flow_bed.models.flow_matching import LEGACY_ACTIVATION
from flow_bed.models.history_encoder import HistoryEncoder, SelfAttentionHistoryEncoder
from flow_bed.models.policy import Policy
from flow_bed.simulators.atmospheric_source import AtmosphericSource
from flow_bed.simulators.base import Simulator
from flow_bed.simulators.inverse_pde import InversePDE
from flow_bed.simulators.linear_gaussian import LinearGaussian
from flow_bed.simulators.location_finding import LocationFinding
from flow_bed.simulators.minflux import Minflux
from flow_bed.simulators.pharmacokinetic import Pharmacokinetic
from flow_bed.simulators.sir import SIR

OUTCOME_KEYS = ("sigma", "m")
PDE_KEYS = (
    "mesh",
    "mesh_resolution",
    "dt",
    "diffusivity",
    "reynolds",
    "flow_direction",
    "prior_mean",
    "gamma",
    "delta",
    "noise_fraction",
    "stabilization",
    "solver_backend",
    "operator_cache",
)
SIR_KEYS = {"n_paths": "n_paths", "sde_dt": "sde_dt", "save_dt": "save_dt", "path_seed": "seed"}  # config -> SIR
MINFLUX_KEYS = ("pattern", "counts")
ENCODER_KEYS = (
    "encoder",
    "enc_hidden_dims",
    "embed_dim",
    "attn_layers",
    "attn_heads",
    "y_loc",
    "y_scale",
)


def build_sim(cfg: dict) -> Simulator:
    """Build the configured simulator; old checkpoints default to location finding."""
    name = cfg.get("simulator", "location_finding")
    if name == "location_finding":
        return LocationFinding(**{k: cfg[k] for k in OUTCOME_KEYS if cfg.get(k) is not None})
    if name == "inverse_pde":
        return InversePDE(**{k: cfg[k] for k in PDE_KEYS if cfg.get(k) is not None})
    if name == "pharmacokinetic":
        return Pharmacokinetic()
    if name == "linear_gaussian":
        return LinearGaussian(cfg["dim"], cfg["noise"])
    if name == "sir":
        return SIR(**{arg: cfg[k] for k, arg in SIR_KEYS.items() if cfg.get(k) is not None})
    if name == "atmospheric_source":
        return AtmosphericSource(motion=cfg["motion"])
    if name == "minflux":
        return Minflux(**{k: cfg[k] for k in MINFLUX_KEYS if cfg.get(k) is not None})
    raise ValueError(f"Unknown simulator {name!r}; choose 'location_finding', 'inverse_pde', 'pharmacokinetic', 'sir', 'atmospheric_source', 'minflux' or 'linear_gaussian'")


def validate_prior_config(cfg: dict, prior_cfg: dict) -> None:
    """Reject a frozen prior with a different simulator or parameter dimension."""
    name = cfg.get("simulator", "location_finding")
    if name != prior_cfg.get("simulator", "location_finding"):
        raise ValueError("The prior checkpoint uses a different simulator")
    if (
        "theta_dim" in prior_cfg
        and "theta_dim" in cfg
        and prior_cfg["theta_dim"] != cfg["theta_dim"]
    ):
        raise ValueError("The prior checkpoint has a different parameter dimension")
    if cfg.get("latent_dim") != prior_cfg.get("latent_dim"):
        raise ValueError("The prior checkpoint has a different latent representation dimension")


def resolve_sim(flow_cfg: dict | None, **given: float | None) -> LocationFinding:
    """Simulator with the outcome model of a flow's config, or without a flow of ``given`` (sigma, m; None = default).
    A value given together with a flow must equal the flow's (ValueError otherwise)."""
    if flow_cfg is None:
        return build_sim(given)
    sim = build_sim(flow_cfg)
    for k, v in given.items():
        if v is not None and v != getattr(sim, k):
            raise ValueError(f"--{k} {v} differs from the flow's ({getattr(sim, k)})")
    return sim


def build_encoder(cfg: dict, sim: Simulator) -> HistoryEncoder | SelfAttentionHistoryEncoder:
    """History encoder from a config dict (the parsed arguments)."""
    y_norm = {"y_loc": cfg.get("y_loc", 0.0), "y_scale": cfg.get("y_scale", 1.0)}
    act = cfg.get("activation", LEGACY_ACTIVATION)
    if cfg["encoder"] == "deepsets":
        return HistoryEncoder(
            sim.y_dim,
            sim.eps_dim,
            cfg["enc_hidden_dims"],
            cfg["embed_dim"],
            **y_norm,
            activation=act,
        )
    return SelfAttentionHistoryEncoder(
        sim.y_dim,
        sim.eps_dim,
        cfg["enc_hidden_dims"],
        cfg["embed_dim"],
        cfg["attn_layers"],
        cfg["attn_heads"],
        **y_norm,
        activation=act,
        ff_dim=cfg.get("attn_ff_dim"),
    )


GUIDANCE_LOSS = "residual"  # recorded as cfg["guidance_loss"] in the checkpoints of every script that trains a guidance


def guidance_prior_form(cfg: dict) -> str:
    """The prior field a checkpoint's guidance is relative to: "velocity" for the residual loss, "score" for
    checkpoints trained with the former score loss (no "guidance_loss" in their config)."""
    return "velocity" if str(cfg.get("guidance_loss", "score")).startswith("residual") else "score"


def build_guidance(cfg: dict, sim: Simulator, prior: PriorFlowModel) -> LikelihoodGuidanceModel:
    """History encoder + guidance from a config dict (the parsed arguments). Freezes ``prior``."""
    hidden_dims = cfg.get("guidance_hidden_dims") or cfg["hidden_dims"]
    return LikelihoodGuidanceModel(
        prior,
        build_encoder(cfg, sim),
        hidden_dims=hidden_dims,
        parametrization=cfg.get("param", "w"),
        activation=cfg.get("activation", LEGACY_ACTIVATION),
        prior_form=guidance_prior_form(cfg),
        loss_weight=cfg.get("loss_weight", "none"),
        weight_cap=cfg.get("weight_cap"),
        flow_times=cfg.get("flow_times", 1),
    )


def build_flow(cfg: dict, sim: Simulator) -> tuple[PriorFlowModel, LikelihoodGuidanceModel]:
    """Prior flow and guidance, e.g. to load a checkpoint of train_flow.py."""
    if cfg.get("theta_dim", sim.dim) != sim.dim:
        raise ValueError("The simulator's mesh/parameter dimension differs from the checkpoint")
    prior = PriorFlowModel(
        cfg.get("latent_dim") or sim.dim,
        hidden_dims=cfg["hidden_dims"], activation=cfg.get("activation", LEGACY_ACTIVATION)
    )
    return prior, build_guidance(cfg, sim, prior)


def build_autoencoder(cfg: dict, sim: Simulator) -> FieldAutoencoder | None:
    if not cfg.get("latent_dim"):
        return None
    return FieldAutoencoder(
        sim.dim,
        cfg["latent_dim"],
        hidden_dims=cfg.get("autoencoder", {}).get("hidden_dims", [512, 256]),
        mean=getattr(sim, "prior_mean", 0.0),
        activation=cfg.get("activation", LEGACY_ACTIVATION),
    )


def build_posterior_sampler(checkpoint: dict, sim: Simulator, **sampling):
    """Load a flow checkpoint; latent checkpoints return decoded field samples."""
    cfg = checkpoint["config"]
    prior, guidance = build_flow(cfg, sim)
    prior.load_state_dict(checkpoint["prior"])
    guidance.load_state_dict(checkpoint["guidance"])
    sampler = PosteriorSampler(prior, guidance, **sampling)
    autoencoder = build_autoencoder(cfg, sim)
    if autoencoder is None:
        return sampler
    autoencoder.load_state_dict(checkpoint["autoencoder"])
    autoencoder.eval().requires_grad_(False)
    return DecodedPosteriorSampler(sampler, autoencoder)


def load_policy(pk: dict, guidance: LikelihoodGuidanceModel, sim: LocationFinding) -> Policy:
    """Policy from a checkpoint of train_policy.py: on its own encoder if it has one, else on the guidance model's."""
    if "encoder" in pk:
        encoder = build_encoder(pk["config"]["policy_encoder"], sim)
        encoder.load_state_dict(pk["encoder"])
    else:
        encoder = guidance.encoder
    policy = Policy(
        encoder,
        sim.eps_dim,
        pk["config"]["policy_hidden_dims"],
        pk["config"].get("activation", LEGACY_ACTIVATION),
        pk["config"].get("design_bound"),
        pk["config"].get("bound_type", "radial"),
    )
    policy.net.load_state_dict(pk["policy"])
    return policy
