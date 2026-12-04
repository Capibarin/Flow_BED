"""Causal PDE sensor rollouts and frozen-flow divergence utilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from flow_bed.models.posterior_sampler import hutchinson_divergence


@dataclass
class PDERollout:
    designs: torch.Tensor
    observations: torch.Tensor
    positions: torch.Tensor
    actions: torch.Tensor
    histories: list[torch.Tensor]
    noise_reference: torch.Tensor


def load_pde_flow(path, device):
    """Load the fixed physical simulator, latent representation, and posterior."""
    from flow_bed.pipeline.builders import build_autoencoder, build_flow, build_sim

    checkpoint = torch.load(path, map_location="cpu")
    cfg = checkpoint["config"]
    sim = build_sim(cfg)
    sim.prepare_operators(device)
    autoencoder = build_autoencoder(cfg, sim)
    autoencoder.load_state_dict(checkpoint["autoencoder"])
    autoencoder.to(device).eval().requires_grad_(False)
    prior, guidance = build_flow(cfg, sim)
    prior.load_state_dict(checkpoint["prior"])
    guidance.load_state_dict(checkpoint["guidance"])
    guidance.to(device).eval().requires_grad_(False)
    return sim, autoencoder, prior, guidance


@torch.no_grad()
def initial_noise_reference(sim, theta, states):
    """One scale per field from all observation times at the initial sensor sites.

    The posterior was trained with max readings over the *chosen full path*.
    That reference depends on future actions and cannot be used directly in an
    adaptive causal rollout. This trial uses a fixed initial-site reference;
    both learned and baseline policies use the same scale on each field.
    """
    zero_actions = theta.new_zeros(len(theta), sim.n_stages, 2 * sim.n_sensors)
    designs = sim.trajectory_design(zero_actions)
    return sim.observe(theta, designs, states=states).abs().amax((1, 2))


def rollout_pde(
    sim,
    encoder,
    theta,
    policy=None,
    *,
    states=None,
    noise_reference=None,
    noise=None,
    actions=None,
    action_noise_std=0.0,
):
    """Roll out four adaptive moves and 6/6/6/39 readings without future data.

    ``policy=None`` samples the original uniform random movement baseline;
    ``actions`` can instead supply a fixed action sequence (e.g. all zeros).
    Providing states/noise allows paired comparisons with identical fields and
    observation-noise draws. PDE propagation runs once for the whole episode.
    """
    if states is None:
        states = sim.solve(theta)
    if noise_reference is None:
        noise_reference = initial_noise_reference(sim, theta, states)
    if noise is None:
        noise = torch.randn(len(theta), 57, 1, device=theta.device, dtype=theta.dtype)
    if policy is None and actions is None:
        actions = sim.sample_displacements(len(theta), theta.device).to(theta.dtype)
    if actions is not None:
        sim.sensor_positions(actions)  # Check supplied action shapes and bounds.
    position = sim.initial_sensors.to(theta)[None].expand(len(theta), -1, -1)
    tokens, designs, observations, positions, moves, histories = [], [], [], [], [], []
    history = encoder.pool(theta.new_zeros(len(theta), 0, encoder.embed_dim))
    count = 0
    for stage in range(sim.n_stages):
        action = (
            actions[:, stage]
            if actions is not None
            else policy.design(history, position, stage, noise_std=action_noise_std)
        )
        position = position + action.reshape(len(theta), sim.n_sensors, 2)
        start, stop = 2 * stage, (2 * stage + 2 if stage < sim.n_stages - 1 else 19)
        times = sim.observation_times[start:stop].to(theta)
        xy = position[:, None].expand(-1, len(times), -1, -1)
        ts = times[None, :, None, None].expand(len(theta), -1, sim.n_sensors, -1)
        design = torch.cat((xy, ts), dim=-1).reshape(len(theta), -1, sim.eps_dim)
        mean = sim.observe(theta, design, states=states)
        n = design.shape[1]
        observed = (
            mean + sim.noise_fraction * noise_reference[:, None, None] * noise[:, count : count + n]
        )
        count += n
        tokens.append(encoder.tokens(observed, design))
        history = encoder.pool(torch.cat(tokens, dim=1))
        histories.append(history)
        designs.append(design)
        observations.append(observed)
        positions.append(position)
        moves.append(action)
    return PDERollout(
        torch.cat(designs, 1),
        torch.cat(observations, 1),
        torch.stack(positions, 1),
        torch.stack(moves, 1),
        histories,
        noise_reference,
    )


def divergence_loss(guidance, latent, history, tau, base, probes, *, create_graph=True):
    """Per-field divergence utility loss, with mixed derivatives for policy training."""
    with torch.enable_grad():
        x = tau[:, None] * latent + guidance.prior.lambda_t(tau)[:, None] * base
        x = x.detach().requires_grad_(True)
        w = guidance(x, tau, history)
        values = [hutchinson_divergence(w, x, probe, create_graph=create_graph) for probe in probes]
        return torch.stack(values).mean(0)
