"""Adaptive bounded sensor movements for the four-stage inverse PDE experiment."""

from __future__ import annotations

import torch
from torch import nn

from flow_bed.models.flow_matching import MLP


class PDEPolicy(nn.Module):
    """Six displacement outputs from history, current locations, and stage index.

    The history encoder belongs to the frozen posterior. Only ``net`` is trained.
    Optional Gaussian exploration is applied before tanh, so every action still
    satisfies the original coordinatewise movement bounds.
    """

    def __init__(self, encoder, sim, hidden_dims=(128, 128, 128), activation="silu"):
        super().__init__()
        self.encoder = encoder
        self.n_stages = sim.n_stages
        self.register_buffer("displacement_bounds", sim.displacement_bounds.float().clone())
        self.net = MLP(
            encoder.out_dim + 2 * sim.n_sensors + sim.n_stages,
            list(hidden_dims),
            2 * sim.n_sensors,
            activation,
        )
        # The deterministic initial policy keeps all sensors at their initial sites.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def design(self, history, positions, stage, *, noise_std=0.0):
        one_hot = history.new_zeros(len(history), self.n_stages)
        one_hot[:, stage] = 1
        features = torch.cat((history, 2 * positions.flatten(1) - 1, one_hot), dim=-1)
        raw = self.net(features)
        if noise_std:
            raw = raw + noise_std * torch.randn_like(raw)
        return self.displacement_bounds.to(raw) * torch.tanh(raw)
