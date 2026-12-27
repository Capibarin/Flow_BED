"""Interface shared by the simulators, as used by the training scripts.

A simulator has ``dim``, ``eps_dim``, ``y_dim``, ``sample_prior(n, device)``, ``sample_design(n, n_obs, device)`` and
``simulate(theta, eps)``. This base class adds the defaults the flow trainer relies on:

- ``prepare(device)``: one-off set-up before sampling on ``device`` (PDE operators, the SIR path bank); a no-op here.
- ``sample_joint(n, n_obs, device)``: theta from the prior, ``n_obs`` random designs and their outcomes.
- ``training_joint(n, n_obs, device)``: the histories the flow is trained on; ``sample_joint`` unless the simulator
  has its own random-design scheme (the inverse PDE takes prefixes of whole random sensor trajectories; MINFLUX
  mixes in histories that track the emitter).
"""

from __future__ import annotations

import torch
from torch import Tensor


class Simulator:
    dim: int
    eps_dim: int
    y_dim: int
    # Designs must lie in (-design_box, design_box)^eps_dim (e.g. PK and SIR map (-1, 1) to times); None = unbounded.
    design_box: float | None = None
    # False: simulate has no gradient in the designs, so no policy can be trained through it (MINFLUX, exact counts).
    design_gradient: bool = True
    # True: train_policy.py refuses a design_bound, because order_design keeps the designs in range for any raw policy
    # output and a bounded policy could not reach all of them (MINFLUX). Simulators without the flag are not checked.
    bounds_designs: bool = False

    def prepare(self, device=None) -> None:
        """Set up whatever sampling on ``device`` needs; nothing by default."""

    def sample_joint(self, n: int, n_obs: int = 1, device=None) -> tuple[Tensor, Tensor, Tensor]:
        theta = self.sample_prior(n, device)
        eps = self.sample_design(n, n_obs, device)
        return theta, eps, self.simulate(theta, eps)

    @torch.no_grad()
    def training_joint(self, n: int, n_obs: int, device=None) -> tuple[Tensor, Tensor, Tensor]:
        """(theta, eps, y) for flow training: n histories of n_obs random designs."""
        return self.sample_joint(n, n_obs, device)
