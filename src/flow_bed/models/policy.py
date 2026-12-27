"""Design policy: proposes the next design eps_{n+1} from the encoded history {(y_i, eps_i)}_{i=1..n}.

``design_bound`` s (optional) keeps designs bounded, so the policy <-> encoder loop cannot leave the range the networks
were trained on: "radial" maps u -> s tanh(|u| / s) u / |u| (|eps| < s), "coord" maps each coordinate u -> s tanh(u / s).
Both are the identity near 0. Without a bound (default, as all checkpoints saved before the option) eps = net(h).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from flow_bed.models.flow_matching import MLP
from flow_bed.models.history_encoder import HistoryEncoder


class Policy(nn.Module):
    def __init__(
        self,
        encoder: HistoryEncoder,
        eps_dim: int,
        hidden_dims: list[int] = (256, 256, 256),
        activation: str = "silu",
        design_bound: float | None = None,
        bound_type: str = "radial",
    ):
        super().__init__()
        self.encoder = encoder
        self.net = MLP(encoder.out_dim, list(hidden_dims), eps_dim, activation)
        self.design_bound = design_bound
        self.bound_type = bound_type

    def design(self, history: Tensor) -> Tensor:
        """Encoded history (B, out_dim) -> next design (B, de), bounded if ``design_bound`` is set."""
        u = self.net(history)
        s = self.design_bound
        if s is None:
            return u
        if self.bound_type == "coord":
            return s * torch.tanh(u / s)
        norm = u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return s * torch.tanh(norm / s) * u / norm

    def forward(self, y: Tensor, eps: Tensor) -> Tensor:
        """``y`` (B, n, dy), ``eps`` (B, n, de) with n >= 0 -> next design (B, de)."""
        return self.design(self.encoder(y, eps))


class StepCounter(nn.Module):
    """A history "encoder" that keeps only the number of experiments so far, for policies that ignore the
    observations. It has the interface ``flow_bed.pipeline.policy_loss.rollout`` uses (``tokens``, ``pool``)."""

    embed_dim = 1

    def tokens(self, y: Tensor, eps: Tensor) -> Tensor:
        return y.new_zeros(len(y), y.shape[1], 1)

    def pool(self, tokens: Tensor) -> tuple[int, int, torch.device]:
        return len(tokens), tokens.shape[1], tokens.device


class StaticPolicy(nn.Module):
    """A non-adaptive policy: the raw design of experiment t is the learned row ``designs[t]``, the same for every
    rollout (the simulator's order_design, if any, still turns it into the design row after the previous one)."""

    def __init__(self, designs: Tensor):
        super().__init__()
        self.designs = nn.Parameter(designs.clone())
        self.encoder = StepCounter()

    def design(self, history: tuple[int, int, torch.device]) -> Tensor:
        batch, n, _ = history
        return self.designs[n].expand(batch, -1)


class RandomPolicy(nn.Module):
    """Random designs: for the atmospheric source, the raw design whose order_design is distributed as the simulator's
    own random histories (``sample_design``: a step uniform in the disc of radius max_step, or a position uniform in
    the box), so the rollouts match ``sim.sample_design``'s distribution."""

    def __init__(self, sim):
        super().__init__()
        if not hasattr(sim, "motion"):
            raise ValueError(f"RandomPolicy supports the atmospheric source only, not {type(sim).__name__}")
        self.sim = sim
        self.encoder = StepCounter()

    def design(self, history: tuple[int, int, torch.device]) -> Tensor:
        batch, _, dev = history
        sim, edge = self.sim, 1 - 1e-6  # atanh at the edge of the range would be infinite
        if sim.motion == "free":
            v = (2 * torch.rand(batch, 2, device=dev) - 1).clamp(-edge, edge)  # position - center, / half_width
            return sim.center + sim.half_width * torch.atanh(v)
        r = torch.rand(batch, 1, device=dev).sqrt().clamp(max=edge)  # step length / max_step
        angle = 2 * torch.pi * torch.rand(batch, 1, device=dev)
        return sim.max_step * torch.atanh(r) * torch.cat([angle.cos(), angle.sin()], -1)
