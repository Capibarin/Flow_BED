from __future__ import annotations

import math

import pytest
import torch

from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.models.policy import Policy
from flow_bed.pipeline.builders import build_sim
from flow_bed.pipeline.policy_loss import rollout
from flow_bed.simulators import AtmosphericSource, Simulator


def reference_concentration(sim, s, q, r, k, wind):
    """The puff sum of the problem statement, one puff at a time (wind (K, 2), steps 1-based)."""
    total = 0.0
    for j in range(1, k + 1):
        c = s + wind[j - 1 : k].sum(0)
        v = sim.sigma0**2 + 2 * sim.diffusivity * (k - j + 1)
        total += q / (2 * math.pi * v) * math.exp(-((r - c) ** 2).sum().item() / (2 * v))
    return total


@pytest.mark.parametrize("motion", ["free", "incremental"])
def test_concentration_matches_puff_sum(motion):
    torch.manual_seed(0)
    sim = AtmosphericSource(motion=motion)
    theta = sim.sample_prior(3).double()
    eps = sim.sample_design(3, 8).double()
    eps[..., :2] = sim.params(theta)[0][:, None, :] + 0.1 * torch.randn(3, 8, 2, dtype=torch.float64)  # near source
    wind = sim.sample_wind(3, dtype=torch.float64)
    c = sim.concentration(theta, eps, wind)
    s, q = sim.params(theta)
    for b in range(3):
        for n in range(8):
            ref = reference_concentration(sim, s[b], q[b].item(), eps[b, n, :2], n + 1, wind[b])
            assert c[b, n, 0].item() == pytest.approx(ref, rel=1e-10)


def test_prior_and_wind_statistics():
    torch.manual_seed(0)
    sim = AtmosphericSource()
    s, q = sim.params(sim.sample_prior(200_000))
    assert (s >= 0).all() and (s <= 1).all() and (q >= 0.5).all() and (q <= 1.5).all()
    assert s.mean().item() == pytest.approx(0.5, abs=0.01) and q.var().item() == pytest.approx(1 / 12, abs=0.005)
    w = sim.sample_wind(200_000)
    assert w.shape == (200_000, 8, 2)
    assert w.mean((0, 1)).tolist() == pytest.approx([0.06, 0.0], abs=1e-3)
    assert w.std(0).flatten().tolist() == pytest.approx([0.03] * 16, abs=1e-3)  # stationary


def test_random_designs_follow_the_motion():
    sim = AtmosphericSource(motion="incremental")
    eps = sim.sample_design(500, 8)
    assert torch.allclose(eps[..., 2], torch.arange(1, 9) / 8 * torch.ones(500, 1))
    pos = torch.cat([sim.start.expand(500, 1, 2), eps[..., :2]], dim=1)
    assert (pos.diff(dim=1).norm(dim=-1) <= 0.15 + 1e-6).all()
    free = AtmosphericSource(motion="free").sample_design(500, 8)
    assert (free[..., :2] >= -0.5).all() and (free[..., :2] <= 1.5).all()
    with pytest.raises(ValueError):
        sim.sample_design(2, 9)


def test_wind_is_shared_within_an_episode():
    """Step-by-step calls continue the episode started at step 1: same readings as one call on the whole history."""
    sim = AtmosphericSource(noise=0.0)
    theta = sim.sample_prior(4)
    eps = sim.sample_design(4, 8)
    torch.manual_seed(1)
    whole = sim.simulate(theta, eps)
    torch.manual_seed(1)
    steps = torch.cat([sim.simulate(theta, eps[:, i : i + 1]) for i in range(8)], dim=1)
    assert torch.allclose(whole, steps)
    with pytest.raises(ValueError, match="theta"):
        sim.simulate(sim.sample_prior(4), eps[:, 1:2])  # continuing with other episodes


@pytest.mark.parametrize("motion", ["free", "incremental"])
def test_policy_rollout_obeys_the_motion_and_is_differentiable(motion):
    torch.manual_seed(0)
    sim = AtmosphericSource(motion=motion)
    encoder = HistoryEncoder(sim.y_dim, sim.eps_dim, hidden_dims=[8], embed_dim=4)
    policy = Policy(encoder, sim.eps_dim, [8])
    with torch.no_grad():
        [m for m in policy.net.modules() if isinstance(m, torch.nn.Linear)][-1].bias.fill_(3.0)  # large raw outputs, so the bounds matter
    h, eps, y = rollout(policy, encoder, sim, sim.sample_prior(6), 8, return_data=True)
    assert eps.shape == (6, 8, 3) and y.shape == (6, 8, 1)
    assert torch.allclose(eps[..., 2], torch.arange(1, 9) / 8 * torch.ones(6, 1))
    if motion == "incremental":
        pos = torch.cat([sim.start.expand(6, 1, 2), eps[..., :2]], dim=1)
        assert (pos.diff(dim=1).norm(dim=-1) <= 0.15 + 1e-6).all()
    else:
        assert (eps[..., :2] > -0.5).all() and (eps[..., :2] < 1.5).all()
    h.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.net.parameters())


def test_build_and_interface():
    sim = build_sim({"simulator": "atmospheric_source", "motion": "free"})
    assert isinstance(sim, AtmosphericSource) and isinstance(sim, Simulator) and sim.motion == "free"
    assert not hasattr(sim, "log_likelihood")
    theta, eps, y = sim.training_joint(5, 3, "cpu")
    assert theta.shape == (5, 3) and eps.shape == (5, 3, 3) and y.shape == (5, 3, 1)
    with pytest.raises(ValueError):
        AtmosphericSource(motion="teleport")
