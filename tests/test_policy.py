import math
from pathlib import Path

import pytest
import torch
import yaml

from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.models.policy import Policy, action_noise_std_at


def make_policy(bound_type="radial", bound=2.0):
    return Policy(HistoryEncoder(1, 2, hidden_dims=[8], embed_dim=4), 2, [8], design_bound=bound,
                  bound_type=bound_type)


def test_noise_schedule_leaves_final_eighty_epochs_deterministic():
    total = 400 * 781
    assert action_noise_std_at(0, total, 1.0) == 1.0
    assert action_noise_std_at(160 * 781, total, 1.0) == 0.5
    assert action_noise_std_at(320 * 781, total, 1.0) == 0.0
    assert action_noise_std_at(total - 1, total, 1.0) == 0.0
    assert action_noise_std_at(0, total, 0.0) == 0.0
    assert action_noise_std_at(0, 1, 1.0) == 1.0
    assert action_noise_std_at(1, 1, 1.0) == 0.0


@pytest.mark.parametrize("std,frac", [(-1, .8), (math.nan, .8), (math.inf, .8), (1, 0), (1, 1.1)])
def test_noise_schedule_rejects_invalid_settings(std, frac):
    with pytest.raises(ValueError):
        action_noise_std_at(0, 20, std, frac)


def test_zero_noise_preserves_output_and_all_random_streams():
    policy = make_policy()
    h = torch.randn(16, policy.encoder.out_dim)
    expected = policy.design(h)
    generator = torch.Generator().manual_seed(43)
    global_state, noise_state = torch.random.get_rng_state(), generator.get_state()
    assert torch.equal(policy.design(h, noise_std=0, generator=generator), expected)
    assert torch.equal(torch.random.get_rng_state(), global_state)
    assert torch.equal(generator.get_state(), noise_state)


@pytest.mark.parametrize("bound_type", ["radial", "coord"])
def test_noise_precedes_bound_is_independent_and_preserves_gradients(bound_type):
    policy = make_policy(bound_type)
    h = torch.ones(64, policy.encoder.out_dim, requires_grad=True)
    generator = torch.Generator().manual_seed(43)
    global_state = torch.random.get_rng_state()
    actual = policy.design(h, noise_std=3.0, generator=generator)
    assert torch.equal(torch.random.get_rng_state(), global_state)
    assert not torch.equal(actual[0], actual[1])
    # A paired unbounded policy exposes the noisy raw coordinates before the physical design bound.
    raw = make_policy(bound=None)
    raw.net.load_state_dict(policy.net.state_dict())
    u = raw.design(h, noise_std=3.0, generator=torch.Generator().manual_seed(43))
    if bound_type == "coord":
        expected = 2 * torch.tanh(u / 2)
        assert (actual.abs() < 2).all()
    else:
        norm = u.norm(dim=-1, keepdim=True)
        expected = 2 * torch.tanh(norm / 2) * u / norm
        assert (actual.norm(dim=-1) < 2).all()
    assert torch.allclose(actual, expected)
    actual.square().sum().backward()
    assert torch.isfinite(h.grad).all() and h.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.net.parameters())


def test_forward_stays_deterministic_in_train_and_eval_modes():
    policy = make_policy()
    y, xi = torch.randn(8, 3, 1), torch.randn(8, 3, 2)
    policy.train()
    expected = policy(y, xi)
    policy.design(policy.encoder(y, xi), noise_std=1.0, generator=torch.Generator().manual_seed(43))
    assert torch.equal(policy(y, xi), expected)
    policy.eval()
    assert torch.equal(policy(y, xi), expected)


def test_comparison_configs_are_matched():
    configs = Path(__file__).resolve().parents[1] / "configs/lf"
    noisy = yaml.safe_load((configs / "policy_div_noisy.yaml").read_text())
    deterministic = yaml.safe_load((configs / "policy_div_deterministic.yaml").read_text())
    assert noisy.pop("action_noise_std") == 1.0
    assert deterministic.pop("action_noise_std") == 0.0
    assert noisy == deterministic
