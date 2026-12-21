import json

import pytest
import torch

from flow_bed.hh import (
    current_of,
    data_range,
    eps_of,
    load_split,
    log_prior_z,
    matching_draws,
    network_input,
)
from flow_bed.hh.builders import build_hh_flow, continue_rollout, rollout, theta_to_z, z_to_theta
from flow_bed.models.flow_matching import MLP
from flow_bed.simulators import hh

CFG = {"hidden_dims": [16], "guidance_hidden_dims": [16], "encoder": "attention", "enc_hidden_dims": [16],
       "embed_dim": 8, "attn_layers": 1, "attn_heads": 2, "attn_ff_dim": 16, "current_range": [0.0, 10.0],
       "y_mean": [0.0] * hh.OBS_DIM, "y_sd": [1.0] * hh.OBS_DIM}


def test_simulator_shapes_and_common_noise():
    theta = hh.sample_prior(3, seed=0).repeat(2, 1)
    I = torch.tensor([0.0, 3.0, 6.0, 0.0, 3.0, 9.0])
    idx = torch.arange(3).repeat(2)
    V = hh.simulate(theta, I, noise_idx=idx, seed=1)
    assert V.shape == (6, hh.n_steps() + 1) and torch.isfinite(V).all()
    assert torch.equal(V[:2], V[3:5])  # same cell, current and noise stream
    on = round(hh.T_ON / hh.DT)
    assert torch.equal(V[2, : on + 1], V[5, : on + 1]) and not torch.equal(V[2], V[5])  # differ only after the onset
    y = hh.observe(theta, I, seed=1, noise_idx=idx)
    assert y.shape == (6, hh.OBS_DIM) and torch.equal(y[:2], y[3:5])
    assert not torch.equal(hh.observe(theta, I, seed=2, noise_idx=idx), y)


def test_parameter_and_design_transforms():
    theta = hh.sample_prior(1000, seed=0)
    z = theta_to_z(theta)
    assert torch.allclose(z_to_theta(z), theta, rtol=1e-3, atol=1e-4)
    assert abs(z.mean().item()) < 0.05 and abs(z.std().item() - 1) < 0.05  # the prior of z is N(0, I)
    assert log_prior_z(torch.zeros(2, hh.DIM)).allclose(torch.tensor(-0.5 * hh.DIM * 1.8378770664))
    rng = [0.0, 5.0]
    assert torch.equal(eps_of(torch.tensor([0.0, 2.5, 5.0]), rng)[:, 0], torch.tensor([-1.0, 0.0, 1.0]))
    I = current_of(torch.tensor([-50.0, 0.0, 50.0]), rng)
    assert torch.allclose(I, torch.tensor([0.0, 2.5, 5.0]))


def test_network_input_handles_log_feature_and_non_finite():
    y = torch.ones(2, hh.OBS_DIM)
    y[0, 0] = float("nan")
    x = network_input(y, CFG)
    assert x[0, 0] == 0 and x[1, hh.LOG_FEATURES[0]] == 0 and x[1, 0] == 1
    assert y[1, hh.LOG_FEATURES[0]] == 1  # the input is not changed in place


def test_data_folder_keeps_its_range(tmp_path):
    with open(tmp_path / "range.json", "w") as f:
        json.dump({"current_range": [0, 5]}, f)
    for name, shape in (("theta", (4, hh.DIM)), ("I", (4, 16)), ("y", (4, 16, hh.OBS_DIM))):
        torch.save(torch.zeros(shape), tmp_path / f"test_{name}.pt")
    assert data_range(tmp_path) == [0.0, 5.0]
    theta, I, y = load_split(tmp_path, "test", "cpu", 3)
    assert theta.shape == (3, hh.DIM) and I.shape == (3, 16) and y.shape == (3, 16, hh.OBS_DIM)
    with pytest.raises(FileNotFoundError):
        data_range(tmp_path / "missing")


def test_matching_draws_are_stratified_per_cell():
    prior, _ = build_hh_flow(CFG)
    z = torch.randn(5, hh.DIM)
    dr = matching_draws(prior, z, 4)
    t = dr["t"].view(4, 5)
    for m in range(4):
        assert (t[m] >= m / 4).all() and (t[m] < (m + 1) / 4).all()
    assert dr["x"].shape == dr["r"].shape == (20, hh.DIM)
    assert torch.allclose(dr["inv_b"] * dr["c"], dr["t"])


def test_rollout_stays_in_range_and_shares_noise():
    torch.manual_seed(0)
    _, guidance = build_hh_flow(CFG)
    enc = guidance.encoder
    nets = {k: MLP(enc.out_dim, [8], 1, "silu") for k in ("a", "b")}
    nets["b"].load_state_dict(nets["a"].state_dict())
    theta = hh.sample_prior(4, seed=3)
    ro = rollout(nets, enc, CFG, theta, 2, seed=5, fd_step={"a": 1.0, "b": 1.0})
    for k in nets:
        I = torch.stack(ro[k]["I"], 1)
        assert I.shape == (4, 2) and (I >= 0).all() and (I <= 10).all() and I.requires_grad
        assert len(ro[k]["tok_p"]) == 2 and ro[k]["tok"][0].shape == (4, 1, 8)
        assert all((w > 0).all() and (w <= 2.0 + 1e-5).all() for w in ro[k]["width"])
    assert torch.equal(ro["a"]["tok"][1], ro["b"]["tok"][1])  # equal policies see the same noise


def test_continued_rollout_follows_the_policy():
    torch.manual_seed(0)
    _, guidance = build_hh_flow(CFG)
    enc = guidance.encoder
    nets = {"a": MLP(enc.out_dim, [8], 1, "silu"), "c": MLP(enc.out_dim, [8], 1, "silu")}
    for q in list(nets["c"].parameters())[:-1]:  # a policy that ignores its input: only the last bias is left
        torch.nn.init.zeros_(q)
    theta = hh.sample_prior(4, seed=3)
    ro = rollout(nets, enc, CFG, theta, 3, seed=5, fd_step={"a": 1.0, "c": 1.0})
    br = continue_rollout(nets, enc, CFG, theta, ro, 3, seed=5)
    for k in nets:
        assert [len(v) for v in br[k]["tok_p"]] == [2, 1, 0] and br[k]["tok_m"][0][0].shape == (4, 1, 8)
    # the later sweeps of a policy that does not react are the sweeps of the unshifted rollout, noise included
    assert torch.allclose(br["c"]["tok_p"][0][1], ro["c"]["tok"][2], atol=1e-5)
    assert torch.allclose(br["c"]["tok_m"][1][0], ro["c"]["tok"][2], atol=1e-5)
    assert not torch.allclose(br["a"]["tok_p"][0][1], ro["a"]["tok"][2], atol=1e-5)
