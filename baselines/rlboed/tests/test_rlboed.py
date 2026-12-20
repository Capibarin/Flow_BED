"""Tests of the RL-BOED baseline:  .venv/bin/python -m pytest baselines/rlboed/tests -q"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from baselines.rlboed import evaluate as evaluate_script
from baselines.rlboed import train as train_script
from baselines.rlboed.env import ContrastiveEnv
from baselines.rlboed.networks import QEnsemble, TanhGaussianPolicy, tanh_gaussian_log_prob
from baselines.rlboed.schemas import RLBOEDConfig, RLBOEDEvalConfig
from baselines.rlboed.train import ReplayBuffer, rollout
from flow_bed.config import load_config
from flow_bed.simulators import Pharmacokinetic

CONFIGS = Path(__file__).parents[1] / "configs"
NET = {
    "encoder_sizes": [16],
    "encoding_dim": 8,
    "emitter_sizes": [16],
    "init_std": math.sqrt(1 / 3),
    "log_std_min": -20.0,
    "log_std_max": 0.0,
    "ens_size": 3,
}


def test_rewards_sum_to_spce():
    torch.manual_seed(0)
    sim, L, T = Pharmacokinetic(), 50, 4
    env = ContrastiveEnv(sim, L, chunk=64)  # chunked over episodes
    env.reset(sim.sample_prior(6))
    eps = 2 * torch.rand(6, T, 1) - 1
    ys, total = [], torch.zeros(6)
    for t in range(T):
        y, r = env.step(eps[:, t])
        ys.append(y)
        total += r
    y = torch.stack(ys, 1)
    ll = torch.stack(
        [sim.log_likelihood(env.theta[:, l], eps, y) for l in range(L + 1)], 1
    )  # (6, L + 1)
    spce = ll[:, 0] - ll.logsumexp(1) + math.log(L + 1)
    assert torch.allclose(total, spce, atol=1e-4)
    assert (total <= math.log(L + 1) + 1e-5).all()


def test_tanh_gaussian_log_prob_matches_change_of_variables():
    torch.manual_seed(0)
    mean, log_std = torch.randn(5, 2), 0.3 * torch.randn(5, 2)
    u = mean + log_std.exp() * torch.randn(5, 2)
    base = torch.distributions.Normal(mean, log_std.exp()).log_prob(u)
    ref = (base - torch.log(1 - torch.tanh(u) ** 2)).sum(-1)
    assert torch.allclose(tanh_gaussian_log_prob(u, mean, log_std), ref, atol=1e-5)


def test_networks_masking_and_rollout():
    torch.manual_seed(0)
    sim = Pharmacokinetic()
    policy, qf = TanhGaussianPolicy(NET, 1, 1), QEnsemble(NET, 1, 1)
    hist = torch.randn(4, 5, 2)
    n = torch.tensor([0, 1, 3, 5])
    # padded entries beyond n are ignored, and the pooling is permutation invariant
    junk = hist.clone()
    junk[0], junk[1, 1:], junk[2, 3:] = 7.0, 7.0, 7.0
    assert torch.allclose(policy.dist(hist, n)[0], policy.dist(junk, n)[0])
    perm = torch.randperm(5)
    assert torch.allclose(policy.dist(hist)[0], policy.dist(hist[:, perm])[0], atol=1e-5)
    a, logp = policy(hist, n)
    assert a.shape == (4, 1) and logp.shape == (4,) and (a.abs() < 1).all()
    assert qf(hist, n, a).shape == (3, 4)
    # initial std is init_std
    assert torch.allclose(
        policy.dist(hist[:, :0])[1].exp(), torch.full((4, 1), math.sqrt(1 / 3)), atol=0.3
    )
    eps, y = rollout(sim, policy, sim.sample_prior(8), 5, deterministic=False)
    assert eps.shape == y.shape == (8, 5, 1) and (eps.abs() < 1).all()
    e1, _ = rollout(sim, policy, sim.sample_prior(8), 5, deterministic=True)
    assert torch.allclose(e1[:, 0], e1[0, 0].expand(8, 1))  # same first design for every theta


def test_replay_buffer_wraps_around():
    buf = ReplayBuffer(5, 3, 1, 2, torch.device("cpu"))
    for i in range(3):
        buf.add(
            torch.full((2, 3, 2), float(i)),
            i,
            torch.zeros(2, 1),
            torch.full((2,), float(i)),
            done=i == 2,
        )
    assert buf.size == 5 and buf.ptr == 1
    assert buf.reward.tolist() == [2.0, 0.0, 1.0, 1.0, 2.0]
    assert buf.done.tolist() == [1.0, 0.0, 0.0, 0.0, 1.0]
    hist, n, *_ = buf.sample(7)
    assert hist.shape == (7, 3, 2) and n.shape == (7,)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")))
def test_configs_validate(path):
    load_config(path, RLBOEDEvalConfig if path.stem.endswith("eval") else RLBOEDConfig)


def test_train_and_evaluate_end_to_end(tmp_path):
    cfg = yaml.safe_load((CONFIGS / "pk_redq.yaml").read_text())
    cfg.update(
        NET,
        M=2,
        out=str(tmp_path / "m.pt"),
        log_csv=str(tmp_path / "log.csv"),
        eval_csv=str(tmp_path / "e.csv"),
        n_contrastive=20,
        n_parallel=8,
        n_epochs=6,
        grad_steps_per_epoch=3,
        minibatch=16,
        buffer_capacity=100,
        min_buffer_size=40,
        eval_every=3,
        eval_batch=32,
        eval_L=50,
        ckpt_every=3,
        device="cpu",
    )
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    train_script.main(["--config", str(tmp_path / "c.yaml")])
    ck = torch.load(tmp_path / "m.pt")
    assert ck["epoch"] == 6
    assert ck["eval"]["spce_stoch"] <= ck["eval"]["snmc_stoch"] + 1e-6
    rows = (tmp_path / "log.csv").read_text().splitlines()
    # updates ran once the buffer was full
    assert len(rows) == 7 and rows[-1].split(",")[2] != "nan"
    assert len((tmp_path / "e.csv").read_text().splitlines()) == 4  # epochs 0, 3, 6
    ev = {
        "ckpt": str(tmp_path / "m.pt"),
        "T": [3, 5],
        "deterministic": True,
        "n_rollout": 32,
        "L": 50,
        "seed": 1,
        "device": "cpu",
        "out_json": str(tmp_path / "ev.json"),
    }
    (tmp_path / "ev.yaml").write_text(yaml.safe_dump(ev))
    evaluate_script.main(["--config", str(tmp_path / "ev.yaml")])
    assert (tmp_path / "ev.json").exists()
