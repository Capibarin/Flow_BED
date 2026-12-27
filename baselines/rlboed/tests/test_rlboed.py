"""Tests of the RL-BOED baseline:  .venv/bin/python -m pytest baselines/rlboed/tests -q"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from baselines.rlboed import evaluate as evaluate_script
from baselines.rlboed import train as train_script
from baselines.rlboed import train_scee
from baselines.rlboed.env import ContrastiveEnv
from baselines.rlboed.networks import (
    HistoryEncoder,
    PosteriorFlow,
    QEnsemble,
    TanhGaussianPolicy,
    tanh_gaussian_log_prob,
)
from baselines.rlboed.schemas import RLBOEDConfig, RLBOEDEvalConfig, RLSCEEConfig
from baselines.rlboed.train import ReplayBuffer, rollout
from flow_bed.config import load_config
from flow_bed.simulators import AtmosphericSource, Pharmacokinetic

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
    schema = RLBOEDEvalConfig if path.stem.endswith("eval") else RLBOEDConfig
    load_config(path, RLSCEEConfig if path.stem.endswith("scee") else schema)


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


# RL-sCEE (baselines/rlboed/train_scee.py)
SCEE_NET = {**NET, "attn_heads": 2, "flow_layers": 4, "flow_hidden": [16]}


def test_attention_encoder_ignores_padding_and_empty_histories():
    torch.manual_seed(0)
    enc = HistoryEncoder(SCEE_NET, 3)
    hist, n = torch.randn(4, 5, 3), torch.tensor([0, 1, 3, 5])
    junk = hist.clone()
    junk[0], junk[1, 1:], junk[2, 3:] = 7.0, 7.0, 7.0
    out = enc(hist, n)
    assert torch.allclose(out, enc(junk, n), atol=1e-6) and torch.isfinite(out).all()
    assert (out[0] == 0).all()  # empty history
    assert torch.allclose(out[2], enc(hist[2:3, :3])[0], atol=1e-5)  # as the unpadded history
    perm = torch.randperm(5)
    assert torch.allclose(enc(hist), enc(hist[:, perm]), atol=1e-5)


def test_posterior_flow_is_a_density_and_starts_at_the_standard_normal():
    torch.manual_seed(0)
    flow = PosteriorFlow(SCEE_NET, 2, 3)
    hist, n = torch.randn(1, 5, 3), torch.tensor([3])
    theta = torch.randn(6, 2)
    ref = torch.distributions.Normal(0.0, 1.0).log_prob(theta).sum(-1)
    assert torch.allclose(flow.log_prob(theta, hist.expand(6, -1, -1), n.expand(6)), ref, atol=1e-5)
    for m in flow.maps:  # away from the identity
        torch.nn.init.normal_(m[-1].weight, std=0.2)
        torch.nn.init.normal_(m[-1].bias, std=0.2)
    g = torch.linspace(-20, 20, 801)
    grid = torch.cartesian_prod(g, g)
    with torch.no_grad():
        logq = flow.log_prob(grid, hist.expand(len(grid), -1, -1), n.expand(len(grid)))
    assert (logq.exp().sum() * (g[1] - g[0]) ** 2).item() == pytest.approx(1.0, abs=2e-2)
    assert not torch.allclose(logq, torch.distributions.Normal(0.0, 1.0).log_prob(grid).sum(-1))


def test_scee_rewards_telescope_to_the_final_log_posterior():
    torch.manual_seed(0)
    flow = PosteriorFlow(SCEE_NET, 3, 2)
    for m in flow.maps:
        torch.nn.init.normal_(m[-1].weight, std=0.3)
    theta, hist = torch.randn(5, 3), torch.randn(5, 4, 2)
    for fixed in (True, False):
        total = sum(
            train_scee.scee_reward(flow, theta, hist, torch.full((5,), t), fixed) for t in range(4)
        )
        first = 0.0 if fixed else flow.log_prob(theta, hist, torch.zeros(5, dtype=torch.long))
        assert torch.allclose(total, flow.log_prob(theta, hist) - first, atol=1e-4)


@pytest.mark.parametrize("motion", ["free", "incremental"])
def test_scee_designs_of_the_atmospheric_source(motion):
    torch.manual_seed(0)
    cfg = yaml.safe_load((CONFIGS / f"atmos_{motion}_scee.yaml").read_text())
    cfg.update(SCEE_NET)
    sim = AtmosphericSource(motion=motion)
    policy, _, _ = train_scee.build(cfg, sim, torch.device("cpu"))
    hist = train_scee.rollout(cfg, sim, policy, sim.sample_prior(16), 8, deterministic=False)
    assert hist.shape == (16, 8, 4)
    pos = hist[..., :2]
    assert torch.allclose(hist[0, :, 2], torch.arange(1, 9) / 8)  # the time of each reading
    if motion == "free":
        assert (pos > -0.5).all() and (pos < 1.5).all()
    else:
        moves = torch.cat([pos[:, :1] - sim.start, pos[:, 1:] - pos[:, :-1]], 1)
        assert (moves.norm(dim=-1) <= 0.15 + 1e-6).all()
    # the extreme actions reach (nearly) the whole design range
    a = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    e = train_scee.to_design(cfg, sim, a, None)
    if motion == "free":
        assert e[0, 0] > 1.45 and e[1, 0] < -0.45
    else:
        assert torch.allclose(
            (e[:, :2] - sim.start).norm(dim=-1), torch.full((2,), 0.15), atol=6e-3
        )


@pytest.mark.parametrize("simulator", ["pharmacokinetic", "atmospheric_source"])
def test_scee_trains_end_to_end(tmp_path, simulator):
    cfg = yaml.safe_load((CONFIGS / "atmos_incremental_scee.yaml").read_text())
    cfg.update(
        SCEE_NET,
        M=2,
        out=str(tmp_path / "m.pt"),
        log_csv=str(tmp_path / "log.csv"),
        eval_csv=str(tmp_path / "e.csv"),
        n_parallel=8,
        n_epochs=6,
        grad_steps_per_epoch=3,
        minibatch=16,
        buffer_capacity=100,
        min_buffer_size=40,
        eval_every=3,
        eval_batch=32,
        ckpt_every=3,
        device="cpu",
    )
    if simulator == "pharmacokinetic":  # has a likelihood: sPCE / sNMC are logged too
        cfg.update(
            simulator=simulator,
            sim_settings={},
            T=5,
            action_dim=None,
            action_center=0.0,
            action_scale=1.0,
            eval_L=50,
        )
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    train_scee.main(["--config", str(tmp_path / "c.yaml")])
    ck = torch.load(tmp_path / "m.pt")
    assert ck["epoch"] == 6 and math.isfinite(ck["eval"]["scee_stoch"])
    assert ("spce_det" in ck["eval"]) == (simulator == "pharmacokinetic")
    rows = (tmp_path / "log.csv").read_text().splitlines()
    assert (
        len(rows) == 7 and rows[-1].split(",")[2] != "nan"
    )  # updates ran once the buffer was full
    assert len((tmp_path / "e.csv").read_text().splitlines()) == 4  # epochs 0, 3, 6
    sim = train_script.make_sim(ck["config"], torch.device("cpu"))
    posterior = train_scee.build(ck["config"], sim, torch.device("cpu"))[2]
    posterior.load_state_dict(ck["posterior"])
    # the posterior was trained (its last layers start at zero), and its target lags behind it
    assert all(m[-1].weight.abs().sum() > 0 for m in posterior.maps)
    assert any(not torch.equal(ck["posterior"][k], v) for k, v in ck["posterior_target"].items())
    # continue the run to 9 epochs: the logs grow and the epoch counter goes on
    if simulator == "atmospheric_source":
        cfg.update(resume=str(tmp_path / "m.pt"), out=str(tmp_path / "m2.pt"), n_epochs=9)
        (tmp_path / "c2.yaml").write_text(yaml.safe_dump(cfg))
        train_scee.main(["--config", str(tmp_path / "c2.yaml")])
        ck2 = torch.load(tmp_path / "m2.pt")
        assert ck2["epoch"] == 9 and "optim" in ck2
        epochs = [int(r.split(",")[0]) for r in (tmp_path / "log.csv").read_text().splitlines()[1:]]
        assert epochs == list(range(1, 10))
        evals = [int(r.split(",")[0]) for r in (tmp_path / "e.csv").read_text().splitlines()[1:]]
        assert evals == [0, 3, 6, 6, 9]
