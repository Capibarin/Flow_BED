"""Tests of the iDAD baseline:  .venv/bin/python -m pytest baselines/idad/tests -q"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from baselines.idad import evaluate as evaluate_script
from baselines.idad import train as train_script
from baselines.idad.networks import build_critic, build_design_net
from baselines.idad.rollout import infonce, nwj, rollout, to_design
from baselines.idad.schemas import IDADConfig, IDADEvalConfig
from flow_bed.config import load_config
from flow_bed.simulators import Pharmacokinetic

CONFIGS = Path(__file__).parents[1] / "configs"
NET = {
    "hidden_dim": 32,
    "encoding_dim": 16,
    "attn_layers": 2,
    "attn_heads": 4,
    "T": 5,
    "design_arch": "attention",
}


def test_bounds_match_their_formulas():
    torch.manual_seed(0)
    s = torch.randn(6, 6)
    ref = sum(s[i, i] - torch.logsumexp(s[i], 0) for i in range(6)) / 6 + math.log(6)
    assert torch.allclose(infonce(s), ref)
    off = [s[i, j].exp() for i in range(6) for j in range(6) if i != j]
    assert torch.allclose(nwj(s), s.diagonal().mean() - math.exp(-1) * sum(off) / 30)
    # InfoNCE is at most log B, reached by a critic that separates the pairs perfectly
    assert infonce(100 * torch.eye(6)).item() == pytest.approx(math.log(6), abs=1e-6)


def test_pk_design_map_is_idads_sigmoid():
    u = torch.linspace(-6, 6, 13)
    assert torch.allclose(
        Pharmacokinetic().time(to_design(Pharmacokinetic(), u)), 24 * torch.sigmoid(u), atol=1e-5
    )


def test_rollout_shapes_gradients_and_permutation_invariance():
    torch.manual_seed(0)
    sim = Pharmacokinetic()
    design_net, critic = build_design_net(NET, 1, 1), build_critic(NET, 1, 1, 3)
    theta = sim.sample_prior(8)
    u, eps, y = rollout(sim, design_net, theta, 5)
    assert u.shape == eps.shape == y.shape == (8, 5, 1)
    assert torch.allclose(u[:, 0, 0], torch.full((8,), 2.0))  # learned first design
    assert (eps.abs() < 1).all()
    scores = critic(theta, u, y)
    assert scores.shape == (8, 8)
    infonce(scores).backward()
    assert design_net.first_design.grad.abs() > 0  # through the simulator
    assert all(p.grad is not None for p in design_net.encoder.parameters())
    perm = torch.randperm(5)
    assert torch.allclose(critic(theta, u[:, perm], y[:, perm]), scores, atol=1e-4)
    # warm-up: random designs in (-r, r), no network needed
    u_r, _, _ = rollout(sim, None, theta, 5, random_range=5.0)
    assert (u_r.abs() <= 5).all() and u_r.std() > 1


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")))
def test_configs_validate(path):
    load_config(path, IDADEvalConfig if path.stem.endswith("eval") else IDADConfig)


@pytest.mark.parametrize("estimator", ["infonce", "nwj", "spce"])
def test_train_and_evaluate_end_to_end(tmp_path, estimator):
    cfg = yaml.safe_load((CONFIGS / "pk_infonce.yaml").read_text())
    cfg.update(
        NET,
        out=str(tmp_path / "m.pt"),
        log_csv=str(tmp_path / "log.csv"),
        eval_csv=str(tmp_path / "e.csv"),
        mi_estimator=estimator,
        spce_L=15 if estimator == "spce" else None,
        num_steps=40,
        batch=16,
        anneal_every=10,
        critic_warmup_frac=0.0 if estimator == "spce" else 0.25,
        eval_every=20,
        eval_batch=32,
        eval_L=50,
        ckpt_every=20,
        device="cpu",
    )
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    train_script.main(["--config", str(tmp_path / "c.yaml")])
    ck = torch.load(tmp_path / "m.pt")
    assert ck["step"] == 40 and ("critic" in ck) == (estimator != "spce")
    assert ck["eval"]["spce"] <= ck["eval"]["snmc"]
    assert len((tmp_path / "log.csv").read_text().splitlines()) == 41
    ev = {
        "ckpt": str(tmp_path / "m.pt"),
        "T": [3, 5],
        "n_rollout": 32,
        "L": 50,
        "seed": 1,
        "device": "cpu",
        "out_json": str(tmp_path / "ev.json"),
    }
    (tmp_path / "ev.yaml").write_text(yaml.safe_dump(ev))
    evaluate_script.main(["--config", str(tmp_path / "ev.yaml")])
    assert (tmp_path / "ev.json").exists()


@pytest.mark.parametrize("motion", ["free", "incremental"])
def test_atmospheric_source_trains_on_the_simulators_designs(tmp_path, motion):
    # no likelihood: the networks read the design rows (position, time), and the evaluation is the critic's bound
    cfg = yaml.safe_load((CONFIGS / f"atmos_{motion}_infonce.yaml").read_text())
    cfg.update(
        NET,
        T=8,
        out=str(tmp_path / "m.pt"),
        log_csv=None,
        eval_csv=str(tmp_path / "e.csv"),
        num_steps=20,
        batch=16,
        anneal_every=10,
        critic_warmup_frac=0.25,
        eval_every=10,
        eval_batch=32,
        ckpt_every=20,
        device="cpu",
    )
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    train_script.main(["--config", str(tmp_path / "c.yaml")])
    ck = torch.load(tmp_path / "m.pt")
    assert set(ck["eval"]) == {"critic_bound"} and math.isfinite(ck["eval"]["critic_bound"])
    sim = train_script.make_sim(ck["config"], torch.device("cpu"))
    design_net, critic = train_script.build(ck["config"], sim, torch.device("cpu"))
    design_net.load_state_dict(ck["design"])
    theta = sim.sample_prior(8)
    _, eps, y = rollout(sim, design_net, theta, 8, net_input="design")
    assert torch.allclose(eps[0, :, 2], torch.arange(1, 9) / 8)  # the time of each reading
    infonce(critic(theta, eps, y)).backward()
    assert design_net.first_design.grad[:2].abs().sum() > 0  # through the simulator
    assert all(p.grad is not None for p in design_net.encoder.parameters())
