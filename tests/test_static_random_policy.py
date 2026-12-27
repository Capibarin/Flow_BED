"""Non-adaptive (StaticPolicy) and random (RandomPolicy) policies, and the static joint training."""

from __future__ import annotations

import math
import runpy
from pathlib import Path

import pytest
import torch
import yaml

from flow_bed.models.policy import RandomPolicy, StaticPolicy
from flow_bed.pipeline.builders import build_sim
from flow_bed.pipeline.policy_loss import rollout

ROOT = Path(__file__).resolve().parents[1]


def atmos(motion: str):
    sim = build_sim({"simulator": "atmospheric_source", "motion": motion})
    sim.prepare(torch.device("cpu"))
    return sim


@pytest.mark.parametrize("motion", ["incremental", "free"])
def test_random_policy_matches_the_simulators_random_designs(motion):
    sim = atmos(motion)
    torch.manual_seed(0)
    theta = sim.sample_prior(20000)
    with torch.no_grad():
        _, eps, _ = rollout(RandomPolicy(sim), RandomPolicy(sim).encoder, sim, theta, 8, return_data=True)
    ref = sim.sample_design(20000, 8)
    assert torch.allclose(eps[..., 2], ref[..., 2])  # times k / K
    if motion == "incremental":
        start = sim.start.expand(20000, 1, 2)
        steps = torch.diff(torch.cat([start, eps[..., :2]], 1), dim=1).norm(dim=-1)
        ref_steps = torch.diff(torch.cat([start, ref[..., :2]], 1), dim=1).norm(dim=-1)
        assert steps.max() <= sim.max_step + 1e-6
        assert abs(steps.mean() - ref_steps.mean()) < 2e-3  # uniform in the disc: 2/3 max_step
    else:
        pos = eps[..., :2]
        assert (pos - sim.center).abs().max() <= sim.half_width + 1e-6
        assert abs(pos.mean() - sim.center) < 0.01 and abs(pos.std() - sim.half_width / math.sqrt(3)) < 0.01


def test_static_policy_is_the_same_for_every_rollout():
    sim = atmos("incremental")
    torch.manual_seed(0)
    policy = StaticPolicy(0.1 * torch.randn(8, sim.eps_dim))
    with torch.no_grad():
        _, eps, _ = rollout(policy, policy.encoder, sim, sim.sample_prior(32), 8, return_data=True)
    assert torch.allclose(eps, eps[:1].expand_as(eps))
    first = sim.order_design(policy.designs[:1, None].detach(), None)[0, 0]
    assert torch.allclose(eps[0, 0], first)


def test_static_joint_training_and_finetuned_evaluation(tmp_path):
    """train_policy_joint.py with policy_type static moves the designs and saves them; eval_policy_finetuned.py
    scores the static policy and the random one."""
    flow = yaml.safe_load((ROOT / "runs/configs/atmos/flow_attn_incremental.yaml").read_text())
    flow.update(
        out=str(tmp_path / "flow.pt"), prior_epochs=1, epochs=1, steps_per_epoch=2, batch=8, hidden_dims=[8],
        guidance_hidden_dims=[8], enc_hidden_dims=[8], embed_dim=8, attn_layers=1, attn_heads=2, attn_ff_dim=8,
        normalization_samples=16, ckpt_every=None, save_epochs=None, device="cpu", sim_device="cpu",
    )
    (tmp_path / "flow.yaml").write_text(yaml.safe_dump(flow))
    runpy.run_path(str(ROOT / "runs/scripts/training/train_flow.py"))["main"](["--config", str(tmp_path / "flow.yaml")])

    cfg = yaml.safe_load((ROOT / "runs/configs/atmos/policy_static_incremental.yaml").read_text())
    cfg.update(
        flow_ckpt=str(tmp_path / "flow.pt"), out=str(tmp_path / "static"), log_csv=None, eval_csv=None, n_tau=2,
        epochs=2, steps_per_epoch=3, batch=8, ckpt_every=1, eval_every=1, eval_batch=16, eval_n_tau=2, device="cpu",
    )
    (tmp_path / "static.yaml").write_text(yaml.safe_dump(cfg))
    runpy.run_path(str(ROOT / "runs/scripts/training/train_policy_joint.py"))["main"](
        ["--config", str(tmp_path / "static.yaml")]
    )
    ck = torch.load(tmp_path / "static_policy.pt")
    assert ck["config"]["policy_type"] == "static" and ck["designs"].shape == (8, 3) and ck["epoch"] == 2
    torch.manual_seed(cfg["seed"])
    assert not torch.allclose(ck["designs"], cfg["static_init_std"] * torch.randn(8, 3))  # trained

    # JADAI-style joint training: the unweighted loss summed over every prefix
    cfg.update(out=str(tmp_path / "jadai"), no_weighting=True, policy_term="sum_fixed", eval_every=None)
    (tmp_path / "jadai.yaml").write_text(yaml.safe_dump(cfg))
    runpy.run_path(str(ROOT / "runs/scripts/training/train_policy_joint.py"))["main"](
        ["--config", str(tmp_path / "jadai.yaml")]
    )
    jk = torch.load(tmp_path / "jadai_policy.pt")
    assert jk["config"]["joint"]["policy_term"] == "sum_fixed" and torch.isfinite(jk["designs"]).all()

    ev = yaml.safe_load((ROOT / "runs/configs/pk/eval_policy_finetuned.yaml").read_text())
    ev.update(
        policies=[str(tmp_path / "static_policy.pt"), "random"], init_flow=str(tmp_path / "flow.pt"), Q=8,
        finetune_steps=2, batch=8, log_every=1, eval_every=None, eval_metrics=["j_bound"], eval_batch=16,
        eval_repeats=2, eval_n_tau=2, eval_spce_L=None, out_dir=str(tmp_path / "eval"), save_flows=False,
        device="cpu",
    )
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(ev))
    runpy.run_path(str(ROOT / "runs/scripts/evaluation/eval_policy_finetuned.py"))["main"](
        ["--config", str(tmp_path / "eval.yaml")]
    )
    res = (tmp_path / "eval" / "results.json").read_text()
    assert "0_static_policy" in res and "1_random" in res
