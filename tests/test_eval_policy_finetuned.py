"""eval_policy_finetuned.py: fixed policies scored by a posterior fine-tuned on their rollouts."""

from __future__ import annotations

import json
import math
import runpy
from pathlib import Path

import pytest
import torch
import yaml

from flow_bed.config import ConfigError
from flow_bed.models.flow_matching import MLP
from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.pipeline.builders import build_encoder
from flow_bed.simulators import Pharmacokinetic

ROOT = Path(__file__).resolve().parents[1]


def script(name: str):
    return runpy.run_path(str(ROOT / name))["main"]


def write_yaml(path: Path, cfg: dict) -> Path:
    path.write_text(yaml.safe_dump(cfg))
    return path


def tiny_flow(tmp_path: Path) -> Path:
    cfg = yaml.safe_load((ROOT / "runs/configs/pk/flow_q5.yaml").read_text())
    cfg.update(
        out=str(tmp_path / "flow.pt"), prior_epochs=1, epochs=1, steps_per_epoch=2, batch=8, hidden_dims=[8],
        guidance_hidden_dims=[8], enc_hidden_dims=[8], embed_dim=8, attn_layers=1, attn_heads=2, attn_ff_dim=8,
        normalization_samples=16, ckpt_every=None, save_epochs=None, device="cpu", sim_device="cpu",
    )
    path = write_yaml(tmp_path / "flow.yaml", cfg)
    script("runs/scripts/training/train_flow.py")(["--config", str(path)])
    return path


def policy_checkpoints(tmp_path: Path, flow: Path) -> list[Path]:
    """A policy on its flow's encoder and one with its own encoder (as train_policy.py saves them)."""
    torch.manual_seed(0)
    base = {"simulator": "pharmacokinetic", "policy_hidden_dims": [8], "activation": "silu", "design_bound": 1.0,
            "bound_type": "coord", "Q": 5, "flow_ckpt": str(flow)}
    flow_encoder = build_encoder(torch.load(flow, weights_only=False)["config"], Pharmacokinetic())
    shared = tmp_path / "policy_shared.pt"
    torch.save({"config": base, "policy": MLP(flow_encoder.out_dim, [8], 1, "silu").state_dict()}, shared)
    own = tmp_path / "policy_own.pt"
    enc_cfg = {"encoder": "deepsets", "enc_hidden_dims": [8], "embed_dim": 4, "activation": "silu"}
    encoder = HistoryEncoder(1, 1, [8], embed_dim=4)
    torch.save({"config": {**base, "policy_encoder": enc_cfg}, "policy": MLP(encoder.out_dim, [8], 1, "silu")
                .state_dict(), "encoder": encoder.state_dict()}, own)
    return [shared, own]


def eval_config(tmp_path: Path, policies: list[Path], **changes) -> Path:
    cfg = yaml.safe_load((ROOT / "runs/configs/pk/eval_policy_finetuned.yaml").read_text())
    cfg.update(
        policies=[str(p) for p in policies], init_flow=str(tmp_path / "flow.pt"), pretrain_steps=2, finetune_steps=4,
        random_fraction=0.25, batch=8, log_every=2, eval_every=2, eval_metrics=["j_bound", "spce"], eval_batch=16,
        eval_repeats=2, eval_n_tau=2, eval_spce_L=4, out_dir=str(tmp_path / "out"), save_flows=True, device="cpu",
    )
    cfg.update(changes)
    return write_yaml(tmp_path / "eval.yaml", cfg)


def test_fine_tunes_a_copy_per_policy_and_reports_the_j_bound(tmp_path):
    flow = tmp_path / "flow.pt"
    tiny_flow(tmp_path)
    policies = policy_checkpoints(tmp_path, flow)
    script("runs/scripts/evaluation/eval_policy_finetuned.py")(["--config", str(eval_config(tmp_path, policies))])
    out = tmp_path / "out"
    results = json.loads((out / "results.json").read_text())["results"]
    assert list(results) == ["0_policy_shared", "1_policy_own"]
    for res in results.values():
        assert set(res["metrics"]) == {"j_bound", "spce"}
        assert all(math.isfinite(v) for m in res["metrics"].values() for v in m.values())
    rows = (out / "eval.csv").read_text().splitlines()
    assert {r.split(",")[1] for r in rows[1:]} == {"start", "final", "train"}
    original = torch.load(flow, weights_only=False)["guidance"]
    pretrained = torch.load(out / "flow_pretrained.pt", weights_only=False)["guidance"]
    tuned = [torch.load(out / f"flow_{n}.pt", weights_only=False)["guidance"] for n in results]
    key = "encoder.phi.0.weight" if "encoder.phi.0.weight" in original else next(iter(original))
    assert not torch.equal(original[key], pretrained[key])  # step 1 trained the shared posterior
    assert not torch.equal(tuned[0][key], tuned[1][key])  # each policy has its own fine-tuned copy


def test_new_flow_from_a_flow_config(tmp_path):
    flow_yaml = tiny_flow(tmp_path)
    policies = policy_checkpoints(tmp_path, tmp_path / "flow.pt")[1:]  # own encoder
    cfg = eval_config(tmp_path, policies, init_flow=None, flow_config=str(flow_yaml), prior_steps=2,
                      eval_metrics=["j_bound"], eval_spce_L=None, eval_every=None, save_flows=False)
    script("runs/scripts/evaluation/eval_policy_finetuned.py")(["--config", str(cfg)])
    assert "j_bound" in json.loads((tmp_path / "out/results.json").read_text())["results"]["0_policy_own"]["metrics"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"flow_config": "x.yaml"}, "exactly one"),
        ({"eval_metrics": ["spce"]}, "j_bound"),
        ({"eval_spce_L": None}, "eval_spce_L"),
        ({"eval_every": 3}, "multiple of log_every"),
    ],
)
def test_invalid_settings(tmp_path, changes, message):
    cfg = eval_config(tmp_path, [tmp_path / "p.pt"], **changes)
    with pytest.raises(ConfigError, match=message):
        script("runs/scripts/evaluation/eval_policy_finetuned.py")(["--config", str(cfg)])


def test_rlscee_policy_runs_as_in_its_own_script(tmp_path):
    """An RL-sCEE checkpoint is accepted, and flow_bed's rollout of it gives the designs and outcomes of
    baselines/rlboed/train_scee.py (deterministic policy, same random stream)."""
    from baselines.rlboed import train_scee
    from flow_bed.pipeline.builders import build_sim
    from flow_bed.pipeline.policy_loss import rollout

    cfg = yaml.safe_load((ROOT / "baselines/rlboed/configs/atmos_incremental_scee.yaml").read_text())
    cfg.update(encoder_sizes=[8], encoding_dim=8, emitter_sizes=[8], attn_heads=2, flow_layers=2, flow_hidden=[8])
    flow_cfg = {"simulator": cfg["simulator"], **cfg["sim_settings"]}
    sim = build_sim(flow_cfg)
    sim.prepare(torch.device("cpu"))
    torch.manual_seed(0)
    net, qf, posterior = train_scee.build(cfg, sim, torch.device("cpu"))
    torch.save({"config": cfg, "policy": net.state_dict(), "qf": qf.state_dict(),
                "posterior": posterior.state_dict()}, tmp_path / "scee.pt")
    fixed_policy = runpy.run_path(str(ROOT / "runs/scripts/evaluation/eval_policy_finetuned.py"))["fixed_policy"]
    policy, pcfg = fixed_policy(tmp_path / "scee.pt", flow_cfg, sim, torch.device("cpu"), cfg["T"])
    assert pcfg["Q"] == cfg["T"]
    theta = sim.sample_prior(16)
    torch.manual_seed(1)
    hist = train_scee.rollout(cfg, sim, net, theta, cfg["T"], deterministic=True)
    torch.manual_seed(1)
    with torch.no_grad():
        _, eps, y = rollout(policy, policy.encoder, sim, theta, cfg["T"], return_data=True)
    assert torch.allclose(torch.cat([eps, y], -1), hist, atol=1e-6)
    with pytest.raises(ConfigError, match="not Q"):
        fixed_policy(tmp_path / "scee.pt", flow_cfg, sim, torch.device("cpu"), cfg["T"] - 1)


def test_idad_policy_runs_as_in_its_own_script(tmp_path):
    """An iDAD checkpoint (net_input: design) is accepted, and flow_bed's rollout of it gives the designs and
    outcomes of baselines/idad/rollout.py (same random stream)."""
    from baselines.idad import train as idad_train
    from baselines.idad.rollout import rollout as idad_rollout
    from flow_bed.pipeline.builders import build_sim
    from flow_bed.pipeline.policy_loss import rollout

    cfg = yaml.safe_load((ROOT / "baselines/idad/configs/atmos_incremental_infonce.yaml").read_text())
    cfg.update(hidden_dim=8, encoding_dim=8, attn_layers=1, attn_heads=2)
    flow_cfg = {"simulator": cfg["simulator"], **cfg["sim_settings"]}
    sim = build_sim(flow_cfg)
    sim.prepare(torch.device("cpu"))
    torch.manual_seed(0)
    net, critic = idad_train.build(cfg, sim, torch.device("cpu"))
    torch.save({"config": cfg, "design": net.state_dict(), "critic": critic.state_dict()}, tmp_path / "idad.pt")
    fixed_policy = runpy.run_path(str(ROOT / "runs/scripts/evaluation/eval_policy_finetuned.py"))["fixed_policy"]
    policy, pcfg = fixed_policy(tmp_path / "idad.pt", flow_cfg, sim, torch.device("cpu"), cfg["T"])
    assert pcfg["Q"] == cfg["T"]
    theta = sim.sample_prior(16)
    torch.manual_seed(1)
    with torch.no_grad():
        _, eps_ref, y_ref = idad_rollout(sim, net, theta, cfg["T"], net_input="design")
    torch.manual_seed(1)
    with torch.no_grad():
        _, eps, y = rollout(policy, policy.encoder, sim, theta, cfg["T"], return_data=True)
    assert torch.allclose(eps, eps_ref, atol=1e-6) and torch.allclose(y, y_ref, atol=1e-6)
    cfg["net_input"] = "u"
    torch.save({"config": cfg, "design": net.state_dict(), "critic": critic.state_dict()}, tmp_path / "idad_u.pt")
    with pytest.raises(ConfigError, match="net_input"):
        fixed_policy(tmp_path / "idad_u.pt", flow_cfg, sim, torch.device("cpu"), cfg["T"])
