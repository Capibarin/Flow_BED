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
