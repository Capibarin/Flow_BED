"""Flow-stage study: train_flow's save_epochs and policies whose designs do not depend on the flow."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
import torch
import yaml

from flow_bed.config import ConfigError
from flow_bed.models import LikelihoodGuidanceModel, PriorFlowModel
from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.models.policy import Policy
from flow_bed.pipeline.policy_loss import rollout
from flow_bed.simulators import Pharmacokinetic

ROOT = Path(__file__).resolve().parents[1]


def flow_main():
    return runpy.run_path(str(ROOT / "runs/scripts/training/train_flow.py"))["main"]


def tiny_pk_config(tmp_path: Path, **changes) -> Path:
    cfg = yaml.safe_load((ROOT / "runs/configs/pk/flow_q5.yaml").read_text())
    cfg.update(
        out=str(tmp_path / "flow.pt"), prior_epochs=1, epochs=3, steps_per_epoch=2, batch=8, hidden_dims=[8],
        guidance_hidden_dims=[8], enc_hidden_dims=[8], embed_dim=8, attn_layers=1, attn_heads=2, attn_ff_dim=8,
        normalization_samples=16, ckpt_every=None, device="cpu", sim_device="cpu", **changes,
    )
    path = tmp_path / "flow.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_save_epochs_keeps_a_copy_at_each_listed_epoch(tmp_path):
    flow_main()(["--config", str(tiny_pk_config(tmp_path, save_epochs=[1, 3]))])
    assert sorted(p.name for p in tmp_path.glob("flow_ep*.pt")) == ["flow_ep0001.pt", "flow_ep0003.pt"]
    first, last = (torch.load(tmp_path / f"flow_ep000{e}.pt") for e in (1, 3))
    assert (first["epoch"], last["epoch"]) == (1, 3)
    assert all(torch.equal(first["prior"][k], last["prior"][k]) for k in first["prior"])  # one prior for all stages
    final = torch.load(tmp_path / "flow.pt")
    assert all(torch.equal(final["guidance"][k], last["guidance"][k]) for k in final["guidance"])


@pytest.mark.parametrize("epochs", [[0, 2], [2, 2], [4]])
def test_save_epochs_must_be_distinct_training_epochs(tmp_path, epochs):
    with pytest.raises(ConfigError, match="save_epochs"):
        flow_main()(["--config", str(tiny_pk_config(tmp_path, save_epochs=epochs))])


def test_a_policy_with_its_own_encoder_gives_the_same_designs_for_any_flow():
    sim = Pharmacokinetic()
    torch.manual_seed(0)
    policy = Policy(HistoryEncoder(sim.y_dim, sim.eps_dim, [8], embed_dim=4), sim.eps_dim, [8], design_bound=1.0,
                    bound_type="coord")
    designs = []
    for seed in (1, 2):  # two different flows (encoders)
        torch.manual_seed(seed)
        prior = PriorFlowModel(sim.dim, hidden_dims=[8])
        guidance = LikelihoodGuidanceModel(prior, HistoryEncoder(sim.y_dim, sim.eps_dim, [8], embed_dim=4), [8])
        torch.manual_seed(3)
        theta = sim.sample_prior(16)
        with torch.no_grad():
            history, eps, y = rollout(policy, guidance.encoder, sim, theta, 5, return_data=True)
        designs.append((eps, y, history))
    assert torch.equal(designs[0][0], designs[1][0]) and torch.equal(designs[0][1], designs[1][1])
    assert not torch.equal(designs[0][2], designs[1][2])  # only the flow's summary of the history differs
