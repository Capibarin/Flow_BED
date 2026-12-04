"""Policy-history continuation keeps the behavior policy and latent prior fixed."""

import hashlib
import runpy
from pathlib import Path

import pytest
import torch
import yaml

from flow_bed.models.pde_policy import PDEPolicy
from flow_bed.pipeline.builders import build_autoencoder, build_flow
from flow_bed.pipeline.pde_policy import initial_noise_reference, rollout_pde
from flow_bed.simulators import InversePDE

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "runs/scripts/pde/train_pde_posterior.py"


@pytest.fixture
def refresh_setup(tmp_path):
    torch.manual_seed(91)
    sim = InversePDE(mesh_resolution=4)
    cfg = {
        "simulator": "inverse_pde", "mesh": "structured", "mesh_resolution": 4,
        "theta_dim": int(sim.dim), "latent_dim": 4, "encoder": "deepsets",
        "autoencoder": {"hidden_dims": [8]}, "hidden_dims": [8],
        "guidance_hidden_dims": [16], "enc_hidden_dims": [8], "embed_dim": 8,
        "activation": "silu", "param": "h",
    }
    ae = build_autoencoder(cfg, sim)
    prior, guidance = build_flow(cfg, sim)
    flow = tmp_path / "flow.pt"
    torch.save(
        {"config": cfg, "autoencoder": ae.state_dict(), "prior": prior.state_dict(),
         "guidance": guidance.state_dict(), "epoch": 7}, flow,
    )
    policy = PDEPolicy(guidance.encoder, sim, [8])
    torch.nn.init.normal_(policy.net[-1].weight, std=0.1)
    policy_path = tmp_path / "policy.pt"
    torch.save(
        {"config": {"flow_ckpt": str(flow), "flow_sha256": hashlib.sha256(flow.read_bytes()).hexdigest(),
                    "policy_hidden_dims": [8], "activation": "silu"},
         "policy": policy.net.state_dict()}, policy_path,
    )
    settings = yaml.safe_load((ROOT / "runs/configs/pde/flow_policy_refresh.yaml").read_text())
    settings.update(
        init_flow=str(flow), policy_checkpoint=str(policy_path), device="cpu",
        out=str(tmp_path / "continued/flow.pt"), batch=4, epochs=1, steps_per_epoch=2,
        validation_cases=4, validation_bridges=1, validate_every=1,
    )
    return settings, runpy.run_path(str(SCRIPT))


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_mixed_histories_match_frozen_policy_and_causal_random_noise(refresh_setup, fraction):
    settings, script = refresh_setup
    _, sim, _, _, _, policy = script["load_models"](settings)
    seed, n = 52, 4
    torch.manual_seed(seed)
    theta, eps, y = script["sample_refresh_joint"](sim, policy, n, fraction, "cpu")
    torch.manual_seed(seed)
    expected_theta = sim.sample_prior(n)
    states = sim.solve(expected_theta)
    reference = initial_noise_reference(sim, expected_theta, states)
    noise = torch.randn(n, 57, 1)
    count = round(n * fraction)
    if count:
        rollout = rollout_pde(
            sim, policy.encoder, expected_theta[:count], policy, states=states[:count],
            noise_reference=reference[:count], noise=noise[:count],
        )
        torch.testing.assert_close(eps[:count], rollout.designs)
        torch.testing.assert_close(y[:count], rollout.observations)
    if count < n:
        random_designs = sim.trajectory_design(sim.sample_displacements(n - count))
        torch.testing.assert_close(eps[count:], random_designs)
    torch.testing.assert_close(theta, expected_theta)
    torch.testing.assert_close(
        y, sim.observe(theta, eps, states=states) + sim.noise_fraction * reference[:, None, None] * noise
    )


def test_refresh_updates_posterior_without_changing_policy_or_latent_representation(refresh_setup):
    settings, script = refresh_setup
    source, sim, ae, prior, guidance, policy = script["load_models"](settings)
    assert guidance.encoder is not policy.encoder
    assert all(not p.requires_grad for p in policy.parameters())
    assert all(not p.requires_grad for p in prior.parameters())
    assert all(not p.requires_grad for p in ae.parameters())
    assert all(p.requires_grad for p in guidance.encoder.parameters())
    history = torch.randn(2, policy.encoder.out_dim)
    positions = sim.initial_sensors.float()[None].expand(2, -1, -1)
    before = policy.design(history, positions, 1).detach().clone()
    # Mutating the posterior representation cannot change the behavior encoder.
    with torch.no_grad():
        next(guidance.encoder.parameters()).add_(1)
    torch.testing.assert_close(before, policy.design(history, positions, 1))
    for name, value in policy.encoder.state_dict().items():
        torch.testing.assert_close(value, source["guidance"]["encoder." + name])

    originals = {Path(settings[key]): Path(settings[key]).read_bytes() for key in ("init_flow", "policy_checkpoint")}
    config = Path(settings["out"]).parent.parent / "refresh.yaml"
    config.write_text(yaml.safe_dump(settings))
    script["main"](["--config", str(config)])
    saved = torch.load(settings["out"], map_location="cpu", weights_only=False)
    assert saved["step"] == 2 and saved["epoch"] == 1
    assert saved["total_guidance_epochs"] == 8
    assert saved["optimizer"]["state"]
    assert saved["config"]["noise_reference"] == "initial_sensor_trajectory"
    for key in ("prior", "autoencoder"):
        for name, value in source[key].items():
            torch.testing.assert_close(saved[key][name], value, rtol=0, atol=0)
    assert any(not torch.equal(value, saved["guidance"][name]) for name, value in source["guidance"].items())
    assert all(value.isfinite().all() for value in saved["guidance"].values())
    assert Path(settings["out"]).with_name("flow_best.pt").exists()
    for path, contents in originals.items():
        assert path.read_bytes() == contents
