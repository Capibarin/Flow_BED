"""PDE posterior-flow batches, checkpoint compatibility, and training integration."""

import math
import runpy
from pathlib import Path

import pytest
import torch
import yaml

from flow_bed.models import PosteriorSampler
from flow_bed.pipeline.builders import (
    build_flow,
    build_posterior_sampler,
    build_sim,
    validate_prior_config,
)
from flow_bed.pipeline.training import estimate_y_normalization, sample_training_joint
from flow_bed.simulators import InversePDE
from flow_bed.simulators.location_finding import LocationFinding

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sim():
    return build_sim({"simulator": "inverse_pde", "mesh": "structured", "mesh_resolution": 4})


@pytest.fixture(scope="module")
def flow_main():
    return runpy.run_path(str(ROOT / "runs/scripts/training/train_flow.py"))["main"]


@pytest.fixture
def config(tmp_path):
    cfg = yaml.safe_load((ROOT / "runs/configs/pde/flow_attn.yaml").read_text())
    cfg.update(
        mesh="structured",
        mesh_resolution=4,
        solver_backend="sparse",
        sim_device="cpu",
        latent_dim=None,
        prior_epochs=1,
        epochs=1,
        steps_per_epoch=2,
        batch=2,
        normalization_samples=5,
        hidden_dims=[8],
        guidance_hidden_dims=[16],
        enc_hidden_dims=[8],
        embed_dim=8,
        attn_layers=1,
        attn_heads=2,
        attn_ff_dim=16,
        q_min=6,
        ckpt_every=1,
        device="cpu",
    )
    path = tmp_path / "flow.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def run_flow(flow_main, config, **changes):
    """Run train_flow.py on ``config`` with some keys changed (written to a new YAML file)."""
    settings = yaml.safe_load(Path(config).read_text())
    settings.update({key: str(value) if isinstance(value, Path) else value for key, value in changes.items()})
    path = Path(config).with_name(f"run_{Path(changes.get('out', 'config')).stem}.yaml")
    path.write_text(yaml.safe_dump(settings))
    flow_main(["--config", str(path)])


def test_simulator_selection_keeps_legacy_location_finding(sim):
    assert isinstance(build_sim({}), LocationFinding)
    assert isinstance(sim, InversePDE)
    assert sim.dim == 54 and sim.eps_dim == 3 and sim.y_dim == 1
    with pytest.raises(ValueError, match="simulator"):
        build_sim({"simulator": "misspelled"})


def test_pde_history_prefix_preserves_full_trajectory_noise(sim):
    torch.manual_seed(7)
    theta, eps, y = sample_training_joint(sim, 2, 57)
    torch.manual_seed(7)
    short_theta, short_eps, short_y = sample_training_joint(sim, 2, 6)
    assert torch.equal(short_theta, theta)
    assert torch.equal(short_eps, eps[:, :6])
    assert torch.equal(short_y, y[:, :6])
    assert eps.shape == (2, 57, 3) and y.shape == (2, 57, 1)
    assert torch.allclose(eps[0, :, 2].double(), sim.observation_times.repeat_interleave(3))
    assert not y.requires_grad


def test_observation_normalization_uses_bounded_batches():
    class Samples:
        def __init__(self):
            self.count = 0
            self.requests = []

        def sample_joint(self, n, n_obs, device):
            self.requests.append(n)
            theta = torch.arange(self.count, self.count + n, device=device).float()[:, None]
            self.count += n
            eps = torch.zeros(n, n_obs, 1, device=device)
            return theta, eps, theta[:, None] + torch.arange(n_obs, device=device)[None, :, None]

    samples = Samples()
    mean, std = estimate_y_normalization(samples, 5, 2, 3)
    expected = torch.arange(5, dtype=torch.float64)[:, None] + torch.arange(3)[None]
    assert samples.requests == [2, 2, 1]
    assert mean == pytest.approx(expected.mean().item())
    assert std == pytest.approx(expected.std().item())


@pytest.mark.parametrize(
    "changed",
    [
        {"simulator": "location_finding"},
        {"theta_dim": 4},
    ],
)
def test_frozen_prior_rejects_different_simulator_or_dimension(changed):
    cfg = {"simulator": "inverse_pde", "theta_dim": 54}
    with pytest.raises(ValueError, match="prior checkpoint"):
        validate_prior_config(cfg, {**cfg, **changed})


def test_frozen_pde_prior_can_be_reused_for_other_transport_settings():
    cfg = {"simulator": "inverse_pde", "mesh": "paper", "theta_dim": 7863}
    validate_prior_config(cfg, {**cfg, "diffusivity": 0.002, "noise_fraction": 0.02})


def test_pde_flow_trains_saves_reloads_and_samples(flow_main, config, tmp_path):
    checkpoint = tmp_path / "flow.pt"
    run_flow(flow_main, config, out=checkpoint)
    saved = torch.load(checkpoint, map_location="cpu")
    cfg = saved["config"]
    assert cfg["simulator"] == "inverse_pde" and cfg["theta_dim"] == 54
    assert cfg["Q"] == 57 and cfg["sim_device"] == "cpu"
    assert math.isfinite(cfg["y_loc"]) and cfg["y_scale"] > 0
    sim = build_sim(cfg)
    prior, guidance = build_flow(cfg, sim)
    prior.load_state_dict(saved["prior"])
    guidance.load_state_dict(saved["guidance"])
    assert guidance.encoder.y_loc == cfg["y_loc"]
    assert all(not p.requires_grad for p in prior.parameters())
    assert all(torch.isfinite(value).all() for value in saved["guidance"].values())
    _, eps, y = sample_training_joint(sim, 1, 6)
    with torch.no_grad():
        history = guidance.encoder(y, eps)
        samples = PosteriorSampler(prior, guidance, solver="rk4", n_steps=2).sample(2, history)
    assert samples.shape == (1, 2, sim.dim) and torch.isfinite(samples).all()


def test_pde_prior_only_then_frozen_prior_training(flow_main, config, tmp_path):
    prior_path, posterior_path = tmp_path / "prior.pt", tmp_path / "posterior.pt"
    run_flow(flow_main, config, prior_only=True, out=prior_path)
    prior_checkpoint = torch.load(prior_path, map_location="cpu")
    assert "guidance" not in prior_checkpoint and "y_loc" not in prior_checkpoint["config"]
    run_flow(flow_main, config, init_prior=prior_path, out=posterior_path)
    posterior_checkpoint = torch.load(posterior_path, map_location="cpu")
    for key, value in prior_checkpoint["prior"].items():
        assert torch.equal(value, posterior_checkpoint["prior"][key])


def test_restart_preserves_flow_weights_and_observation_normalization(flow_main, config, tmp_path, monkeypatch):
    original, restarted = tmp_path / "original.pt", tmp_path / "restarted.pt"
    run_flow(flow_main, config, out=original)
    previous = torch.load(original, map_location="cpu")
    settings = yaml.safe_load(config.read_text())
    settings.update(init_flow=str(original), batch=4)
    config.write_text(yaml.safe_dump(settings))
    stages = []
    monkeypatch.setitem(flow_main.__globals__, "train", lambda name, *args: stages.append(name))
    run_flow(flow_main, config, out=restarted)
    current = torch.load(restarted, map_location="cpu")
    assert stages == ["guidance"]
    for key, value in previous["guidance"].items():
        assert torch.equal(value, current["guidance"][key])
    assert current["config"]["batch"] == 4
    assert current["config"]["y_loc"] == previous["config"]["y_loc"]
    assert current["config"]["y_scale"] == previous["config"]["y_scale"]


def test_original_location_finding_training_still_runs(flow_main, tmp_path):
    output = tmp_path / "lf.pt"
    config = tmp_path / "lf.yaml"
    config.write_text((ROOT / "runs/configs/lf/flow_attn.yaml").read_text())
    run_flow(
        flow_main, config, out=output, epochs=1, prior_epochs=None, steps_per_epoch=2, batch=2,
        hidden_dims=[8], guidance_hidden_dims=None, encoder="deepsets", enc_hidden_dims=[8], embed_dim=8,
        Q=2, q_min=1, ckpt_every=None, device="cpu", sim_device="cpu",
    )
    saved = torch.load(output, map_location="cpu")
    assert saved["config"]["simulator"] == "location_finding"
    assert saved["config"]["theta_dim"] == 4
    assert "guidance" in saved


def test_latent_flow_trains_reloads_decodes_and_reuses_representation(flow_main, config, tmp_path):
    settings = yaml.safe_load(config.read_text())
    settings.update(
        latent_dim=4, solver_backend="dense", operator_cache=str(tmp_path / "operators"),
        autoencoder={"hidden_dims": [16, 8], "epochs": 1, "steps_per_epoch": 2,
                     "validation_samples": 4, "normalization_samples": 8},
    )
    config.write_text(yaml.safe_dump(settings))
    output = tmp_path / "latent.pt"
    run_flow(flow_main, config, out=output)
    saved = torch.load(output, map_location="cpu")
    assert saved["config"]["theta_dim"] == 54 and saved["config"]["flow_dim"] == 4
    assert "autoencoder" in saved and saved["autoencoder"]["latent_scale"].min() > 0
    sim = build_sim(saved["config"])
    prior, _ = build_flow(saved["config"], sim)
    assert prior.dim == 4
    sampler = build_posterior_sampler(saved, sim, solver="rk4", n_steps=2)
    _, eps, y = sample_training_joint(sim, 2, 6)
    with torch.no_grad():
        history = sampler.latent_sampler.vf.guidance.encoder(y, eps)
        fields = sampler.sample(3, history)
        latent, logq = sampler.sample_latent(3, history, return_log_prob=True)
    assert fields.shape == (2, 3, 54) and fields.isfinite().all()
    assert latent.shape == (2, 3, 4) and logq.shape == (2, 3) and logq.isfinite().all()
    # Loading a frozen latent prior must restore the identical encoder and normalization.
    reused = tmp_path / "reused.pt"
    run_flow(flow_main, config, init_prior=output.with_suffix(".prior.pt"), out=reused)
    reused = torch.load(reused, map_location="cpu")
    for name, value in saved["autoencoder"].items():
        assert torch.equal(value, reused["autoencoder"][name])


def test_autoencoder_standardization_preserves_decoding_and_consistent_mass_loss(sim):
    from flow_bed.models import FieldAutoencoder
    from flow_bed.pipeline.latent import field_mse, mass_tensor

    encoder = FieldAutoencoder(sim.dim, 4, [16, 8])
    fields = sim.sample_prior(5)
    before = encoder(fields)
    with torch.no_grad():
        raw = encoder.encoder(fields - encoder.field_mean)
        encoder.latent_loc.copy_(raw.mean(0))
        encoder.latent_scale.copy_(raw.std(0).clamp_min(1e-4))
    torch.testing.assert_close(encoder(fields), before)
    latent = encoder.encode(fields)
    torch.testing.assert_close(latent.mean(0), torch.zeros(4), atol=2e-5, rtol=0)
    torch.testing.assert_close(latent.std(0), torch.ones(4), atol=2e-5, rtol=0)
    error = encoder(fields) - fields
    mass = mass_tensor(sim, "cpu")
    expected = torch.einsum("bi,ij,bj->b", error, mass.to_dense(), error).mean() / mass.values().sum()
    torch.testing.assert_close(field_mse(error, mass), expected)
