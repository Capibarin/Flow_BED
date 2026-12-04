"""Safety, causality, mixed policy gradients, and policy checkpoint training."""

import runpy
from pathlib import Path

import pytest
import torch
import yaml

from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.models.pde_policy import PDEPolicy
from flow_bed.pipeline.builders import build_autoencoder, build_flow
from flow_bed.pipeline.pde_policy import divergence_loss, initial_noise_reference, rollout_pde
from flow_bed.simulators import InversePDE

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sim():
    return InversePDE(mesh_resolution=4)


@pytest.fixture
def math_attention():
    fast = torch.backends.mha.get_fastpath_enabled()
    flash = torch.backends.cuda.flash_sdp_enabled()
    efficient = torch.backends.cuda.mem_efficient_sdp_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    yield
    torch.backends.mha.set_fastpath_enabled(fast)
    torch.backends.cuda.enable_flash_sdp(flash)
    torch.backends.cuda.enable_mem_efficient_sdp(efficient)


def test_cached_states_preserve_readings_and_field_design_gradients(sim):
    theta = (3 + 0.1 * torch.randn(2, sim.dim, dtype=torch.float64)).requires_grad_()
    eps = torch.tensor(
        [[[0.13, 0.52, 0.73], [0.91, 0.39, 1.37]]] * 2, dtype=torch.float64, requires_grad=True
    )
    states = sim.solve(theta)
    expected = sim.observe(theta, eps)
    actual = sim.observe(theta, eps, states=states)
    torch.testing.assert_close(actual, expected)
    grad = torch.autograd.grad(actual.sum(), (theta, eps), retain_graph=True)
    ref = torch.autograd.grad(expected.sum(), (theta, eps))
    for a, b in zip(grad, ref):
        torch.testing.assert_close(a, b)


def test_stage_histories_match_full_observations_and_are_causal(sim):
    torch.manual_seed(7)
    theta = sim.sample_prior(3)
    states = sim.solve(theta)
    encoder = HistoryEncoder(1, 3, [8], 8).eval()
    reference = initial_noise_reference(sim, theta, states)
    noise = torch.randn(3, 57, 1)
    actions = sim.sample_displacements(3)
    rollout = rollout_pde(
        sim, encoder, theta, actions=actions, states=states, noise_reference=reference, noise=noise
    )
    eps = sim.trajectory_design(actions)
    expected = sim.observe(theta, eps, states=states) + 0.01 * reference[:, None, None] * noise
    torch.testing.assert_close(rollout.designs, eps)
    torch.testing.assert_close(rollout.observations, expected)
    for history, count in zip(rollout.histories, (6, 12, 18, 57)):
        torch.testing.assert_close(history, encoder(expected[:, :count], eps[:, :count]))
    changed = actions.clone()
    changed[:, 3] = -changed[:, 3]
    later = rollout_pde(
        sim, encoder, theta, actions=changed, states=states, noise_reference=reference, noise=noise
    )
    torch.testing.assert_close(later.observations[:, :18], rollout.observations[:, :18])
    assert not torch.equal(later.designs[:, 18:], rollout.designs[:, 18:])


def test_policy_respects_bounds_and_uses_only_previous_observations(sim):
    torch.manual_seed(92)
    theta = sim.sample_prior(3)
    encoder = HistoryEncoder(1, 3, [16], 8).eval()
    policy = PDEPolicy(encoder, sim, [16, 16])
    torch.nn.init.normal_(policy.net[-1].weight, std=0.2)
    states = sim.solve(theta)
    noise = torch.zeros(3, 57, 1)
    a = rollout_pde(sim, encoder, theta, policy, states=states, noise=noise)
    changed = noise.clone()
    changed[:, 6:12] += 100
    b = rollout_pde(sim, encoder, theta, policy, states=states, noise=changed)
    # Stage 2's action precedes readings 6:12; only stage 3 can react to their noise.
    torch.testing.assert_close(a.actions[:, :2], b.actions[:, :2])
    assert not torch.allclose(a.actions[:, 2], b.actions[:, 2], rtol=1e-5, atol=1e-8)
    for rollout in (a, b):
        assert (rollout.actions.abs() <= sim.displacement_bounds.float()).all()
        torch.testing.assert_close(rollout.positions, sim.sensor_positions(rollout.actions))
    h = encoder.pool(torch.zeros(128, 0, encoder.embed_dim))
    positions = sim.initial_sensors.float()[None].expand(128, -1, -1)
    exploratory = policy.design(h, positions, 0, noise_std=10.0)
    assert (exploratory.abs() <= sim.displacement_bounds.float()).all()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_terminal_divergence_updates_only_policy_with_mixed_gradients(sim, math_attention, device):
    torch.manual_seed(3)
    cfg = {
        "latent_dim": 4,
        "encoder": "attention",
        "hidden_dims": [8],
        "guidance_hidden_dims": [16],
        "enc_hidden_dims": [8],
        "embed_dim": 8,
        "attn_layers": 1,
        "attn_heads": 2,
        "attn_ff_dim": 16,
        "param": "h",
    }
    ae = build_autoencoder(cfg, sim).to(device).eval().requires_grad_(False)
    _, guidance = build_flow(cfg, sim)
    guidance.to(device).eval().requires_grad_(False)
    policy = PDEPolicy(guidance.encoder, sim, [16, 16]).to(device)
    theta = sim.sample_prior(2, device)
    with torch.no_grad():
        z, states = ae.encode(theta), sim.solve(theta)
    rollout = rollout_pde(sim, guidance.encoder, theta, policy, states=states)
    probes = torch.randn(2, *z.shape, device=device)
    loss = divergence_loss(
        guidance,
        z,
        rollout.histories[-1],
        torch.full((2,), 0.5, device=device),
        torch.randn_like(z),
        probes,
    ).mean()
    before = policy.net[-1].weight.detach().clone()
    optimizer = torch.optim.Adam(policy.net.parameters(), lr=1e-3)
    optimizer.zero_grad()
    loss.backward()
    assert loss.isfinite()
    assert policy.net[-1].weight.grad.isfinite().all()
    assert policy.net[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in guidance.parameters())
    assert all(p.grad is None for p in ae.parameters())
    optimizer.step()
    assert not torch.equal(before, policy.net[-1].weight)


def test_trial_trainer_saves_policy_and_optimizer_without_modifying_flow(
    sim, math_attention, tmp_path
):
    cfg = {
        "simulator": "inverse_pde",
        "mesh": "structured",
        "mesh_resolution": 4,
        "theta_dim": int(sim.dim),
        "latent_dim": 4,
        "encoder": "deepsets",
        "hidden_dims": [8],
        "guidance_hidden_dims": [16],
        "enc_hidden_dims": [8],
        "embed_dim": 8,
        "activation": "silu",
        "param": "h",
    }
    ae = build_autoencoder(cfg, sim)
    prior, guidance = build_flow(cfg, sim)
    flow = tmp_path / "flow.pt"
    torch.save(
        {
            "config": cfg,
            "autoencoder": ae.state_dict(),
            "prior": prior.state_dict(),
            "guidance": guidance.state_dict(),
        },
        flow,
    )
    original = flow.read_bytes()
    out = tmp_path / "trial/policy.pt"
    settings = yaml.safe_load((ROOT / "runs/configs/pde/policy_div.yaml").read_text())
    settings.update(
        flow_ckpt=str(flow),
        out=str(out),
        device="cpu",
        epochs=1,
        steps_per_epoch=2,
        batch=2,
        policy_hidden_dims=[8],
        trace_probes=1,
        validation_cases=4,
        validation_probes=1,
        validate_every=1,
    )
    config = tmp_path / "policy.yaml"
    config.write_text(yaml.safe_dump(settings))
    main = runpy.run_path(str(ROOT / "runs/scripts/pde/train_pde_policy.py"))["main"]
    main(["--config", str(config)])
    saved = torch.load(out, map_location="cpu")
    assert saved["step"] == 2 and saved["epoch"] == 1
    assert saved["config"]["latent_dim"] == 4
    assert "optimizer" in saved and "scheduler" in saved
    assert all(t.isfinite().all() for t in saved["policy"].values())
    assert flow.read_bytes() == original
    assert out.with_name("policy_best.pt").exists()
