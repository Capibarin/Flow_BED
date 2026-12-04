"""Compare cached GPU operators to the sparse FEM reference and time complete batches."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from flow_bed.pipeline.builders import build_autoencoder, build_flow, build_sim
from flow_bed.pipeline.training import sample_training_joint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("runs/configs/pde/flow_attn.yaml"))
    parser.add_argument("--out", type=Path, default=Path("outputs/inverse_pde/gpu_benchmark.json"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(cfg.get("seed", 42))
    sim = build_sim(cfg)
    sim.prepare_operators("cuda")
    backend = sim._dense
    results = {
        "batch": cfg["batch"],
        "field_dim": int(sim.dim),
        "latent_dim": cfg["latent_dim"],
        "operator_cache": str(backend.directory),
        "gpu": torch.cuda.get_device_name(),
    }

    def timed(function):
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = function()
        torch.cuda.synchronize()
        return value, time.perf_counter() - start

    # CPU float64 sparse rollout is the numerical reference, not a second dense solve.
    sim._dense = None
    theta = sim.sample_prior(2).double()
    reference = sim.solve(theta)
    designs = sim.trajectory_design(sim.sample_displacements(2)).double()
    readings = sim.observe(theta, designs)
    field = theta[:1].requires_grad_()
    eps = torch.tensor(
        [[[0.13, 0.52, 0.73], [0.91, 0.39, 1.37]]], dtype=torch.float64, requires_grad=True
    )
    ref_grad = torch.autograd.grad(sim.observe(field, eps).sum(), (field, eps))
    sim._dense = backend
    with torch.no_grad():
        actual, results["gpu_full_rollout_cold_s"] = timed(lambda: sim.solve(theta.float().cuda()))
        delta = actual.cpu().double() - reference
        results["rollout_max_abs_error"] = delta.abs().max().item()
        results["rollout_relative_rmse"] = (
            (delta.square().mean() / reference.square().mean()).sqrt().item()
        )
        torch.testing.assert_close(actual.cpu().double(), reference, rtol=2e-5, atol=2e-4)
        observed = sim.observe(theta.float().cuda(), designs.float().cuda()).cpu().double()
        results["observation_max_abs_error"] = (observed - readings).abs().max().item()
        torch.testing.assert_close(observed, readings, rtol=2e-5, atol=2e-4)
    del actual
    field_gpu = field.detach().float().cuda().requires_grad_()
    eps_gpu = eps.detach().float().cuda().requires_grad_()
    grad = torch.autograd.grad(sim.observe(field_gpu, eps_gpu).sum(), (field_gpu, eps_gpu))
    results["gradient_max_abs_errors"] = [
        (left.cpu().double() - right).abs().max().item() for left, right in zip(grad, ref_grad)
    ]
    for left, right in zip(grad, ref_grad):
        torch.testing.assert_close(left.cpu().double(), right, rtol=2e-4, atol=3e-4)
    sim.release_operators()
    torch.cuda.empty_cache()

    # Match the FE white-noise loads exactly when comparing the prior solves.
    torch.cuda.manual_seed(123)
    prior = sim.sample_prior(32, "cuda")
    sim._dense = None
    torch.cuda.manual_seed(123)
    prior_reference = sim.sample_prior(32, "cuda")
    sim._dense = backend
    results["prior_max_abs_error"] = (prior - prior_reference).abs().max().item()
    torch.testing.assert_close(prior, prior_reference, rtol=2e-5, atol=2e-5)

    autoencoder = build_autoencoder(cfg, sim).cuda().eval().requires_grad_(False)
    _, guidance = build_flow(cfg, sim)
    guidance = guidance.cuda()
    optimizer = torch.optim.Adam(
        [p for p in guidance.parameters() if p.requires_grad], lr=cfg["lr"]
    )

    def training_batch():
        fields, eps, y = sample_training_joint(sim, cfg["batch"], cfg["Q"], "cuda")
        with torch.no_grad():
            z = autoencoder.encode(fields)
        loss = guidance.shared_step((z, eps, y))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.detach()

    with torch.no_grad():
        _, results["gpu_simulation_cold_s"] = timed(
            lambda: sample_training_joint(sim, cfg["batch"], cfg["Q"], "cuda")
        )
        timings = [
            timed(lambda: sample_training_joint(sim, cfg["batch"], cfg["Q"], "cuda"))[1]
            for _ in range(3)
        ]
        results["gpu_simulation_warm_s"] = sum(timings) / len(timings)
    results["gpu_training_step_s"] = [timed(training_batch)[1] for _ in range(4)]
    results["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
    results["resident_transition_count"] = sum(
        name.startswith("transition_") for name, *_ in backend._resident
    )
    sim.release_operators()
    torch.cuda.empty_cache()
    sim._dense = None
    with torch.no_grad():
        _, results["cpu_simulation_s"] = timed(
            lambda: sample_training_joint(sim, cfg["batch"], cfg["Q"], "cpu")
        )
    results["simulation_speedup"] = results["cpu_simulation_s"] / results["gpu_simulation_warm_s"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
