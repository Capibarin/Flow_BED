"""Train a bounded four-stage movement policy on a frozen latent PDE posterior.

All settings are read from YAML. The causal observation-noise reference is the
full initial-position sensor trajectory, fixed before the first action; this
differs from the chosen-full-path reference used for posterior pretraining.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
import yaml

from flow_bed.models.pde_policy import PDEPolicy
from flow_bed.pipeline.pde_policy import (
    divergence_loss,
    initial_noise_reference,
    load_pde_flow,
    rollout_pde,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    # Policy gradients differentiate the divergence through the history encoder.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(cfg["seed"])
    dev = torch.device(cfg["device"])
    path, out = Path(cfg["flow_ckpt"]).resolve(), Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg.update(
        flow_ckpt=str(path),
        out=str(out),
        flow_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        noise_reference="initial_sensor_trajectory",
        utility="terminal_divergence",
    )
    sim, autoencoder, prior, guidance = load_pde_flow(path, dev)
    cfg.update(field_dim=int(sim.dim), latent_dim=prior.dim, n_stages=sim.n_stages)
    (out.parent / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    policy = PDEPolicy(guidance.encoder, sim, cfg["policy_hidden_dims"], cfg["activation"]).to(dev)
    parameters = list(policy.net.parameters())
    optimizer = torch.optim.Adam(parameters, lr=cfg["lr"])
    total = cfg["epochs"] * cfg["steps_per_epoch"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, total, eta_min=cfg["lr"] * 0.1
    )

    # Independent common validation fields/noise/bridges; evaluating does not consume
    # the training RNG stream, and all policies see the same validation realizations.
    with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
        torch.manual_seed(cfg["seed"] + 10000)
        with torch.no_grad():
            fields = sim.sample_prior(cfg["validation_cases"], dev)
            states = sim.solve(fields)
            reference = initial_noise_reference(sim, fields, states)
            noise = torch.randn(len(fields), 57, 1, device=dev)
            random_actions = sim.sample_displacements(len(fields), dev)
            latent = autoencoder.encode(fields)
            tau = torch.rand(len(fields), device=dev)
            base = torch.randn_like(latent)
            probes = torch.randn(cfg["validation_probes"], *latent.shape, device=dev)

    @torch.no_grad()
    def validate(candidate=None, actions=None):
        rollout = rollout_pde(
            sim,
            guidance.encoder,
            fields,
            candidate,
            states=states,
            noise_reference=reference,
            noise=noise,
            actions=actions,
        )
        value = -divergence_loss(
            guidance, latent, rollout.histories[-1], tau, base, probes, create_graph=False
        )
        x = tau[:, None] * latent + prior.lambda_t(tau)[:, None] * base
        lam, lam_sp = prior.lambda_t(tau)[:, None], prior.lambda_sp_t(tau)[:, None]
        c = lam.square() - lam_sp * tau[:, None]
        target = tau[:, None] * (latent + lam_sp / lam * base) - x
        residual = (
            c * prior(x, tau)[1] + tau[:, None] * guidance(x, tau, rollout.histories[-1]) - target
        )
        return {
            "utility": value.mean().item(),
            "utility_se": (value.std() / len(value) ** 0.5).item(),
            "score_loss": residual.square().mean().item(),
        }

    baseline = {
        "random": validate(actions=random_actions),
        "stationary": validate(actions=torch.zeros_like(random_actions)),
    }
    (out.parent / "validation_baselines.json").write_text(json.dumps(baseline, indent=2) + "\n")
    print(f"[policy baseline] {baseline}", flush=True)
    best = float("-inf")
    records = []

    def save(destination, step, validation):
        temporary = destination.with_suffix(".tmp")
        torch.save(
            {
                "config": cfg,
                "policy": policy.net.state_dict(),
                "displacement_bounds": policy.displacement_bounds,
                "step": step,
                "epoch": step // cfg["steps_per_epoch"],
                "validation": validation,
                "best_validation_utility": best,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
            },
            temporary,
        )
        temporary.replace(destination)

    started = time.perf_counter()
    latest = validate(policy)
    best = latest["utility"]
    records.append({"step": 0, **latest})
    save(out, 0, latest)
    save(out.with_name(out.stem + "_best.pt"), 0, latest)
    with (out.parent / "training.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "step",
                "epoch",
                "loss",
                "exploration_std",
                "lr",
                "seconds",
                "validation_utility",
                "validation_score_loss",
            ],
        )
        writer.writeheader()
        for step in range(total):
            with torch.no_grad():
                theta = sim.sample_prior(cfg["batch"], dev)
                batch_states = sim.solve(theta)
                batch_reference = initial_noise_reference(sim, theta, batch_states)
                z = autoencoder.encode(theta)
            exploration = cfg["action_noise_std"] * max(
                0.0, 1 - step / max(1, cfg["action_noise_decay_fraction"] * total)
            )
            rollout = rollout_pde(
                sim,
                guidance.encoder,
                theta,
                policy,
                states=batch_states,
                noise_reference=batch_reference,
                action_noise_std=exploration,
            )
            t = torch.rand(len(theta), device=dev)
            gaussian = torch.randn_like(z)
            probe = torch.randn(cfg["trace_probes"], *z.shape, device=dev)
            loss = divergence_loss(guidance, z, rollout.histories[-1], t, gaussian, probe).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError("Policy loss or gradient became nonfinite")
            optimizer.step()
            scheduler.step()
            validation = None
            if (step + 1) % cfg["validate_every"] == 0 or step + 1 == total:
                latest = validation = validate(policy)
                records.append({"step": step + 1, **latest})
                if latest["utility"] > best:
                    best = latest["utility"]
                    save(out.with_name(out.stem + "_best.pt"), step + 1, latest)
                save(out, step + 1, latest)
                (out.parent / "validation.json").write_text(json.dumps(records, indent=2) + "\n")
                print(f"[policy validation] step {step + 1}  {latest}", flush=True)
            writer.writerow(
                {
                    "step": step + 1,
                    "epoch": (step + 1) // cfg["steps_per_epoch"],
                    "loss": loss.item(),
                    "exploration_std": exploration,
                    "lr": optimizer.param_groups[0]["lr"],
                    "seconds": time.perf_counter() - started,
                    "validation_utility": validation["utility"] if validation else "",
                    "validation_score_loss": validation["score_loss"] if validation else "",
                }
            )
            if (step + 1) % cfg["steps_per_epoch"] == 0:
                handle.flush()
                memory = (
                    torch.cuda.max_memory_allocated(dev) / 1024**3 if dev.type == "cuda" else 0.0
                )
                print(
                    f"[pde policy] epoch {(step + 1) // cfg['steps_per_epoch']:3d}  "
                    f"loss {loss.item():.4f}  exploration {exploration:.3f}  "
                    f"peak memory {memory:.2f} GiB  ({time.perf_counter() - started:.0f}s)",
                    flush=True,
                )
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
