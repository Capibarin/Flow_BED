"""Continue a PDE posterior on a mixture of fixed-policy and random histories.

Only the posterior guidance and its encoder train. The behavior policy keeps its
own original encoder, and both history distributions use causal initial-site
observation noise. Settings are read from YAML.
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
from flow_bed.pipeline.builders import GUIDANCE_LOSS, build_encoder
from flow_bed.pipeline.pde_policy import initial_noise_reference, load_pde_flow, rollout_pde


def load_models(cfg):
    """Keep the behavior policy's encoder independent of the trainable encoder."""
    source = torch.load(cfg["init_flow"], map_location="cpu", weights_only=False)
    sim, ae, prior, guidance = load_pde_flow(cfg["init_flow"], cfg["device"])
    saved_policy = torch.load(cfg["policy_checkpoint"], map_location="cpu", weights_only=False)
    policy_cfg = saved_policy["config"]
    policy_flow = Path(policy_cfg["flow_ckpt"])
    if hashlib.sha256(policy_flow.read_bytes()).hexdigest() != policy_cfg["flow_sha256"]:
        raise ValueError("The behavior policy's original posterior checkpoint has changed")
    policy_source = torch.load(policy_flow, map_location="cpu", weights_only=False)
    encoder = build_encoder(policy_source["config"], sim)
    encoder.load_state_dict(
        {
            name.removeprefix("encoder."): value
            for name, value in policy_source["guidance"].items()
            if name.startswith("encoder.")
        }
    )
    policy = PDEPolicy(encoder, sim, policy_cfg["policy_hidden_dims"], policy_cfg["activation"])
    policy.net.load_state_dict(saved_policy["policy"])
    policy.to(cfg["device"]).eval().requires_grad_(False)
    guidance.train().requires_grad_(True)
    prior.eval().requires_grad_(False)
    return source, sim, ae, prior, guidance, policy


@torch.no_grad()
def sample_refresh_joint(sim, policy, n, policy_fraction, device):
    """Sample fresh physical fields and complete histories before taking prefixes."""
    theta = sim.sample_prior(n, device)
    states = sim.solve(theta)
    reference = initial_noise_reference(sim, theta, states)
    noise = torch.randn(n, 57, 1, device=device)
    n_policy = round(n * policy_fraction)
    designs, observations = [], []
    if n_policy:
        rollout = rollout_pde(
            sim, policy.encoder, theta[:n_policy], policy,
            states=states[:n_policy], noise_reference=reference[:n_policy],
            noise=noise[:n_policy], action_noise_std=0.0,
        )
        designs.append(rollout.designs)
        observations.append(rollout.observations)
    if n_policy < n:
        eps = sim.trajectory_design(sim.sample_displacements(n - n_policy, device))
        mean = sim.observe(theta[n_policy:], eps, states=states[n_policy:])
        designs.append(eps)
        observations.append(
            mean + sim.noise_fraction * reference[n_policy:, None, None] * noise[n_policy:]
        )
    return theta, torch.cat(designs), torch.cat(observations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    for key in ("init_flow", "policy_checkpoint", "out"):
        cfg[key] = str(Path(cfg[key]).resolve())
    out = Path(cfg["out"])
    if cfg["out"] in (cfg["init_flow"], cfg["policy_checkpoint"]):
        raise ValueError("Save the refreshed posterior separately from the source checkpoints")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(cfg["seed"])
    dev = torch.device(cfg["device"])
    source, sim, ae, prior, guidance, policy = load_models(cfg)
    cfg.update(
        init_flow_sha256=hashlib.sha256(Path(cfg["init_flow"]).read_bytes()).hexdigest(),
        policy_sha256=hashlib.sha256(Path(cfg["policy_checkpoint"]).read_bytes()).hexdigest(),
        noise_reference="initial_sensor_trajectory",
        behavior_policy_encoder="frozen original policy encoder; independent of posterior encoder",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    flow_cfg = {
        **source["config"],
        **{key: cfg[key] for key in ("out", "device", "epochs", "steps_per_epoch", "batch", "lr", "seed")},
        "init_flow": cfg["init_flow"],
        "noise_reference": cfg["noise_reference"],
        "posterior_refresh": cfg,
        "guidance_loss": GUIDANCE_LOSS,
    }
    parameters = [parameter for parameter in guidance.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=cfg["lr"])
    total = cfg["epochs"] * cfg["steps_per_epoch"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, total, eta_min=cfg["lr"] * 0.1
    )
    devices = [dev.index or 0] if dev.type == "cuda" else []
    validation = {}
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(cfg["seed"] + 10000)
        for name, fraction in (("policy", 1.0), ("random", 0.0)):
            theta, eps, y = sample_refresh_joint(sim, policy, cfg["validation_cases"], fraction, dev)
            validation[name] = (ae.encode(theta), eps, y)

    @torch.no_grad()
    def validate():
        guidance.eval()
        result = {}
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(cfg["seed"] + 20000)
            for name, (z, eps, y) in validation.items():
                losses = {}
                for q in (6, 12, 18, 57):
                    losses[q] = sum(
                        guidance.shared_step((z, eps[:, :q], y[:, :q])).item()
                        for _ in range(cfg["validation_bridges"])
                    ) / cfg["validation_bridges"]
                result[f"{name}_score_loss_by_q"] = losses
                result[f"{name}_full_score_loss"] = losses[57]
                result[f"{name}_score_loss"] = sum(losses.values()) / len(losses)
        result["score_loss"] = (result["policy_score_loss"] + result["random_score_loss"]) / 2
        guidance.train()
        prior.eval()
        return result

    best = float("inf")

    def save(destination, step, metrics):
        epoch = step // cfg["steps_per_epoch"]
        temporary = destination.with_suffix(".tmp")
        torch.save(
            {
                "config": flow_cfg,
                "prior": prior.state_dict(),
                "guidance": guidance.state_dict(),
                "autoencoder": ae.state_dict(),
                "autoencoder_validation": source.get("autoencoder_validation", {}),
                "epoch": epoch,
                "total_guidance_epochs": source.get("total_guidance_epochs", source.get("epoch", 0)) + epoch,
                "step": step,
                "validation": metrics,
                "best_validation_score_loss": best,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
            },
            temporary,
        )
        temporary.replace(destination)

    latest = validate()
    best = latest["score_loss"]
    records = [{"step": 0, **latest}]
    (out.parent / "validation_baseline.json").write_text(json.dumps(latest, indent=2) + "\n")
    (out.parent / "validation.json").write_text(json.dumps(records, indent=2) + "\n")
    save(out, 0, latest)
    save(out.with_name(out.stem + "_best.pt"), 0, latest)
    print(f"[posterior baseline] {latest}", flush=True)
    started = time.perf_counter()
    epoch_loss = 0.0
    with (out.parent / "training.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["step", "epoch", "q", "loss", "grad_norm", "lr", "seconds"]
        )
        writer.writeheader()
        for step in range(total):
            theta, eps, y = sample_refresh_joint(sim, policy, cfg["batch"], cfg["policy_fraction"], dev)
            with torch.no_grad():
                z = ae.encode(theta)
            q = 57 if torch.rand(()).item() < cfg["full_history_fraction"] else int(torch.randint(1, 57, ()))
            optimizer.zero_grad(set_to_none=True)
            loss = guidance.shared_step((z, eps[:, :q], y[:, :q]))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise FloatingPointError("Posterior loss or gradient became nonfinite")
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            writer.writerow(
                {
                    "step": step + 1,
                    "epoch": (step + 1) // cfg["steps_per_epoch"],
                    "q": q,
                    "loss": loss.item(),
                    "grad_norm": norm.item(),
                    "lr": optimizer.param_groups[0]["lr"],
                    "seconds": time.perf_counter() - started,
                }
            )
            if (step + 1) % cfg["validate_every"] == 0 or step + 1 == total:
                latest = validate()
                records.append({"step": step + 1, **latest})
                if latest["score_loss"] < best:
                    best = latest["score_loss"]
                    save(out.with_name(out.stem + "_best.pt"), step + 1, latest)
                save(out, step + 1, latest)
                (out.parent / "validation.json").write_text(json.dumps(records, indent=2) + "\n")
                print(f"[posterior validation] step {step + 1}  {latest}", flush=True)
            if (step + 1) % cfg["steps_per_epoch"] == 0:
                handle.flush()
                print(
                    f"[posterior refresh] epoch {(step + 1) // cfg['steps_per_epoch']:3d}  "
                    f"mean loss {epoch_loss / cfg['steps_per_epoch']:.6f}  "
                    f"({time.perf_counter() - started:.0f}s)", flush=True,
                )
                epoch_loss = 0.0
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
