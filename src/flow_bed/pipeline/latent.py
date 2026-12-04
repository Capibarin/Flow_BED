"""Autoencoder fitting and field-level validation for latent posterior flows."""

from __future__ import annotations

import time

import numpy as np
import torch

from flow_bed.pipeline.training import train

LATENT_KEYS = ("latent_dim", "autoencoder")


def mass_tensor(sim, device):
    matrix = sim.mass_matrix.tocoo()
    return torch.sparse_coo_tensor(
        torch.as_tensor(np.stack((matrix.row, matrix.col)), device=device),
        torch.as_tensor(matrix.data, device=device, dtype=torch.float32),
        matrix.shape,
        check_invariants=True,
    ).coalesce()


def field_mse(error, mass):
    """Exact consistent-FE L2 error per unit area, averaged over the batch."""
    weighted = torch.sparse.mm(mass, error.T).T
    return (error * weighted).sum(-1).mean() / mass.values().sum()


def train_autoencoder(autoencoder, sim, cfg, device, checkpoint_path):
    settings = cfg.get("autoencoder", {})
    mass = mass_tensor(sim, device)
    batch = cfg["batch"]
    validation = sim.sample_prior(settings.get("validation_samples", 256), device)
    epochs = settings.get("epochs", 60)
    steps = settings.get("steps_per_epoch", cfg["steps_per_epoch"])
    best = float("inf")
    t0 = time.perf_counter()

    def loss(_):
        fields = sim.sample_prior(batch, device)
        return field_mse(autoencoder(fields) - fields, mass)

    @torch.no_grad()
    def on_epoch(epoch):
        nonlocal best
        autoencoder.eval()
        error = field_mse(autoencoder(validation) - validation, mass).item()
        print(f"[autoencoder validation] epoch {epoch:4d}  field_mse {error:.6f}", flush=True)
        if error < best:
            best = error
            torch.save(
                {
                    "config": cfg,
                    "autoencoder": autoencoder.state_dict(),
                    "epoch": epoch,
                    "validation_field_mse": error,
                },
                checkpoint_path,
            )
        autoencoder.train()

    train(
        "autoencoder",
        list(autoencoder.parameters()),
        loss,
        epochs * steps,
        settings.get("lr", 5e-4),
        steps,
        on_epoch,
    )
    autoencoder.load_state_dict(torch.load(checkpoint_path, map_location=device)["autoencoder"])
    autoencoder.eval().requires_grad_(False)
    with torch.no_grad():
        # Fresh training-prior draws, independent of the held-out validation set.
        latents = []
        count = settings.get("normalization_samples", 4096)
        for start in range(0, count, batch):
            fields = sim.sample_prior(min(batch, count - start), device)
            latents.append(autoencoder.encoder(fields - autoencoder.field_mean))
        latents = torch.cat(latents)
        autoencoder.latent_loc.copy_(latents.mean(0))
        autoencoder.latent_scale.copy_(latents.std(0).clamp_min(1e-4))
        reconstruction = autoencoder(validation)
        fluctuation = field_mse(validation - sim.prior_mean, mass).item()
        # Observation error tests the compression in the actual forward model.
        n = min(len(validation), 32)
        designs = sim.trajectory_design(sim.sample_displacements(n, device))
        actual = sim.observe(validation[:n], designs)
        reconstructed = sim.observe(reconstruction[:n], designs)
        metadata = {
            "field_mse": best,
            "retained_variance": 1 - best / fluctuation,
            "observation_rmse": (actual - reconstructed).square().mean().sqrt().item(),
            "observation_relative_rmse": (
                (actual - reconstructed).square().mean() / actual.square().mean()
            )
            .sqrt()
            .item(),
            "seconds": time.perf_counter() - t0,
        }
    torch.save(
        {"config": cfg, "autoencoder": autoencoder.state_dict(), "validation": metadata},
        checkpoint_path,
    )
    print(f"[autoencoder] held-out metrics: {metadata}", flush=True)
    return metadata
