"""Training loop, simulator batches and observation-count schedule for flow training."""

from __future__ import annotations

import math
import time

import torch


@torch.no_grad()
def estimate_y_normalization(sim, n_samples: int, batch_size: int, n_obs: int = 1, device=None):
    """Scalar mean and std of the observations in ``sim.training_joint`` histories of ``n_obs`` designs, in batches."""
    if n_samples < 2 or batch_size < 1:
        raise ValueError("Normalization needs at least two samples and a positive batch size")
    count, mean, m2 = 0, 0.0, 0.0
    for start in range(0, n_samples, batch_size):
        n = min(batch_size, n_samples - start)
        _, _, y = sim.training_joint(n, n_obs, device)
        values = y.double()
        batch_count = values.numel()
        batch_mean = values.mean().item()
        batch_m2 = ((values - batch_mean) ** 2).sum().item()
        difference = batch_mean - mean
        new_count = count + batch_count
        m2 += batch_m2 + difference**2 * count * batch_count / new_count
        mean += difference * batch_count / new_count
        count = new_count
    return mean, max(math.sqrt(m2 / (count - 1)), 1e-6)


def q_max_at(step: int, q_min: int, Q: int, warmup: int) -> int:
    """Cosine schedule: q_max goes from q_min to Q over ``warmup`` steps."""
    frac = min(1.0, step / max(warmup, 1))
    return q_min + int((1 - math.cos(frac * math.pi)) / 2 * (Q - q_min))


def train(name, params, loss_fn, total_steps, lr, steps_per_epoch, on_epoch=None):
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=lr,
        div_factor=1e5,
        final_div_factor=2.0,
        total_steps=total_steps,
        pct_start=0.08,
    )
    t0 = time.time()
    for step in range(total_steps):
        loss = loss_fn(step)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        opt.step()
        sched.step()
        if (step + 1) % steps_per_epoch == 0:
            epoch = (step + 1) // steps_per_epoch
            print(
                f"[{name}] epoch {epoch:4d}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
            if on_epoch is not None:
                on_epoch(epoch)
