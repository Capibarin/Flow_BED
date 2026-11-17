"""Training loop, simulator batches and observation-count schedule for flow training."""

from __future__ import annotations

import math
import time

import torch

from flow_bed.simulators.inverse_pde import InversePDE


@torch.no_grad()
def sample_training_joint(sim, n: int, n_obs: int, device=None):
    """LF random designs, or a prefix of a complete random PDE sensor trajectory.

    PDE histories use the paper's four bounded displacement actions and 57
    scalar readings. Generate noise once for the whole trajectory before
    taking a prefix, so its reference scale does not change with history length.
    """
    if not isinstance(sim, InversePDE):
        return sim.sample_joint(n, n_obs, device)
    theta = sim.sample_prior(n, device)
    eps = sim.trajectory_design(sim.sample_displacements(n, device))
    y = sim.simulate(theta, eps)
    return theta, eps[:, :n_obs], y[:, :n_obs]


@torch.no_grad()
def estimate_y_normalization(sim, n_samples: int, batch_size: int, n_obs: int = 1, device=None):
    """Estimate scalar observation mean/std in bounded batches of prior draws."""
    if n_samples < 2 or batch_size < 1:
        raise ValueError("Normalization needs at least two samples and a positive batch size")
    count, mean, m2 = 0, 0.0, 0.0
    for start in range(0, n_samples, batch_size):
        n = min(batch_size, n_samples - start)
        _, _, y = sample_training_joint(sim, n, n_obs, device)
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
