"""Single-compartment Hodgkin-Huxley neuron of Goncalves et al. 2020 (eLife 56261), batched in torch.

Model, solver, protocol and prior follow the paper's code (mackelab/IdentifyMechanisticModels_2020, 5_hh/model:
biophys_cython_comp.pyx `updatefe`, utils.py, HodgkinHuxleyStatsMoments.py):

  C dV/dt = g_l (E_l - V) + g_Na m^3 h (E_Na - V) + g_K n^4 (E_K - V) + g_M p (E_K - V) + I(t) + sigma eta(t)
  theta = (g_Na, g_K, g_l, g_M, tau_max, -V_T, sigma, -E_l), uniform on [PRIOR_LOW, PRIOR_HIGH]
  exponential Euler; the noise enters the current as sigma * z / sqrt(dt), z ~ N(0, 1) per step
  protocol: 120 ms, V(0) = -70 mV, gates at their steady state for V(0), current step on [10, 110) ms
  the paper's stimulus: 5e-4 uA on a soma of area A_SOMA -> 3.25 uA/cm^2

Design: the amplitude of the current step in uA/cm^2, one number per sweep. A sweep is observed as 20 smooth features
of the noisy voltage trace (``observe``: measurement noise MEAS_SD mV per sample at DT = 0.05 ms, then ``binned``).
Rows that share a ``noise_idx`` get the same intrinsic and measurement noise (common random numbers).
The time loop is compiled with TorchScript (several times faster than the Python loop for the batch sizes of the
policy training, where the simulator is the cost of a step).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

A_SOMA = math.pi * (70.0e-4) ** 2  # cm^2
I_PAPER = 5e-4 / A_SOMA  # uA/cm^2
NAMES = ["g_Na", "g_K", "g_l", "g_M", "tau_max", "-V_T", "sigma", "-E_l"]
PRIOR_LOW = [0.5, 1e-4, 1e-4, 1e-4, 50.0, 40.0, 1e-4, 35.0]
PRIOR_HIGH = [80.0, 15.0, 0.6, 0.6, 3000.0, 90.0, 0.15, 100.0]
THETA_REF = [50.0, 5.0, 0.1, 0.07, 600.0, 60.0, 0.1, 70.0]  # the paper's ground truth for simulated data
DIM = 8
E_NA, E_K, C_M = 53.0, -107.0, 1.0
DURATION, T_ON, V0 = 120.0, 10.0, -70.0
T_OFF = DURATION - T_ON
DT = 0.05  # ms, time step of the data and of every training script
MEAS_SD = 0.25  # mV of measurement noise per sample at DT
OBS_DIM = 20


def sample_prior(n: int, device=None, dtype=torch.float32, seed: int | None = None) -> Tensor:
    g = None
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
    u = torch.rand(n, DIM, generator=g, dtype=torch.float64)
    lo, hi = torch.tensor(PRIOR_LOW, dtype=torch.float64), torch.tensor(PRIOR_HIGH, dtype=torch.float64)
    return (lo + u * (hi - lo)).to(device=device, dtype=dtype)


@torch.jit.script
def _efun(z: Tensor) -> Tensor:
    """z / (exp(z) - 1), with the series 1 - z / 2 near 0."""
    small = z.abs() < 1e-4
    zs = torch.where(small, torch.ones_like(z), z)
    return torch.where(small, 1 - z / 2, zs / torch.expm1(zs))


@torch.jit.script
def _rates(V: Tensor, Vt: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Opening and closing rates (alpha, beta) of the gates n, m, h at V."""
    v = V - Vt
    an = 0.032 * _efun(-0.2 * (v - 15.0)) / 0.2
    bn = 0.5 * torch.exp(-(v - 10.0) / 40.0)
    am = 0.32 * _efun(-0.25 * (v - 13.0)) / 0.25
    bm = 0.28 * _efun(0.2 * (v - 40.0)) / 0.2
    ah = 0.128 * torch.exp(-(v - 17.0) / 18.0)
    bh = 4.0 / (1.0 + torch.exp(-0.2 * (v - 40.0)))
    return an, bn, am, bm, ah, bh


@torch.jit.script
def _integrate(
    theta: Tensor, I_amp: Tensor, noise: Tensor, dt: float, on_lo: int, on_hi: int, v0: float, e_na: float, e_k: float,
    c_m: float,
) -> Tensor:
    """Exponential Euler; ``noise`` (K, N) is the noise current of every step. -> V (N, K + 1)."""
    gNa, gK, gl, gM, tau_max = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3], theta[:, 4]
    Vt, El = -theta[:, 5], -theta[:, 7]
    K = noise.shape[0]
    V = torch.full_like(gNa, v0)
    an, bn, am, bm, ah, bh = _rates(V, Vt)
    n, m, h = an / (an + bn), am / (am + bm), ah / (ah + bh)
    p = 1.0 / (1.0 + torch.exp(-0.1 * (V + 35.0)))
    out = torch.empty(V.shape[0], K + 1, device=V.device, dtype=V.dtype)
    out[:, 0] = V
    for i in range(K):
        gna, gk, gm = m**3 * h * gNa, n**4 * gK, gM * p
        g_tot = gna + gk + gl + gm
        drive = gna * e_na + (gk + gm) * e_k + gl * El + noise[i]
        if on_lo <= i < on_hi:
            drive = drive + I_amp
        V_inf = drive / g_tot
        V = V_inf + (V - V_inf) * torch.exp(-dt * g_tot / c_m)
        an, bn, am, bm, ah, bh = _rates(V, Vt)
        w = V + 35.0
        p_inf = 1.0 / (1.0 + torch.exp(-0.1 * w))
        rp = (3.3 * torch.exp(0.05 * w) + torch.exp(-0.05 * w)) / tau_max
        n = an / (an + bn) + (n - an / (an + bn)) * torch.exp(-dt * (an + bn))
        m = am / (am + bm) + (m - am / (am + bm)) * torch.exp(-dt * (am + bm))
        h = ah / (ah + bh) + (h - ah / (ah + bh)) * torch.exp(-dt * (ah + bh))
        p = p_inf + (p - p_inf) * torch.exp(-dt * rp)
        out[:, i + 1] = V
    return out


def n_steps(dt: float = DT) -> int:
    return round(DURATION / dt)


def time_grid(dt: float = DT, device=None, dtype=torch.float32) -> Tensor:
    return torch.arange(n_steps(dt) + 1, device=device, dtype=dtype) * dt


@torch.no_grad()
def simulate(theta: Tensor, I_amp: Tensor, dt: float = DT, noise_idx: Tensor | None = None, seed: int = 0) -> Tensor:
    """theta (N, 8), I_amp (N,) -> V (N, K + 1), K = DURATION / dt, without measurement noise and without gradients.

    noise_idx (N,) long: row i uses the noise stream noise_idx[i] (default: one stream per row).
    """
    N, dev, dty = theta.shape[0], theta.device, theta.dtype
    K = n_steps(dt)
    if noise_idx is None:
        noise_idx = torch.arange(N, device=dev)
    n_streams = int(noise_idx.max().item()) + 1
    gen = torch.Generator(device=dev).manual_seed(seed)
    z = torch.stack([torch.randn(n_streams, generator=gen, device=dev, dtype=dty) for _ in range(K)])
    noise = theta[:, 6] / math.sqrt(dt) * z[:, noise_idx]
    return _integrate(theta, I_amp, noise, dt, round(T_ON / dt), round(T_OFF / dt), V0, E_NA, E_K, C_M)


# ---------------------------------------------------------------------------------------------------------------------
# observation: 20 smooth features of the trace

N_STIM_BINS, N_POST_BINS = 6, 2
SOFT_TH, SOFT_BETA, V_CLIP, SOFT_KAPPA = -20.0, 5.0, -30.0, 0.5
LOG_FEATURES = [17]  # the baseline sd enters the networks as its logarithm
FEATURE_NAMES = (
    [f"softspk_{j}" for j in range(8)] + [f"vclip_{j}" for j in range(8)] + ["rest_mean", "rest_sd", "soft_max", "soft_min"]
)


def _windows(dt: float, device, dtype) -> Tensor:
    """(8, K + 1) raised-cosine windows: 6 over the stimulus (half-width = spacing, so neighbours overlap by half) and
    2 over the 10 ms after it."""
    t = time_grid(dt, device, dtype)
    L = (T_OFF - T_ON) / N_STIM_BINS
    centres = [T_ON + (j + 0.5) * L for j in range(N_STIM_BINS)]
    widths = [L] * N_STIM_BINS
    Lp = (DURATION - T_OFF) / N_POST_BINS
    centres += [T_OFF + (j + 0.5) * Lp for j in range(N_POST_BINS)]
    widths += [Lp] * N_POST_BINS
    rows = []
    for c, s in zip(centres, widths, strict=True):
        u = (t - c) / s
        rows.append(torch.where(u.abs() < 1, 0.5 * (1 + torch.cos(math.pi * u)), torch.zeros_like(u)))
    return torch.stack(rows)


def binned(V: Tensor, dt: float = DT) -> Tensor:
    """(N, 20) smooth features of the traces V (N, K + 1):
    0-7   soft spike time per window: integral of w_j(t) sigmoid((V + 20) / 5) dt  (ms above threshold)
    8-15  window mean of min(V, -30 mV)  (the voltage between spikes)
    16    mean of V before the stimulus;  17  sd of V in the last 10% before the stimulus
    18    soft maximum, 19  soft minimum of V during the stimulus (log-mean-exp, 1 / kappa = 2 mV)."""
    W = _windows(dt, V.device, V.dtype)
    t = time_grid(dt, V.device, V.dtype)
    pre, stim = t < T_ON, (t > T_ON) & (t < T_OFF)
    lo, hi = int(0.9 * T_ON / dt), int(T_ON / dt)
    r = torch.sigmoid((V - SOFT_TH) / SOFT_BETA) @ W.T * dt
    vb = V.clamp(max=V_CLIP) @ (W / W.sum(1, keepdim=True)).T
    x = V[:, stim]
    n = x.shape[1]
    smax = (torch.logsumexp(SOFT_KAPPA * x, dim=1) - math.log(n)) / SOFT_KAPPA
    smin = -(torch.logsumexp(-SOFT_KAPPA * x, dim=1) - math.log(n)) / SOFT_KAPPA
    base = torch.stack([V[:, pre].mean(1), V[:, lo:hi].std(1, correction=0), smax, smin], dim=1)
    return torch.cat([r, vb, base], dim=1)


@torch.no_grad()
def observe(theta: Tensor, I_amp: Tensor, seed: int, noise_idx: Tensor | None = None) -> Tensor:
    """One sweep per row: theta (N, 8), I_amp (N,) -> raw features (N, 20), with intrinsic and measurement noise.

    Rows with the same ``noise_idx`` share both noises, so their features differ only through the current.
    """
    V = simulate(theta, I_amp, DT, noise_idx, seed)
    if noise_idx is None:
        noise_idx = torch.arange(V.shape[0], device=V.device)
    gen = torch.Generator(device=V.device).manual_seed(seed + 1)
    meas = torch.randn(int(noise_idx.max().item()) + 1, V.shape[1], generator=gen, device=V.device, dtype=V.dtype)
    return binned(V + MEAS_SD * meas[noise_idx], DT)
