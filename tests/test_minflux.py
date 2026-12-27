"""Iterative MINFLUX localisation (flow_bed.simulators.minflux): the model against its equations and the paper's
bound, the live estimate and the flow-training histories, and the training and evaluation scripts."""

from __future__ import annotations

import csv
import itertools
import json
import math
import runpy
from pathlib import Path

import pytest
import torch
import yaml

from flow_bed.config import ConfigError, load_config
from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.models.policy import Policy
from flow_bed.pipeline.builders import build_sim
from flow_bed.pipeline.policy_loss import rollout
from flow_bed.schemas import FlowSettings
from flow_bed.simulators import Minflux, Simulator

ROOT = Path(__file__).resolve().parents[1]
LN2 = math.log(2.0)
SIGMA0 = 200.0 / (2 * math.sqrt(2 * LN2))  # nm
PHOTONS = (150, 100, 120, 230)
RING_ANGLES = {"ring": (0, 90, 180, 270), "paper": (90, 210, 330)}  # degrees; "paper" also has the centre


def ring_offsets(pattern):
    """Unit offsets of the doughnut pattern's ring positions, (4, 2) or (3, 2)."""
    angles = torch.deg2rad(torch.tensor(RING_ANGLES[pattern], dtype=torch.float64))
    return torch.stack([angles.cos(), angles.sin()], dim=-1).float()


def reference_probabilities(pattern, theta, eps, zeta):
    """The count probabilities of one round as in the problem statement, one beam position at a time (float)."""
    x, y = SIGMA0 * theta[0], SIGMA0 * theta[1]
    k = round(eps[3] * 4)
    size = 40.0 * 7.5 ** ((1 + eps[2]) / 2)
    doughnut = k > 1
    angles = (None, 90, 210, 330) if doughnut and pattern == "paper" else (0, 90, 180, 270)
    rates = []
    for angle in angles:
        px, py = SIGMA0 * eps[0], SIGMA0 * eps[1]
        if angle is not None:
            px += size / 2 * math.cos(math.radians(angle))
            py += size / 2 * math.sin(math.radians(angle))
        r2 = (x - px) ** 2 + (y - py) ** 2
        if doughnut:
            rho2 = 4 * LN2 * r2 / 360.0**2
            h = math.e * rho2 * math.exp(-rho2)
        else:
            h = math.exp(-4 * LN2 * r2 / 300.0**2)
        rates.append(h + 0.0064 * math.exp(0.5 * theta[2]) * math.exp(0.1 * zeta))
    return [r / sum(rates) for r in rates]


def design(sim, centre_nm, size_nm, k, n=1):
    """One design row (n, 1, 4) in float64: centre and diameter in nm, round k."""
    row = torch.tensor([centre_nm[0] / SIGMA0, centre_nm[1] / SIGMA0, 0.0, k / 4], dtype=torch.float64)
    row[2] = sim.size_coordinate(torch.tensor(size_nm, dtype=torch.float64))
    return row.repeat(n, 1, 1)


def multinomial_covariance(p, n):
    return (torch.diag_embed(p) - p[..., :, None] * p[..., None, :]) / n


def position_bound(sim, k, size):
    """Cramer-Rao bound (nm per axis) on the position of a centred emitter with known background, from the counts of
    round k with a centred pattern of diameter ``size`` (nm)."""
    eps = design(sim, (0.0, 0.0), size, k)
    theta = torch.zeros(1, 3, dtype=torch.float64)
    jac = torch.autograd.functional.jacobian(lambda t: sim.probabilities(t, eps)[0, 0], theta)[:, 0, :2] / SIGMA0
    p = sim.probabilities(theta, eps)[0, 0]
    fisher = PHOTONS[k - 1] * (jac[:, :, None] * jac[:, None, :] / p[:, None, None]).sum(0)  # per nm^2
    assert fisher[0, 1].item() == pytest.approx(0.0, abs=1e-12 * fisher[0, 0].item())
    assert fisher[0, 0].item() == pytest.approx(fisher[1, 1].item(), rel=1e-10)
    return fisher[0, 0].item() ** -0.5


def uninformative(theta, eps):
    """Equal fractions in place of ``simulate``: every live estimate is then the pattern centre."""
    return torch.full((len(theta), 1, 4), 0.25)


@pytest.mark.parametrize("pattern", ["ring", "paper"])
def test_probabilities_match_the_equations(pattern):
    torch.manual_seed(0)
    sim = Minflux(pattern=pattern)
    theta = sim.sample_prior(6).double()
    eps = sim.sample_design(6, 4).double()
    eps[..., :2] = theta[:, None, :2] + 0.3 * torch.randn(6, 4, 2, dtype=torch.float64)  # patterns near the emitter
    zeta = torch.randn(6, 4, dtype=torch.float64)
    p = sim.probabilities(theta, eps, zeta)
    assert torch.allclose(p.sum(-1), torch.ones(6, 4, dtype=torch.float64), atol=1e-12)
    for b in range(6):
        for n in range(4):
            ref = reference_probabilities(pattern, theta[b].tolist(), eps[b, n].tolist(), zeta[b, n].item())
            assert p[b, n].tolist() == pytest.approx(ref, rel=1e-10)
    assert torch.equal(sim.probabilities(theta, eps), sim.probabilities(theta, eps, torch.zeros_like(zeta)))


def test_prior_and_background_level():
    torch.manual_seed(0)
    sim = Minflux()
    assert sim.position_std == pytest.approx(SIGMA0) and SIGMA0 == pytest.approx(84.93, abs=0.01)
    x, beta = sim.params(sim.sample_prior(200_000))
    assert x.mean(0).tolist() == pytest.approx([0.0, 0.0], abs=1.0)
    assert x.std(0).tolist() == pytest.approx([SIGMA0] * 2, rel=0.01)
    assert beta.median().item() == pytest.approx(0.0064, rel=0.01)
    assert beta.log().std().item() == pytest.approx(0.5, rel=0.01)
    # the median background is the paper's median signal-to-background ratio of 4.2 at its final 50 nm pattern:
    # the centre exposure of a centred emitter is pure background, the same in each of the four exposures
    paper = Minflux(pattern="paper")
    centred = torch.zeros(1, 3, dtype=torch.float64)
    p = paper.probabilities(centred, design(paper, (0.0, 0.0), 50.0, 4))[0, 0]
    assert ((1 - 4 * p[0]) / (4 * p[0])).item() == pytest.approx(4.2, abs=0.01)
    # in the 40 nm pattern of the last round of the schedule it is 2.7, and 3.6 with four positions on the ring
    p = paper.probabilities(centred, design(paper, (0.0, 0.0), 40.0, 4))[0, 0]
    assert ((1 - 4 * p[0]) / (4 * p[0])).item() == pytest.approx(2.70, abs=0.01)
    signal = sim.profile(torch.tensor(20.0**2), torch.tensor(True)).item()  # of each ring position, 20 nm away
    assert signal / 0.0064 == pytest.approx(3.60, abs=0.01)
    for background in (0.0, -0.01):
        with pytest.raises(ValueError, match="background"):
            Minflux(background=background)


@pytest.mark.parametrize(("k", "size", "expected"), [(4, 50.0, 1.4270), (3, 90.0, 3.2372), (2, 150.0, 6.1840)])
def test_fisher_information_gives_the_papers_bound(k, size, expected):
    """A centred emitter on the paper's pattern: the Cramer-Rao bound of the counts is the closed form of Gwosch et
    al. (Supplementary Note iv), L / (2 sqrt(2 N)) / (1 - L^2 ln2 / w^2) sqrt((1 + 1/SBR)(1 + 3/(4 SBR)))."""
    rho2 = 4 * LN2 * (size / 2) ** 2 / 360.0**2
    sbr = 3 * math.e * rho2 * math.exp(-rho2) / (4 * 0.0064)
    bound = (size / (2 * math.sqrt(2 * PHOTONS[k - 1])) / (1 - size**2 * LN2 / 360.0**2)
             * math.sqrt((1 + 1 / sbr) * (1 + 3 / (4 * sbr))))
    assert position_bound(Minflux(pattern="paper"), k, size) == pytest.approx(bound, rel=1e-9)
    assert bound == pytest.approx(expected, abs=5e-5)


def test_centre_exposure_costs_little_position_information():
    """For a centred emitter with known background the paper's pattern (centre + three) is 2.5% less precise at
    L = 50 nm than four positions on the ring; what its centre exposure buys is the background."""
    ratio = position_bound(Minflux(pattern="paper"), 4, 50.0) / position_bound(Minflux(pattern="ring"), 4, 50.0)
    assert ratio == pytest.approx(1.025, abs=0.002)


@pytest.mark.parametrize("pattern", ["ring", "paper"])
def test_relaxed_counts_have_the_multinomial_moments(pattern):
    torch.manual_seed(0)
    sim = Minflux(pattern=pattern, blink_spread=0.0)
    theta = torch.tensor([[0.2, -0.1, 0.3]])
    eps = sim.sample_design(1, 4)
    eps[..., :2] = theta[:, None, :2] + torch.tensor([[0.5, 0.2], [-0.3, 0.3], [0.1, -0.2], [0.05, 0.1]])
    p = sim.probabilities(theta, eps)[0]  # (4, 4)
    y = sim.simulate(theta.expand(400_000, 3), eps.expand(400_000, 4, 4))
    assert y.shape == (400_000, 4, 4) and torch.allclose(y.sum(-1), torch.ones(400_000, 4), atol=1e-5)
    n = torch.tensor(PHOTONS)[:, None, None]
    cov = multinomial_covariance(p, n) + (torch.eye(4) - 0.25) / (3 * n**2)  # + 1 / (4 N^2) per position
    assert torch.allclose(y.mean(0), p, atol=3e-4)
    centred = y - y.mean(0)
    empirical = torch.einsum("bki,bkj->kij", centred, centred) / len(y)
    assert torch.allclose(empirical, cov, atol=0.02 * cov.abs().max().item())


def test_empty_positions_keep_the_added_variance():
    """A position with (almost) no signal and no background has only the 1 / (4 N^2) that the relaxation adds: the
    doughnut's zero on the emitter, here the centre exposure of the paper's pattern."""
    torch.manual_seed(0)
    sim = Minflux(pattern="paper", background=1e-12, blink_spread=0.0)
    eps = design(sim, (0.0, 0.0), 150.0, 2).float()
    centre = sim.simulate(torch.zeros(200_000, 3), eps.expand(200_000, 1, 4))[:, 0, 0]
    assert centre.mean().item() == pytest.approx(0.0, abs=1e-4)
    assert centre.var().item() == pytest.approx(0.25 / 100**2, rel=0.02)


def test_exact_counts_are_multinomial():
    torch.manual_seed(0)
    sim = Minflux(counts="multinomial", blink_spread=0.0)
    theta = torch.tensor([[0.2, -0.1, 0.3]])
    eps = sim.sample_design(1, 4)
    eps[..., :2] = theta[:, None, :2] + torch.tensor([[0.5, 0.2], [-0.3, 0.3], [0.1, -0.2], [0.05, 0.1]])
    p = sim.probabilities(theta, eps)[0]
    y = sim.simulate(theta.expand(200_000, 3), eps.expand(200_000, 4, 4))
    n = torch.tensor(PHOTONS)[:, None]
    counts = y * n
    assert torch.allclose(counts, counts.round(), atol=1e-3) and (counts.round() >= 0).all()
    assert torch.equal(counts.round().sum(-1), n[:, 0].expand(200_000, 4).float())
    assert torch.allclose(y.mean(0), p, atol=5e-4)
    centred = y - y.mean(0)
    cov = multinomial_covariance(p, n[:, :, None])
    empirical = torch.einsum("bki,bkj->kij", centred, centred) / len(y)
    assert torch.allclose(empirical, cov, atol=0.03 * cov.abs().max().item())
    with pytest.raises(ValueError, match="gradient"):
        sim.simulate(theta, eps.clone().requires_grad_())


def test_hidden_factor_is_drawn_per_round():
    """The blinking factor moves the background share of each round on its own: on the paper's pattern the centre
    exposure of a centred emitter is pure background, so its fraction spreads beyond the shot noise, uncorrelated
    between rounds."""
    torch.manual_seed(0)
    theta = torch.zeros(100_000, 3)
    spreads, correlations = [], []
    for blink in (0.0, 1.0):
        sim = Minflux(pattern="paper", blink_spread=blink)
        eps = torch.cat([design(sim, (0.0, 0.0), 40.0, 3), design(sim, (0.0, 0.0), 40.0, 4)], dim=1).float()
        centre = sim.simulate(theta, eps.expand(100_000, 2, 4))[..., 0]
        spreads.append(centre.std(0))
        correlations.append(torch.corrcoef(centre.T)[0, 1].item())
    assert (spreads[1] > 1.5 * spreads[0]).all()
    assert correlations[1] == pytest.approx(0.0, abs=0.02)


def test_hidden_factor_has_the_stated_strength():
    """With many photons the shot noise is small and the spread of a fraction is that of p(zeta), zeta ~ N(0, 1), at
    s_zeta = 0.1 (again the centre exposure of the paper's pattern, which is pure background)."""
    torch.manual_seed(0)
    n, photons = 200_000, 100_000
    sim = Minflux(pattern="paper", photons=(150, 100, 120, photons))
    eps = design(sim, (0.0, 0.0), 40.0, 4)
    centre = sim.simulate(torch.zeros(n, 3), eps.float().expand(n, 1, 4))[:, 0, 0]
    zeta = torch.linspace(-8, 8, 4001, dtype=torch.float64)
    weight = torch.exp(-0.5 * zeta**2)
    weight = weight / weight.sum()
    p = sim.probabilities(torch.zeros(4001, 3, dtype=torch.float64), eps.expand(4001, 1, 4), zeta[:, None])[:, 0, 0]
    mean = (weight * p).sum()
    spread = (weight * (p - mean) ** 2).sum()  # the variance of p over the hidden factor
    expected = (weight * p * (1 - p)).sum() / photons + 0.25 / photons**2 + spread
    assert spread.item() > 0.95 * expected.item()
    assert centre.var().item() == pytest.approx(expected.item(), rel=0.03)


def test_design_rows():
    torch.manual_seed(0)
    sim = Minflux()
    ends = sim.size(torch.tensor([-1.0, 0.0, 1.0]))
    assert ends.tolist() == pytest.approx([40.0, math.sqrt(40.0 * 300.0), 300.0], rel=1e-6)
    sizes = torch.tensor([40.0, 55.0, 150.0, 300.0])
    assert torch.allclose(sim.size(sim.size_coordinate(sizes)), sizes, rtol=1e-5)
    eps = sim.sample_design(100_000, 4)
    assert eps.shape == (100_000, 4, 4)
    assert torch.allclose(eps[..., 3], torch.arange(1, 5) / 4 * torch.ones(100_000, 1))
    assert (eps[..., :2].abs() <= sim.centre_bound).all() and sim.centre_bound * SIGMA0 == pytest.approx(300.0)
    assert (eps[..., 2] >= -1).all() and (eps[..., 2] <= 1).all()
    assert torch.equal(sim.step_index(eps), torch.arange(1, 5).expand(100_000, 4))
    # centres ~ N(0, I) in units of sigma_0 (the clamp at 3.5 hardly matters), size coordinates ~ U(-1, 1)
    assert eps[..., :2].mean().item() == pytest.approx(0.0, abs=0.01)
    assert eps[..., :2].std().item() == pytest.approx(1.0, rel=0.02)
    assert eps[..., 2].mean().item() == pytest.approx(0.0, abs=0.01)
    assert eps[..., 2].std().item() == pytest.approx(1 / math.sqrt(3), rel=0.02)
    assert sim.sample_design(3, 2).shape == (3, 2, 4)
    for n_obs in (0, 5):
        with pytest.raises(ValueError):
            sim.sample_design(2, n_obs)
    with pytest.raises(ValueError, match="rounds"):
        sim.simulate(sim.sample_prior(2), torch.tensor([0.0, 0.0, 0.0, 1.25]).repeat(2, 1, 1))


def test_order_design_recentres_and_bounds():
    sim = Minflux()
    raw = torch.tensor([[[1.0, -0.5, 0.0, 9.0]]])
    first = sim.order_design(raw, None)  # from the origin, in half-diameters of 300 nm
    assert (first[0, 0, :2] * SIGMA0).tolist() == pytest.approx([150.0, -75.0], rel=1e-5)
    assert sim.size(first[0, 0, 2]).item() == pytest.approx(math.sqrt(40.0 * 300.0), rel=1e-5)
    assert first[0, 0, 3].item() == pytest.approx(0.25)
    second = sim.order_design(torch.tensor([[[-0.5, 2.0, -20.0, 0.0]]]), first)  # half-diameter 54.8 nm now
    half = math.sqrt(40.0 * 300.0) / 2
    assert (second[0, 0, :2] * SIGMA0).tolist() == pytest.approx([150.0 - 0.5 * half, -75.0 + 2 * half], rel=1e-5)
    assert sim.size(second[0, 0, 2]).item() == pytest.approx(40.0, rel=1e-4)
    assert second[0, 0, 3].item() == pytest.approx(0.5)
    far = sim.order_design(torch.tensor([[[50.0, -50.0, 20.0, 0.0]]]), second)
    assert (far[0, 0, :2] * SIGMA0).tolist() == pytest.approx([300.0, -300.0], rel=1e-5)
    assert sim.size(far[0, 0, 2]).item() == pytest.approx(300.0, rel=1e-4)
    last = sim.order_design(torch.zeros(1, 1, 4), far)
    assert torch.equal(sim.step_index(torch.cat([first, second, far, last], dim=1)), torch.tensor([[1, 2, 3, 4]]))
    with pytest.raises(ValueError, match="rounds"):
        sim.simulate(sim.sample_prior(1), sim.order_design(torch.zeros(1, 1, 4), last))  # a fifth round
    # a centre coordinate at its bound passes no gradient; the others do
    raw = torch.tensor([[[50.0, 0.1, 0.3, 0.0]]], requires_grad=True)
    sim.order_design(raw, second)[0, 0, :3].sum().backward()
    assert raw.grad[0, 0, 0] == 0 and (raw.grad[0, 0, 1:3] > 0).all() and raw.grad[0, 0, 3] == 0


@pytest.mark.parametrize("pattern", ["ring", "paper"])
def test_live_estimate_inverts_the_noise_free_fractions(pattern):
    angles = torch.linspace(0, 2 * math.pi, 13, dtype=torch.float64)[:-1]
    directions = torch.stack([angles.cos(), angles.sin()], dim=-1)
    nuisance = torch.zeros(12, 1, dtype=torch.float64)
    for background in (1e-12, 0.0064):
        sim = Minflux(pattern=pattern, background=background)
        for k, size in ((1, 300.0), (2, 150.0), (3, 90.0), (4, 40.0)):
            centre = (30.0, -20.0)
            eps = design(sim, centre, size, k, n=12)
            for fraction, tolerance in ((0.002, 0.004), (0.02, 0.04)):  # exact to first order in |d| / L
                d = fraction * size * directions  # nm
                theta = torch.cat([(d + torch.tensor(centre)) / SIGMA0, nuisance], dim=-1)
                estimate = sim.estimate_offset(sim.probabilities(theta, eps), eps)[:, 0] * SIGMA0
                assert ((estimate - d).norm(dim=-1) / d.norm(dim=-1)).max().item() < tolerance
        # the regular focus is inverted exactly without background, and a quadratic zero (small L) with it
        d = 0.3 * directions
        for k, size, tolerance in ((1, 300.0, 1e-9 if background < 1e-6 else 0.01), (4, 40.0, 0.03)):
            eps = design(sim, (0.0, 0.0), size, k, n=12)
            theta = torch.cat([d * size / SIGMA0, nuisance], dim=-1)
            estimate = sim.estimate_offset(sim.probabilities(theta, eps), eps)[:, 0] * SIGMA0
            assert ((estimate - d * size).norm(dim=-1) / (0.3 * size)).max().item() < tolerance


def test_live_estimate_of_extreme_fractions():
    """Empty positions count as half a photon and |m| is limited to the domain of the root, so a round with all its
    photons at one beam position has a finite estimate."""
    sim = Minflux()
    y = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64)
    # regular focus, L = 300 nm: y_+ / y_- = 1 / (0.5 / N) = 2 N along x and 1 along y
    gain = 1 + 0.0064 / 0.5  # 1 + 1 / SBR with h_G(150 nm) = 1 / 2
    expected = gain * 300.0**2 / (8 * LN2 * 300.0) * math.log(2 * 150) / SIGMA0
    assert sim.estimate_offset(y, design(sim, (0.0, 0.0), 300.0, 1))[0, 0].tolist() == pytest.approx([expected, 0.0])
    assert expected == pytest.approx(3.6798, abs=1e-4)
    # doughnut, L = 90 nm: the estimate saturates near the ring, on the side away from the position with the photons
    rho2 = LN2 * 90.0**2 / 360.0**2
    gain = 1 + 0.0064 / (math.e * rho2 * math.exp(-rho2))
    m = math.sqrt(0.999 * 4 / (16 * gain))
    expected = -gain * 90.0 * m / (1 + math.sqrt(0.001)) / (1 - rho2)  # nm
    estimate = sim.estimate_offset(y, design(sim, (0.0, 0.0), 90.0, 3))[0, 0] * SIGMA0
    assert estimate.tolist() == pytest.approx([expected, 0.0], rel=1e-9, abs=1e-9)
    assert -0.55 * 90.0 < expected < -0.5 * 90.0


@pytest.mark.parametrize("counts", ["gaussian", "multinomial"])
def test_scheduled_rollout_follows_the_papers_protocol(counts):
    torch.manual_seed(0)
    sim = Minflux(counts=counts)
    theta = sim.sample_prior(20_000)
    eps, y = sim.scheduled_rollout(theta)
    assert eps.shape == (20_000, 4, 4) and y.shape == (20_000, 4, 4)
    schedule = torch.tensor([300.0, 150.0, 90.0, 40.0])
    assert torch.allclose(sim.size(eps[..., 2]), schedule.expand(20_000, 4), rtol=1e-4)
    assert torch.equal(sim.step_index(eps), torch.arange(1, 5).expand(20_000, 4))
    assert torch.equal(eps[:, 0, :2], torch.zeros(20_000, 2))  # the prior mean first
    estimate = (eps[..., :2] + sim.estimate_offset(y, eps)).clamp(-sim.centre_bound, sim.centre_bound)
    assert torch.allclose(eps[:, 1:, :2], estimate[:, :-1], atol=1e-5)  # then the live estimate of the round before
    distance = ((theta[:, None, :2] - eps[..., :2]) * SIGMA0).norm(dim=-1).median(0).values
    assert distance[0] > 80 and distance[1] < 25 and distance[2] < 12 and distance[3] < 6  # nm: the pattern closes in
    error = ((theta[:, :2] - estimate[:, -1]) * SIGMA0).abs().median().item()
    assert error < 1.5  # nm per axis after the last round (about 1 nm)
    # other schedules: sizes per round, and patterns displaced from the estimate by half-diameters
    eps2, y2 = sim.scheduled_rollout(theta[:8], sizes=[300.0, 60.0], displacement=[[0.0, 0.0], [1.0, 0.0]])
    assert eps2.shape == (8, 2, 4) and y2.shape == (8, 2, 4)
    assert torch.allclose(sim.size(eps2[..., 2]), torch.tensor([300.0, 60.0]).expand(8, 2), rtol=1e-4)
    with pytest.raises(ValueError, match="sizes"):
        sim.scheduled_rollout(theta[:2], sizes=[300.0, 20.0])


def test_displaced_schedule_places_a_beam_position_on_the_estimate():
    sim = Minflux(blink_spread=0.0)
    torch.manual_seed(0)
    theta = sim.sample_prior(64)
    sizes = [300.0, 60.0, 60.0]

    def centres(simulator, second):
        torch.manual_seed(1)
        displacement = [[0.0, 0.0], second, [0.0, 0.0]]
        return simulator.scheduled_rollout(theta, sizes=sizes, displacement=displacement)[0][..., :2]

    centred, displaced = centres(sim, [0.0, 0.0]), centres(sim, [1.0, 0.0])
    assert torch.equal(centred[:, 0], displaced[:, 0])
    inside = centred[:, 1].abs().max(-1).values < sim.centre_bound - 1  # not clamped at the range
    shift = (displaced[:, 1] - centred[:, 1])[inside] * SIGMA0  # one half-diameter of the round itself: 30 nm
    assert inside.sum() > 50 and torch.allclose(shift, torch.tensor([30.0, 0.0]).expand_as(shift), atol=1e-3)
    # such a round does not update the live estimate: round 3 is centred on the estimate that round 2 was aimed at
    assert torch.allclose(displaced[inside, 2], centred[inside, 1], atol=1e-5)
    # a round displaced by less than ``hold`` does, and so does every round without the hold
    for moved in (centres(sim, [0.5, 0.0]), centres(Minflux(blink_spread=0.0, hold=math.inf), [1.0, 0.0])):
        assert ((moved[inside, 2] - centred[inside, 1]).norm(dim=-1) * SIGMA0 > 0.5).float().mean() > 0.9
    # the regular focus always updates the estimate, however far its pattern is displaced
    eps, y = sim.scheduled_rollout(theta, sizes=sizes, displacement=[[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    update = (eps[:, 0, :2] + sim.estimate_offset(y, eps)[:, 0]).clamp(-sim.centre_bound, sim.centre_bound)
    assert torch.allclose(eps[:, 1, :2], update, atol=1e-5) and (eps[:, 1, :2] != 0).any(-1).all()


def test_training_histories():
    torch.manual_seed(0)
    sim = Minflux()
    n = 40_000
    theta, eps, y = sim.training_joint(n, 4)
    assert theta.shape == (n, 3) and eps.shape == (n, 4, 4) and y.shape == (n, 4, 4)
    assert torch.isfinite(eps).all() and torch.isfinite(y).all()
    assert torch.equal(sim.step_index(eps), torch.arange(1, 5).expand(n, 4))
    assert (eps[..., :2].abs() <= sim.centre_bound).all() and (eps[..., 2].abs() <= 1 + 1e-6).all()
    size = sim.size(eps[..., 2])
    offset = (theta[:, None, :2] - eps[..., :2]) * SIGMA0  # the emitter from the pattern centre, nm
    distance = offset.norm(dim=-1)
    on_target = ((size < 60) & (distance < size / 2)).float().mean(0)  # a small pattern around the emitter
    _, free, _ = sim.sample_joint(n, 4)
    free_size = sim.size(free[..., 2])
    free_distance = ((theta[:, None, :2] - free[..., :2]) * SIGMA0).norm(dim=-1)
    free_on_target = ((free_size < 60) & (free_distance < free_size / 2)).float().mean(0)
    assert (on_target[2:] > 0.1).all() and (free_on_target < 0.01).all()  # tracked histories zoom in on the emitter
    # both kinds of late rounds are there: the emitter close to the centre in every doughnut round (about 4% of the
    # histories), and a beam position of a small last pattern on the emitter (about 5%)
    well_centred = (distance[:, 1:] < 0.3 * size[:, 1:] / 2).all(1).float().mean().item()
    from_beam = (offset[:, 3, None, :] - size[:, 3, None, None] / 2 * ring_offsets("ring")).norm(dim=-1).min(-1).values
    on_beam = ((from_beam < 0.3 * size[:, 3] / 2) & (size[:, 3] < 60)).float().mean().item()
    assert well_centred > 0.03 and on_beam > 0.04
    # the first design cannot know the emitter; later ones follow it through the observations
    first = torch.corrcoef(torch.stack([theta[:, 0], eps[:, 0, 0]]))[0, 1].item()
    later = torch.corrcoef(torch.stack([theta[:, 0], eps[:, 3, 0]]))[0, 1].item()
    assert first == pytest.approx(0.0, abs=0.02) and later > 0.5
    assert sim.training_joint(5, 2)[1].shape == (5, 2, 4)


def test_tracked_histories_have_the_documented_displacements_and_sizes(monkeypatch):
    """Round k is displaced by jitter (u u_k)^2 N(0, I) of its half-diameters, u per history and u_k per round, and
    has the reference size times size_spread^U(-1, 1). With fractions that say "centred" the displacement is the
    step from the previous centre."""
    torch.manual_seed(0)
    n = 100_000
    sim = Minflux(free_fraction=0.0, probe_fraction=0.0, hold=math.inf, centre_max=1e6)  # no clamp, no held round
    monkeypatch.setattr(sim, "simulate", uninformative)
    _, eps, _ = sim.training_joint(n, 4)
    size = sim.size(eps[..., 2])
    previous = torch.cat([torch.zeros(n, 1, 2), eps[:, :-1, :2]], dim=1)
    step = ((eps[..., :2] - previous) / (size[..., None] / (2 * SIGMA0))).abs()[..., 0]  # |d_x| per round, (n, 4)
    assert step.mean().item() == pytest.approx(math.sqrt(2 / math.pi) / 9, rel=0.03)  # E[u^2] E[u_k^2] E|z|
    pairs = [(step[:, j] * step[:, k]).mean() / (step[:, j].mean() * step[:, k].mean())
             for j in range(4) for k in range(j)]
    assert torch.stack(pairs).mean().item() == pytest.approx(9 / 5, rel=0.04)  # the shared u: E[u^4] / E[u^2]^2
    reference = torch.tensor([300.0, 150.0, 90.0, 40.0])
    assert (size >= (reference / 4).clamp_min(40.0) - 1e-3).all()
    assert (size <= (reference * 4).clamp_max(300.0) + 1e-3).all()
    assert size[:, 2].median().item() == pytest.approx(90.0, rel=0.03)  # log-uniform around the reference size
    assert (size[:, 1] > 299.9).float().mean().item() == pytest.approx(0.25, abs=0.01)  # 150 * 4^U(-1, 1) >= 300


@pytest.mark.parametrize("pattern", ["ring", "paper"])
def test_probe_rounds_put_a_ring_position_on_the_estimate(monkeypatch, pattern):
    """Without jitter and with fractions that say "centred" the live estimate stays at the origin: every centre is
    the origin or, in a probe round, minus a ring offset times the half-diameter, and probe rounds do not move the
    estimate."""
    n = 100_000

    def centres(**settings):
        sim = Minflux(pattern=pattern, free_fraction=0.0, jitter=0.0, **settings)
        monkeypatch.setattr(sim, "simulate", uninformative)
        torch.manual_seed(0)
        _, eps, _ = sim.training_joint(n, 4)
        return eps[..., :2], eps[..., :2] / (sim.size(eps[..., 2:3]) / (2 * SIGMA0))  # and in half-diameters

    held, shift = centres()
    radius = shift.norm(dim=-1)
    probe = radius > 0.5
    assert torch.allclose(radius[probe], torch.ones(())) and (radius[~probe] == 0).all()
    assert not probe[:, 0].any()  # the regular focus is never a probe round
    assert probe[:, 1:].float().mean(0).tolist() == pytest.approx([0.15] * 3, abs=0.005)
    ring = ring_offsets(pattern)
    which = (shift[probe][:, None, :] + ring).norm(dim=-1).argmin(-1)  # the ring position put on the estimate
    assert (shift[probe] + ring[which]).abs().max() < 1e-5
    share = torch.bincount(which, minlength=len(ring)) / len(which)
    assert share.tolist() == pytest.approx([1 / len(ring)] * len(ring), abs=0.01)
    # without the hold the round after a probe round is centred on the probe round's centre instead
    moving, _ = centres(hold=math.inf)
    after = probe[:, 1] & ~probe[:, 2]  # a probe in round 2, none in round 3
    assert after.sum() > 1000 and torch.equal(moving[after, 2], moving[after, 1]) and (held[after, 2] == 0).all()


def test_free_histories_are_the_stated_share_of_the_training_histories(monkeypatch):
    """A share ``free_fraction`` of the histories has the designs of ``sample_design`` in every round. With fractions
    that say "centred", no jitter and no probe rounds, every other centre is the origin."""
    torch.manual_seed(0)
    n = 100_000
    sim = Minflux(jitter=0.0, probe_fraction=0.0)
    monkeypatch.setattr(sim, "simulate", uninformative)
    _, eps, _ = sim.training_joint(n, 4)
    moved = (eps[..., :2] != 0).any(-1)  # (n, 4): rounds with a centre off the origin
    free = moved[:, 0]
    assert free.float().mean().item() == pytest.approx(0.25, abs=0.01)
    assert moved[free].all() and not moved[~free].any()  # whole histories, never single rounds
    centres, coordinates = eps[free][..., :2], eps[free][..., 2]
    assert centres.mean((0, 2)).tolist() == pytest.approx([0.0] * 4, abs=0.02)  # N(0, I) centres in every round
    assert centres.std((0, 2)).tolist() == pytest.approx([1.0] * 4, rel=0.02)
    assert (coordinates.abs() <= 1).all()  # and U(-1, 1) size coordinates
    assert coordinates.std(0).tolist() == pytest.approx([1 / math.sqrt(3)] * 4, rel=0.02)


def test_training_designs_see_the_emitter_only_through_the_observations(monkeypatch):
    """With observations that do not depend on the emitter, the same random numbers give the same designs for any
    emitters: a design is a function of the earlier observations and independent noise alone, as a policy's is."""
    sim = Minflux()
    prior = sim.sample_prior

    def histories(fractions, transform):
        monkeypatch.setattr(sim, "simulate", lambda theta, eps: torch.tensor(fractions).expand(len(theta), 1, 4))
        monkeypatch.setattr(sim, "sample_prior", lambda n, device=None: transform(prior(n, device)))
        torch.manual_seed(0)
        theta, eps, _ = sim.training_joint(4096, 4)
        return theta, eps

    fractions = (0.4, 0.3, 0.2, 0.1)
    theta, designs = histories(fractions, lambda t: t)
    for transform in (lambda t: t + 5.0, lambda t: -3.0 * t[:, [1, 0, 2]]):
        other, same = histories(fractions, transform)
        assert not torch.allclose(other, theta) and torch.equal(same, designs)
    # and they do follow the observations: other fractions move every round after the first
    _, moved = histories((0.1, 0.2, 0.3, 0.4), lambda t: t)
    assert torch.equal(moved[:, 0], designs[:, 0])
    changed = ((moved[:, 1:, :2] - designs[:, 1:, :2]).abs().amax((1, 2)) > 0.01).float().mean().item()
    assert changed == pytest.approx(0.75, abs=0.04)  # the tracked ones (the free ones never look at the observations)


def test_reference_likelihood_of_the_relaxed_counts():
    torch.manual_seed(0)
    plain = Minflux(blink_spread=0.0)
    theta, eps, y = plain.training_joint(32, 4)
    p = plain.probabilities(theta.double(), eps.double())
    n = torch.tensor(PHOTONS, dtype=torch.float64)[:, None, None]
    cov = (multinomial_covariance(p, n) + (torch.eye(4, dtype=torch.float64) - 0.25) / (3 * n**2))[..., :3, :3]
    normal = torch.distributions.MultivariateNormal(p[..., :3], covariance_matrix=cov)
    expected = normal.log_prob(y.double()[..., :3]).sum(-1)
    assert torch.allclose(plain.reference_log_likelihood(theta, eps, y), expected, rtol=1e-9, atol=1e-9)
    # with the hidden factor: its integral, here against the trapezoidal rule on a fine grid of zeta
    sim = Minflux()
    theta, eps, y = sim.training_joint(8, 4)
    value = sim.reference_log_likelihood(theta, eps, y)
    assert value.shape == (8,) and value.dtype == torch.float64
    zeta = torch.linspace(-8, 8, 1601, dtype=torch.float64)
    log_weight = -0.5 * zeta**2 - 0.5 * math.log(2 * math.pi) + math.log(16 / 1600)
    log_weight[[0, -1]] -= LN2
    wide = [t.double().repeat_interleave(len(zeta), 0) for t in (theta, eps, y)]  # every history at every node
    p = sim.probabilities(wide[0], wide[1], zeta.repeat(8)[:, None].expand(-1, 4))
    photons = torch.tensor(PHOTONS, dtype=torch.float64).expand(len(p), 4)
    density = sim._log_density(wide[2], p, photons).reshape(8, len(zeta), 4)  # per history, node and round
    grid = torch.logsumexp(density + log_weight[:, None], dim=1).sum(-1)
    assert torch.allclose(value, grid, rtol=0, atol=1e-9)
    assert (value - plain.reference_log_likelihood(theta, eps, y)).abs().max() > 1e-3  # the factor matters


def test_reference_likelihood_of_the_exact_counts_sums_to_one():
    sim = Minflux(counts="multinomial", photons=(3, 3, 3, 3))
    theta = torch.tensor([[0.1, -0.2, 0.4]])
    for k in (1, 3):
        eps = design(sim, (20.0, 0.0), 80.0, k).float()
        outcomes = [c for c in itertools.product(range(4), repeat=4) if sum(c) == 3]
        y = torch.tensor(outcomes, dtype=torch.float32)[:, None, :] / 3
        log_prob = sim.reference_log_likelihood(theta.expand(len(y), 3), eps.expand(len(y), 1, 4), y)
        assert len(outcomes) == 20 and log_prob.exp().sum().item() == pytest.approx(1.0, abs=1e-10)
    y = sim.simulate(theta.expand(50, 3), eps.expand(50, 1, 4))
    assert torch.isfinite(sim.reference_log_likelihood(theta.expand(50, 3), eps.expand(50, 1, 4), y)).all()
    # anything but counts / N is rejected: relaxed fractions, a negative count, a wrong total
    relaxed = Minflux().simulate(theta, eps)
    for bad in (relaxed, torch.tensor([[[4 / 3, -1 / 3, 0.0, 0.0]]]), torch.tensor([[[2 / 3, 0.0, 0.0, 0.0]]])):
        with pytest.raises(ValueError, match="counts"):
            sim.reference_log_likelihood(theta, eps, bad)


def test_reference_likelihood_reads_float32_fractions_of_many_photons():
    """Fractions in float32 are counts / N_k only to about 3e-8 N_k counts; the check of the counts allows for it."""
    torch.manual_seed(0)
    photons = 100_000
    sim = Minflux(counts="multinomial", photons=(150, 100, 120, photons))
    theta = sim.sample_prior(256)
    eps, y = sim.scheduled_rollout(theta)
    scaled = y[:, 3].double() * photons
    assert y.dtype == torch.float32 and (scaled - scaled.round()).abs().max() > 1e-3  # not counts / N in float64
    value = sim.reference_log_likelihood(theta, eps, y)
    n = torch.tensor(sim.photons, dtype=torch.float64)[:, None]
    exact = (y.double() * n).round() / n  # the same counts as float64 fractions
    assert torch.isfinite(value).all() and torch.equal(value, sim.reference_log_likelihood(theta, eps, exact))
    for dtype in (torch.float32, torch.float64):  # a tenth of a count off is still rejected
        bad = exact.to(dtype)
        bad[0, 3, 0] += 0.1 / photons
        bad[0, 3, 1] -= 0.1 / photons
        with pytest.raises(ValueError, match="counts"):
            sim.reference_log_likelihood(theta, eps, bad)


def test_policy_rollout_stays_in_range_and_is_differentiable():
    torch.manual_seed(0)
    sim = Minflux()
    encoder = HistoryEncoder(sim.y_dim, sim.eps_dim, hidden_dims=[8], embed_dim=4)
    policy = Policy(encoder, sim.eps_dim, [8])
    with torch.no_grad():  # large raw outputs, so that the bounds matter
        [m for m in policy.net.modules() if isinstance(m, torch.nn.Linear)][-1].bias.fill_(3.0)
    h, eps, y = rollout(policy, encoder, sim, sim.sample_prior(6), 4, return_data=True)
    assert eps.shape == (6, 4, 4) and y.shape == (6, 4, 4)
    assert torch.allclose(eps[..., 3], torch.arange(1, 5) / 4 * torch.ones(6, 1))
    assert (eps[..., :2].abs() <= sim.centre_bound).all() and (eps[..., 2].abs() < 1).all()
    assert (eps[:, -1, :2].abs() == sim.centre_bound).all()  # shifts of 3 half-diameters per round reach the range
    h.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.net.parameters())
    with pytest.raises(ValueError, match="rounds"):
        rollout(policy, encoder, sim, sim.sample_prior(2), 5)


def test_designs_get_gradients_through_the_relaxed_counts():
    torch.manual_seed(0)
    sim = Minflux()
    theta = sim.sample_prior(16)
    eps = sim.sample_design(16, 4)
    eps[..., :2] = theta[:, None, :2] + 0.1 * torch.randn(16, 4, 2)
    eps.requires_grad_()
    sim.simulate(theta, eps)[..., 0].sum().backward()
    assert torch.isfinite(eps.grad).all() and (eps.grad[..., :3].abs().sum(-1) > 0).all()
    assert (eps.grad[..., 3] == 0).all()  # the round is not a continuous design


def test_build_and_interface():
    sim = build_sim({"simulator": "minflux", "pattern": "paper", "counts": "multinomial"})
    assert isinstance(sim, Minflux) and isinstance(sim, Simulator)
    assert sim.pattern == "paper" and sim.counts == "multinomial"
    default = build_sim({"simulator": "minflux", "pattern": None})  # settings left out: the simulator's defaults
    assert (default.pattern, default.counts) == ("ring", "gaussian")
    assert (sim.dim, sim.eps_dim, sim.y_dim, sim.n_steps, sim.design_box) == (3, 4, 4, 4, None)
    assert (sim.beams, sim.photons, sim.reference_sizes) == (("G", "D", "D", "D"), PHOTONS, (300.0, 150.0, 90.0, 40.0))
    assert not hasattr(sim, "log_likelihood")  # implicit: the pipeline must not use a likelihood
    # what train_policy.py asks of a simulator: order_design bounds the designs; exact counts carry no gradient
    assert sim.bounds_designs and not sim.design_gradient and Minflux().design_gradient
    assert Simulator.design_gradient and not Simulator.bounds_designs  # the defaults of the other simulators
    theta, eps, y = sim.training_joint(5, 3, "cpu")
    assert theta.shape == (5, 3) and eps.shape == (5, 3, 4) and y.shape == (5, 3, 4)
    for bad in ({"pattern": "square"}, {"counts": "poisson"}, {"photons": (150, 100)}, {"beams": ("G", "D", "D", "X")},
                {"size_range": (40.0, 500.0)}, {"reference_sizes": (300.0, 150.0, 90.0, 20.0)}, {"n_quad": 400}):
        with pytest.raises(ValueError):
            Minflux(**bad)


def script(name: str):
    return runpy.run_path(str(ROOT / name))["main"]


def train_tiny_flow(tmp_path, name="flow", **settings) -> Path:
    """A flow of runs/configs/minflux/flow_attn.yaml at toy size, trained for two steps on the CPU."""
    flow = yaml.safe_load((ROOT / "runs/configs/minflux/flow_attn.yaml").read_text())
    flow.update(
        out=str(tmp_path / f"{name}.pt"), prior_epochs=1, epochs=1, steps_per_epoch=2, batch=8, hidden_dims=[8],
        guidance_hidden_dims=[8], enc_hidden_dims=[8], embed_dim=8, attn_layers=1, attn_heads=2, attn_ff_dim=8,
        normalization_samples=16, ckpt_every=None, save_epochs=None, device="cpu", sim_device="cpu", **settings,
    )
    (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(flow))
    script("runs/scripts/training/train_flow.py")(["--config", str(tmp_path / f"{name}.yaml")])
    return tmp_path / f"{name}.pt"


def tiny_policy_config(tmp_path, flow, name="policy_jbound.yaml", **settings) -> Path:
    """A policy config of runs/configs/minflux at toy size, on the flow checkpoint ``flow``."""
    policy = yaml.safe_load((ROOT / "runs/configs/minflux" / name).read_text())
    policy.update(
        flow_ckpt=str(flow), out=str(tmp_path / "policy.pt"), log_csv=str(tmp_path / "log.csv"),
        eval_csv=str(tmp_path / "eval.csv"), epochs=1, steps_per_epoch=2, batch=8, n_tau=2, policy_hidden_dims=[8],
        policy_enc_hidden_dims=[8], ckpt_every=1, eval_every=1, eval_batch=16, eval_n_tau=2, device="cpu", **settings,
    )
    (tmp_path / "policy.yaml").write_text(yaml.safe_dump(policy))
    return tmp_path / "policy.yaml"


@pytest.mark.parametrize("no_weighting", [False, True])
def test_flow_policy_and_evaluation_scripts_run_on_minflux(tmp_path, no_weighting):
    flow = train_tiny_flow(tmp_path)
    name = "policy_jadai.yaml" if no_weighting else "policy_jbound.yaml"
    settings = yaml.safe_load((ROOT / "runs/configs/minflux" / name).read_text())
    assert settings["no_weighting"] is no_weighting and settings["design_bound"] is None
    script("runs/scripts/training/train_policy.py")(["--config", str(tiny_policy_config(tmp_path, flow, name))])
    saved = torch.load(tmp_path / "policy.pt", weights_only=False)
    assert all(torch.isfinite(v).all() for v in saved["policy"].values())
    config = saved["config"]  # the policy records the experiment it was trained on
    assert (config["simulator"], config["pattern"], config["counts"]) == ("minflux", "ring", "gaussian")
    assert (tmp_path / "policy_best.pt").exists()
    rows = list(csv.DictReader((tmp_path / "eval.csv").open()))
    assert [r["epoch"] for r in rows] == ["0", "1"] and all(math.isfinite(float(r["j_bound"])) for r in rows)
    # the trained policy scored by a posterior fine-tuned on its own rollouts
    evaluation = yaml.safe_load((ROOT / "runs/configs/minflux/eval_policy_finetuned.yaml").read_text())
    assert evaluation["eval_metrics"] == ["j_bound"] and evaluation["Q"] == 4
    evaluation.update(
        policies=[str(tmp_path / "policy.pt")], init_flow=str(flow), pretrain_steps=2, finetune_steps=4,
        random_fraction=0.25, batch=8, log_every=2, eval_every=2, eval_batch=16, eval_repeats=2, eval_n_tau=2,
        out_dir=str(tmp_path / "out"), save_flows=False, device="cpu",
    )
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(evaluation))
    script("runs/scripts/evaluation/eval_policy_finetuned.py")(["--config", str(tmp_path / "eval.yaml")])
    metrics = json.loads((tmp_path / "out/results.json").read_text())["results"]["0_policy"]["metrics"]
    assert set(metrics) == {"j_bound"} and all(math.isfinite(v) for v in metrics["j_bound"].values())


@pytest.mark.parametrize(("flow_settings", "policy_settings", "message"), [
    ({"counts": "multinomial"}, {}, "gradient"),  # exact counts cannot train a policy
    ({}, {"design_bound": 1.0, "bound_type": "coord"}, "design_bound"),  # would cut the size range to 51-236 nm
])
def test_policy_script_rejects_runs_that_cannot_work(tmp_path, flow_settings, policy_settings, message):
    flow = train_tiny_flow(tmp_path, **flow_settings)
    config = tiny_policy_config(tmp_path, flow, **policy_settings)
    with pytest.raises(ConfigError, match=message):
        script("runs/scripts/training/train_policy.py")(["--config", str(config)])
    for left_behind in ("policy.pt", "policy_best.pt", "eval.csv"):  # rejected before the first evaluation
        assert not (tmp_path / left_behind).exists()


def test_evaluation_rejects_a_policy_of_another_pattern(capsys):
    check = runpy.run_path(str(ROOT / "runs/scripts/evaluation/eval_policy_finetuned.py"))["check_simulator"]
    flow = {"simulator": "minflux", "pattern": "paper", "counts": "multinomial"}
    sim = build_sim(flow)
    with pytest.raises(ConfigError, match="pattern"):
        check("policy.pt", {"simulator": "minflux", "pattern": "ring", "counts": "multinomial"}, flow, sim)
    check("policy.pt", {"simulator": "minflux"}, flow, sim)  # an older checkpoint without the settings
    assert capsys.readouterr().out == ""
    # a policy trained on relaxed counts may be scored on the counts themselves, with a note
    trained_on_relaxed = {"simulator": "minflux", "pattern": "paper", "counts": "gaussian"}
    check("policy.pt", trained_on_relaxed, flow, sim)
    assert "counts" in capsys.readouterr().out
    check("policy.pt", trained_on_relaxed, flow, sim, note=False)
    # a flow config without the settings has the simulator's defaults; the policy is compared with those
    bare = {"simulator": "minflux"}
    check("policy.pt", {"simulator": "minflux", "pattern": "ring", "counts": "gaussian"}, bare, build_sim(bare))
    assert capsys.readouterr().out == ""
    with pytest.raises(ConfigError, match="pattern"):
        check("policy.pt", trained_on_relaxed, bare, build_sim(bare))


def test_evaluation_checks_every_policy_before_it_trains(tmp_path):
    flow = train_tiny_flow(tmp_path, pattern="paper")
    for pattern in ("paper", "ring"):  # the second policy is of another pattern
        torch.save({"config": {"simulator": "minflux", "pattern": pattern, "counts": "gaussian"}},
                   tmp_path / f"{pattern}.pt")
    evaluation = yaml.safe_load((ROOT / "runs/configs/minflux/eval_policy_finetuned.yaml").read_text())
    evaluation.update(
        policies=[str(tmp_path / "paper.pt"), str(tmp_path / "ring.pt")], init_flow=str(flow), pretrain_steps=2,
        finetune_steps=2, batch=8, log_every=2, eval_every=2, eval_batch=16, eval_repeats=2, eval_n_tau=2,
        out_dir=str(tmp_path / "out"), save_flows=True, device="cpu",
    )
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(evaluation))
    with pytest.raises(ConfigError, match="pattern"):
        script("runs/scripts/evaluation/eval_policy_finetuned.py")(["--config", str(tmp_path / "eval.yaml")])
    assert not (tmp_path / "out/flow_pretrained.pt").exists()  # rejected before the pre-training


def test_flow_config_allows_at_most_four_rounds(tmp_path):
    settings = yaml.safe_load((ROOT / "runs/configs/minflux/flow_attn.yaml").read_text())
    assert load_config(ROOT / "runs/configs/minflux/flow_attn.yaml", FlowSettings).Q == 4
    for rounds in (0, 5):
        (tmp_path / "flow.yaml").write_text(yaml.safe_dump({**settings, "Q": rounds}))
        with pytest.raises(ConfigError, match="Q"):
            load_config(tmp_path / "flow.yaml", FlowSettings)
