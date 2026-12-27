"""Iterative MINFLUX localisation of one emitter, adapted from Gwosch et al. 2020 (Nat. Methods 17, 217-224).

The paper localises a fluorescent molecule in rounds: an excitation beam is placed at four positions around the
current position estimate, the detected photons are counted per position, then the pattern is re-centred and shrunk.
Its simulation of the scheme (Fig. 1e-f; published Supplementary Tab. S2, row "Simulations Fig. 1") fixes the K = 4
rounds used here:
    round           1               2          3          4
    beam            regular focus   doughnut   doughnut   doughnut
    photons N_k     150             100        120        230
    pattern size    300             150        90         40      nm  (the paper's fixed schedule; here the design)

Parameters, held fixed during an episode: emitter position x (nm) and background level beta,
    theta = (z_1, z_2, z_b) ~ N(0, I),   x = sigma_0 (z_1, z_2),   beta = beta_0 exp(s_b z_b),
with sigma_0 = 200 / (2 sqrt(2 ln 2)) = 84.9 nm (the paper's activation spot of 200 nm FWHM, Fig. 1e), beta_0 = 0.0064
and s_b = 0.5. beta is the background count rate of one exposure relative to the signal at the beam's maximum.
beta_0 reproduces the median signal-to-background ratio of 4.2 of the paper's 2D Nup96-SNAP images (Supplementary
Fig. 5; five rounds, the last with a 50 nm pattern), read as that of an emitter at the centre of a 50 nm pattern of
the paper's doughnut rounds, with SBR = sum of signal rates / sum of background rates (Supplementary Note iv). At
beta_0 a centred emitter in a 40 nm pattern, the last round of the schedule above, has SBR 2.7 ("paper") or 3.6
("ring"). s_b is our reading of the width of that histogram. The log-normal form is our choice.

Design of round k: the pattern centre c_k (|c_k| <= 300 nm per axis) and diameter L_k in [40, 300] nm. The beam is
placed at r_{k,i} = c_k + (L_k / 2) e_i, i = 1..4. ``pattern``:
- "ring" (default): e = (1, 0), (0, 1), (-1, 0), (0, -1) in every round. This is the paper's pattern for the regular
  focus (round 1). In the doughnut rounds it replaces the paper's pattern, so that no exposure sits at the centre.
- "paper": the doughnut rounds use the paper's pattern, the centre and three positions on the ring (at 90, 210 and
  330 degrees; the orientation is our choice). For a centred emitter the centre exposure costs a few percent of
  position information (2.5% in the Cramer-Rao bound at L = 50 nm), but it measures the background. Without it a
  round hardly separates the background from the emitter's distance to the centre, which is what "ring" is for.

Observation of round k (Balzarotti et al. 2017, Supplementary eqs. S3, S4, S16, S18, S27 in the numbering of
arXiv:1611.03401; Gwosch et al., Supplementary Notes i-iv), with r the distance of the emitter from a beam position:
    regular focus   h_G(r) = exp(-4 ln2 r^2 / w_G^2),                        w_G = 300 nm
    doughnut        h_D(r) = e rho^2 exp(-rho^2),  rho^2 = 4 ln2 r^2 / w_D^2,  w_D = 360 nm    (both have maximum 1)
    beta_k = beta exp(s_zeta zeta_k),   zeta_k ~ N(0, 1) independent per round,   s_zeta = 0.1
    p_{k,i} = (h(|x - r_{k,i}|) + beta_k) / sum_j (h(|x - r_{k,j}|) + beta_k)
    n_k | theta, zeta_k ~ Multinomial(N_k, p_k),   y_k = n_k / N_k     (the fractions of the four positions)
zeta_k stands for blinking, which changes the emitter's brightness, and with it the background relative to the
signal, from round to round. The paper's simulation has no blinking (and no background); the factor and its strength
are ours: a two-state emitter with the on and off times of the paper's trace analysis (1 ms and 0.1 ms) has a
relative brightness spread of 0.06 to 0.09 over a round at the count rate of the paper's images (about 50 kHz; 0.09
to 0.13 at 100 kHz), and s_zeta = 0.1 is our choice in that range. zeta_k is never observed, so the likelihood of a
round is an integral over zeta_k without closed form and the simulator has no ``log_likelihood``.
``reference_log_likelihood`` evaluates that integral by quadrature, for reference values only.

``counts``: "gaussian" (default) replaces the counts by a Gaussian relaxation, which is differentiable in the design:
y_k = p_k + noise with the covariance of the multinomial fractions, (diag(p_k) - p_k p_k^T) / N_k, plus a variance of
1 / (4 N_k^2) per position within the plane sum(y) = 1. The added term is our choice (three times the rounding
variance 1 / (12 N_k^2)). With it the Fisher information about the position at unknown background, the case of this
task, stays within about 1% of the multinomial's for an emitter inside the pattern, and that about log beta within
about 12% at the median background (between -3% and +12%). What a nearly empty position tells (N_k p << 1) is
understated: the information about log beta by about 20% at z_b = -2 for a 150 nm pattern with a zero on the emitter,
and by up to 37% for a 300 nm one. The fractions sum to one and may be slightly negative. "multinomial" draws the
counts themselves. They carry no gradient, so no policy can be trained on them (``design_gradient`` is False, and a
design that requires a gradient is an error); they serve for baselines and for checking results obtained with the
relaxation.

Design rows are eps = (c_x / sigma_0, c_y / sigma_0, l, k / K): the centre in units of the prior standard deviation
(the emitter is at theta_{1:2} in the same units), the size coordinate l in [-1, 1] with
L = L_min (L_max / L_min)^((1 + l) / 2) (``size``, ``size_coordinate``; 40 * 7.5^((1 + l) / 2) nm by default) and the
round, which fixes beam and photon number. Histories of n rounds are always rounds 1..n. ``order_design`` turns the
policy's raw output u (its first three coordinates; the fourth is unused) into the next row from the previous one:
c_k = clamp(c_{k-1} + L_{k-1} / (2 sigma_0) (u_1, u_2)), a shift in units of the previous half-diameter (first round:
from the origin, with L_0 = L_max), and l_k = tanh(u_3). The bounds are applied here (``bounds_designs``), so
policies are trained with ``design_bound: null``. A centre coordinate at its bound passes no gradient.

Random designs. ``sample_design``: centres ~ N(0, I) (clamped) and log-uniform sizes, independent of the emitter.
``training_joint`` (flow training) mixes such histories (share ``free_fraction``) with tracked ones, which follow the
paper's protocol with random changes. Round k of a tracked history has the size
reference size * ``size_spread``^U(-1, 1), clipped to the range, and is centred on the live position estimate (the
prior mean in round 1; afterwards ``estimate_offset`` of the counts of an earlier round), displaced by
``jitter`` (u u_k)^2 N(0, I) half-diameters of round k (L_k / 2), with u ~ U(0, 1) per history and u_k ~ U(0, 1) per
round: from closely tracked histories to strongly perturbed ones. A share ``probe_fraction`` of the doughnut rounds is
displaced by one more half-diameter, opposite to a random ring position, which puts that beam position (the
doughnut's zero) on the estimate: such a round measures the background. The live estimate is that of the latest
round, except that a doughnut round displaced by more than ``hold`` half-diameters leaves it unchanged (with the
emitter near the ring or outside it, the estimate of a single round is poor). All these designs depend on the emitter
only through the earlier observations, as a policy's do, so the posterior given such a history is proportional to the
prior times the rounds' likelihoods, as for fixed designs. Without them a small pattern would almost never lie on the
emitter in training. ``scheduled_rollout`` runs a fixed schedule of sizes and displacements with the same
re-centring (default: the paper's schedule, centred), e.g. as a baseline. With relaxed counts the estimate of round 1
has heavier tails than with the counts themselves, so more emitters end outside the last pattern of that schedule
(1.2% against 0.6%; "paper": 1.9% against 1.2%); the median errors are the same. Displacements are in half-diameters
of the round itself, the policy's shifts in ``order_design`` in those of the previous round.

Differences from the paper. Its simulation has no background and a fixed schedule; here the background is unknown and
the schedule is the design. "ring" drops the doughnut's centre exposure. The regular focus has the 300 nm FWHM of the
paper's live estimator. The doughnut is the analytic one of Balzarotti et al. with the width parameter w_D = 360 nm,
the FWHM in the prefactor of the paper's doughnut estimator (whose coefficients were fitted to a measured doughnut).
The paper's simulation used a Gaussian focus of 330 nm FWHM and a measured doughnut. The hidden factor is our model
of blinking. The live estimator
is a closed-form stand-in for the paper's: theirs is numerically optimised for the doughnut and scaled by 0.8 for the
regular focus (Tab. S2), a factor left out here because the unscaled estimate tracks better in this model. The
paper's final position estimate is a maximum-likelihood fit; here the posterior takes its place.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from flow_bed.simulators.base import Simulator

PATTERNS = ("ring", "paper")
COUNTS = ("gaussian", "multinomial")
LN2 = math.log(2.0)
RING = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))  # unit offsets of the four ring positions
TRIANGLE = ((0.0, 0.0), (0.0, 1.0), (-math.sqrt(0.75), -0.5), (math.sqrt(0.75), -0.5))  # centre + 90, 210, 330 deg


class Minflux(Simulator):
    bounds_designs = True  # order_design keeps centre and size in range for any raw policy output

    def __init__(
        self,
        pattern: str = "ring",
        counts: str = "gaussian",
        beams: tuple[str, ...] = ("G", "D", "D", "D"),  # G: regular focus, D: doughnut
        photons: tuple[int, ...] = (150, 100, 120, 230),
        reference_sizes: tuple[float, ...] = (300.0, 150.0, 90.0, 40.0),  # nm, the paper's schedule
        activation_fwhm: float = 200.0,  # nm; the position prior is the Gaussian of this FWHM
        background: float = 0.0064,
        background_spread: float = 0.5,
        blink_spread: float = 0.1,
        fwhm_regular: float = 300.0,
        fwhm_doughnut: float = 360.0,
        size_range: tuple[float, float] = (40.0, 300.0),
        centre_max: float = 300.0,
        free_fraction: float = 0.25,  # training_joint: share of histories with the designs of sample_design
        size_spread: float = 4.0,  # tracked histories: sizes within this factor of the reference sizes
        jitter: float = 1.0,  # their largest displacement scale, in half-diameters
        probe_fraction: float = 0.15,  # their share of doughnut rounds with a ring position on the estimate
        hold: float = 0.75,  # doughnut rounds displaced by more half-diameters do not update the live estimate
        n_quad: int = 16,
    ):
        if pattern not in PATTERNS:
            raise ValueError(f"pattern must be one of {PATTERNS}, not {pattern!r}")
        if counts not in COUNTS:
            raise ValueError(f"counts must be one of {COUNTS}, not {counts!r}")
        if not len(beams) == len(photons) == len(reference_sizes) or any(b not in ("G", "D") for b in beams):
            raise ValueError("beams ('G' or 'D'), photons and reference_sizes need one entry per round")
        if background <= 0:  # without background z_b has no effect, and a count probability of 0 has no gradient
            raise ValueError("background must be positive")
        lo, hi = size_range
        if not 0 < lo < hi < fwhm_doughnut / math.sqrt(LN2):
            raise ValueError("size_range must satisfy 0 < min < max < the doughnut's crest diameter w_D / sqrt(ln 2)")
        if any(not lo <= s <= hi for s in reference_sizes):
            raise ValueError("reference_sizes must lie in size_range")
        self.dim, self.eps_dim, self.y_dim = 3, 4, 4
        self.pattern, self.counts = pattern, counts
        self.design_gradient = counts == "gaussian"  # the counts themselves carry no gradient
        # the rounds: beam, photon number and the paper's pattern size (nm)
        self.beams, self.photons, self.reference_sizes = tuple(beams), tuple(photons), tuple(reference_sizes)
        self.n_steps = len(beams)
        self.position_std = activation_fwhm / (2 * math.sqrt(2 * LN2))  # sigma_0 in nm
        self.background, self.background_spread, self.blink_spread = background, background_spread, blink_spread
        self.fwhm_regular, self.fwhm_doughnut = fwhm_regular, fwhm_doughnut
        self.size_range = (lo, hi)
        self.centre_bound = centre_max / self.position_std  # in units of sigma_0, as the design rows
        self.free_fraction, self.size_spread, self.jitter = free_fraction, size_spread, jitter
        self.probe_fraction, self.hold = probe_fraction, hold
        self._doughnut = torch.tensor([b == "D" for b in beams])
        self._photons = torch.tensor(photons, dtype=torch.float32)
        self._ring = torch.tensor(RING, dtype=torch.float64)
        self._doughnut_offsets = torch.tensor(TRIANGLE if pattern == "paper" else RING, dtype=torch.float64)
        self._doughnut_ring = self._doughnut_offsets[self._doughnut_offsets.norm(dim=-1) > 0]  # without the centre
        # beam positions on the ring per round: 4, or 3 in the paper's doughnut rounds
        self._ring_count = torch.where(self._doughnut, float(len(self._doughnut_ring)), 4.0)
        with np.errstate(all="ignore"):
            nodes, weights = np.polynomial.hermite_e.hermegauss(n_quad)  # for N(0, 1): weights / sqrt(2 pi)
        if not np.isfinite(weights).all():  # numpy's rule breaks down between 360 and 400 nodes
            raise ValueError(f"n_quad = {n_quad} is too large for numpy's Gauss-Hermite rule")
        self._quadrature = (
            torch.tensor(nodes, dtype=torch.float64),
            torch.log(torch.tensor(weights, dtype=torch.float64)) - 0.5 * math.log(2 * math.pi),
        )

    # parameters and prior
    def params(self, theta: Tensor) -> tuple[Tensor, Tensor]:
        """Standardised theta (B, 3) -> emitter position x (B, 2) in nm and background level beta (B,)."""
        return self.position_std * theta[:, :2], self.background * torch.exp(self.background_spread * theta[:, 2])

    def sample_prior(self, n: int, device=None) -> Tensor:
        """theta ~ N(0, I), shape (n, 3)."""
        return torch.randn(n, self.dim, device=device)

    # designs
    def size(self, coordinate: Tensor) -> Tensor:
        """Size coordinate l in [-1, 1] -> pattern diameter L in nm, log-linear between the ends of ``size_range``:
        L = L_min (L_max / L_min)^((1 + l) / 2)."""
        lo, hi = self.size_range
        return lo * torch.exp(0.5 * (1 + coordinate) * math.log(hi / lo))

    def size_coordinate(self, size: Tensor) -> Tensor:
        """Pattern diameter L in nm -> size coordinate l (the inverse of ``size``)."""
        lo, hi = self.size_range
        return 2 * torch.log(size / lo) / math.log(hi / lo) - 1

    def step_index(self, eps: Tensor) -> Tensor:
        """Design rows (B, n, 4) -> round k in 1..K (B, n), long. Raises ValueError for rows of other rounds."""
        k = torch.round(eps[..., 3].detach() * self.n_steps).long()
        if (k < 1).any() or (k > self.n_steps).any():
            raise ValueError(f"design rounds must be k / {self.n_steps} with k in 1..{self.n_steps}")
        return k

    def _rounds(self, eps: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Per design row (B, n): doughnut beam (bool), photon number, the unit offsets e_i of the four beam
        positions (B, n, 4, 2), and how many of them lie on the ring (4, or 3 in the paper's doughnut rounds)."""
        k = self.step_index(eps) - 1
        doughnut = self._doughnut.to(eps.device)[k]
        offsets = torch.where(doughnut[..., None, None], self._doughnut_offsets.to(eps), self._ring.to(eps))
        return doughnut, self._photons.to(eps)[k], offsets, self._ring_count.to(eps)[k]

    def _times(self, n: int, n_obs: int, device=None, dtype=None) -> Tensor:
        """The round coordinate k / K of rounds 1..n_obs, shape (n, n_obs, 1)."""
        if not 1 <= n_obs <= self.n_steps:
            raise ValueError(f"an episode has between 1 and {self.n_steps} rounds, not {n_obs}")
        time = torch.arange(1, n_obs + 1, device=device, dtype=dtype or torch.float32) / self.n_steps
        return time.reshape(1, -1, 1).expand(n, -1, -1)

    def order_design(self, raw: Tensor, previous: Tensor | None) -> Tensor:
        """Policy output ``raw`` (B, 1, >=3) -> next design row (B, 1, 4) after ``previous`` (B, 1, 4; None in the
        first round): the centre is the previous one shifted by raw[..., :2] previous half-diameters (first round:
        the origin, half-diameters of the largest pattern) and clamped to the range, the size coordinate is
        tanh(raw[..., 2]), the round is previous + 1 / K. A clamped centre coordinate has zero gradient, and so has
        a saturated tanh (|raw| above about 9 in float32)."""
        if previous is None:
            start = torch.zeros_like(raw[..., :2])
            half = self.size_range[1] / (2 * self.position_std)
            time = raw.new_full((*raw.shape[:-1], 1), 1 / self.n_steps)
        else:
            start = previous[..., :2]
            half = self.size(previous[..., 2:3]) / (2 * self.position_std)
            time = previous[..., 3:] + 1 / self.n_steps
        centre = (start + half * raw[..., :2]).clamp(-self.centre_bound, self.centre_bound)
        return torch.cat([centre, torch.tanh(raw[..., 2:3]), time], dim=-1)

    def sample_design(self, n: int, n_obs: int = 1, device=None) -> Tensor:
        """Random designs of rounds 1..n_obs, independent of the emitter, shape (n, n_obs, 4): centres ~ N(0, I) in
        units of sigma_0, clamped to the range, and size coordinates ~ U(-1, 1) (log-uniform sizes)."""
        time = self._times(n, n_obs, device)
        centre = torch.randn(n, n_obs, 2, device=device).clamp(-self.centre_bound, self.centre_bound)
        return torch.cat([centre, 2 * torch.rand(n, n_obs, 1, device=device) - 1, time], dim=-1)

    # observations
    def profile(self, r2: Tensor, doughnut: Tensor) -> Tensor:
        """Excitation (maximum 1) at squared distance ``r2`` (nm^2) from the beam position: the doughnut where
        ``doughnut`` (bool, broadcastable to ``r2``), else the regular focus."""
        regular = torch.exp(-4 * LN2 * r2 / self.fwhm_regular**2)
        rho2 = 4 * LN2 * r2 / self.fwhm_doughnut**2
        return torch.where(doughnut, math.e * rho2 * torch.exp(-rho2), regular)

    def _probabilities(self, theta: Tensor, eps: Tensor, zeta: Tensor, doughnut: Tensor, offsets: Tensor) -> Tensor:
        x, beta = self.params(theta)
        half = 0.5 * self.size(eps[..., 2])[..., None, None]  # (B, n, 1, 1) nm
        positions = self.position_std * eps[..., None, :2] + half * offsets  # (B, n, 4, 2) nm
        r2 = ((x[:, None, None, :] - positions) ** 2).sum(-1)  # (B, n, 4)
        rate = self.profile(r2, doughnut[..., None]) + (beta[:, None] * torch.exp(self.blink_spread * zeta))[..., None]
        return rate / rate.sum(-1, keepdim=True)

    def probabilities(self, theta: Tensor, eps: Tensor, zeta: Tensor | None = None) -> Tensor:
        """Count probabilities p of the four beam positions: theta (B, 3), eps (B, n, 4), hidden factors zeta (B, n)
        (None: 0) -> (B, n, 4); differentiable in theta and in the centres and sizes."""
        doughnut, _, offsets, _ = self._rounds(eps)
        if zeta is None:
            zeta = torch.zeros_like(eps[..., 0])
        return self._probabilities(theta, eps, zeta, doughnut, offsets)

    def simulate(self, theta: Tensor, eps: Tensor) -> Tensor:
        """theta (B, 3), eps (B, n, 4) -> count fractions y (B, n, 4), a fresh hidden factor per round. With
        ``counts`` "gaussian" differentiable in the centres and sizes, with "multinomial" the exact counts / N_k."""
        doughnut, photons, offsets, _ = self._rounds(eps)
        zeta = torch.randn(eps.shape[:2], device=theta.device, dtype=theta.dtype)
        p = self._probabilities(theta, eps, zeta, doughnut, offsets)
        photons = photons[..., None]  # (B, n, 1)
        if self.counts == "multinomial":
            if eps.requires_grad:
                raise ValueError("counts 'multinomial' has no gradient in the design; use counts 'gaussian' to train "
                                 "a policy")
            p = p.detach()
            tail = p.flip(-1).cumsum(-1).flip(-1)  # tail_i = sum of p_j over j >= i
            left, counts = photons[..., 0].to(p.dtype), []
            for i in range(3):  # position i takes Binomial(photons left, p_i / tail_i) of them
                counts.append(torch.binomial(left, (p[..., i] / tail[..., i]).clamp(0, 1)))
                left = left - counts[-1]
            return torch.stack([*counts, left], dim=-1) / photons
        shot = p.sqrt() * torch.randn_like(p)
        shot = (shot - p * shot.sum(-1, keepdim=True)) / photons.sqrt()  # covariance (diag(p) - p p^T) / N
        grain = torch.randn_like(p)
        grain = (grain - grain.mean(-1, keepdim=True)) / (math.sqrt(3.0) * photons)  # variance 1 / (4 N^2) each
        return p + shot + grain

    def reference_log_likelihood(self, theta: Tensor, eps: Tensor, y: Tensor) -> Tensor:
        """log p(y | theta, eps) summed over the rounds, with the hidden factor of every round integrated out by
        Gauss-Hermite quadrature (``n_quad`` nodes, in float64): theta (B, 3), eps and y (B, n, 4) -> (B,). For the
        Gaussian relaxation a density in the first three fractions (the fourth follows from them), for the counts
        their probability (ValueError if y are not counts / N_k; float32 fractions identify the counts for N_k up to
        about 1e6). At the default photon numbers 16 nodes are accurate to 1e-7 nats at the default
        ``blink_spread`` of 0.1 and to 1e-4 nats at 0.2, for any theta whose log-likelihood is within 30 nats of
        that of the data-generating one. A larger spread needs more nodes (0.3: a few 1e-3 nats, 0.5: up to 0.1),
        and so do more photons (``blink_spread`` 0.1, N_k = 1e5: about 0.2 nats with 16 nodes, 1e-3 with 64;
        N_k = 1e6: 1e-2 with 300). For reference values only (it is not ``log_likelihood``: the task is meant to be
        solved without it)."""
        resolution = torch.finfo(y.dtype).eps if y.is_floating_point() else 0.0  # of y as given, before the cast
        theta, eps, y = theta.double(), eps.double(), y.double()
        doughnut, photons, offsets, _ = self._rounds(eps)
        if self.counts == "multinomial":
            y = self._counts(y, photons, resolution)
        nodes, log_weights = (t.to(eps.device) for t in self._quadrature)
        total = torch.full(eps.shape[:2], -math.inf, dtype=torch.float64, device=eps.device)
        for node, log_weight in zip(nodes, log_weights):
            p = self._probabilities(theta, eps, torch.full_like(eps[..., 0], node.item()), doughnut, offsets)
            total = torch.logaddexp(total, log_weight + self._log_density(y, p, photons))
        return total.sum(-1)

    def _counts(self, y: Tensor, photons: Tensor, resolution: float) -> Tensor:
        """Fractions y (B, n, 4) of ``photons`` (B, n) -> the counts N_k y, or ValueError if they are not counts.
        ``resolution`` is the relative precision of y; it is known to ``resolution`` N_k counts."""
        scaled = y * photons[..., None]
        n = torch.round(scaled)
        tolerance = (resolution * photons).clamp_min(1e-3)[..., None]
        if ((scaled - n).abs() > tolerance).any() or (n < 0).any() or (n.sum(-1) != photons).any():
            raise ValueError("with counts 'multinomial', y must be counts / N_k: non-negative and summing to 1 (to "
                             "within max(1e-3, eps(dtype of y) N_k) counts; pass float32 fractions as float32)")
        return n

    def _log_density(self, y: Tensor, p: Tensor, photons: Tensor) -> Tensor:
        """log p(y | p) of one round given its hidden factor: p (B, n, 4), photons (B, n) -> (B, n). y (B, n, 4) are
        the fractions of the relaxation or, with counts "multinomial", the counts themselves (``_counts``)."""
        if self.counts == "multinomial":
            return torch.lgamma(photons + 1) - torch.lgamma(y + 1).sum(-1) + torch.xlogy(y, p).sum(-1)
        q, big_n = p[..., :3], photons[..., None, None]
        grain = (torch.eye(3, dtype=p.dtype, device=p.device) - 0.25) / (3 * big_n**2)
        chol = torch.linalg.cholesky((torch.diag_embed(q) - q[..., :, None] * q[..., None, :]) / big_n + grain)
        r = torch.linalg.solve_triangular(chol, (y[..., :3] - q)[..., None], upper=False)[..., 0]
        log_det = torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)  # half the log-determinant
        return -0.5 * (r**2).sum(-1) - log_det - 1.5 * math.log(2 * math.pi)

    # the paper's protocol: live estimate, re-centring, size schedule
    def estimate_offset(self, y: Tensor, eps: Tensor) -> Tensor:
        """Live position estimate of single rounds: fractions y (B, n, 4) of the designs eps (B, n, 4) -> estimated
        emitter position relative to the pattern centre, in units of sigma_0 (B, n, 2). Closed-form counterparts of
        the paper's estimators, exact to first order in the displacement d of the emitter from the centre. With
        g = 1 + 1 / SBR, SBR that of a centred emitter at the prior median of the background:
        - regular focus: d = g w_G^2 / (8 ln2 L) log(y_+ / y_-) per axis (the paper's two-exposure estimator; exact
          at any d without background);
        - doughnut: with m = sum_i y_i e_i and n the number of ring positions,
          d = -g L m / (1 + sqrt(1 - 16 g |m|^2 / n)) / (1 - ln2 L^2 / w_D^2): the inverse of m(d) for a quadratic
          zero and that background, times the first-order correction for the doughnut's shape. |m| grows with |d|
          up to a maximum at 0.7 to 1.1 L / 2 ("paper": 0.4 to 1.0 L / 2; the smaller L, the further out) and falls
          beyond it. Outside large patterns m reverses and the estimate points away from the emitter: at
          L = 300 nm from 1.25 L / 2 ("paper": from L / 2), for L <= 90 nm not within 4 L / 2. The estimate is of
          use inside the pattern only.
        Fractions are raised to at least 0.5 / N_k (empty positions; relaxed fractions can be negative) and |m| is
        limited to the domain of the root."""
        doughnut, photons, offsets, n_ring = self._rounds(eps)
        doughnut, photons, n_ring = doughnut[..., None], photons[..., None], n_ring[..., None]  # (B, n, 1)
        size = self.size(eps[..., 2:3])  # (B, n, 1) nm
        gain = 1 + 4 * self.background / (n_ring * self.profile(0.25 * size**2, doughnut))  # g = 1 + 1 / SBR
        y = y.clamp_min(0.5 / photons)
        ratio = torch.stack([torch.log(y[..., 0] / y[..., 2]), torch.log(y[..., 1] / y[..., 3])], dim=-1)
        regular = gain * self.fwhm_regular**2 / (8 * LN2 * size) * ratio
        m = (y[..., None] * offsets).sum(-2)  # (B, n, 2)
        norm2, limit = (m**2).sum(-1, keepdim=True), 0.999 * n_ring / (16 * gain)  # 16 g |m|^2 <= n inside
        m = m * torch.sqrt(limit / norm2.clamp_min(limit))
        root = torch.sqrt(1 - 16 * gain * norm2.clamp_max(limit) / n_ring)
        ring = -gain * size * m / (1 + root) / (1 - LN2 * size**2 / self.fwhm_doughnut**2)
        return torch.where(doughnut, ring, regular) / self.position_std

    def _tracked(self, theta: Tensor, sizes: Tensor, displacement: Tensor,
                 free: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
        """Rounds 1..n for theta (B, 3): round k has the diameter of column k of ``sizes`` (B, n; nm) and is centred
        on the live estimate (the prior mean first), displaced by column k of ``displacement`` (B, n, 2), in
        half-diameters of that round. The live estimate is that of the latest round, except that a doughnut round
        displaced by more than ``hold`` half-diameters leaves it unchanged. ``free`` = (designs (B, n, 4), mask
        (B, 1)): the histories in the mask take those designs instead. -> eps, y."""
        time = self._times(len(theta), sizes.shape[1], theta.device, theta.dtype)
        estimate = theta.new_zeros(len(theta), 2)
        rows, observations = [], []
        for k in range(sizes.shape[1]):
            size = sizes[:, k : k + 1]
            centre = estimate + size / (2 * self.position_std) * displacement[:, k]
            centre = centre.clamp(-self.centre_bound, self.centre_bound)
            row = torch.cat([centre, self.size_coordinate(size), time[:, k]], dim=-1)[:, None]  # (B, 1, 4)
            if free is not None:
                row = torch.where(free[1][:, None], free[0][:, k : k + 1].to(row), row)
            y = self.simulate(theta, row)
            latest = row[:, 0, :2] + self.estimate_offset(y, row)[:, 0]
            if self._doughnut[k]:
                held = displacement[:, k].norm(dim=-1, keepdim=True) > self.hold
                latest = torch.where(held, estimate, latest)
            estimate = latest
            rows.append(row)
            observations.append(y)
        return torch.cat(rows, dim=1), torch.cat(observations, dim=1)

    @torch.no_grad()
    def scheduled_rollout(self, theta: Tensor, sizes=None, displacement=None) -> tuple[Tensor, Tensor]:
        """A fixed schedule with the paper's re-centring, for theta (B, 3). ``sizes``: the diameter of each round in
        nm, (n,) or (B, n); default the paper's schedule. ``displacement``: the shift of each round's centre from
        the live estimate (the prior mean in round 1) in half-diameters of that round, (n, 2) or (B, n, 2); default
        0. A displacement of minus a ring offset e_i puts that beam position on the estimate; doughnut rounds
        displaced by more than ``hold`` do not update the estimate (see the module docstring).
        -> designs eps (B, n, 4) and observations y (B, n, 4)."""
        sizes = torch.as_tensor(self.reference_sizes if sizes is None else sizes).to(theta)
        sizes = sizes.expand(len(theta), sizes.shape[-1])
        lo, hi = self.size_range
        if (sizes < lo).any() or (sizes > hi).any():
            raise ValueError(f"sizes must lie in [{lo}, {hi}] nm")
        if displacement is None:
            displacement = theta.new_zeros(len(theta), sizes.shape[1], 2)
        displacement = torch.as_tensor(displacement).to(theta).expand(len(theta), sizes.shape[1], 2)
        return self._tracked(theta, sizes, displacement)

    @torch.no_grad()
    def training_joint(self, n: int, n_obs: int, device=None) -> tuple[Tensor, Tensor, Tensor]:
        """(theta, eps, y) for flow training: n histories of rounds 1..n_obs, a share ``free_fraction`` with the
        random designs of ``sample_design``, the others tracked with random sizes and displacements, some of them
        with a ring position on the estimate (see the module docstring)."""
        theta = self.sample_prior(n, device)
        free = self.sample_design(n, n_obs, device)
        is_free = torch.rand(n, 1, device=device) < self.free_fraction
        spread = self.size_spread ** (2 * torch.rand(n, n_obs, device=device) - 1)
        sizes = (torch.tensor(self.reference_sizes[:n_obs], device=device) * spread).clamp(*self.size_range)
        level = torch.rand(n, 1, 1, device=device) * torch.rand(n, n_obs, 1, device=device)  # per history x per round
        displacement = self.jitter * level**2 * torch.randn(n, n_obs, 2, device=device)
        ring = self._doughnut_ring.to(displacement)  # a random ring position of the doughnut pattern per round
        aim = ring[torch.randint(len(ring), (n, n_obs), device=device)]
        probe = torch.rand(n, n_obs, 1, device=device) < self.probe_fraction
        probe = probe & self._doughnut[:n_obs, None].to(device)
        eps, y = self._tracked(theta, sizes, displacement - probe * aim, (free, is_free))
        return theta, eps, y
