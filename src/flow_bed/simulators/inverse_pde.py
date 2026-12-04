"""Contaminant transport inverse problem from arXiv:2601.05868v1, Section 6.

The unknown is the nodal Gaussian field m; u(0) = m**2 and
u_t - kappa * Laplacian(u) + velocity.dot(grad(u)) = 0, with no-flux walls.
P1 finite elements discretize m and u, and Taylor--Hood elements determine
the steady Navier--Stokes velocity. Backward Euler with optional consistent
SUPG stabilization advances the concentration. The default is a configurable
structured mesh; ``mesh="paper"`` refines the hIPPYlib reference mesh twice
to reproduce the paper's geometry and 7,863-node discretization.

Design rows are (x, y, time), giving scalar observations. ``trajectory_design``
expands the paper's four displacement actions into its 57 sensor/time pairs.
Sparse CPU solves or cached dense PyTorch propagators support gradients
(including higher derivatives) through both the field and sensor coordinates.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from importlib.resources import files

import numpy as np
import torch
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementTriP1, FacetBasis, MeshTri, asm
from skfem.helpers import dot, grad
from skfem.models.poisson import laplace, mass
from torch import Tensor

from flow_bed.simulators._inverse_pde_dense import DensePDEOperators
from flow_bed.simulators._navier_stokes import solve_velocity
from flow_bed.simulators.base import Simulator


def _build_mesh(mesh: str, mesh_resolution: int, buildings) -> MeshTri:
    """Build the structured default or the twice-refined hIPPYlib reference mesh."""
    if mesh == "paper":
        resource = files("flow_bed.simulators").joinpath("meshes", "ad_20.xml")
        with resource.open("rb") as stream:
            elements = ET.parse(stream).getroot().find("mesh")
        vertices = elements.find("vertices")
        cells = elements.find("cells")
        points = np.empty((2, int(vertices.attrib["size"])))
        triangles = np.empty((3, int(cells.attrib["size"])), dtype=np.int32)
        for vertex in vertices:
            points[:, int(vertex.attrib["index"])] = [
                float(vertex.attrib["x"]),
                float(vertex.attrib["y"]),
            ]
        for cell in cells:
            triangles[:, int(cell.attrib["index"])] = [int(cell.attrib[f"v{i}"]) for i in range(3)]
        return MeshTri(points, triangles).refined(2)
    if mesh != "structured":
        raise ValueError("mesh must be 'structured' or 'paper'")

    # Insert every building edge before meshing so holes remain exact even
    # on coarse meshes. Rounding prevents almost-coincident grid vertices.
    grid = np.linspace(0.0, 1.0, mesh_resolution + 1)
    xs = np.unique(np.round(np.r_[grid, [b[i] for b in buildings for i in (0, 1)]], 12))
    ys = np.unique(np.round(np.r_[grid, [b[i] for b in buildings for i in (2, 3)]], 12))
    result = MeshTri.init_tensor(xs, ys)
    midpoints = result.p[:, result.t].mean(axis=1)
    inside = np.zeros(result.nelements, dtype=bool)
    for x0, x1, y0, y1 in buildings:
        inside |= (
            (midpoints[0] > x0) & (midpoints[0] < x1) & (midpoints[1] > y0) & (midpoints[1] < y1)
        )
    return result.remove_elements(np.flatnonzero(inside))


class _SparseSolve(torch.autograd.Function):
    """Apply a fixed sparse inverse, using its transpose in the backward pass."""

    @staticmethod
    def forward(ctx, rhs, factor, transpose=False):
        ctx.factor, ctx.transpose = factor, transpose
        array = rhs.detach().to(device="cpu", dtype=torch.float64).numpy()
        result = factor.solve(array.T, trans="T" if transpose else "N").T.copy()
        return torch.as_tensor(result, device=rhs.device, dtype=rhs.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return _SparseSolve.apply(grad_output, ctx.factor, not ctx.transpose), None, None


@BilinearForm
def _transport_mass(u, v, w):
    return u * (v + w.tau * dot(w.velocity, grad(v)))


@BilinearForm
def _transport(u, v, w):
    return w.kappa * dot(grad(u), grad(v)) + dot(w.velocity, grad(u)) * (
        v + w.tau * dot(w.velocity, grad(v))
    )


class InversePDE(Simulator):
    """Batched finite-element simulator with the existing simulator sampling API.

    ``theta`` has shape (B, dim) and contains actual field values, with mean
    three under the prior. ``eps`` has shape (B, n, 3), with rows (x, y, t).
    Observations have shape (B, n, 1). Coordinates must lie in the fluid
    domain and times in [0, 4]. Float32 and float64 inputs are supported.

    The Gaussian prior is sampled with covariance A^-1 M A^-T, where
    A = gamma*K + delta*M + beta*boundary_mass and
    beta = sqrt(gamma*delta)/1.42. All walls, including buildings, have the
    Robin prior condition and homogeneous Neumann concentration condition.

    By default observation noise is 1% of the maximum absolute noiseless
    reading in each supplied trajectory. Pass the same ``noise_reference``
    to successive ``simulate`` calls when readings belong to one trajectory.
    A reference is a nonnegative scalar or a tensor with one value per batch.

    ``mesh="structured"`` (default) uses ``mesh_resolution`` intervals per
    axis, with building edges inserted. ``mesh="paper"`` instead loads the
    bundled hIPPYlib reference mesh and uniformly refines it twice, giving
    7,863 vertices and 15,264 triangles; ``mesh_resolution`` does not apply.
    This matches the paper's geometry and dimension; the paper does not
    identify its mesh file or guarantee the same node ordering.

    ``solver_backend="dense"`` persists all full-field transition powers and
    the prior inverse under ``operator_cache``. Calls apply these fixed matrices
    and perform triangle lookup on the input device, including CUDA.
    """

    eps_dim, y_dim = 3, 1
    terminal_time = 4.0
    n_sensors, n_stages = 3, 4
    # xmin, xmax, ymin, ymax, read from Figures 1 and 4.
    buildings = ((0.25, 0.5, 0.15, 0.4), (0.6, 0.75, 0.6, 0.85))

    def __init__(
        self,
        mesh_resolution: int = 20,
        dt: float = 0.1,
        diffusivity: float = 0.001,
        reynolds: float = 100.0,
        flow_direction: int = 1,
        prior_mean: float = 3.0,
        gamma: float = 0.1,
        delta: float = 0.8,
        noise_fraction: float = 0.01,
        stabilization: bool = True,
        *,
        mesh: str = "structured",
        solver_backend: str = "sparse",
        operator_cache: str = "outputs/inverse_pde/operators",
    ):
        if mesh not in ("structured", "paper"):
            raise ValueError("mesh must be 'structured' or 'paper'")
        if not isinstance(mesh_resolution, int) or mesh_resolution < 2:
            raise ValueError("mesh_resolution must be an integer at least 2")
        for name, value in (
            ("dt", dt),
            ("diffusivity", diffusivity),
            ("gamma", gamma),
            ("delta", delta),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(prior_mean):
            raise ValueError("prior_mean must be finite")
        if not math.isfinite(noise_fraction) or noise_fraction < 0:
            raise ValueError("noise_fraction must be finite and nonnegative")
        n_steps = round(self.terminal_time / dt)
        if n_steps < 1 or not math.isclose(n_steps * dt, self.terminal_time):
            raise ValueError("dt must divide the terminal time 4.0")
        self.dt, self.diffusivity = dt, diffusivity
        self.reynolds, self.flow_direction = reynolds, flow_direction
        self.prior_mean, self.gamma, self.delta = prior_mean, gamma, delta
        self.beta = math.sqrt(gamma * delta) / 1.42
        self.noise_fraction = noise_fraction
        self.stabilization = stabilization
        self.mesh_type = mesh
        self.times = torch.linspace(0.0, self.terminal_time, n_steps + 1, dtype=torch.float64)
        self.observation_times = torch.linspace(0.4, 4.0, 19, dtype=torch.float64)
        self.initial_sensors = torch.tensor(
            [[0.3, 0.7], [0.8, 0.375], [0.5, 0.075]], dtype=torch.float64
        )
        self.displacement_bounds = (
            torch.tensor([0.3, 0.3, 0.2, 0.225, 0.5, 0.075], dtype=torch.float64) / self.n_stages
        )

        self.mesh = _build_mesh(mesh, mesh_resolution, self.buildings)
        self.basis = Basis(self.mesh, ElementTriP1(), intorder=4)
        self.dim = self.basis.N
        self.mass_matrix = asm(mass, self.basis).tocsr()
        stiffness = asm(laplace, self.basis)
        boundary_mass = asm(mass, FacetBasis(self.mesh, ElementTriP1()))
        self.prior_operator = (
            gamma * stiffness + delta * self.mass_matrix + self.beta * boundary_mass
        ).tocsc()
        self._prior_factor = splu(self.prior_operator)

        self.velocity_basis, self.velocity = solve_velocity(
            self.mesh, reynolds=reynolds, flow_direction=flow_direction
        )
        velocity = self.velocity_basis.interpolate(self.velocity)
        speed = np.sqrt((velocity**2).sum(axis=0))
        # Standard steady SUPG tau, with a series near zero Peclet number.
        peclet = speed * self.basis.mesh_parameters() / (2 * diffusivity)
        small = peclet < 1e-3
        safe_pe = np.maximum(peclet, 1e-3)
        coth_minus_inverse = np.where(
            small,
            peclet / 3 - peclet**3 / 45,
            1 / np.tanh(safe_pe) - 1 / safe_pe,
        )
        tau = (
            (self.basis.mesh_parameters() * coth_minus_inverse / (2 * np.maximum(speed, 1e-30)))
            if stabilization
            else np.zeros_like(speed)
        )
        self._time_mass = asm(_transport_mass, self.basis, velocity=velocity, tau=tau).tocsr()
        self.transport_operator = asm(
            _transport, self.basis, velocity=velocity, tau=tau, kappa=diffusivity
        ).tocsr()
        self._step_factor = splu((self._time_mass + dt * self.transport_operator).tocsc())
        self._tensor_cache: dict = {}
        self._finder = self.mesh.element_finder()

        vertices = self.mesh.p[:, self.mesh.t].transpose(2, 1, 0)
        self._origins = vertices[:, 0].copy()
        edges = np.stack(
            (vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]), axis=-1
        )
        self._inverse_edges = np.linalg.inv(edges)
        self._areas = np.abs(np.linalg.det(edges)) / 2
        if solver_backend not in ("sparse", "dense"):
            raise ValueError("solver_backend must be 'sparse' or 'dense'")
        self.solver_backend = solver_backend
        self._dense = DensePDEOperators(self, operator_cache) if solver_backend == "dense" else None

    def prepare_operators(self, device="cpu"):
        """Build/reuse the persistent full transition cache for the dense backend."""
        if self._dense is not None:
            self._dense.prepare(device)

    def prepare(self, device=None) -> None:
        self.prepare_operators(device if device is not None else "cpu")

    def release_operators(self):
        """Release device copies without deleting the reusable on-disk operators."""
        if self._dense is not None:
            self._dense._resident.clear()

    def _tensor(self, name: str, array, like: Tensor) -> Tensor:
        key = (name, like.device, like.dtype)
        if key not in self._tensor_cache:
            self._tensor_cache[key] = torch.as_tensor(array, device=like.device, dtype=like.dtype)
        return self._tensor_cache[key]

    def _check_theta(self, theta: Tensor):
        if theta.ndim != 2 or theta.shape[-1] != self.dim:
            raise ValueError(f"theta must have shape (B, {self.dim})")
        if theta.dtype not in (torch.float32, torch.float64) or not torch.isfinite(theta).all():
            raise ValueError("theta must contain finite float32 or float64 values")

    @staticmethod
    def _check_count(n: int, name="n"):
        if not isinstance(n, int) or n < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    def sample_prior(self, n: int, device=None) -> Tensor:
        """Sample the full nodal Gaussian field, with exact FE mass covariance."""
        self._check_count(n)
        if n == 0:
            return torch.empty(0, self.dim, device=device)
        # Independent element load vectors assemble to covariance M, avoiding
        # a dense global mass-matrix square root or a mass-lumped approximation.
        noise = torch.randn(n, self.mesh.nelements, 3, device=device)
        local_cholesky = np.linalg.cholesky((np.ones((3, 3)) + np.eye(3)) / 12)
        loads = noise @ self._tensor("local_cholesky", local_cholesky, noise).T
        loads = loads * self._tensor("sqrt_areas", np.sqrt(self._areas), noise)[None, :, None]
        indices = self._tensor("prior_nodes", self.mesh.t.T.copy(), noise).long()
        rhs = noise.new_zeros(n, self.dim).scatter_add(
            1, indices.reshape(1, -1).expand(n, -1), loads.reshape(n, -1)
        )
        centered = self._dense.prior(rhs) if self._dense is not None else _SparseSolve.apply(rhs, self._prior_factor)
        return self.prior_mean + centered

    def sample_design(self, n: int, n_obs: int = 1, device=None) -> Tensor:
        """Uniform fluid-domain points at random times from the 19-time schedule."""
        self._check_count(n)
        self._check_count(n_obs, "n_obs")
        xy = torch.rand(n * n_obs, 2, device=device)
        for x0, x1, y0, y1 in self.buildings:
            invalid = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
            while invalid.any():
                xy[invalid] = torch.rand(int(invalid.sum()), 2, device=device)
                # Recheck both buildings after resampling.
                invalid = torch.zeros(len(xy), dtype=torch.bool, device=device)
                for a, b, c, d in self.buildings:
                    invalid |= (xy[:, 0] > a) & (xy[:, 0] < b) & (xy[:, 1] > c) & (xy[:, 1] < d)
        times = self.observation_times.to(device=device, dtype=xy.dtype)
        t = times[torch.randint(len(times), (len(xy),), device=device)]
        return torch.cat((xy, t[:, None]), dim=-1).reshape(n, n_obs, self.eps_dim)

    def solve(self, theta: Tensor) -> Tensor:
        """Concentration at all simulation times, shape (B, len(times), dim)."""
        self._check_theta(theta)
        if theta.shape[0] == 0:
            return theta.new_empty(0, len(self.times), self.dim)
        if self._dense is not None:
            return self._dense.states(theta.square(), range(len(self.times)))
        key = ("time_mass", theta.device, theta.dtype)
        if key not in self._tensor_cache:
            coo = self._time_mass.tocoo()
            indices = torch.as_tensor(np.stack((coo.row, coo.col)), device=theta.device)
            values = torch.as_tensor(coo.data, device=theta.device, dtype=theta.dtype)
            self._tensor_cache[key] = torch.sparse_coo_tensor(
                indices, values, coo.shape, check_invariants=True
            ).coalesce()
        matrix = self._tensor_cache[key]
        states = [theta.square()]
        for _ in range(len(self.times) - 1):
            rhs = torch.sparse.mm(matrix, states[-1].T).T
            states.append(_SparseSolve.apply(rhs, self._step_factor))
        return torch.stack(states, dim=1)

    def observe(self, theta: Tensor, eps: Tensor, *, states: Tensor | None = None) -> Tensor:
        """Noise-free readings; optionally reuse ``solve(theta)`` across sensor stages."""
        self._check_theta(theta)
        if states is not None and (
            states.shape != (len(theta), len(self.times), self.dim)
            or states.device != theta.device or states.dtype != theta.dtype
        ):
            raise ValueError("states must be solve(theta)'s full trajectory on the same device/dtype")
        if eps.ndim != 3 or eps.shape[0] != theta.shape[0] or eps.shape[-1] != self.eps_dim:
            raise ValueError("eps must have shape (B, n, 3) matching theta's batch")
        if eps.device != theta.device or eps.dtype != theta.dtype:
            raise ValueError("eps and theta must have the same device and dtype")
        if not torch.isfinite(eps).all():
            raise ValueError("eps must be finite")
        tolerance = 4 * torch.finfo(eps.dtype).eps
        if ((eps[..., :2] < -tolerance) | (eps[..., :2] > 1 + tolerance)).any():
            raise ValueError("sensor coordinates must lie in [0, 1]")
        if ((eps[..., 2] < 0) | (eps[..., 2] > self.terminal_time)).any():
            raise ValueError("observation times must lie in [0, 4]")
        if eps.numel() == 0:
            return theta.new_empty(*eps.shape[:2], 1)
        if self._dense is not None:
            cells_t = self._dense.locate(eps[..., :2])
        else:
            cells_t = self._locate_cells(eps, tolerance)
        origins = self._tensor("origins", self._origins, theta)[cells_t]
        inverse = self._tensor("inverse_edges", self._inverse_edges, theta)[cells_t]
        relative = eps[..., :2].reshape(-1, 2) - origins
        local = (inverse @ relative[..., None]).squeeze(-1)
        weights = torch.cat((1 - local.sum(-1, keepdim=True), local), dim=-1)
        nodes = self._tensor("mesh_nodes", self.mesh.t.T.copy(), theta).long()[cells_t]
        scaled_time = eps[..., 2].reshape(-1) / self.dt
        lower = scaled_time.floor().long().clamp(max=len(self.times) - 2)
        fraction = scaled_time - lower
        if states is None and self._dense is not None:
            return self._dense.observe(theta, eps, nodes, weights, lower, fraction)
        if states is None:
            states = self.solve(theta)
        batch = torch.arange(len(theta), device=theta.device).repeat_interleave(eps.shape[1])
        left = (states[batch[:, None], lower[:, None], nodes] * weights).sum(-1)
        right = (states[batch[:, None], (lower + 1)[:, None], nodes] * weights).sum(-1)
        return torch.lerp(left, right, fraction).reshape(*eps.shape[:2], 1)

    def _locate_cells(self, eps, tolerance):
        """Reference scikit-fem point lookup for the sparse backend."""
        points = eps[..., :2].detach().cpu().double().reshape(-1, 2).numpy().copy()
        # A legal float32 action can put a sensor at .600000024 rather than
        # exactly .6. Snap only the detached point-location coordinates to
        # nearby wall faces; use the original tensor for interpolation/gradients.
        for axis, edges in enumerate(
            ((0.0, 1.0, 0.25, 0.5, 0.6, 0.75), (0.0, 1.0, 0.15, 0.4, 0.6, 0.85))
        ):
            for edge in edges:
                points[np.abs(points[:, axis] - edge) <= tolerance, axis] = edge
        try:
            cells = np.concatenate(
                [
                    self._finder(*part.T)
                    for part in np.array_split(points, max(1, math.ceil(len(points) / 256)))
                ]
            )
        except ValueError as exc:
            raise ValueError("sensor coordinates must lie outside the buildings") from exc
        return torch.as_tensor(cells, device=eps.device, dtype=torch.long)

    def simulate(self, theta: Tensor, eps: Tensor, noise_reference=None, *, states: Tensor | None = None) -> Tensor:
        """Reparameterized observations; see class docstring for noise calibration."""
        mean = self.observe(theta, eps, states=states)
        if self.noise_fraction == 0 or mean.numel() == 0:
            return mean
        if noise_reference is None:
            reference = mean.abs().amax(dim=(1, 2), keepdim=True)
        else:
            reference = torch.as_tensor(noise_reference, device=mean.device, dtype=mean.dtype)
            if reference.numel() not in (1, len(theta)):
                raise ValueError("noise_reference must be scalar or have one value per batch")
            if not torch.isfinite(reference).all() or (reference < 0).any():
                raise ValueError("noise_reference must be finite and nonnegative")
            reference = reference.reshape(-1, 1, 1)
        return mean + self.noise_fraction * reference * torch.randn_like(mean)

    @torch.no_grad()
    def training_joint(self, n: int, n_obs: int, device=None) -> tuple[Tensor, Tensor, Tensor]:
        """The first n_obs readings of complete random sensor trajectories (the paper's four bounded displacement
        actions, 57 readings). The noise is drawn for the whole trajectory before the prefix is taken, so its
        reference scale does not change with the history length."""
        theta = self.sample_prior(n, device)
        eps = self.trajectory_design(self.sample_displacements(n, device))
        y = self.simulate(theta, eps)
        return theta, eps[:, :n_obs], y[:, :n_obs]

    def sample_displacements(self, n: int, device=None) -> Tensor:
        """Four independent uniform actions respecting the paper's safety bounds."""
        self._check_count(n)
        actions = 2 * torch.rand(n, self.n_stages, 2 * self.n_sensors, device=device) - 1
        return actions * self.displacement_bounds.to(actions)

    def sensor_positions(self, displacements: Tensor) -> Tensor:
        """Cumulative displacement actions (B, stages, 6) -> (B, stages, 3, 2)."""
        if (
            displacements.ndim != 3
            or displacements.shape[-1] != 6
            or not 1 <= displacements.shape[1] <= self.n_stages
        ):
            raise ValueError("displacements must have shape (B, stages, 6), with 1 <= stages <= 4")
        if not displacements.is_floating_point() or not torch.isfinite(displacements).all():
            raise ValueError("displacements must contain finite floating point values")
        bounds = self.displacement_bounds.to(displacements)
        if (displacements.abs() > bounds + 4 * torch.finfo(displacements.dtype).eps).any():
            raise ValueError("displacements exceed the paper's per-stage bounds")
        moves = displacements.reshape(*displacements.shape[:2], self.n_sensors, 2)
        return self.initial_sensors.to(displacements) + moves.cumsum(dim=1)

    def trajectory_design(self, displacements: Tensor) -> Tensor:
        """Four actions -> (B, 57, 3), ordered by observation time then sensor.

        Stages cover respectively 2, 2, 2 and 13 observation times. Sensor
        positions change at t = 0.4, 0.8, 1.2 and 1.6 and stay fixed within
        each stage, exactly as in equations (53)--(55).
        """
        positions = self.sensor_positions(displacements)
        if positions.shape[1] != self.n_stages:
            raise ValueError("trajectory_design requires all four stages")
        stage = torch.tensor([0, 0, 1, 1, 2, 2] + [3] * 13, device=positions.device)
        xy = positions[:, stage]
        times = self.observation_times.to(positions)[None, :, None, None]
        times = times.expand(len(positions), -1, self.n_sensors, -1)
        return torch.cat((xy, times), dim=-1).reshape(len(positions), 57, 3)
