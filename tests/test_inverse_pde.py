"""Physical invariants and differentiability of the contaminant inverse problem."""

import numpy as np
import pytest
import torch
from skfem import Basis, BilinearForm, ElementTriP1, asm
from skfem.helpers import div

from flow_bed.simulators.inverse_pde import InversePDE


@pytest.fixture(scope="module")
def sim():
    # Include the exact building boundaries while keeping these solves inexpensive.
    return InversePDE(mesh_resolution=4)


def test_constant_solution_and_neumann_mass_conservation(sim):
    theta = torch.stack(
        [
            torch.full((sim.dim,), 3.0, dtype=torch.float64),
            torch.linspace(1.0, 4.0, sim.dim, dtype=torch.float64),
        ]
    )
    states = sim.solve(theta)
    assert states.shape == (2, 41, sim.dim)
    assert torch.equal(states[:, 0], theta.square())
    assert torch.allclose(states[0], torch.full_like(states[0], 9.0), atol=1e-7)
    weights = torch.as_tensor(np.asarray(sim.mass_matrix.sum(axis=1)).ravel())
    mass = states @ weights
    assert torch.allclose(mass, mass[:, :1].expand_as(mass), atol=1e-7, rtol=1e-7)


def test_navier_stokes_wall_conditions_and_weak_incompressibility(sim):
    basis = sim.velocity_basis
    boundary = basis.get_dofs().all()
    expected = np.zeros(basis.N)
    vertical = np.intersect1d(boundary, basis.split_indices()[1])
    x, y = basis.doflocs[:, vertical]
    moving = (~np.isclose(y, 0.0)) & (~np.isclose(y, 1.0))
    expected[vertical] = moving * (
        np.isclose(x, 0.0).astype(float) - np.isclose(x, 1.0).astype(float)
    )
    np.testing.assert_allclose(sim.velocity[boundary], expected[boundary], atol=1e-12)
    pressure = Basis(sim.mesh, ElementTriP1(), intorder=4)
    divergence = asm(BilinearForm(lambda u, q, w: q * div(u)), basis, pressure)
    assert np.linalg.norm(divergence @ sim.velocity) < 1e-8
    # Both impenetrable buildings must be removed from the state mesh.
    assert np.isclose(sim.mass_matrix.sum(), 0.9)


def test_robin_prior_has_the_finite_element_covariance(sim):
    """A(m-mean) has covariance M, including the mass-matrix mesh scaling."""
    torch.manual_seed(123)
    samples = sim.sample_prior(4096).double()
    a = torch.as_tensor(sim.prior_operator.toarray(), dtype=torch.float64)
    mass = torch.as_tensor(sim.mass_matrix.toarray(), dtype=torch.float64)
    rhs = (samples - 3.0) @ a.T
    q = torch.randn(sim.dim, 4, dtype=torch.float64)
    # Normalize and decorrelate the projected FE white noise.
    q = q @ torch.linalg.inv(torch.linalg.cholesky(q.T @ mass @ q)).T
    projected = rhs @ q
    assert projected.mean(0).abs().max() < 0.06
    assert torch.allclose(torch.cov(projected.T), torch.eye(4, dtype=torch.float64), atol=0.08)


def test_point_observations_interpolate_the_initial_field(sim):
    # A constant field is preserved at arbitrary spatial and temporal coordinates.
    theta = torch.full((1, sim.dim), 2.0, dtype=torch.float64)
    eps = torch.tensor(
        [[[0.13, 0.52, 0.0], [0.91, 0.39, 1.37], [0.54, 0.92, 4.0]]], dtype=torch.float64
    )
    actual = sim.observe(theta, eps)
    assert actual.shape == (1, 3, 1)
    assert torch.allclose(actual, torch.full_like(actual, 4.0), atol=1e-7)


def test_initial_affine_concentration_is_interpolated_exactly(sim):
    coordinates = torch.as_tensor(sim.mesh.p, dtype=torch.float64)
    theta = (2.0 + coordinates[0] + 3.0 * coordinates[1]).sqrt()[None]
    eps = torch.tensor(
        [
            [
                [0.13, 0.52, 0.0],
                [0.91, 0.39, 0.0],
                [0.54, 0.92, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    actual = sim.observe(theta, eps)
    expected = 2.0 + eps[..., 0] + 3.0 * eps[..., 1]
    assert torch.allclose(actual[..., 0], expected, atol=1e-12, rtol=1e-12)
    (gradient,) = torch.autograd.grad(actual.sum(), eps)
    assert torch.allclose(
        gradient[..., :2], torch.tensor([1.0, 3.0], dtype=eps.dtype), atol=1e-12, rtol=1e-12
    )


def test_observations_differentiate_through_field_position_and_time(sim):
    torch.manual_seed(5)
    base = 2.0 + 0.2 * torch.randn(1, sim.dim, dtype=torch.float64)
    direction = torch.randn_like(base)
    scale = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    eps = torch.tensor([[[0.13, 0.52, 0.73]]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, e: sim.observe(base + a * direction, e),
        (scale, eps),
        eps=1e-5,
        atol=2e-5,
        rtol=2e-4,
        fast_mode=True,
    )
    output = sim.observe(base + scale * direction, eps)
    field_grad, design_grad = torch.autograd.grad(output.sum(), (scale, eps), create_graph=True)
    assert field_grad.isfinite() and field_grad.abs() > 1e-8
    assert torch.isfinite(design_grad).all() and (design_grad.abs() > 1e-8).all()
    # The quadratic initial condition also has useful second derivatives.
    second = torch.autograd.grad(field_grad, scale)[0]
    assert torch.isfinite(second) and second.abs() > 1e-8


def test_noise_uses_one_percent_of_each_trajectory_reference(sim):
    theta = torch.full((2, sim.dim), 3.0, dtype=torch.float64)
    eps = torch.tensor([[[0.13, 0.52, 0.4], [0.91, 0.39, 1.0]]] * 2, dtype=torch.float64)
    mean = sim.observe(theta, eps)
    reference = torch.tensor([10.0, 20.0], dtype=torch.float64)
    torch.manual_seed(19)
    noise = torch.randn_like(mean)
    torch.manual_seed(19)
    actual = sim.simulate(theta, eps, noise_reference=reference)
    assert torch.allclose(actual, mean + 0.01 * reference[:, None, None] * noise)
    torch.manual_seed(19)
    default = sim.simulate(theta, eps)
    assert torch.allclose(default, mean + 0.01 * mean.abs().amax((1, 2))[:, None, None] * noise)


def test_paper_sensor_positions_and_fixed_observation_schedule(sim):
    initial = torch.tensor([[0.3, 0.7], [0.8, 0.375], [0.5, 0.075]])
    steps = torch.zeros(1, 4, 6)
    steps[:, :, 0] = 0.01
    positions = sim.sensor_positions(steps)
    expected = initial[None, None].expand(1, 4, 3, 2).clone()
    expected[0, :, 0, 0] += torch.arange(1, 5) * 0.01
    assert torch.allclose(positions, expected)
    designs = sim.trajectory_design(steps)
    assert designs.shape == (1, 57, 3)
    designs = designs.reshape(1, 19, 3, 3)
    times = torch.linspace(0.4, 4.0, 19)
    stages = torch.tensor([0, 0, 1, 1, 2, 2] + [3] * 13)
    assert torch.allclose(designs[0, :, :, :2], expected[0, stages])
    assert torch.allclose(designs[0, :, :, 2], times[:, None].expand(19, 3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_extreme_legal_displacements_remain_observable(sim, dtype):
    # Every corner of the six-dimensional action box, repeated for all stages,
    # puts sensors on permissible-region edges; +x/-y for sensor 1 previously
    # rounded just inside a building during detached point location.
    signs = torch.cartesian_prod(*[torch.tensor([-1.0, 1.0], dtype=dtype)] * 6)
    moves = signs[:, None] * sim.displacement_bounds.to(dtype)[None, None]
    moves = moves.expand(-1, 4, -1).clone()
    designs = sim.trajectory_design(moves)
    theta = torch.ones(len(signs), sim.dim, dtype=dtype)
    readings = sim.observe(theta, designs)
    assert readings.shape == (64, 57, 1)
    assert torch.allclose(readings, torch.ones_like(readings), atol=2e-5, rtol=2e-5)


def test_random_designs_and_moves_stay_in_fluid_and_permissible_regions(sim):
    torch.manual_seed(91)
    theta, eps, y = sim.sample_joint(3, n_obs=5)
    assert theta.shape == (3, sim.dim)
    assert eps.shape == (3, 5, sim.eps_dim)
    assert y.shape == (3, 5, sim.y_dim)
    assert (sim.eps_dim, sim.y_dim) == (3, 1)
    assert torch.isfinite(theta).all() and torch.isfinite(y).all()
    points = sim.sample_design(32, 16)
    assert ((points[..., :2] >= 0) & (points[..., :2] <= 1)).all()
    for xmin, xmax, ymin, ymax in [(0.25, 0.5, 0.15, 0.4), (0.6, 0.75, 0.6, 0.85)]:
        inside = (
            (points[..., 0] > xmin)
            & (points[..., 0] < xmax)
            & (points[..., 1] > ymin)
            & (points[..., 1] < ymax)
        )
        assert not inside.any()
    assert torch.isclose(points[..., 2, None], sim.observation_times.to(points)).any(-1).all()
    moves = sim.sample_displacements(64)
    assert moves.shape == (64, 4, 6)
    bounds = torch.tensor([0.3, 0.3, 0.2, 0.225, 0.5, 0.075]) / 4
    assert torch.allclose(sim.displacement_bounds, bounds.to(sim.displacement_bounds))
    assert (moves.abs() <= bounds).all()
    positions = sim.sensor_positions(moves)
    lower = torch.tensor([[0.0, 0.4], [0.6, 0.15], [0.0, 0.0]])
    upper = torch.tensor([[0.6, 1.0], [1.0, 0.6], [1.0, 0.15]])
    assert ((positions >= lower) & (positions <= upper)).all()


@pytest.mark.parametrize(
    "bad",
    [
        [-0.1, 0.5, 0.4],
        [1.1, 0.5, 0.4],
        [0.35, 0.2, 0.4],
        [0.7, 0.7, 0.4],
        [0.1, 0.5, -0.1],
        [0.1, 0.5, 4.1],
        [float("nan"), 0.5, 0.4],
    ],
)
def test_invalid_measurements_are_rejected(sim, bad):
    theta = torch.ones(1, sim.dim)
    with pytest.raises(ValueError):
        sim.observe(theta, torch.tensor([[bad]]))


def test_batch_and_design_shapes_are_checked(sim):
    theta = torch.ones(2, sim.dim)
    for eps in [torch.zeros(2, 3, 2), torch.zeros(1, 3, 3), torch.zeros(3, 3)]:
        with pytest.raises(ValueError):
            sim.observe(theta, eps)
    with pytest.raises(ValueError):
        sim.solve(torch.ones(2, sim.dim + 1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_empty_observations_and_input_dtype(sim, dtype):
    theta = torch.ones(2, sim.dim, dtype=dtype)
    eps = torch.empty(2, 0, 3, dtype=dtype)
    assert sim.observe(theta, eps).shape == (2, 0, 1)
    assert sim.simulate(theta, eps).shape == (2, 0, 1)
    eps = torch.tensor([[[0.13, 0.52, 0.73]]] * 2, dtype=dtype)
    assert sim.observe(theta, eps).dtype == dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_sampling_and_design_gradients(sim):
    theta = sim.sample_prior(1, device="cuda").requires_grad_()
    eps = torch.tensor([[[0.13, 0.52, 0.73]]], device="cuda", requires_grad=True)
    output = sim.observe(theta, eps)
    assert output.device.type == "cuda"
    grads = torch.autograd.grad(output.sum(), (theta, eps))
    assert all(torch.isfinite(g).all() for g in grads)
