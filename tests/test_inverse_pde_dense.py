"""Dense propagation preserves the sparse FEM solve and its derivatives."""

import json

import pytest
import torch

from flow_bed.simulators import InversePDE


@pytest.fixture(scope="module")
def dense(tmp_path_factory):
    sim = InversePDE(
        mesh_resolution=4,
        solver_backend="dense",
        operator_cache=tmp_path_factory.mktemp("pde_operators"),
    )
    sim.prepare_operators()
    return sim


def test_full_cached_rollout_matches_sparse_and_preserves_mass(dense):
    torch.manual_seed(3)
    theta = 3 + torch.randn(2, dense.dim, dtype=torch.float64)
    actual = dense.solve(theta)
    backend = dense._dense
    try:
        dense._dense = None
        reference = dense.solve(theta)
    finally:
        dense._dense = backend
    torch.testing.assert_close(actual, reference, rtol=3e-6, atol=3e-5)
    weights = torch.as_tensor(dense.mass_matrix.sum(1).A.ravel())
    mass = actual @ weights
    torch.testing.assert_close(mass, mass[:, :1].expand_as(mass), rtol=3e-6, atol=3e-5)
    metadata = json.loads((backend.directory / "manifest.json").read_text())
    assert metadata["steps"] == 40 and metadata["dim"] == dense.dim
    assert len(list(backend.directory.glob("transition_*.pt"))) == 40


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_dense_readings_and_first_and_second_derivatives_match_sparse(dense, device):
    torch.manual_seed(10)
    fields = (3 + torch.randn(2, dense.dim, dtype=torch.float64)).to(device).requires_grad_()
    eps = torch.tensor(
        [[[0.13, 0.52, 0.73], [0.91, 0.39, 4.0]]] * 2,
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    actual = dense.observe(fields, eps)
    grad = torch.autograd.grad(actual.sum(), (fields, eps), create_graph=True)
    second = torch.autograd.grad(grad[0].sum(), fields)[0]
    backend = dense._dense
    try:
        dense._dense = None
        reference = dense.observe(fields, eps)
        ref_grad = torch.autograd.grad(reference.sum(), (fields, eps), create_graph=True)
        ref_second = torch.autograd.grad(ref_grad[0].sum(), fields)[0]
    finally:
        dense._dense = backend
    for left, right in zip((actual, *grad, second), (reference, *ref_grad, ref_second)):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=3e-5)


def test_dense_prior_reuses_exact_mass_loads_and_cache(dense, monkeypatch):
    torch.manual_seed(91)
    actual = dense.sample_prior(64)
    backend = dense._dense
    try:
        dense._dense = None
        torch.manual_seed(91)
        reference = dense.sample_prior(64)
    finally:
        dense._dense = backend
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=2e-6)
    from flow_bed.simulators._inverse_pde_dense import DensePDEOperators

    reloaded = DensePDEOperators(dense, backend.directory.parent)
    assert reloaded.fingerprint == backend.fingerprint
    monkeypatch.setattr(dense, "_dense", reloaded)

    class NoSolve:
        def solve(self, *args, **kwargs):
            raise AssertionError("A cached dense call used a sparse LU solve")

    monkeypatch.setattr(dense, "_step_factor", NoSolve())
    monkeypatch.setattr(dense, "_prior_factor", NoSolve())
    monkeypatch.setattr(dense, "_finder", lambda *args: pytest.fail("CPU triangle finder used"))
    fields = dense.sample_prior(2)
    designs = dense.trajectory_design(dense.sample_displacements(2))
    assert dense.simulate(fields, designs).isfinite().all()


def test_gpu_lookup_handles_extreme_legal_actions_and_obstacle_interiors(dense):
    signs = torch.cartesian_prod(*[torch.tensor([-1.0, 1.0])] * 6)
    moves = (signs[:, None] * dense.displacement_bounds.float()).expand(-1, 4, -1)
    eps = dense.trajectory_design(moves)
    values = dense.observe(torch.ones(len(moves), dense.dim), eps)
    torch.testing.assert_close(values, torch.ones_like(values), rtol=3e-6, atol=3e-6)
    with pytest.raises(ValueError, match="buildings"):
        dense.observe(torch.ones(1, dense.dim), torch.tensor([[[0.35, 0.2, 0.4]]]))
