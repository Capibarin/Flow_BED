"""Paper-mesh topology, domain geometry, and transport integration."""

import numpy as np
import pytest
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from flow_bed.simulators.inverse_pde import InversePDE, _build_mesh


@pytest.fixture(scope="module")
def paper_mesh():
    return _build_mesh("paper", 20, InversePDE.buildings)


@pytest.mark.parametrize("resolution, vertices, triangles", [(20, 417, 720), (40, 1555, 2880)])
def test_structured_mesh_keeps_existing_resolution_control(resolution, vertices, triangles):
    mesh = _build_mesh("structured", resolution, InversePDE.buildings)
    assert mesh.nvertices == vertices
    assert mesh.nelements == triangles


def test_paper_mesh_reproduces_reported_dimension_and_two_holes(paper_mesh):
    mesh = paper_mesh
    assert mesh.nvertices == 7863
    assert mesh.nelements == 15264
    assert len(mesh.boundary_facets()) == 464
    # One connected planar domain with two holes has Euler characteristic -1.
    assert mesh.nvertices - mesh.facets.shape[1] + mesh.nelements == -1
    points = mesh.p[:, mesh.t]
    first, second = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    areas = np.abs(first[0] * second[1] - first[1] * second[0]) / 2
    assert (areas > 0).all()
    assert areas.sum() == pytest.approx(0.9, abs=1e-12)
    assert np.all((mesh.p >= 0) & (mesh.p <= 1))


def test_paper_mesh_boundaries_follow_outer_walls_and_buildings(paper_mesh):
    mesh = paper_mesh
    edges = mesh.facets[:, mesh.boundary_facets()]
    vertices, indices = np.unique(edges, return_inverse=True)
    edge_indices = indices.reshape(2, -1)
    adjacency = coo_matrix(
        (np.ones(edges.shape[1]), edge_indices), shape=(len(vertices), len(vertices))
    )
    assert connected_components(adjacency, directed=False, return_labels=False) == 3
    endpoints = mesh.p[:, edges]
    edge_lengths = np.linalg.norm(endpoints[:, 1] - endpoints[:, 0], axis=0)
    assert edge_lengths.sum() == pytest.approx(5.8, abs=1e-12)
    midpoint = endpoints.mean(axis=1)
    x, y = midpoint
    outer = np.isclose(x, 0) | np.isclose(x, 1) | np.isclose(y, 0) | np.isclose(y, 1)
    classified = outer.copy()
    for xmin, xmax, ymin, ymax in InversePDE.buildings:
        vertical = (np.isclose(x, xmin) | np.isclose(x, xmax)) & (y > ymin) & (y < ymax)
        horizontal = (np.isclose(y, ymin) | np.isclose(y, ymax)) & (x > xmin) & (x < xmax)
        building = vertical | horizontal
        assert building.any()
        assert edge_lengths[building].sum() == pytest.approx(
            2 * (xmax - xmin + ymax - ymin), abs=1e-12
        )
        classified |= building
    assert classified.all()


def test_invalid_mesh_choice_is_rejected_before_simulator_setup():
    with pytest.raises(ValueError, match="mesh"):
        InversePDE(mesh="unknown")


@pytest.mark.slow
def test_paper_mesh_runs_transport_and_differentiable_observations():
    sim = InversePDE(mesh="paper")
    assert sim.dim == 7863
    coordinates = torch.as_tensor(sim.mesh.p, dtype=torch.float64)
    theta = torch.stack((torch.full((sim.dim,), 3.0), 2 + coordinates[0] + coordinates[1]))
    states = sim.solve(theta)
    assert states.shape == (2, 41, 7863)
    assert torch.allclose(states[0], torch.full_like(states[0], 9.0), atol=1e-8, rtol=1e-8)
    mass_weights = torch.as_tensor(np.asarray(sim.mass_matrix.sum(axis=1)).ravel())
    total_mass = states @ mass_weights
    assert torch.allclose(total_mass, total_mass[:, :1].expand_as(total_mass), atol=1e-7)
    samples = sim.sample_prior(2)
    assert samples.shape == (2, 7863) and torch.isfinite(samples).all()
    theta = theta[1:].requires_grad_()
    eps = torch.tensor([[[0.13, 0.52, 0.73]]], dtype=torch.float64, requires_grad=True)
    mean = sim.observe(theta, eps)
    field_grad, design_grad = torch.autograd.grad(mean.sum(), (theta, eps))
    assert torch.isfinite(mean).all()
    assert torch.isfinite(field_grad).all() and field_grad.norm() > 0
    assert torch.isfinite(design_grad).all() and design_grad.norm() > 0
