"""Steady incompressible cavity flow for the contaminant transport simulator.

The mixed Taylor--Hood discretization is assembled only at simulator setup;
the inverse parameter enters the subsequent transport solve, not this flow.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import bmat
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from skfem import Basis, BilinearForm, ElementTriP1, ElementTriP2, ElementVector, asm
from skfem.helpers import ddot, div, dot, grad, mul


@BilinearForm
def _viscosity(u, v, w):
    return ddot(grad(u), grad(v))


@BilinearForm
def _divergence(u, q, w):
    return q * div(u)


@BilinearForm
def _convection(u, v, w):
    return dot(mul(grad(u), w.velocity), v)


@BilinearForm
def _convection_derivative(u, v, w):
    return dot(mul(grad(w.velocity), u), v)


def solve_velocity(mesh, reynolds=100.0, flow_direction=1, tolerance=1e-8, max_iter=100):
    """Return a P2 vector basis and steady Navier--Stokes velocity coefficients.

    On the unit square's left/right walls the imposed velocities are
    ``(0, flow_direction)`` and ``(0, -flow_direction)``, respectively.
    All other boundaries, including the buildings, have zero velocity.
    Top/bottom conditions take precedence at the four outer corners.

    A P1 pressure and P2 velocity (Taylor--Hood) pair avoids pressure
    stabilization. Damped Newton iterations start from a Stokes solution;
    Reynolds-number continuation is tried if the direct solve stalls.
    Failure to reach the requested residual tolerance raises RuntimeError.
    """
    if not np.isfinite(reynolds) or reynolds <= 0:
        raise ValueError("reynolds must be finite and positive")
    if flow_direction not in (-1, 1):
        raise ValueError("flow_direction must be -1 or 1")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")

    velocity_basis = Basis(mesh, ElementVector(ElementTriP2()), intorder=4)
    pressure_basis = Basis(mesh, ElementTriP1(), intorder=4)
    stiffness = asm(_viscosity, velocity_basis).tocsr()
    divergence = asm(_divergence, velocity_basis, pressure_basis).tocsr()
    nv, np_ = velocity_basis.N, pressure_basis.N

    boundary = velocity_basis.get_dofs().all()
    vertical_boundary = np.intersect1d(boundary, velocity_basis.split_indices()[1])
    x, y = velocity_basis.doflocs[:, vertical_boundary]
    imposed = np.zeros(nv + np_)
    away_from_corners = (~np.isclose(y, 0.0)) & (~np.isclose(y, 1.0))
    imposed[vertical_boundary] = (
        flow_direction
        * away_from_corners
        * (np.isclose(x, 0.0).astype(float) - np.isclose(x, 1.0).astype(float))
    )
    # Pressure is defined up to a constant. Fix one coefficient as a gauge.
    fixed = np.concatenate((boundary, [nv]))
    free = np.setdiff1d(np.arange(nv + np_), fixed)

    def mixed(velocity_matrix):
        return bmat([[velocity_matrix, -divergence.T], [-divergence, None]], format="csr")

    def linear_solve(matrix, rhs):
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                result = spsolve(matrix[free][:, free].tocsc(), rhs)
            except (MatrixRankWarning, RuntimeError, ValueError) as exc:
                raise RuntimeError("Navier--Stokes linear solve failed") from exc
        if not np.isfinite(result).all():
            raise RuntimeError("Navier--Stokes linear solve returned nonfinite values")
        return result

    def stokes(re):
        system = mixed(stiffness / re)
        solution = imposed.copy()
        solution[free] = linear_solve(system, -(system @ imposed)[free])
        return solution

    def residual(solution, re):
        advection = asm(
            _convection, velocity_basis, velocity=velocity_basis.interpolate(solution[:nv])
        )
        return mixed(stiffness / re + advection) @ solution

    def newton(initial, re):
        solution = initial.copy()
        for _ in range(max_iter):
            velocity = velocity_basis.interpolate(solution[:nv])
            advection = asm(_convection, velocity_basis, velocity=velocity)
            system = mixed(stiffness / re + advection)
            res = (system @ solution)[free]
            norm = np.linalg.norm(res)
            if norm <= tolerance:
                return solution
            derivative = asm(_convection_derivative, velocity_basis, velocity=velocity)
            increment = linear_solve(mixed(stiffness / re + advection + derivative), -res)
            step = 1.0
            for _ in range(16):
                trial = solution.copy()
                trial[free] += step * increment
                trial_norm = np.linalg.norm(residual(trial, re)[free])
                if np.isfinite(trial_norm) and trial_norm < norm * (1.0 - 1e-4 * step):
                    solution = trial
                    break
                step *= 0.5
            else:
                return None
        return solution if np.linalg.norm(residual(solution, re)[free]) <= tolerance else None

    solution = newton(stokes(reynolds), reynolds)
    if solution is None:
        # Reusing each converged solution is more reliable than forcing a
        # large nonlinear change when the requested flow is strongly driven.
        stages = [re for re in (1.0, 5.0, 10.0, 25.0, 50.0) if re < reynolds]
        stages.append(float(reynolds))
        solution = stokes(stages[0])
        for re in stages:
            solution = newton(solution, re)
            if solution is None:
                raise RuntimeError(
                    f"Steady Navier--Stokes solve did not converge at Reynolds number {re:g} "
                    f"within {max_iter} iterations (tolerance {tolerance:g})"
                )
    return velocity_basis, solution[:nv]
