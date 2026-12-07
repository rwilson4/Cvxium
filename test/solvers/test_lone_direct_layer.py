"""A direct curved layer as the only inequality layer, with no x0 (issue #107).

The direct form of Phase I hoists the active layer to the objective and keeps the
background layers as constraints. With no background layers that leaves no inequality
layer, which the interior-point solvers reject, so ``Problem.make_phase1`` builds the
slack form instead: minimize s subject to f(w) ≤ s.
"""

from __future__ import annotations

import unittest
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from parameterized import parameterized

from cvxium.linalg.systems import DiagonalSystem
from cvxium.problems.linear_constraints import EqualityConstraintLayer
from cvxium.problems.objective import QuadraticObjective
from cvxium.problems.problem import Problem
from cvxium.problems.quadratic_constraints import (
    NormConstraintLayer,
    ObjectiveConstraintLayer,
    SquaredNormConstraintLayer,
)
from cvxium.solvers.barrier_solver import BarrierSolver
from cvxium.solvers.optimization import ProblemCertifiablyInfeasibleError
from cvxium.solvers.primal_dual_solver import PrimalDualSolver

if TYPE_CHECKING:
    from collections.abc import Callable

    from cvxium.problems.constraint_layers import ConstraintLayer
    from cvxium.solvers.solver import Solver

N = 3


def _layer(kind: str) -> tuple[ConstraintLayer, npt.NDArray[np.float64], float, float]:
    """The layer, a strictly feasible point, and sums b of 1^T w that the
    layer meets (with that point on the manifold) and misses."""
    ones = np.ones(N)
    if kind == "squared_norm":  # w^T w <= 1, around the origin
        return (
            SquaredNormConstraintLayer(phi=1.0, dimension=N),
            0.1 / N * ones,
            0.1,
            5.0,
        )
    if kind == "norm_offset":  # ||w - 3|| <= 1: the origin is outside
        layer = NormConstraintLayer(B=np.eye(N), c=3.0 * ones, phi=1.0)
        return layer, 3.0 * ones, 9.0, 50.0
    if kind == "norm_wide":  # |1^T w - 3| <= 0.5: B has rank one, f a flat valley
        layer = NormConstraintLayer(B=ones[None, :], c=np.array([3.0]), phi=0.5)
        return layer, ones, 3.0, 50.0
    # 1/2 w^T w - 1^T w <= -1/2, a ball of radius sqrt(2) around 1
    curved = QuadraticObjective(c=-ones, hessian_contribution=DiagonalSystem(ones))
    return ObjectiveConstraintLayer(curved, upper_bound=-0.5), ones, 3.0, 50.0


def _problem(layer: ConstraintLayer, b: float | None) -> Problem:
    objective = QuadraticObjective(
        c=np.ones(N), hessian_contribution=DiagonalSystem(np.ones(N))
    )
    eq = (
        None
        if b is None
        else EqualityConstraintLayer(A=np.ones((1, N)), b=np.array([b]))
    )
    return Problem.minimize(objective).subject_to(eq=eq, ineq=[layer])


_KINDS = ("squared_norm", "norm_offset", "norm_wide", "objective_constraint")
_SOLVERS: list[tuple[str, Callable[[], Solver]]] = [
    ("primal_dual", PrimalDualSolver),
    ("barrier", BarrierSolver),
]


class LoneDirectLayerTest(unittest.TestCase):
    """Phase I for a lone direct layer runs in slack form (#107)."""

    @parameterized.expand(
        [
            (f"{kind}_{eq}_{name}", kind, eq, solver)
            for kind in _KINDS
            for eq in ("no_equality", "equality")
            for name, solver in _SOLVERS
        ]
    )
    def test_solves_without_x0(
        self, _name: str, kind: str, eq: str, solver: Callable[[], Solver]
    ) -> None:
        """No x0: the solve matches one started from a strictly feasible point."""
        layer, x_feasible, b_feasible, _ = _layer(kind)
        problem = _problem(layer, None if eq == "no_equality" else b_feasible)
        result = problem.solve(solver=solver())
        self.assertTrue(result.succeeded, result.message)
        self.assertTrue(problem.is_feasible(result.solution))
        if problem.eq is not None:
            self.assertTrue(problem.eq.is_satisfied(result.solution))
        reference = problem.solve(solver=solver(), x0=x_feasible)
        self.assertAlmostEqual(
            result.objective_value, reference.objective_value, delta=1e-6
        )

    @parameterized.expand(
        [
            (f"{kind}_{name}", kind, solver)
            for kind in _KINDS
            for name, solver in _SOLVERS
        ]
    )
    def test_an_infeasible_equality_is_certified(
        self, _name: str, kind: str, solver: Callable[[], Solver]
    ) -> None:
        """A manifold that misses the layer is certified infeasible, not rejected."""
        layer, _, _, b_infeasible = _layer(kind)
        with self.assertRaises(ProblemCertifiablyInfeasibleError):
            _problem(layer, b_infeasible).solve(solver=solver())

    def test_phase1_takes_the_slack_form(self) -> None:
        layer, _, b, _ = _layer("squared_norm")
        phase1, x0 = _problem(layer, b).make_phase1(np.zeros(N))
        self.assertEqual(phase1.dimension, N + 1)
        self.assertEqual(len(x0), N + 1)
        self.assertGreaterEqual(len(phase1.ineq), 1)
        self.assertFalse(phase1.ineq[-1].is_linear)  # the wrapper keeps the curvature


class SquaredNormStepBoundTest(unittest.TestCase):
    """``btls_max_step`` stays accurate for a step almost all in the shift (#107)."""

    def test_a_tiny_w_step_does_not_cancel_to_zero(self) -> None:
        layer = SquaredNormConstraintLayer(phi=1.0, dimension=N)
        w = np.full(N, 0.5)  # w^T w = 0.75
        shift, ds = 1.0, -1.0  # w^T w < phi + shift + alpha ds = 2 - alpha
        dw = np.full(N, 1e-17)
        alpha = layer.btls_max_step(w, dw, shift=shift, ds=ds)
        self.assertAlmostEqual(alpha, 1.25, places=12)


if __name__ == "__main__":
    unittest.main()
