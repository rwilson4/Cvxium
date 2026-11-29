"""A linear layer with more rows than variables, solved to the end (issue #74).

With m > n rows the barrier Hessian diag(eta) + G^T diag(d) G is an update wider than
the dimension. Near the optimum d = 1 / f^2 spans 20 or more orders of magnitude, and
the Woodbury solve that was used for it lost the Newton step entirely: on a scaled,
mostly linear objective the barrier failed with ``InteriorPointMethodError`` and the
primal-dual solver ran to its iteration cap.
"""

from __future__ import annotations

import unittest

import numpy as np
import numpy.typing as npt
from parameterized import parameterized

from cvxium.linalg.systems import DiagonalSystem
from cvxium.problems.linear_constraints import (
    BoundsConstraintLayer,
    LinearInequalityConstraintLayer,
)
from cvxium.problems.objective import QuadraticObjective
from cvxium.problems.problem import Problem
from cvxium.problems.result import SolveStatus
from cvxium.solvers.barrier_solver import BarrierSolver
from cvxium.solvers.primal_dual_solver import PrimalDualSolver


def _problem(
    n: int = 20, m: int = 60, scale: float = 1e6, seed: int = 0
) -> tuple[Problem, npt.NDArray[np.float64]]:
    """Issue #74's generator: bounds, m random rows, curvature on ~10% of variables."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n))
    x_c = rng.uniform(1.0, 2.0, n)
    h = A @ x_c + rng.uniform(0.1, 1.0, m)
    c = scale * rng.uniform(-1.0, 1.0, n)
    q = scale * rng.uniform(0.0, 1.0, n) * (rng.random(n) < 0.1)
    problem = Problem.minimize(
        QuadraticObjective(c=c, hessian_contribution=DiagonalSystem(q))
    ).subject_to(
        ineq=[
            BoundsConstraintLayer(lb=0.0, ub=10.0, dimension=n),
            LinearInequalityConstraintLayer(A, cu=h),
        ]
    )
    return problem, x_c


class WideLinearLayerTest(unittest.TestCase):
    @parameterized.expand(
        [("barrier", BarrierSolver), ("primal_dual", PrimalDualSolver)]
    )
    def test_the_solve_finishes(
        self, _name: str, solver: type[BarrierSolver] | type[PrimalDualSolver]
    ) -> None:
        problem, x_c = _problem()
        result = problem.solve(solver=solver(), x0=x_c)
        # An absolute 1e-6 on an objective of 1e7 asks for 13 digits; ACCEPTABLE is
        # the honest outcome there, a failure is not.
        self.assertIn(
            result.status, (SolveStatus.OPTIMAL, SolveStatus.ACCEPTABLE), result.message
        )
        self.assertTrue(problem.is_feasible(result.solution))

    def test_the_solvers_agree(self) -> None:
        problem, x_c = _problem()
        barrier = problem.solve(solver=BarrierSolver(), x0=x_c)
        primal_dual = problem.solve(solver=PrimalDualSolver(), x0=x_c)
        self.assertAlmostEqual(
            barrier.objective_value,
            primal_dual.objective_value,
            delta=1e-9 * abs(primal_dual.objective_value),
        )
