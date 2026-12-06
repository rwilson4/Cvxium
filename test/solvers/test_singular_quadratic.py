"""Regression tests for QPs whose Hessian Q is singular.

With Q positive semidefinite but singular (some variables enter only linearly), the
Lagrangian is linear along null(Q), so the mini-Newton of ``evaluate_dual`` cannot
minimize it. That used to leave every dual bound at -inf, so:
- ``BarrierSolver`` reported multipliers from an arbitrary step (the "best" of all-inf
  dual values), far from stationary;
- ``PrimalDualSolver`` could not certify its gap, and reported ``MAX_ITERATIONS`` for
  a solve that had converged.
The fix certifies the bound through the Wolfe-dual correction, and the primal-dual
step solve refines once, since the reduced system is nearly singular along null(Q)
late in the solve.
"""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
from parameterized import parameterized

from cvxium.linalg.systems import DenseSystem
from cvxium.problems.linear_constraints import (
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from cvxium.problems.objective import QuadraticObjective
from cvxium.problems.problem import Problem
from cvxium.problems.result import SolveResult, SolveStatus
from cvxium.solvers.barrier_solver import BarrierSolver
from cvxium.solvers.primal_dual_solver import PrimalDualSolver
from cvxium.solvers.settings import OptimizationSettings, PrimalDualSettings

N, RANK, M = 30, 10, 60


def _problem(
    with_equality: bool,
) -> tuple[
    Problem, npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
]:
    """A random QP with rank-10 Q over 30 variables, bounds and 60 inequalities."""
    rng = np.random.default_rng(1)
    F = rng.standard_normal((N, RANK))
    F[RANK:] = 0.0  # the last 20 variables have no curvature
    Q = F @ F.T
    q = rng.standard_normal(N)
    G = rng.standard_normal((M, N))
    h = G @ rng.uniform(0.5, 1.0, N) + 0.5
    eq = (
        EqualityConstraintLayer(A=np.ones((1, N)), b=np.array([0.7 * N]))
        if with_equality
        else None
    )
    problem = Problem.minimize(
        QuadraticObjective(c=q, hessian_contribution=DenseSystem(Q))
    ).subject_to(
        eq=eq,
        ineq=[
            BoundsConstraintLayer(lb=0.0, dimension=N),
            LinearInequalityConstraintLayer(G, cu=h),
        ],
    )
    return problem, Q, q, G


def _stationarity_residual(
    problem: Problem,
    Q: npt.NDArray[np.float64],
    q: npt.NDArray[np.float64],
    G: npt.NDArray[np.float64],
    result: SolveResult,
) -> float:
    """Relative ‖Q x + q + G^T y - z + A^T ν‖ at the returned point and multipliers."""
    x = result.solution
    lam = result.inequality_multipliers
    z, y = lam[:N], lam[N:]
    terms = [Q @ x, q, G.T @ y, -z]
    if problem.eq is not None:
        terms.append(problem.eq.A.T @ result.equality_multipliers)
    scale = 1.0 + max(float(np.abs(t).max()) for t in terms)
    return float(np.abs(sum(terms)).max()) / scale


_CASES = [
    (f"{solver.__name__}_{'eq' if eq else 'ineq'}", solver, eq)
    for solver in (BarrierSolver, PrimalDualSolver)
    for eq in (False, True)
]


class SingularQuadraticTest(unittest.TestCase):
    """Both interior-point solvers certify and report duals with a singular Q."""

    @parameterized.expand(_CASES)
    def test_certified_optimal_with_stationary_duals(
        self, _: str, solver_cls: type, with_equality: bool
    ) -> None:
        problem, Q, q, G = _problem(with_equality)
        result = problem.solve(solver=solver_cls())
        self.assertIs(result.status, SolveStatus.OPTIMAL)
        self.assertTrue(np.isfinite(result.dual_value))
        gap = result.objective_value - result.dual_value
        self.assertGreaterEqual(gap, -1e-9)
        self.assertLessEqual(gap, 1e-5)
        self.assertLessEqual(_stationarity_residual(problem, Q, q, G, result), 1e-4)

    @parameterized.expand([("ineq", False), ("eq", True)])
    def test_dual_bounds_the_other_solvers_optimum(
        self, _name: str, with_equality: bool
    ) -> None:
        # Weak duality across solvers: each certified bound sits below the other
        # solver's (feasible) objective value.
        problem = _problem(with_equality)[0]
        barrier = problem.solve(solver=BarrierSolver())
        primal_dual = problem.solve(solver=PrimalDualSolver())
        self.assertLessEqual(barrier.dual_value, primal_dual.objective_value + 1e-9)
        self.assertLessEqual(primal_dual.dual_value, barrier.objective_value + 1e-9)


class BadlyScaledTest(unittest.TestCase):
    """The dual correction re-solves when its clamp costs stationarity (#65).

    With the objective scaled by 1e-6, primal-dual's absolute stopping test passes
    while ‖r_dual‖ is still a sizeable fraction of ‖∇f0‖, so the correction to
    stationarity is large and drives a few small multipliers negative. Clamping them
    to zero left a residual far above rounding, every weighting was rejected, and
    the solve ended at ``MAX_ITERATIONS`` with no bound. Fixing those multipliers at
    zero and re-solving the correction certifies it.
    """

    @staticmethod
    def _problem() -> Problem:
        """The singular-Q QP, objective scaled by 1e-6, rows by up to 1e±3.

        The seeds pick an instance on which the clamp loses stationarity, so that
        ``test_without_the_retry_the_bound_is_lost`` holds; that depends on the
        iterate the solve stops at, and the first instance (seeds 1 and 2) stopped
        stationary enough to need no retry once the Mehrotra step was safeguarded
        (issue #64).
        """
        rng = np.random.default_rng(7)
        F = rng.standard_normal((N, RANK))
        F[RANK:] = 0.0
        q = rng.standard_normal(N)
        G = rng.standard_normal((M, N))
        h = G @ rng.uniform(0.5, 1.0, N) + 0.5
        rows = np.vstack([-np.eye(N), G])
        upper = np.concatenate([np.zeros(N), h])
        d = np.exp(np.random.default_rng(0).uniform(-np.log(1e3), np.log(1e3), N + M))
        return Problem.minimize(
            QuadraticObjective(
                c=1e-6 * q, hessian_contribution=DenseSystem(1e-6 * (F @ F.T))
            )
        ).subject_to(
            eq=EqualityConstraintLayer(
                A=1e3 * np.ones((1, N)), b=np.array([1e3 * 0.7 * N])
            ),
            ineq=[LinearInequalityConstraintLayer(d[:, None] * rows, cu=d * upper)],
        )

    # The retry guards the Phase I path, whose strictly feasible start lands on the
    # clamp; the infeasible start (#101) does not need it here.
    _PHASE1 = OptimizationSettings(
        primal_dual=PrimalDualSettings(infeasible_start=False)
    )

    def test_primal_dual_certifies_a_valid_bound(self) -> None:
        problem = self._problem()
        result = problem.solve(solver=PrimalDualSolver())
        self.assertIs(result.status, SolveStatus.OPTIMAL, result.message)
        self.assertTrue(np.isfinite(result.dual_value))
        result = problem.solve(solver=PrimalDualSolver(self._PHASE1))
        self.assertIs(result.status, SolveStatus.OPTIMAL, result.message)
        self.assertTrue(np.isfinite(result.dual_value))
        barrier = problem.solve(solver=BarrierSolver())
        self.assertIs(barrier.status, SolveStatus.OPTIMAL, barrier.message)
        # Weak duality against the other solver's feasible point.
        self.assertLessEqual(result.dual_value, barrier.objective_value + 1e-12)
        self.assertLessEqual(barrier.dual_value, result.objective_value + 1e-12)

    def test_without_the_retry_the_bound_is_lost(self) -> None:
        # Guards that the test above exercises the retry: with no passes the
        # clamp's lost stationarity leaves no certified bound.
        import cvxium.solvers.barrier_solver as barrier_module

        with patch.object(barrier_module, "_DUAL_ACTIVE_SET_PASSES", 0):
            result = self._problem().solve(solver=PrimalDualSolver(self._PHASE1))
        self.assertFalse(np.isfinite(result.dual_value))


class FreeVariablesTest(unittest.TestCase):
    """A singular Q with no bounds layer, so nothing adds a diagonal (#61).

    The Hessian Q + G^T diag(d) G is then a low-rank update on the singular dense
    base Q, whose Woodbury solve failed at the base's factorization although the sum
    is positive definite. The solves still finished, but only through the singular
    Newton step's damped retry (#71), which every Newton step then needed; the
    update is now folded into the dense base instead.
    """

    @staticmethod
    def _problem() -> Problem:
        rng = np.random.default_rng(0)
        n = 12
        F = rng.standard_normal((n, 4))
        G = rng.standard_normal((20, n))
        x_c = rng.standard_normal(n)
        return Problem.minimize(
            QuadraticObjective(
                c=rng.standard_normal(n), hessian_contribution=DenseSystem(F @ F.T)
            )
        ).subject_to(ineq=[LinearInequalityConstraintLayer(G, cu=G @ x_c + 1.0)])

    def test_both_solvers_agree_with_certified_duals(self) -> None:
        problem = self._problem()
        barrier = problem.solve(solver=BarrierSolver())
        primal_dual = problem.solve(solver=PrimalDualSolver())
        for result in (barrier, primal_dual):
            self.assertIn(
                result.status,
                (SolveStatus.OPTIMAL, SolveStatus.ACCEPTABLE),
                result.message,
            )
            self.assertTrue(np.isfinite(result.dual_value))
        self.assertAlmostEqual(
            barrier.objective_value, primal_dual.objective_value, delta=1e-6
        )
        self.assertLessEqual(barrier.dual_value, primal_dual.objective_value + 1e-9)
        self.assertLessEqual(primal_dual.dual_value, barrier.objective_value + 1e-9)

    def test_the_barrier_needs_no_damped_retry(self) -> None:
        import cvxium.solvers.barrier_solver as barrier_module

        calls: list[int] = []
        damping = barrier_module._singular_damping

        def counted(system: Any, rhs: npt.NDArray[np.float64]) -> Any:
            calls.append(1)
            return damping(system, rhs)

        with patch.object(barrier_module, "_singular_damping", counted):
            result = self._problem().solve(solver=BarrierSolver())
        self.assertEqual(result.status, SolveStatus.OPTIMAL, result.message)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
