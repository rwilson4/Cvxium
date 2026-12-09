"""Safe bounds on the optimal value from repaired multipliers (issue #127)."""

import unittest
from typing import TYPE_CHECKING, Any
from unittest import mock

import numpy as np
import scipy.optimize
from parameterized import parameterized

from cvxium._typing import none_throws
from cvxium.linalg.systems import DiagonalSystem
from cvxium.problems.linear_constraints import (
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from cvxium.problems.objective import LinearObjective, QuadraticObjective
from cvxium.problems.problem import Problem
from cvxium.problems.quadratic_constraints import NormConstraintLayer
from cvxium.problems.result import ObjectiveOutcome, SolveStatus
from cvxium.problems.unboundedness import DualFeasibilityProblem
from cvxium.solvers.barrier_solver import BarrierSolver
from cvxium.solvers.hsd_solver import HsdSolver
from cvxium.solvers.primal_dual_solver import PrimalDualSolver
from cvxium.solvers.solver import Solver

if TYPE_CHECKING:
    from cvxium.problems.constraint_layers import ConstraintLayer

SOLVERS: list[type[Solver]] = [PrimalDualSolver, BarrierSolver, HsdSolver]


def _random_lp(seed: int, kind: str) -> tuple[Problem, float]:
    """Return a bounded random LP and its optimal value from HiGHS.

    ``kind`` is "lower" (w ≥ 0), "equality" (w ≥ 0 and A w = b) or "free" (no
    coordinate bounds; the cost is -Gᵀ u for u > 0, so the LP is bounded).
    """
    rng = np.random.default_rng(seed)
    n, m = 30, 20
    G = rng.standard_normal((m, n))
    x0 = rng.random(n)
    h = G @ x0 + rng.random(m)
    c = rng.random(n) - 0.2
    ineq: list[ConstraintLayer] = [LinearInequalityConstraintLayer(G, cu=h)]
    bounds: list[tuple[float | None, float | None]] = [(0.0, None)] * n
    A_eq = b_eq = None
    if kind == "free":
        c = -G.T @ rng.random(m)
        bounds = [(None, None)] * n
    else:
        ineq.insert(0, BoundsConstraintLayer(lb=np.zeros(n)))
    eq = None
    if kind == "equality":
        c = c + 0.3
        A_eq = rng.standard_normal((5, n))
        b_eq = A_eq @ x0
        eq = EqualityConstraintLayer(A_eq, b_eq)
    problem = Problem.minimize(LinearObjective(c)).subject_to(ineq=ineq, eq=eq)
    lp = scipy.optimize.linprog(
        c, A_ub=G, b_ub=h, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
    )
    assert lp.status == 0
    return problem, float(lp.fun)


class SafeBoundTest(unittest.TestCase):
    """``objective.safe_bound`` is a bound whatever the solve's tolerance."""

    @parameterized.expand(
        [
            (solver.__name__, solver, seed, kind)
            for solver in SOLVERS
            for kind in ("lower", "equality", "free")
            for seed in range(3)
        ]
    )
    def test_random_lp_bound_is_valid_and_tight(
        self, _: str, solver_type: type[Solver], seed: int, kind: str
    ) -> None:
        # Barrier's multipliers on these LPs leave reduced costs of either sign at
        # 1e-6, and HSD's at 1e-8: the raw dual point bounds nothing.
        problem, optimum = _random_lp(seed, kind)
        outcome = none_throws(problem.solve(solver=solver_type()).objective)
        bound = none_throws(outcome.safe_bound)
        self.assertLessEqual(bound, optimum + 1e-12 * max(1.0, abs(optimum)))
        self.assertGreaterEqual(bound, optimum - 1e-4 * max(1.0, abs(optimum)))
        self.assertLessEqual(none_throws(outcome.safe_bound_residual), 1e-12)

    def test_dual_degenerate_multipliers_need_the_correction_program(self) -> None:
        # Barrier leaves many reduced costs at 1e-6 on both sides of zero; the
        # least-squares step alone cannot fix all the signs.
        problem, optimum = _random_lp(0, "lower")
        corrections = []
        original = DualFeasibilityProblem._correction_lp

        def counted(self: DualFeasibilityProblem, *args: Any) -> Any:
            corrections.append(1)
            return original(self, *args)

        with mock.patch.object(DualFeasibilityProblem, "_correction_lp", counted):
            outcome = none_throws(problem.solve(solver=BarrierSolver()).objective)
        self.assertTrue(corrections)
        bound = none_throws(outcome.safe_bound)
        self.assertLessEqual(bound, optimum)
        self.assertGreaterEqual(bound, optimum - 1e-4)

    @parameterized.expand([(solver.__name__, solver) for solver in SOLVERS])
    def test_quadratic_program(self, _: str, solver_type: type[Solver]) -> None:
        rng = np.random.default_rng(4)
        n, m = 30, 20
        G = rng.standard_normal((m, n))
        h = G @ rng.random(n) + rng.random(m)
        objective = QuadraticObjective(
            rng.random(n) - 0.2, DiagonalSystem(rng.random(n))
        )
        problem = Problem.minimize(objective).subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(n)),
                LinearInequalityConstraintLayer(G, cu=h),
            ]
        )
        reference = none_throws(
            problem.solve(solver=PrimalDualSolver()).objective
        ).value
        outcome = none_throws(problem.solve(solver=solver_type()).objective)
        bound = none_throws(outcome.safe_bound)
        self.assertLessEqual(bound, reference + 1e-6)
        self.assertGreaterEqual(bound, reference - 1e-4)

    def test_norm_constrained_program(self) -> None:
        # minimize c'w over |w - a| <= 1: the optimum is c'a - |c|.
        c = np.array([1.0, -2.0, 0.5])
        a = np.array([0.3, 0.1, -0.2])
        problem = Problem.minimize(LinearObjective(c)).subject_to(
            ineq=[NormConstraintLayer(np.eye(3), a, 1.0)]
        )
        optimum = float(c @ a - np.linalg.norm(c))
        outcome = none_throws(problem.solve(solver=PrimalDualSolver()).objective)
        bound = none_throws(outcome.safe_bound)
        self.assertLessEqual(bound, optimum + 1e-12)
        self.assertGreaterEqual(bound, optimum - 1e-5)

    def test_maximization_gives_an_upper_bound(self) -> None:
        problem, optimum = _random_lp(0, "lower")
        flipped = Problem.maximize(
            LinearObjective(-np.asarray(none_throws(problem.obj).c))  # type: ignore[attr-defined]
        ).subject_to(ineq=problem.ineq)
        outcome = none_throws(flipped.solve(solver=BarrierSolver()).objective)
        bound = none_throws(outcome.safe_bound)
        self.assertGreaterEqual(bound, -optimum - 1e-12)
        self.assertLessEqual(bound, -optimum + 1e-4)

    def test_dual_value_above_the_optimum_is_corrected(self) -> None:
        # The example of issue #127: with OpenBLAS, HSD's dual value lies above the
        # optimum, so it bounds nothing. Which side it lands on is a matter of
        # rounding (with Accelerate it lands 1e-7 below), but the safe bound comes
        # from the repaired multipliers, not the dual value, and must be valid and
        # tight on either side.
        rng = np.random.default_rng(2)
        G = rng.standard_normal((40, 10))
        h = G @ rng.standard_normal(10) + rng.random(40)
        c = -G.T @ rng.random(40)
        problem = Problem.minimize(LinearObjective(c)).subject_to(
            ineq=[LinearInequalityConstraintLayer(G, cu=h)]
        )
        optimum = float(
            scipy.optimize.linprog(
                c, A_ub=G, b_ub=h, bounds=[(None, None)] * 10, method="highs"
            ).fun
        )
        outcome = none_throws(problem.solve(solver=HsdSolver()).objective)
        safe_bound = none_throws(outcome.safe_bound)
        self.assertLessEqual(safe_bound, optimum + 1e-12 * max(1.0, abs(optimum)))
        self.assertGreaterEqual(safe_bound, optimum - 1e-4 * max(1.0, abs(optimum)))

    def test_weakly_unbounded_program_has_no_finite_bound(self) -> None:
        # The other example of issue #127: without the dual check HSD calls this
        # OPTIMAL, with a finite dual value, though x0 can grow without limit.
        problem = Problem.minimize(LinearObjective(np.array([-1e-7, 1.0]))).subject_to(
            ineq=[BoundsConstraintLayer(lb=np.zeros(2), ub=np.array([np.inf, 1.0]))]
        )
        result = problem.solve(solver=HsdSolver(), certify_unbounded=False)
        outcome = none_throws(result.objective)
        self.assertEqual(none_throws(outcome.safe_bound), -np.inf)

    def test_an_unmet_free_coordinate_bounds_nothing(self) -> None:
        # The same program with general rows: the free coordinates' equations ask
        # for a negative multiplier, so the repair leaves residual 1, and the
        # "bound" lower_bound would give (0) is no bound at all.
        problem = Problem.minimize(LinearObjective(np.array([-1e-7, 1.0]))).subject_to(
            ineq=[
                LinearInequalityConstraintLayer(
                    np.array([[-1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]),
                    cu=np.array([0.0, 0.0, 1.0]),
                )
            ]
        )
        result = problem.solve(solver=HsdSolver(), certify_unbounded=False)
        outcome = none_throws(result.objective)
        self.assertEqual(none_throws(outcome.safe_bound), -np.inf)
        self.assertGreater(none_throws(outcome.safe_bound_residual), 0.5)

    def test_opting_out_and_certificates_leave_it_unset(self) -> None:
        problem, _ = _random_lp(1, "lower")
        outcome = none_throws(
            problem.solve(solver=PrimalDualSolver(), safe_bound=False).objective
        )
        self.assertIsNone(outcome.safe_bound)
        unbounded = Problem.minimize(LinearObjective(np.array([-1.0]))).subject_to(
            ineq=[BoundsConstraintLayer(lb=np.zeros(1))]
        )
        result = unbounded.solve(solver=PrimalDualSolver())
        self.assertIs(result.status, SolveStatus.UNBOUNDED)
        self.assertIsNone(none_throws(result.objective).safe_bound)

    def test_serialization_round_trip(self) -> None:
        outcome = ObjectiveOutcome(1.0, 1e-6, 0.999, 0.998, 1e-16)
        again = ObjectiveOutcome.from_dict(outcome.to_dict())
        self.assertEqual(again.safe_bound, 0.998)
        self.assertEqual(again.safe_bound_residual, 1e-16)
        older = {"value": 1.0, "suboptimality": 1e-6, "dual_value": 0.999}
        self.assertIsNone(ObjectiveOutcome.from_dict(older).safe_bound)
        self.assertEqual(outcome.negated().safe_bound, -0.998)


if __name__ == "__main__":
    unittest.main()
