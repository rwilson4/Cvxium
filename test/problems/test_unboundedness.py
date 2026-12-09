"""Unboundedness through the dual's infeasibility (issue #55)."""

import unittest
from dataclasses import replace

import numpy as np
import numpy.typing as npt
import scipy.linalg
import scipy.sparse
from parameterized import parameterized

from cvxium._typing import none_throws
from cvxium.linalg.systems import (
    BandedSystem,
    BlockDiagonalSystem,
    DenseSystem,
    DiagonalSystem,
    MatrixSystem,
    ZeroSystem,
)
from cvxium.problems.linear_constraints import (
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from cvxium.problems.objective import (
    LinearObjective,
    Objective,
    QuadraticObjective,
)
from cvxium.problems.problem import Problem
from cvxium.problems.quadratic_constraints import (
    NormConstraintLayer,
    ObjectiveConstraintLayer,
    SquaredNormConstraintLayer,
)
from cvxium.problems.result import SolveStatus
from cvxium.problems.unboundedness import (
    _hessian_pieces,
    _needs_dual_check,
    certify_unbounded,
    find_unbounded_ray,
    verify_ray,
)
from cvxium.solvers.barrier_solver import BarrierSolver, _BarrierAdapter
from cvxium.solvers.hsd_solver import HsdSolver
from cvxium.solvers.primal_dual_solver import PrimalDualSolver
from cvxium.solvers.solver import Solver

_SOLVERS = [(PrimalDualSolver,), (HsdSolver,), (BarrierSolver,)]


def _weak_descent(eps: float, as_rows: bool) -> Problem:
    """minimize -eps w_0 + w_1 over w_0 >= 0, 0 <= w_1 <= 1: unbounded along e_0."""
    c = np.array([-eps, 1.0])
    if as_rows:
        G = np.array([[-1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
        layer = LinearInequalityConstraintLayer(G, cu=np.array([0.0, 0.0, 1.0]))
        return Problem.minimize(LinearObjective(c)).subject_to(ineq=[layer])
    bounds = BoundsConstraintLayer(lb=[0.0, 0.0], ub=[np.inf, 1.0])
    return Problem.minimize(LinearObjective(c)).subject_to(ineq=[bounds])


_QP_BOUNDS = BoundsConstraintLayer(lb=[0.0, -np.inf, 0.0], ub=[np.inf, np.inf, 1.0])


def _qp(eps: float, kind: str) -> Problem:
    """minimize -eps w_0 + 0.3 w_1 + (1/2) wᵀ Q w over w_0 >= 0, 0 <= w_2 <= 1.

    Q has no curvature along w_0, so the problem is unbounded along e_0 for every
    eps > 0; with c_0 = +eps it is bounded. ``kind`` picks Q's structure: curvature on
    w_1 alone, a dense block coupling w_1 and w_2, or the rank-one κ κᵀ, κ = (0, 1, 1).
    """
    c = np.array([-eps, 0.3, 0.0])
    hessian: MatrixSystem
    if kind == "diagonal":
        hessian = DiagonalSystem(np.array([0.0, 1.0, 0.0]))
    elif kind == "dense":
        Q = np.zeros((3, 3))
        Q[1:, 1:] = [[2.0, 1.0], [1.0, 1.0]]
        hessian = DenseSystem(Q)
    else:
        hessian = ZeroSystem(3).low_rank_update(np.array([0.0, 1.0, 1.0]))
    return Problem.minimize(QuadraticObjective(c, hessian)).subject_to(
        ineq=[_QP_BOUNDS]
    )


_QP_KINDS = ["diagonal", "dense", "low_rank"]


class DualFeasibilityProblemTest(unittest.TestCase):
    """The compressed dual system and its maps."""

    def test_coordinates_are_classified_by_their_bounds(self) -> None:
        problem = Problem.minimize(LinearObjective(np.ones(4))).subject_to(
            eq=EqualityConstraintLayer(np.ones((1, 4)), np.array([1.0])),
            ineq=[
                BoundsConstraintLayer(
                    lb=[0.0, -np.inf, 0.0, -np.inf], ub=[np.inf, 2.0, 1.0, np.inf]
                ),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, 1.0, 0.0, 0.0]]), cu=np.array([3.0])
                ),
            ],
        )
        dual = problem.make_dual_feasibility()
        np.testing.assert_array_equal(dual.lower_only, [0])
        np.testing.assert_array_equal(dual.upper_only, [1])
        np.testing.assert_array_equal(dual.free, [3])
        self.assertEqual(dual.num_general_rows, 1)
        assert dual.problem is not None
        # y = [lambda; nu]: one general row and one equality.
        self.assertEqual(dual.problem.dimension, 2)
        # lambda >= 0, then the lower-only row, then the upper-only row.
        self.assertEqual(len(dual.problem.ineq), 3)
        assert dual.problem.eq is not None
        self.assertEqual(np.asarray(dual.problem.eq.A).shape, (1, 2))

    def test_a_fully_boxed_problem_has_no_dual_constraints(self) -> None:
        problem = Problem.minimize(LinearObjective(np.array([-1.0, 1.0])))
        problem = problem.subject_to(
            ineq=[BoundsConstraintLayer(lb=np.zeros(2), ub=np.ones(2))]
        )
        dual = problem.make_dual_feasibility()
        self.assertIsNone(dual.problem)
        self.assertEqual(find_unbounded_ray(problem).outcome, "bounded")
        self.assertEqual(find_unbounded_ray(problem).lower_bound, -1.0)

    def test_rejects_a_nonconvex_quadratic(self) -> None:
        # Maximizing a convex quadratic is not a convex program.
        objective = QuadraticObjective(np.zeros(2), DiagonalSystem(np.ones(2)))
        bounds = BoundsConstraintLayer(lb=np.zeros(2))
        problem = Problem.maximize(objective).subject_to(ineq=[bounds])
        with self.assertRaises(ValueError):
            problem.make_dual_feasibility()

    def test_rejects_a_negative_low_rank_weight(self) -> None:
        # Q = I - 0.1 κ κᵀ is positive definite, but folding a negative weight into
        # the range would be unsound in general, so it is refused.
        hessian = DiagonalSystem(np.ones(3)).low_rank_update(
            np.array([[0.0], [1.0], [1.0]]), np.array([-0.1])
        )
        objective = QuadraticObjective(np.array([-1.0, 0.0, 0.0]), hessian)
        problem = Problem.minimize(objective).subject_to(ineq=[_QP_BOUNDS])
        with self.assertRaises(ValueError):
            problem.make_dual_feasibility()

    def test_verify_ray_rejects_a_direction_that_leaves_the_set(self) -> None:
        dual = _weak_descent(1.0, as_rows=True).make_dual_feasibility()
        self.assertIsNone(verify_ray(dual, np.array([1.0, 1.0])))  # w_1 <= 1
        self.assertIsNone(verify_ray(dual, np.array([-1.0, 0.0])))  # w_0 >= 0
        self.assertIsNone(verify_ray(dual, np.array([0.0, -1.0])))  # w_1 >= 0
        ray = verify_ray(dual, np.array([2.0, 0.0]))
        assert ray is not None
        self.assertAlmostEqual(float(dual.c @ ray), -1.0)


class FindUnboundedRayTest(unittest.TestCase):
    """``find_unbounded_ray`` on the cases of issue #55."""

    @parameterized.expand([(1e-7,), (1e-4,), (1.0,)])
    def test_weak_descent_on_bounds(self, eps: float) -> None:
        # No general rows: the dual has no variables, and r = c is checked directly.
        diagnosis = find_unbounded_ray(_weak_descent(eps, as_rows=False))
        self.assertEqual(diagnosis.outcome, "unbounded")
        assert diagnosis.ray is not None
        np.testing.assert_allclose(diagnosis.ray, [1.0 / eps, 0.0])

    @parameterized.expand([(1e-7,), (1e-4,), (1.0,)])
    def test_weak_descent_on_rows(self, eps: float) -> None:
        # The default solver's Phase I certifies the dual infeasible even when the
        # margin, eps, is below the solve tolerance.
        problem = _weak_descent(eps, as_rows=True)
        diagnosis = find_unbounded_ray(problem, x0=np.array([0.5, 0.5]))
        self.assertEqual(diagnosis.outcome, "unbounded")
        assert diagnosis.ray is not None and diagnosis.point is not None
        np.testing.assert_allclose(diagnosis.ray, [1.0 / eps, 0.0], rtol=1e-9)
        self.assertTrue(problem.is_feasible(diagnosis.point))

    @parameterized.expand(_SOLVERS)
    def test_unbounded_along_a_mixed_ray(self, solver_type: type[Solver]) -> None:
        # w >= 0 and w_0 - w_1 <= 1 with c = (-1, -1): every d >= 0 with
        # d_0 <= d_1 descends.
        problem = Problem.minimize(LinearObjective(np.array([-1.0, -1.0])))
        problem = problem.subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(2)),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, -1.0]]), cu=np.array([1.0])
                ),
            ]
        )
        diagnosis = find_unbounded_ray(problem, solver=solver_type())
        self.assertEqual(diagnosis.outcome, "unbounded")
        d = diagnosis.ray
        assert d is not None
        self.assertGreaterEqual(float(d.min()), 0.0)
        self.assertLessEqual(float(d[0] - d[1]), 1e-12)
        self.assertAlmostEqual(float(np.array([-1.0, -1.0]) @ d), -1.0)

    @parameterized.expand(_SOLVERS)
    def test_bounded_lp_gives_a_valid_lower_bound(
        self, solver_type: type[Solver]
    ) -> None:
        # minimize w_0 + w_1 over w >= 0, w_0 + w_1 >= 1: p* = 1.
        problem = Problem.minimize(LinearObjective(np.array([1.0, 1.0])))
        problem = problem.subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(2)),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, 1.0]]), cl=np.array([1.0])
                ),
            ]
        )
        diagnosis = find_unbounded_ray(problem, solver=solver_type())
        self.assertEqual(diagnosis.outcome, "bounded")
        assert diagnosis.lower_bound is not None
        self.assertLessEqual(diagnosis.lower_bound, 1.0 + 1e-12)
        self.assertIsNone(diagnosis.ray)

    @parameterized.expand(_SOLVERS)
    def test_infeasible_primal_is_not_unbounded(
        self, solver_type: type[Solver]
    ) -> None:
        # The descending ray (1, 1) exists, but w_0 - w_1 >= 1 and <= -1 cannot
        # both hold: dual infeasibility alone must not give "unbounded".
        problem = Problem.minimize(LinearObjective(np.array([-1.0, -1.0])))
        problem = problem.subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(2)),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, -1.0]]), cl=np.array([1.0])
                ),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, -1.0]]), cu=np.array([-1.0])
                ),
            ]
        )
        diagnosis = find_unbounded_ray(problem, solver=solver_type())
        self.assertEqual(diagnosis.outcome, "infeasible")
        self.assertIsNone(diagnosis.point)

    @parameterized.expand(_SOLVERS)
    def test_free_coordinates_with_an_equality(self, solver_type: type[Solver]) -> None:
        # minimize w_0 - w_1 subject to w_0 + w_1 = 1, w_0 <= 5, both free:
        # unbounded along (-1, 1).
        problem = Problem.minimize(LinearObjective(np.array([1.0, -1.0])))
        problem = problem.subject_to(
            eq=EqualityConstraintLayer(np.array([[1.0, 1.0]]), np.array([1.0])),
            ineq=[
                LinearInequalityConstraintLayer(
                    np.array([[1.0, 0.0]]), cu=np.array([5.0])
                )
            ],
        )
        diagnosis = find_unbounded_ray(problem, solver=solver_type())
        self.assertEqual(diagnosis.outcome, "unbounded")
        np.testing.assert_allclose(none(diagnosis.ray), [-0.5, 0.5], rtol=1e-9)

    @parameterized.expand(_SOLVERS)
    def test_free_lineality_space_is_bounded(self, solver_type: type[Solver]) -> None:
        # w_1 is free but costs nothing: a lineality direction, not a descent.
        problem = Problem.minimize(LinearObjective(np.array([1.0, 0.0])))
        problem = problem.subject_to(
            ineq=[
                BoundsConstraintLayer(lb=[0.0, -np.inf]),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, 0.0]]), cu=np.array([3.0])
                ),
            ]
        )
        diagnosis = find_unbounded_ray(problem, solver=solver_type())
        self.assertEqual(diagnosis.outcome, "bounded")
        assert diagnosis.lower_bound is not None
        self.assertLessEqual(diagnosis.lower_bound, 1e-9)

    def test_equality_only_dual_takes_the_least_squares_ray(self) -> None:
        # No general rows, an equality, both coordinates free: the dual system is
        # [1 1]^T nu = -c, infeasible for c = (1, -1).
        problem = Problem(
            obj=LinearObjective(np.array([1.0, -1.0])),
            eq=EqualityConstraintLayer(np.array([[1.0, 1.0]]), np.array([1.0])),
        )
        dual = problem.make_dual_feasibility()
        assert dual.problem is not None
        self.assertEqual(dual.problem.ineq, [])
        diagnosis = find_unbounded_ray(problem)
        self.assertEqual(diagnosis.outcome, "unbounded")
        np.testing.assert_allclose(none(diagnosis.ray), [-0.5, 0.5], rtol=1e-9)


class SparseUnboundedTest(unittest.TestCase):
    """Many coordinates, few general rows: the dual system is small."""

    @parameterized.expand([(PrimalDualSolver,), (HsdSolver,)])
    def test_a_coordinate_no_row_touches(self, solver_type: type[Solver]) -> None:
        # Of 2,000 coordinates, 200 are bounded only below and the rest are boxed;
        # every row pushes the open coordinates up, so only coordinate j, which no
        # row touches and whose cost is -1e-6, descends. Its dual row is 0 >= 1e-6,
        # so the Farkas certificate rests on a row that vanishes identically.
        rng = np.random.default_rng(0)
        M, m = 2000, 20
        G = scipy.sparse.random(m, M, density=0.05, random_state=1, format="csc")
        G.data = np.abs(G.data)
        ub = np.ones(M)
        open_idx = rng.choice(M, 200, replace=False)
        ub[open_idx] = np.inf
        j = int(open_idx[0])
        G[:, j] = 0.0
        G = G.tocsr()
        G.eliminate_zeros()
        c = rng.uniform(0.1, 1.0, M)
        c[j] = -1e-6
        h = np.asarray(G.sum(axis=1)).ravel() + 1.0
        problem = Problem.minimize(LinearObjective(c)).subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(M), ub=ub),
                LinearInequalityConstraintLayer(G, cu=h),
            ]
        )
        dual = problem.make_dual_feasibility()
        assert dual.problem is not None
        self.assertEqual(dual.problem.dimension, m)
        diagnosis = find_unbounded_ray(
            problem, solver=solver_type(), x0=np.full(M, 0.5)
        )
        self.assertEqual(diagnosis.outcome, "unbounded")
        # Any nonnegative combination of rays with negative total slope is a ray
        # (coordinates no row touches may join e_j), so check the conditions.
        d = none(diagnosis.ray)
        self.assertGreater(d[j], 0.0)
        self.assertGreaterEqual(float(d.min()), 0.0)
        np.testing.assert_array_equal(d[ub < np.inf], 0.0)
        self.assertLessEqual(float(np.max(G @ d)), 1e-12)
        self.assertAlmostEqual(float(c @ d), -1.0)


class HsdCertificatePrecedenceTest(unittest.TestCase):
    """A verified HSD certificate is not replaced by an earlier soft iterate."""

    def test_nearly_feasible_system_keeps_its_certificate(self) -> None:
        # The dual feasibility system of minimize -1e-4 w_0 + w_1 over w >= 0,
        # w_1 <= 1 (rows, not bounds): infeasible by 1e-4, so an early iterate
        # meets the soft tolerance before τ collapses onto a certificate.
        G = np.array([[-1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
        problem = Problem.minimize(LinearObjective(np.array([-1e-4, 1.0])))
        problem = problem.subject_to(
            ineq=[LinearInequalityConstraintLayer(G, cu=np.array([0.0, 0.0, 1.0]))]
        )
        dual = problem.make_dual_feasibility().problem
        assert dual is not None
        result = HsdSolver().solve(dual)
        self.assertIs(result.status, SolveStatus.INFEASIBLE)
        assert result.certificate is not None
        self.assertEqual(result.certificate.kind, "infeasible")


class SolveCertifiesUnboundedTest(unittest.TestCase):
    """``Problem.solve`` checks a doubtful linear program's dual (issue #55)."""

    @parameterized.expand(
        [
            (solver_type, eps, as_rows)
            for solver_type in (PrimalDualSolver, BarrierSolver, HsdSolver)
            for eps in (1e-7, 1e-4)
            for as_rows in (False, True)
        ]
    )
    def test_weak_descent_is_unbounded(
        self, solver_type: type[Solver], eps: float, as_rows: bool
    ) -> None:
        # Some solvers alone miss this ray (MAX_ITERATIONS, or OPTIMAL/ACCEPTABLE
        # with an uncertified bound); the dual check finds it.
        problem = _weak_descent(eps, as_rows=as_rows)
        x0 = None if solver_type is HsdSolver else np.array([0.5, 0.5])
        result = problem.solve(solver=solver_type(), x0=x0)
        self.assertIs(result.status, SolveStatus.UNBOUNDED)
        assert result.certificate is not None
        d = none(result.certificate.primal_witness)
        self.assertGreater(d[0], 0.0)
        self.assertAlmostEqual(d[1], 0.0, places=12)
        self.assertTrue(problem.is_feasible(np.asarray(result.solution)))

    def test_opting_out_keeps_the_solver_outcome(self) -> None:
        problem = _weak_descent(1e-7, as_rows=False)
        result = problem.solve(solver=HsdSolver(), certify_unbounded=False)
        self.assertIs(result.status, SolveStatus.OPTIMAL)

    def test_the_barrier_certifies_the_weak_ray_itself(self) -> None:
        # Its own ray watch used to need exact zeros and raised a line-search error
        # here; it now verifies through the dual's tolerance (issue #47).
        problem = _weak_descent(1e-7, as_rows=False)
        result = problem.solve(
            solver=BarrierSolver(),
            x0=np.array([0.5, 0.5]),
            certify_unbounded=False,
        )
        self.assertIs(result.status, SolveStatus.UNBOUNDED)

    def test_no_finite_dual_value_bounds_nothing(self) -> None:
        # PD stops short on the weak descent; its dual value is -inf, so its
        # suboptimality cannot be the (finite) surrogate gap.
        problem = _weak_descent(1e-7, as_rows=False)
        result = problem.solve(
            solver=PrimalDualSolver(),
            x0=np.array([0.5, 0.5]),
            certify_unbounded=False,
        )
        objective = none_throws(result.objective)
        self.assertEqual(objective.dual_value, -np.inf)
        self.assertEqual(objective.suboptimality, np.inf)

    def test_unbounded_above_when_maximizing(self) -> None:
        problem = Problem.maximize(LinearObjective(np.array([1e-7, -1.0])))
        problem = problem.subject_to(
            ineq=[BoundsConstraintLayer(lb=[0.0, 0.0], ub=[np.inf, 1.0])]
        )
        result = problem.solve(solver=HsdSolver())
        self.assertIs(result.status, SolveStatus.UNBOUNDED)

    @parameterized.expand(_SOLVERS)
    def test_a_bounded_solve_is_left_alone(self, solver_type: type[Solver]) -> None:
        # minimize w_0 + w_1 over w >= 0, w_0 + w_1 >= 1, with a free w_2 that
        # costs nothing: converged, certified, and not touched by the check.
        problem = Problem.minimize(LinearObjective(np.array([1.0, 1.0, 0.0])))
        problem = problem.subject_to(
            ineq=[
                BoundsConstraintLayer(lb=[0.0, 0.0, -np.inf]),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                    cl=np.array([1.0, -1.0]),
                    cu=np.array([np.inf, 1.0]),
                ),
            ]
        )
        checked = problem.solve(solver=solver_type())
        plain = problem.solve(solver=solver_type(), certify_unbounded=False)
        self.assertIn(checked.status, (SolveStatus.OPTIMAL, SolveStatus.ACCEPTABLE))
        self.assertIs(checked.status, plain.status)
        np.testing.assert_array_equal(checked.solution, plain.solution)

    def test_a_bounded_solve_that_stops_short_keeps_its_status(self) -> None:
        # A result that stopped short sends the problem to the dual check, which
        # finds the dual feasible: no ray, so the result stands.
        problem = Problem.minimize(LinearObjective(np.array([1.0, 2.0])))
        problem = problem.subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(2)),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, 1.0]]), cl=np.array([1.0])
                ),
            ]
        )
        solver = PrimalDualSolver()
        stopped = replace(
            problem.solve(solver=solver, certify_unbounded=False),
            status=SolveStatus.MAX_ITERATIONS,
        )
        dual = problem.make_dual_feasibility()
        self.assertTrue(_needs_dual_check(dual, stopped))
        self.assertIsNone(certify_unbounded(problem, solver, result=stopped))
        self.assertEqual(find_unbounded_ray(problem).outcome, "bounded")


def none(x: np.ndarray | None) -> np.ndarray:
    """Narrow an optional array for an assertion."""
    assert x is not None
    return x


class QuadraticUnboundedTest(unittest.TestCase):
    """A convex QP is unbounded exactly when a recession ray has P d = 0, cᵀ d < 0."""

    def test_hessian_pieces_read_each_structure(self) -> None:
        A = (
            np.diag(np.full(5, 4.0))
            + np.diag(np.ones(4), 1)
            + np.diag(np.ones(4), -1)
            + np.diag(np.full(3, 0.5), 2)
            + np.diag(np.full(3, 0.5), -2)
        )
        lower = np.array([np.r_[np.diag(A, -k), np.zeros(k)] for k in range(3)])
        upper = np.array([np.r_[np.zeros(2 - k), np.diag(A, 2 - k)] for k in range(3)])
        for ab, is_lower in [(lower, True), (upper, False)]:
            P, F = _hessian_pieces(BandedSystem(ab, lower=is_lower))
            np.testing.assert_array_equal(P.toarray(), A)
            self.assertEqual(F.shape, (5, 0))
        kappa = np.array([1.0, 1.0])
        blocks = BlockDiagonalSystem(
            [DiagonalSystem(np.ones(2)), ZeroSystem(2).low_rank_update(kappa)]
        )
        P, F = _hessian_pieces(blocks)
        np.testing.assert_array_equal(P.toarray(), np.diag([1.0, 1.0, 0.0, 0.0]))
        np.testing.assert_array_equal(F.toarray().ravel(), [0.0, 0.0, 1.0, 1.0])

    @parameterized.expand([(kind,) for kind in _QP_KINDS])
    def test_curvature_free_descent_is_found(self, kind: str) -> None:
        problem = _qp(1e-7, kind)
        diagnosis = find_unbounded_ray(problem)
        self.assertEqual(diagnosis.outcome, "unbounded", diagnosis.message)
        ray = none(diagnosis.ray)
        np.testing.assert_allclose(ray, [1e7, 0.0, 0.0])

    @parameterized.expand([(kind,) for kind in _QP_KINDS])
    def test_bounded_qp_gives_a_valid_lower_bound(self, kind: str) -> None:
        problem = _qp(-0.5, kind)  # c_0 = +0.5 >= 0 on a lower-bounded coordinate
        diagnosis = find_unbounded_ray(problem)
        self.assertEqual(diagnosis.outcome, "bounded", diagnosis.message)
        bound = none_throws(diagnosis.lower_bound)
        result = problem.solve(solver=PrimalDualSolver(), x0=np.array([0.5, 0.0, 0.5]))
        value = none_throws(result.objective).value
        # Any dual-feasible point certifies a bound; the feasibility solve need not
        # find the best one.
        self.assertTrue(np.isfinite(bound))
        self.assertLessEqual(bound, value + 1e-9)

    def test_a_ray_with_curvature_is_rejected(self) -> None:
        dual = _qp(1.0, "dense").make_dual_feasibility()
        # Along e_0 - e_1 the linear cost falls, -1 - 0.3, but Q e_1 != 0.
        self.assertIsNone(verify_ray(dual, np.array([1.0, -1.0, 0.0])))
        self.assertIsNotNone(verify_ray(dual, np.array([1.0, 0.0, 0.0])))

    @parameterized.expand(
        [
            (solver_type, kind, eps)
            for (solver_type,) in _SOLVERS
            for kind in _QP_KINDS
            for eps in (1e-7, 1e-4)
        ]
    )
    def test_solve_reports_unbounded(
        self, solver_type: type[Solver], kind: str, eps: float
    ) -> None:
        x0 = None if solver_type is HsdSolver else np.array([0.5, 0.0, 0.5])
        result = _qp(eps, kind).solve(solver=solver_type(), x0=x0)
        self.assertIs(result.status, SolveStatus.UNBOUNDED, result.message)


def _cylinder(c: npt.NDArray[np.float64]) -> Problem:
    """minimize cᵀ w over |w_1 - 1| <= 1 (a norm layer, B = e_1ᵀ), w_0 >= 0."""
    norm = NormConstraintLayer(np.array([[0.0, 1.0]]), np.array([1.0]), 1.0)
    bounds = BoundsConstraintLayer(lb=[0.0, -np.inf])
    return Problem.minimize(LinearObjective(c)).subject_to(ineq=[norm, bounds])


def _parabola_problem(c: npt.NDArray[np.float64]) -> Problem:
    """minimize cᵀ (x, y) over x² <= y, written as an ObjectiveConstraintLayer."""
    f = QuadraticObjective(np.array([0.0, -1.0]), DiagonalSystem(np.array([2.0, 0.0])))
    return Problem.minimize(LinearObjective(c)).subject_to(
        ineq=[ObjectiveConstraintLayer(f, 0.0)]
    )


class QuadraticConstraintTest(unittest.TestCase):
    """Rays and bounds through the closure of a QCQP's dual (an LP)."""

    @parameterized.expand([(1e-7,), (1.0,)])
    def test_descent_along_a_cylinder_is_found(self, eps: float) -> None:
        problem = _cylinder(np.array([-eps, 1.0]))
        diagnosis = find_unbounded_ray(problem, x0=np.array([1.0, 1.0]))
        self.assertEqual(diagnosis.outcome, "unbounded", diagnosis.message)
        np.testing.assert_allclose(none(diagnosis.ray), [1.0 / eps, 0.0])

    @parameterized.expand([(PrimalDualSolver,), (BarrierSolver,)])
    def test_solve_reports_a_slight_cylinder_descent(
        self, solver_type: type[Solver]
    ) -> None:
        # Without the dual check PD stops at MAX_ITERATIONS and Barrier raises.
        problem = _cylinder(np.array([-1e-7, 1.0]))
        result = problem.solve(solver=solver_type(), x0=np.array([1.0, 1.0]))
        self.assertIs(result.status, SolveStatus.UNBOUNDED, result.message)

    def test_a_ray_must_keep_the_constraint_flat(self) -> None:
        dual = _cylinder(np.array([1.0, -1.0])).make_dual_feasibility()
        # Along e_1 the cost falls, but |w_1 - 1| grows: B d != 0.
        self.assertIsNone(verify_ray(dual, np.array([0.0, 1.0])))

    @parameterized.expand(
        [
            ("cylinder", _cylinder(np.array([1.0, 1.0])), 0.0),
            ("epigraph", _parabola_problem(np.array([0.0, 1.0])), 0.0),
        ]
    )
    def test_bounded_problems_give_valid_bounds(
        self, _: str, problem: Problem, optimum: float
    ) -> None:
        diagnosis = find_unbounded_ray(problem)
        self.assertEqual(diagnosis.outcome, "bounded", diagnosis.message)
        bound = none_throws(diagnosis.lower_bound)
        self.assertTrue(np.isfinite(bound))
        self.assertLessEqual(bound, optimum + 1e-9)

    def test_a_ball_is_bounded_and_skipped_by_solve(self) -> None:
        objective = LinearObjective(np.array([1.0, 1.0]))
        problem = Problem.minimize(objective).subject_to(
            ineq=[SquaredNormConstraintLayer(1.0, 2)]
        )
        diagnosis = find_unbounded_ray(problem)
        self.assertEqual(diagnosis.outcome, "bounded", diagnosis.message)
        self.assertLessEqual(none_throws(diagnosis.lower_bound), -np.sqrt(2.0))
        self.assertIsNone(certify_unbounded(problem, PrimalDualSolver(), error=None))

    def test_a_parabola_has_no_ray_and_is_not_called_bounded(self) -> None:
        # minimize x over x² <= y falls along (-t, t²) but along no ray; the dual's
        # closure is feasible only with the constraint's multiplier at zero.
        problem = _parabola_problem(np.array([1.0, 0.0]))
        diagnosis = find_unbounded_ray(problem, x0=np.array([0.0, 1.0]))
        self.assertEqual(diagnosis.outcome, "inconclusive")
        self.assertIn("curve", diagnosis.message)

    def test_the_perspective_term_needs_a_positive_multiplier(self) -> None:
        dual = _parabola_problem(np.array([1.0, 0.0])).make_dual_feasibility()
        y = np.array([0.0, -0.5])  # λ = 0, η = -1/2: in the closure only
        np.testing.assert_allclose(dual.reduced_costs(y), [0.0, 0.0])
        self.assertEqual(dual.lower_bound(y)[0], -np.inf)
        self.assertTrue(dual.zero_weight_curvature(y))
        dual = _parabola_problem(np.array([0.0, 1.0])).make_dual_feasibility()
        y = np.array([1.0, 0.0])  # min y over x² <= y: λ = 1 bounds it by 0
        self.assertEqual(dual.lower_bound(y), (0.0, 0.0))
        self.assertFalse(dual.zero_weight_curvature(y))


def _many_free(unbounded: str) -> tuple[Problem, npt.NDArray[np.float64]]:
    """200 free coordinates, 100 nonnegative ones, 3 sparse rows and 2 equalities.

    ``unbounded`` is "no" (c is in the dual cone), "one_sided" (a nonnegative
    coordinate no row touches has cost -1e-6) or "free" (a free coordinate no row
    touches has cost 1e-6, so the ray moves it alone).
    """
    rng = np.random.default_rng(3)
    M, n_free, m, p = 300, 200, 3, 2
    G = rng.standard_normal((m, M))
    A = rng.standard_normal((p, M))
    lb = np.r_[np.full(n_free, -np.inf), np.zeros(M - n_free)]
    slack = np.r_[np.zeros(n_free), rng.random(M - n_free)]
    c = -(G.T @ rng.random(m)) - A.T @ rng.standard_normal(p) + slack
    if unbounded != "no":
        j = M - 1 if unbounded == "one_sided" else 0
        G[:, j] = 0.0
        A[:, j] = 0.0
        c[j] = -1e-6 if unbounded == "one_sided" else 1e-6
    x0 = np.r_[np.zeros(n_free), np.ones(M - n_free)]
    problem = Problem.minimize(LinearObjective(c)).subject_to(
        ineq=[
            BoundsConstraintLayer(lb=lb),
            LinearInequalityConstraintLayer(G, cu=G @ x0 + 1.0),
        ],
        eq=EqualityConstraintLayer(A, A @ x0),
    )
    return problem, x0


class ManyFreeCoordinatesTest(unittest.TestCase):
    """The free coordinates' rows are reduced to at most m + p independent ones."""

    def test_the_equality_block_has_independent_rows(self) -> None:
        problem, _ = _many_free("no")
        dual = problem.make_dual_feasibility()
        eq = none_throws(none_throws(dual.problem).eq)
        self.assertLessEqual(eq.A.shape[0], 5)
        self.assertEqual(eq.A.shape[1], 5)

    @parameterized.expand(
        [
            ("no", "bounded"),
            ("one_sided", "unbounded"),
            ("free", "unbounded"),
        ]
    )
    def test_verdicts(self, kind: str, outcome: str) -> None:
        problem, x0 = _many_free(kind)
        for solver in (PrimalDualSolver(), HsdSolver()):
            diagnosis = find_unbounded_ray(problem, solver=solver, x0=x0)
            self.assertEqual(diagnosis.outcome, outcome, diagnosis.message)
        if outcome == "unbounded":
            # Rays are not unique; the planted coordinate must move the right way.
            ray = none(diagnosis.ray)
            if kind == "free":
                self.assertLess(ray[0], 0.0)
            else:
                self.assertGreater(ray[299], 0.0)


if __name__ == "__main__":
    unittest.main()


def _dense_low_rank_qp(
    shift: float = 0.0,
) -> tuple[
    Problem,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """The example of issue #47: a dense rank-4 Q with a descending null direction.

    Only 8 rows bound 12 free coordinates, so the cost falls along a direction in
    null(Q) that keeps every row; no computed direction makes Q d exactly zero.
    ``shift`` adds shift * I to Q, which removes the null space.

    Returns the problem, a strictly feasible start, Q, c and the rows G.
    """
    rng = np.random.default_rng(0)
    n = 12
    F = rng.standard_normal((n, 4))
    Q = F @ F.T + shift * np.eye(n)
    G = rng.standard_normal((20, n))[:8]
    x_c = rng.standard_normal(n)
    h = G @ x_c + 1.0
    c = rng.standard_normal(n)
    problem = Problem.minimize(
        QuadraticObjective(c=c, hessian_contribution=DenseSystem(Q))
    ).subject_to(ineq=[LinearInequalityConstraintLayer(G, cu=h)])
    return problem, x_c, Q, c, G


class InSolverRayTest(unittest.TestCase):
    """The solvers' own ray checks share ``verify_ray``'s tolerance (issue #47)."""

    @parameterized.expand([(BarrierSolver,), (PrimalDualSolver,)])
    def test_dense_low_rank_nullspace_ray_is_certified_directly(
        self, solver_type: type[Solver]
    ) -> None:
        # Before: Barrier raised from its line search, and PD ran 1000 iterations
        # to MAX_ITERATIONS with the objective at -1e248.
        problem, x_c, Q, c, G = _dense_low_rank_qp()
        result = solver_type().solve(problem, x_c)
        self.assertIs(result.status, SolveStatus.UNBOUNDED, result.message)
        self.assertLessEqual(result.n_iterations, 10)
        d = none_throws(none_throws(result.certificate).primal_witness)
        scale = float(np.linalg.norm(Q)) * float(np.linalg.norm(d))
        self.assertLess(float(np.linalg.norm(Q @ d)), 1e-9 * scale)
        self.assertLess(float(c @ d), 0.0)
        self.assertLessEqual(float(np.max(G @ d)), 1e-9 * float(np.abs(G).sum()))

    def test_curvature_along_the_ray_is_still_rejected(self) -> None:
        # The ray certified on the rank-4 Q keeps every row; with 1e-6 I added to Q
        # it has curvature well above rounding, the problem is bounded, and only
        # that curvature can reject it.
        problem, x_c, *_ = _dense_low_rank_qp()
        result = PrimalDualSolver().solve(problem, x_c)
        d = none_throws(none_throws(result.certificate).primal_witness)
        d = d / float(np.linalg.norm(d))
        self.assertIsNotNone(_BarrierAdapter(problem).recession_ray(x_c, d))
        curved, *_ = _dense_low_rank_qp(shift=1e-6)
        self.assertIsNone(_BarrierAdapter(curved).recession_ray(x_c, d))


class _PositiveDomainObjective(Objective):
    """f0(w) = -sum log w, which refuses to be evaluated off its domain w > 0."""

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def evaluate(self, w: npt.NDArray[np.float64]) -> float:
        if np.any(w <= 0.0):
            raise AssertionError("evaluated off the domain")
        return float(-np.sum(np.log(w)))

    def gradient(self, w: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if np.any(w <= 0.0):
            raise AssertionError("gradient taken off the domain")
        return np.asarray(-1.0 / w)

    def hessian_multiply(
        self, w: npt.NDArray[np.float64], v: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        return np.asarray(v / np.square(w))

    def hessian_contribution(self, w: npt.NDArray[np.float64]) -> MatrixSystem:
        return DiagonalSystem(1.0 / np.square(w))


class GeneralObjectiveDomainTest(unittest.TestCase):
    """The dual check declines a general objective without touching the origin.

    Problem.solve builds the dual system after every solve for its safe bound. An
    objective whose domain excludes the origin (KL divergence, log barrier) must be
    declined before it is evaluated there: PyRake's KL calibrations otherwise warned
    on log(0) at every solve.
    """

    def test_objective_is_declined_before_evaluation(self) -> None:
        problem = Problem.minimize(_PositiveDomainObjective(3)).subject_to(
            ineq=[BoundsConstraintLayer(lb=np.zeros(3), ub=np.ones(3))],
        )
        with self.assertRaises(ValueError):
            problem.make_dual_feasibility()

    def test_objective_constraint_is_declined_before_evaluation(self) -> None:
        problem = Problem.minimize(LinearObjective(np.ones(3))).subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(3), ub=np.ones(3)),
                ObjectiveConstraintLayer(_PositiveDomainObjective(3), 10.0),
            ],
        )
        with self.assertRaises(ValueError):
            problem.make_dual_feasibility()
