"""Tests for implicit-equality presolve and diagnosis (issue #63)."""

import logging
import unittest

import numpy as np
import numpy.typing as npt
import scipy.sparse
from parameterized import parameterized

from cvxium.linalg.systems import (
    BandedSaddleFactory,
    DiagonalSystem,
    SparseSaddleFactory,
)
from cvxium.problems.linear_constraints import (
    BandedLinearInequalityLayer,
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from cvxium.problems.objective import LinearObjective, QuadraticObjective
from cvxium.problems.presolve import find_implicit_equalities, presolve
from cvxium.problems.problem import Problem
from cvxium.problems.quadratic_constraints import NormConstraintLayer
from cvxium.problems.result import SolveStatus
from cvxium.solvers.barrier_solver import BarrierSolver
from cvxium.solvers.optimization import ProblemMarginallyFeasibleError
from cvxium.solvers.primal_dual_solver import PrimalDualSolver
from cvxium.solvers.solver import Solver


def _qp_with_pair(seed: int = 0, M: int = 8, m: int = 12) -> tuple[
    QuadraticObjective,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    float,
]:
    """A strictly feasible QP's data, plus an equality direction g and value."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, M))
    cu = A @ rng.standard_normal(M) + 1.0
    obj = QuadraticObjective(
        c=rng.standard_normal(M), hessian_contribution=DiagonalSystem(np.ones(M))
    )
    g = rng.standard_normal(M)
    return obj, A, cu, g, 0.3


class ImplicitEqualitiesLayerTest(unittest.TestCase):
    """LinearInequalityConstraintLayer.implicit_equalities."""

    def test_opposed_pair(self) -> None:
        """Rows g <= h and -g <= -h form one equality with value h."""
        g = np.array([1.0, -2.0, 0.5])
        A = np.vstack([[1.0, 1.0, 1.0], g, -g])
        layer = LinearInequalityConstraintLayer(A, cu=np.array([5.0, 0.3, -0.3]))
        (eq,) = layer.implicit_equalities()
        np.testing.assert_array_equal(eq.rows, [1, 2])
        self.assertEqual(eq.representative, 1)
        self.assertAlmostEqual(eq.value, 0.3)
        # Upper side of row 1 (constraint 1) has gradient +g; row 2's has -g.
        self.assertEqual((eq.upper_constraint, eq.upper_scale), (1, 1.0))
        self.assertEqual((eq.lower_constraint, eq.lower_scale), (2, -1.0))

    def test_scaled_rows_and_two_sided_row(self) -> None:
        """Rows matching up to scale, one of them two-sided, are grouped."""
        g = np.array([2.0, 0.0, -1.0])
        A = np.vstack([g, -3.0 * g, 0.5 * g])
        # g w in [-inf, 0.6], -3 g w <= -1.8 (g w >= 0.6), 0.5 g w in [0, 10].
        cl = np.array([-np.inf, -np.inf, 0.0])
        cu = np.array([0.6, -1.8, 10.0])
        (eq,) = LinearInequalityConstraintLayer(A, cl=cl, cu=cu).implicit_equalities()
        np.testing.assert_array_equal(eq.rows, [0, 1, 2])
        self.assertAlmostEqual(eq.value, 0.6)
        self.assertEqual(eq.upper_constraint, 0)
        self.assertEqual(eq.lower_constraint, 1)
        self.assertAlmostEqual(eq.lower_scale, -3.0)

    @parameterized.expand(
        [
            ("gap", -0.2999),  # -g <= -0.2999 leaves g w in [0.2999, 0.3]
            ("crossing", -0.4),  # infeasible; left for Phase I to certify
        ]
    )
    def test_no_equality(self, _name: str, h2: float) -> None:
        """A positive gap, or bounds that cross, is not an implicit equality."""
        g = np.array([1.0, 2.0])
        layer = LinearInequalityConstraintLayer(
            np.vstack([g, -g]), cu=np.array([0.3, h2])
        )
        self.assertEqual(layer.implicit_equalities(), ())

    def test_sparse_matches_dense(self) -> None:
        """A sparse A gives the same groups."""
        g = np.array([0.0, 1.5, 0.0, -1.0])
        A = np.vstack([np.eye(4), g, -g])
        cu = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        dense = LinearInequalityConstraintLayer(A, cu=cu).implicit_equalities()
        sparse = LinearInequalityConstraintLayer(
            scipy.sparse.coo_matrix(A), cu=cu
        ).implicit_equalities()
        self.assertEqual(len(dense), 1)
        self.assertEqual(len(sparse), 1)
        np.testing.assert_array_equal(dense[0].rows, sparse[0].rows)
        self.assertEqual(dense[0].value, sparse[0].value)


class PresolveTest(unittest.TestCase):
    """cvxium.presolve and PresolvedProblem."""

    def test_no_pairs_is_identity(self) -> None:
        """A problem without implicit equalities comes back unchanged."""
        obj, A, cu, _, _ = _qp_with_pair()
        problem = Problem.minimize(obj).subject_to(
            ineq=[LinearInequalityConstraintLayer(A, cu=cu)]
        )
        presolved = presolve(problem)
        self.assertFalse(presolved.changed)
        self.assertIs(presolved.problem, problem)

    @parameterized.expand([("dense", False), ("sparse", True)])
    def test_appends_to_existing_equality(self, _name: str, sparse: bool) -> None:
        """Moved rows stack under the existing equality rows, keeping its factory."""
        obj, A, cu, g, h = _qp_with_pair()
        A2 = np.vstack([A, g, -g])
        cu2 = np.concatenate([cu, [h, -h]])
        E = np.ones((1, A.shape[1]))
        eq = (
            EqualityConstraintLayer(
                scipy.sparse.csr_matrix(E),
                np.array([0.0]),
                saddle_factory=SparseSaddleFactory(),
            )
            if sparse
            else EqualityConstraintLayer(E, np.array([0.0]))
        )
        problem = Problem.minimize(obj).subject_to(
            eq=eq, ineq=[LinearInequalityConstraintLayer(A2, cu=cu2)]
        )
        presolved = presolve(problem)
        reduced_eq = presolved.problem.eq
        assert reduced_eq is not None
        self.assertEqual(reduced_eq.num_eq_constraints, 2)
        self.assertEqual(scipy.sparse.issparse(reduced_eq.A), sparse)
        self.assertIs(reduced_eq.saddle_factory, eq.saddle_factory)
        A_eq = reduced_eq.A.toarray() if sparse else reduced_eq.A
        np.testing.assert_array_equal(A_eq[1], g)
        self.assertEqual(reduced_eq.b[1], h)
        self.assertEqual(presolved.problem.num_inequality_constraints(), A.shape[0])
        (moved,) = presolved.equalities
        self.assertEqual(moved.layer, 0)
        np.testing.assert_array_equal(moved.rows, [A.shape[0], A.shape[0] + 1])

    def test_layer_of_only_pairs_is_dropped(self) -> None:
        """A layer whose rows all move is removed; the other layers stay in order."""
        g = np.array([1.0, -1.0, 0.0])
        bounds = BoundsConstraintLayer(lb=-np.ones(3), ub=np.ones(3))
        pairs = LinearInequalityConstraintLayer(
            np.vstack([g, -g]), cu=np.array([0.0, 0.0])
        )
        problem = Problem.subject_to(ineq=[pairs, bounds])
        presolved = presolve(problem)
        self.assertEqual(presolved.problem.ineq, [bounds])
        result = problem.solve(BarrierSolver())
        self.assertAlmostEqual(float(g @ result.solution), 0.0, places=10)
        lam = result.inequality_multipliers
        self.assertEqual(lam.shape, (problem.num_inequality_constraints(),))

    def test_banded_layer_keeps_its_type(self) -> None:
        """A banded layer is rebuilt as a banded layer over the kept rows."""
        M = 5
        D = np.eye(M, k=1)[:-1] - np.eye(M)[:-1]  # w_{i+1} - w_i rows
        A = np.vstack([D, -D[0]])
        cu = np.concatenate([np.ones(M - 1), [-1.0]])  # pins w_1 - w_0 = 1
        layer = BandedLinearInequalityLayer(A, cu, ridge_scale=1e-6)
        problem = Problem.subject_to(
            ineq=[BoundsConstraintLayer(lb=-10 * np.ones(M), ub=10 * np.ones(M)), layer]
        )
        presolved = presolve(problem)
        reduced = presolved.problem.ineq[-1]
        self.assertIsInstance(reduced, BandedLinearInequalityLayer)
        assert isinstance(reduced, BandedLinearInequalityLayer)
        self.assertEqual(reduced.num_rows, M - 2)
        self.assertEqual(reduced._ridge_scale, 1e-6)
        x = problem.solve(BarrierSolver()).solution
        self.assertAlmostEqual(x[1] - x[0], 1.0, places=10)

    def test_unsupported_saddle_factory_leaves_problem(self) -> None:
        """An equality with a structure-specific saddle factory is left alone."""
        obj, A, cu, g, h = _qp_with_pair()
        eq = EqualityConstraintLayer(
            np.ones((1, A.shape[1])),
            np.array([0.0]),
            saddle_factory=BandedSaddleFactory(),
        )
        problem = Problem.minimize(obj).subject_to(
            eq=eq,
            ineq=[
                LinearInequalityConstraintLayer(
                    np.vstack([A, g, -g]), cu=np.concatenate([cu, [h, -h]])
                )
            ],
        )
        with self.assertLogs("cvxium.presolve", logging.WARNING):
            presolved = presolve(problem)
        self.assertIs(presolved.problem, problem)


class PresolvedSolveTest(unittest.TestCase):
    """Problem.solve presolves an empty-interior problem and restores the duals."""

    @parameterized.expand([("barrier", BarrierSolver), ("pd", PrimalDualSolver)])
    def test_solve_matches_explicit_equality(
        self, _name: str, solver_cls: type[Solver]
    ) -> None:
        """The opposed pair solves like the explicit equality, with valid duals."""
        obj, A, cu, g, h = _qp_with_pair()
        A2 = np.vstack([A, g, -g])
        cu2 = np.concatenate([cu, [h, -h]])
        problem = Problem.minimize(obj).subject_to(
            ineq=[LinearInequalityConstraintLayer(A2, cu=cu2)]
        )
        reference = (
            Problem.minimize(obj)
            .subject_to(
                eq=EqualityConstraintLayer(g[None, :], np.array([h])),
                ineq=[LinearInequalityConstraintLayer(A, cu=cu)],
            )
            .solve(solver_cls())
        )
        result = problem.solve(solver_cls())
        self.assertEqual(result.status, SolveStatus.OPTIMAL)
        np.testing.assert_allclose(result.solution, reference.solution, atol=1e-6)
        self.assertAlmostEqual(
            result.objective_value, reference.objective_value, places=6
        )
        self.assertIsNone(result.duals.equality_multipliers)  # type: ignore[union-attr]
        lam = result.inequality_multipliers
        self.assertEqual(lam.shape, (A2.shape[0],))
        self.assertTrue(np.all(lam >= 0.0))
        # Stationarity and complementarity on the original rows.
        w = result.solution
        stationarity = w + obj.c + A2.T @ lam
        self.assertLess(float(np.linalg.norm(stationarity)), 1e-4)
        self.assertLess(float(np.max(np.abs(lam * (A2 @ w - cu2)))), 1e-6)
        # The moved equality's multiplier lands on one side of the pair.
        self.assertAlmostEqual(
            float(lam[-2] - lam[-1]),
            float(reference.equality_multipliers[0]),
            places=4,
        )

    def test_maximize_keeps_sense(self) -> None:
        """A maximization reports g(w*) through the presolve."""
        g = np.array([1.0, -1.0])
        layer = LinearInequalityConstraintLayer(
            np.vstack([g, -g, np.eye(2)]), cu=np.array([0.0, 0.0, 1.0, 1.0])
        )
        bounds = BoundsConstraintLayer(lb=-np.ones(2) * 5, ub=np.ones(2) * 5)
        problem = Problem.maximize(LinearObjective(c=np.array([1.0, 1.0]))).subject_to(
            ineq=[bounds, layer]
        )
        result = problem.solve(PrimalDualSolver())
        self.assertAlmostEqual(result.objective_value, 2.0, places=5)

    @parameterized.expand([("barrier", BarrierSolver), ("pd", PrimalDualSolver)])
    def test_without_presolve_hint_names_rows(
        self, _name: str, solver_cls: type[Solver]
    ) -> None:
        """Without the presolve, the marginal verdict names the opposed rows."""
        obj, A, cu, g, h = _qp_with_pair()
        problem = Problem.minimize(obj).subject_to(
            ineq=[
                LinearInequalityConstraintLayer(
                    np.vstack([A, g, -g]), cu=np.concatenate([cu, [h, -h]])
                )
            ]
        )
        with self.assertRaises(ProblemMarginallyFeasibleError) as ctx:
            problem.solve(solver_cls(), presolve=False)
        message = str(ctx.exception)
        self.assertIn("layer 0 rows [12, 13]", message)
        self.assertNotIn("find_implicit_equalities", message)

    def test_combination_hint_points_at_diagnosis(self) -> None:
        """An equality implied by a cycle of rows gets the generic hint."""
        C = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-1.0, 0.0, 1.0]])
        problem = Problem.minimize(LinearObjective(c=np.ones(3))).subject_to(
            ineq=[
                BoundsConstraintLayer(lb=-np.ones(3), ub=np.ones(3)),
                LinearInequalityConstraintLayer(C, cu=np.zeros(3)),
            ]
        )
        with self.assertRaises(ProblemMarginallyFeasibleError) as ctx:
            problem.solve(BarrierSolver())
        self.assertIn("find_implicit_equalities", str(ctx.exception))


class FindImplicitEqualitiesTest(unittest.TestCase):
    """cvxium.find_implicit_equalities."""

    def test_cycle(self) -> None:
        """x <= y <= z <= x pins all three rows; a free row is not reported."""
        C = np.array(
            [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
        )
        problem = Problem.subject_to(
            ineq=[
                BoundsConstraintLayer(lb=-np.ones(3), ub=np.ones(3)),
                LinearInequalityConstraintLayer(
                    C, cl=np.array([-np.inf, -np.inf, -np.inf, -5.0]), cu=np.zeros(4)
                ),
            ]
        )
        diagnosis = find_implicit_equalities(problem)
        self.assertTrue(diagnosis.feasible)
        self.assertFalse(diagnosis.has_interior)
        self.assertEqual(list(diagnosis.constraints), [1])
        np.testing.assert_array_equal(diagnosis.constraints[1], [0, 1, 2])
        np.testing.assert_array_equal(diagnosis.rows[1], [0, 1, 2])

    def test_strict_interior(self) -> None:
        """A problem with a strict interior has no tight constraints."""
        _, A, cu, _, _ = _qp_with_pair()
        diagnosis = find_implicit_equalities(
            Problem.subject_to(ineq=[LinearInequalityConstraintLayer(A, cu=cu)])
        )
        self.assertTrue(diagnosis.has_interior)

    def test_bound_pinned_by_row_and_equality(self) -> None:
        """A bound made tight by an equality and a row is reported on its layer."""
        # w0 >= 0 (bound), w0 + w1 <= 0 (row), w1 = 0 (equality): w0 = 0.
        problem = Problem.subject_to(
            eq=EqualityConstraintLayer(np.array([[0.0, 1.0]]), np.array([0.0])),
            ineq=[
                BoundsConstraintLayer(lb=np.array([0.0, -np.inf])),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, 1.0]]), cu=np.array([0.0])
                ),
            ],
        )
        diagnosis = find_implicit_equalities(problem)
        np.testing.assert_array_equal(diagnosis.constraints[0], [0])
        np.testing.assert_array_equal(diagnosis.constraints[1], [0])

    def test_infeasible(self) -> None:
        """Contradictory rows are reported infeasible, not marginal."""
        g = np.array([1.0, 1.0])
        problem = Problem.subject_to(
            ineq=[
                LinearInequalityConstraintLayer(
                    np.vstack([g, -g]), cu=np.array([0.0, -1.0])
                )
            ]
        )
        diagnosis = find_implicit_equalities(problem)
        self.assertFalse(diagnosis.feasible)
        self.assertFalse(diagnosis.has_interior)

    def test_curved_layer_is_skipped(self) -> None:
        """A layer the linear programs cannot represent is listed, not examined."""
        problem = Problem.subject_to(
            ineq=[
                NormConstraintLayer(B=np.eye(2), c=np.zeros(2), phi=1.0),
                BoundsConstraintLayer(lb=-np.ones(2), ub=np.ones(2)),
            ]
        )
        diagnosis = find_implicit_equalities(problem)
        self.assertEqual(diagnosis.skipped_layers, (0,))
        self.assertTrue(diagnosis.has_interior)


if __name__ == "__main__":
    unittest.main()
