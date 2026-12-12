"""Tests for the path-following ADMM warm start of ``HsdSolver``."""

import unittest
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import scipy.sparse
from parameterized import parameterized

from cvxium.linalg.systems import DenseSystem
from cvxium.problems.cone import Nonneg, SecondOrderCone
from cvxium.problems.linear_constraints import (
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from cvxium.problems.objective import LinearObjective, QuadraticObjective
from cvxium.problems.problem import Problem
from cvxium.problems.result import SolveStatus
from cvxium.solvers.admm_warm_start import (
    AdmmSettings,
    path_following_admm,
    ruiz_column_scaling,
)
from cvxium.solvers.hsd_solver import HsdSolver
from cvxium.solvers.sparse_hsd import _SparseNonnegHsdEmbedding

if TYPE_CHECKING:
    from cvxium.problems.constraint_layers import ConstraintLayer


def _qp(seed: int, quadratic: bool, equality: bool) -> Problem:
    """A feasible, bounded QP (or LP) with bounds, inequality rows and an equality."""
    rng = np.random.default_rng(seed)
    n, m, p = 30, 45, 3
    G = rng.standard_normal((m, n))
    x0 = rng.uniform(0.2, 0.8, n)
    h = G @ x0 + rng.uniform(0.1, 1.0, m)
    c = rng.standard_normal(n)
    obj: LinearObjective | QuadraticObjective
    if quadratic:
        M = rng.standard_normal((n, n)) / np.sqrt(n)
        obj = QuadraticObjective(c=c, hessian_contribution=DenseSystem(M.T @ M))
    else:
        obj = LinearObjective(c=c)
    ineq: list[ConstraintLayer] = [
        BoundsConstraintLayer(lb=np.zeros(n), ub=np.ones(n)),
        LinearInequalityConstraintLayer(scipy.sparse.csr_matrix(G), cu=h),
    ]
    if not equality:
        return Problem.minimize(obj).subject_to(ineq=ineq)
    A = rng.standard_normal((p, n))
    return Problem.minimize(obj).subject_to(
        eq=EqualityConstraintLayer(A, A @ x0), ineq=ineq
    )


def _standard_embedding(
    seed: int, quadratic: bool, equality: bool
) -> _SparseNonnegHsdEmbedding:
    """The sparse embedding of ``_qp``'s standard form."""
    from cvxium.solvers.hsd_standard_form import _StandardForm

    form = _StandardForm.build(_qp(seed, quadratic, equality))
    n = int(form.A.shape[1])
    standard = Problem.minimize(LinearObjective(c=form.c))
    if form.A.shape[0]:
        standard = standard.subject_to(eq=EqualityConstraintLayer(form.A, form.b))
    return _SparseNonnegHsdEmbedding(
        problem=standard, cones=[Nonneg(n)], quadratic=form.P
    )


class PathFollowingAdmmTest(unittest.TestCase):
    @parameterized.expand(
        [(0, True, True), (1, True, False), (2, False, True), (3, False, False)]
    )
    def test_iterates_stay_on_central_path(
        self, seed: int, quadratic: bool, equality: bool
    ) -> None:
        # Theorem 1 of Aslani et al.: with the x -> w -> λ order, w ∘ s = μ e exactly.
        embedding = _standard_embedding(seed, quadratic, equality)
        warm = path_following_admm(embedding, AdmmSettings(tolerance=1e-2))
        self.assertTrue(np.all(warm.x > 0.0))
        self.assertTrue(np.all(warm.s > 0.0))
        np.testing.assert_allclose(warm.x * warm.s, warm.mu, rtol=1e-8)

    @parameterized.expand([(0, True, True), (2, False, True)])
    def test_reaches_tolerance(
        self, seed: int, quadratic: bool, equality: bool
    ) -> None:
        embedding = _standard_embedding(seed, quadratic, equality)
        warm = path_following_admm(
            embedding, AdmmSettings(tolerance=1e-2, max_iterations=2000)
        )
        self.assertLess(warm.rel_pres, 1e-2)
        self.assertLess(warm.rel_dres, 1e-2)
        self.assertAlmostEqual(warm.rel_gap, 1e-2, delta=5e-3)

    def test_measures_match_embedding(self) -> None:
        # The returned measures are HsdSolver's, at τ = 1.
        embedding = _standard_embedding(0, True, True)
        warm = path_following_admm(embedding, AdmmSettings(tolerance=5e-2))
        embedding.initial_iterate()
        embedding.restore((warm.x, warm.y, 1.0, warm.s, warm.mu))
        r_p, r_d, _, _, _ = embedding.residuals()
        b_scale = 1.0 + float(np.linalg.norm(embedding._b))
        c_scale = 1.0 + float(np.linalg.norm(embedding._c))
        self.assertAlmostEqual(
            float(np.linalg.norm(r_p)) / b_scale, warm.rel_pres, places=10
        )
        self.assertAlmostEqual(
            float(np.linalg.norm(r_d)) / c_scale, warm.rel_dres, places=10
        )

    def test_x_solver_solves_bordered_system(self) -> None:
        embedding = _standard_embedding(0, True, True)
        A, P = embedding._A, embedding._P
        assert P is not None
        n, p = int(A.shape[1]), int(A.shape[0])
        rng = np.random.default_rng(7)
        rho = rng.uniform(0.1, 10.0, n)
        f, e = rng.standard_normal(n), rng.standard_normal(p)
        x, z = embedding.admm_x_solver(rho)(f, e)
        np.testing.assert_allclose(rho * x + P @ x - A.T @ z, f, atol=1e-8)
        np.testing.assert_allclose(A @ x, e, atol=1e-8)

    def test_ruiz_scaling_equilibrates(self) -> None:
        rng = np.random.default_rng(3)
        A = scipy.sparse.csr_matrix(rng.standard_normal((5, 8)) * np.logspace(-3, 3, 8))
        P = scipy.sparse.csr_matrix(np.diag(np.logspace(2, -2, 8)))
        D, E = ruiz_column_scaling(P, A, iterations=30)
        self.assertTrue(np.all(D > 0.0) and np.all(E > 0.0))
        K = scipy.sparse.bmat([[P, A.T], [A, None]])
        S = scipy.sparse.diags(np.concatenate([D, E]))
        col = abs(S @ K @ S).max(axis=0).toarray().ravel()
        np.testing.assert_allclose(col, 1.0, rtol=1e-2)


class HsdWarmStartTest(unittest.TestCase):
    @parameterized.expand(
        [(0, True, True), (1, True, False), (2, False, True), (3, False, False)]
    )
    def test_matches_cold_start(
        self, seed: int, quadratic: bool, equality: bool
    ) -> None:
        problem = _qp(seed, quadratic, equality)
        cold = problem.solve(solver=HsdSolver())
        solver = HsdSolver(warm_start="admm")
        warm = problem.solve(solver=solver)
        self.assertEqual(warm.status, SolveStatus.OPTIMAL)
        self.assertIsNotNone(solver.last_warm_start)
        np.testing.assert_allclose(warm.solution, cold.solution, atol=1e-5)
        np.testing.assert_allclose(
            warm.objective_value, cold.objective_value, rtol=1e-5, atol=1e-6
        )

    def test_rejects_unknown_warm_start(self) -> None:
        with self.assertRaises(ValueError):
            HsdSolver(warm_start="osqp")  # type: ignore[arg-type]

    def test_dense_embedding_keeps_canonical_start(self) -> None:
        # Second-order cones use the dense embedding, which has no ADMM x-solver.
        c = np.array([0.0, 1.0, 1.0])
        problem = Problem.minimize(LinearObjective(c=c)).subject_to(
            eq=EqualityConstraintLayer(np.array([[1.0, 0.0, 0.0]]), np.array([1.0]))
        )
        solver = HsdSolver(cones=[SecondOrderCone(3)], warm_start="admm")
        result = problem.solve(solver=solver)
        self.assertEqual(result.status, SolveStatus.OPTIMAL)
        self.assertIsNone(solver.last_warm_start)
        expected: npt.NDArray[np.float64] = np.array(
            [1.0, -np.sqrt(0.5), -np.sqrt(0.5)]
        )
        np.testing.assert_allclose(result.solution, expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
