"""Tests for the sparse nonnegative-orthant HSD embedding (issue #90)."""

import unittest
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import scipy.sparse
from parameterized import parameterized

from cvxium.problems.cone import Nonneg, SecondOrderCone
from cvxium.problems.linear_constraints import EqualityConstraintLayer
from cvxium.problems.objective import LinearObjective
from cvxium.problems.problem import Problem
from cvxium.problems.result import SolveResult, SolveStatus
from cvxium.solvers import sparse_hsd
from cvxium.solvers.hsd_solver import HsdSolver, _HsdEmbedding
from cvxium.solvers.sparse_hsd import (
    _ColumnStructure,
    _NormalEquations,
    _SparseNonnegHsdEmbedding,
)


def _lp(
    c: npt.NDArray[np.float64], A: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> Problem:
    """The standard-form LP min c'x s.t. A x = b, x >= 0, with a sparse A."""
    return Problem.minimize(LinearObjective(c=c)).subject_to(
        eq=EqualityConstraintLayer(scipy.sparse.csr_matrix(A), b)
    )


def _solve(problem: Problem, embedding: type[_HsdEmbedding]) -> SolveResult:
    n = problem.dimension
    return HsdSolver(cones=[Nonneg(n)], embedding_class=embedding).solve(problem)


def _diagnosis_form(
    G: npt.NDArray[np.float64],
) -> scipy.sparse.csr_matrix:
    """The standard form [G, -G, I] of G w + s = h, w = u - v."""
    m = G.shape[0]
    Gs = scipy.sparse.csr_matrix(G)
    return scipy.sparse.hstack([Gs, -Gs, scipy.sparse.identity(m)], format="csr")


class ColumnStructureTest(unittest.TestCase):
    """_ColumnStructure merges parallel columns and finds slacks."""

    def test_merges_parallel_columns_and_finds_slacks(self) -> None:
        """Columns equal up to scale share a group; one-nonzero columns are slacks."""
        a = np.array([1.0, -2.0, 0.0])
        A = np.column_stack(
            [a, -a, 3.0 * a, [0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        )
        structure = _ColumnStructure.from_matrix(scipy.sparse.csr_matrix(A))
        group = structure.group
        self.assertEqual(group[0], group[1])
        self.assertEqual(group[0], group[2])
        self.assertEqual(group[4], -1)  # the empty column
        self.assertEqual(structure.num_merged, 3)
        np.testing.assert_allclose(structure.scale2[:3], [1.0, 1.0, 9.0])
        # The column (0, 0, 5) is the only slack, on row 2, with value^2 = 25.
        np.testing.assert_array_equal(structure.singleton_row, [2])
        np.testing.assert_allclose(structure.singleton_value2, [25.0])
        self.assertEqual(structure.R.shape, (3, 2))

    def test_normal_equations_match_a_dense_solve(self) -> None:
        """The factored M agrees with A diag(d) A^T, with and without tight rows."""
        rng = np.random.default_rng(3)
        G = rng.standard_normal((12, 4))
        A = _diagnosis_form(G)
        structure = _ColumnStructure.from_matrix(A)
        n = A.shape[1]
        for tight in (False, True):
            with self.subTest(tight=tight):
                d = rng.uniform(0.5, 2.0, n)
                if tight:
                    d[2 * 4 : 2 * 4 + 3] = 1e-12  # three rows' slack weights vanish
                normal = _NormalEquations(structure, A, d)
                self.assertEqual(normal.space, "split")
                self.assertEqual(normal.num_tight, 3 if tight else 0)
                M = (A @ scipy.sparse.diags(d) @ A.T).toarray()
                rhs = rng.standard_normal(12)
                z = normal.approx_solve(rhs)
                self.assertLess(np.linalg.norm(M @ z - rhs), 1e-8 * np.linalg.norm(rhs))

    def test_rows_without_slacks_use_the_row_space(self) -> None:
        """An equality-form A (no slack columns) factors M directly."""
        rng = np.random.default_rng(4)
        A = scipy.sparse.csr_matrix(rng.standard_normal((5, 20)))
        d = rng.uniform(0.5, 2.0, 20)
        normal = _NormalEquations(_ColumnStructure.from_matrix(A), A, d)
        self.assertEqual(normal.space, "row")
        rhs = rng.standard_normal(5)
        M = (A @ scipy.sparse.diags(d) @ A.T).toarray()
        np.testing.assert_allclose(M @ normal.approx_solve(rhs), rhs, atol=1e-10)


class SparseMatchesDenseTest(unittest.TestCase):
    """The sparse embedding reaches the dense embedding's answers."""

    @parameterized.expand([(seed,) for seed in range(4)])
    def test_feasible_equality_lp(self, seed: int) -> None:
        """A wide equality-form LP: same status and objective."""
        rng = np.random.default_rng(seed)
        A = scipy.sparse.random(15, 60, density=0.3, random_state=rng).toarray()
        b = A @ rng.uniform(0.5, 1.0, 60)
        c = rng.uniform(0.1, 1.0, 60)
        dense = _solve(_lp(c, A, b), _HsdEmbedding)
        sparse = _solve(_lp(c, A, b), _SparseNonnegHsdEmbedding)
        self.assertEqual(sparse.status, SolveStatus.OPTIMAL)
        self.assertAlmostEqual(
            sparse.objective_value, dense.objective_value, delta=1e-6
        )

    @parameterized.expand([(seed,) for seed in range(4)])
    def test_inequality_lp_with_slacks(self, seed: int) -> None:
        """max 1'w s.t. G w <= h, w >= 0, as [G I]: same objective."""
        rng = np.random.default_rng(10 + seed)
        m, n = 30, 20
        G = scipy.sparse.random(m, n, density=0.3, random_state=rng).toarray()
        A = np.hstack([G, np.eye(m)])
        h = rng.uniform(0.5, 2.0, m)
        c = np.r_[-np.ones(n), np.zeros(m)]
        dense = _solve(_lp(c, A, h), _HsdEmbedding)
        sparse = _solve(_lp(c, A, h), _SparseNonnegHsdEmbedding)
        self.assertEqual(sparse.status, SolveStatus.OPTIMAL)
        self.assertAlmostEqual(
            sparse.objective_value,
            dense.objective_value,
            delta=1e-6 * (1 + abs(dense.objective_value)),
        )

    @parameterized.expand([(seed,) for seed in range(6)])
    def test_empty_interior_partition(self, seed: int) -> None:
        """A standard form whose rows include opposed pairs: the tight rows (the
        pairs) separate from the rest the same way, and the pairs' slack weights
        vanish, which plain Woodbury could not survive."""
        rng = np.random.default_rng(20 + seed)
        m, M = 40, 10
        G = rng.standard_normal((m, M))
        h = G @ rng.standard_normal(M) + rng.uniform(0.1, 1.0, m)
        G = np.vstack([G, -G[0], -G[1]])
        h = np.r_[h, -h[0], -h[1]]
        A = _diagnosis_form(G)
        c = np.zeros(A.shape[1])
        results = [
            _solve(_lp(c, A.toarray(), h), embedding)
            for embedding in (_HsdEmbedding, _SparseNonnegHsdEmbedding)
        ]
        partitions = []
        for result in results:
            self.assertEqual(result.status, SolveStatus.OPTIMAL)
            s = result.solution[2 * M :]
            y = result.inequality_multipliers[2 * M :]
            partitions.append(np.flatnonzero(y > s))
        np.testing.assert_array_equal(partitions[1], [0, 1, m, m + 1])
        np.testing.assert_array_equal(partitions[0], partitions[1])

    def test_infeasible_and_unbounded(self) -> None:
        """The #91 cases give the same certificates' statuses."""
        g = np.array([1.0, 1.0])
        A = np.hstack([np.vstack([g, -g]), -np.vstack([g, -g]), np.eye(2)])
        infeasible = _solve(
            _lp(np.zeros(6), A, np.array([0.0, -1.0])), _SparseNonnegHsdEmbedding
        )
        self.assertEqual(infeasible.status, SolveStatus.INFEASIBLE)
        unbounded = _solve(
            _lp(np.array([-1.0, 0.0]), np.array([[1.0, -1.0]]), np.array([0.0])),
            _SparseNonnegHsdEmbedding,
        )
        self.assertEqual(unbounded.status, SolveStatus.UNBOUNDED)

    def test_rank_deficient_rows(self) -> None:
        """Duplicated equality rows: the dense embedding's normal equations are
        singular at the first step, while the sparse one's shifted factorization
        and refinement solve the program."""
        rng = np.random.default_rng(5)
        A = scipy.sparse.random(10, 30, density=0.3, random_state=rng).toarray()
        A = np.vstack([A, A[:3]])
        b = A @ rng.uniform(0.5, 1.0, 30)
        result = _solve(_lp(rng.uniform(0.1, 1, 30), A, b), _SparseNonnegHsdEmbedding)
        self.assertEqual(result.status, SolveStatus.OPTIMAL)
        np.testing.assert_allclose(A @ result.solution, b, atol=1e-5)


class FactorReuseTest(unittest.TestCase):
    """The Mehrotra predictor and corrector share one factorization (#94)."""

    def test_one_normal_equations_build_per_iteration(self) -> None:
        """_NormalEquations is built once per iteration, not once per solve."""
        rng = np.random.default_rng(6)
        G = rng.standard_normal((30, 8))
        h = G @ rng.standard_normal(8) + rng.uniform(0.1, 1.0, 30)
        A = _diagnosis_form(G)
        problem = _lp(np.zeros(A.shape[1]), A.toarray(), h)
        original = _NormalEquations.__init__
        with patch.object(
            _NormalEquations, "__init__", autospec=True, side_effect=original
        ) as build:
            result = HsdSolver(cones=[Nonneg(A.shape[1])]).solve(problem)
        self.assertEqual(result.status, SolveStatus.OPTIMAL)
        self.assertEqual(build.call_count, result.n_iterations)


class DispatchTest(unittest.TestCase):
    """HsdSolver picks the embedding from the cones and A."""

    def test_sparse_a_and_nonneg_cones_choose_the_sparse_embedding(self) -> None:
        """No embedding_class, sparse A, Nonneg cones: the sparse embedding runs."""
        problem = _lp(np.ones(2), np.array([[1.0, 1.0]]), np.array([1.0]))
        with patch.object(
            sparse_hsd._SparseNonnegHsdEmbedding,
            "kkt_solve",
            autospec=True,
            side_effect=sparse_hsd._SparseNonnegHsdEmbedding.kkt_solve,
        ) as spy:
            result = HsdSolver(cones=[Nonneg(2)]).solve(problem)
        self.assertEqual(result.status, SolveStatus.OPTIMAL)
        self.assertGreater(spy.call_count, 0)

    def test_dense_a_keeps_the_dense_embedding(self) -> None:
        """A dense A is not converted."""
        solver = HsdSolver(cones=[Nonneg(2)])
        problem = Problem.minimize(LinearObjective(c=np.ones(2))).subject_to(
            eq=EqualityConstraintLayer(np.array([[1.0, 1.0]]), np.array([1.0]))
        )
        self.assertIs(solver._choose_embedding_class(problem), _HsdEmbedding)

    def test_sparse_a_with_a_cone_densifies(self) -> None:
        """A sparse A with a second-order cone goes to the dense embedding, which
        densifies it (it used to wrap it in a 0-d object array)."""
        problem = Problem.minimize(
            LinearObjective(c=np.array([1.0, 0.0, 0.0]))
        ).subject_to(
            eq=EqualityConstraintLayer(
                scipy.sparse.csr_matrix([[1.0, 0.0, 0.0]]), np.array([1.0])
            )
        )
        solver = HsdSolver(cones=[SecondOrderCone(dim=3)])
        self.assertIs(solver._choose_embedding_class(problem), _HsdEmbedding)
        result = solver.solve(problem)
        self.assertEqual(result.status, SolveStatus.OPTIMAL)
        self.assertAlmostEqual(result.objective_value, 1.0, delta=1e-4)

    def test_explicit_embedding_class_wins(self) -> None:
        """An explicit embedding_class is used as given."""
        problem = _lp(np.ones(2), np.array([[1.0, 1.0]]), np.array([1.0]))
        solver = HsdSolver(cones=[Nonneg(2)], embedding_class=_HsdEmbedding)
        self.assertIs(solver._choose_embedding_class(problem), _HsdEmbedding)

    def test_sparse_embedding_rejects_other_cones(self) -> None:
        """The sparse embedding refuses a cone other than Nonneg."""
        problem = _lp(np.ones(3), np.array([[1.0, 0.0, 0.0]]), np.array([1.0]))
        with self.assertRaises(ValueError):
            _SparseNonnegHsdEmbedding(problem=problem, cones=[SecondOrderCone(dim=3)])


if __name__ == "__main__":
    unittest.main()
