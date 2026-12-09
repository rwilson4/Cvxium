"""Tests for the sparse nonnegative-orthant HSD embedding (issue #90)."""

import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import scipy.linalg
import scipy.sparse
from parameterized import parameterized

from cvxium.linalg.systems import DenseSystem, DiagonalSystem
from cvxium.problems import presolve as presolve_module
from cvxium.problems.cone import Nonneg, SecondOrderCone
from cvxium.problems.linear_constraints import (
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from cvxium.problems.objective import LinearObjective, QuadraticObjective
from cvxium.problems.presolve import find_implicit_equalities
from cvxium.problems.problem import Problem
from cvxium.problems.result import SolveResult, SolveStatus
from cvxium.solvers import sparse_hsd
from cvxium.solvers.hsd_solver import HsdSolver, _HsdEmbedding
from cvxium.solvers.primal_dual_solver import PrimalDualSolver
from cvxium.solvers.sparse_hsd import (
    _ColumnStructure,
    _factor_spd_partitioned,
    _low_degree_split,
    _NormalEquations,
    _ProjectionInverse,
    _RestQuadratic,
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
                M = np.asarray(
                    (A @ scipy.sparse.diags(d) @ A.T).toarray(), dtype=np.float64
                )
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
        M = np.asarray((A @ scipy.sparse.diags(d) @ A.T).toarray(), dtype=np.float64)
        np.testing.assert_allclose(M @ normal.approx_solve(rhs), rhs, atol=1e-10)


def _quadratic_on(
    columns: list[int], n: int, rng: np.random.Generator
) -> scipy.sparse.csr_matrix:
    """A random positive semidefinite P of order n supported on ``columns``."""
    F = rng.standard_normal((len(columns), len(columns)))
    P = np.zeros((n, n))
    P[np.ix_(columns, columns)] = F @ F.T
    return scipy.sparse.csr_matrix(P)


class AugmentedSolveTest(unittest.TestCase):
    """augmented_solve solves K x - A^T z = f, A x = e without factoring K (#103)."""

    @parameterized.expand(
        [
            ("split", False, True),
            ("split_tight", True, True),
            ("row_space", None, True),
            ("row_space_dense_k", None, False),
        ]
    )
    def test_matches_a_dense_kkt_solve(
        self, _: str, tight: bool | None, block_inverse: bool
    ) -> None:
        """In the row space K_R^{-1} is formed block by block (#122), or, when that
        would be dense, applied through a factorization of K_R."""
        rng = np.random.default_rng(7)
        if tight is None:
            A = scipy.sparse.csr_matrix(rng.standard_normal((5, 12)))
        else:
            G = rng.standard_normal((12, 4))
            # Append a column parallel to column 0 (merged with it unless pinned),
            # its negative, and an empty column; P couples them with column 1.
            extra = np.column_stack([2.0 * G[:, 0], -G[:, 0], np.zeros(12)])
            A = scipy.sparse.hstack(
                [_diagnosis_form(G), scipy.sparse.csr_matrix(extra)], format="csr"
            )
        p, n = A.shape
        support = [1, n - 3, n - 1] if tight is not None else [0, 3, 7]
        P = _quadratic_on(support, n, rng)
        pinned = np.zeros(n, dtype=bool)
        pinned[support] = True
        structure = _ColumnStructure.from_matrix(A, pinned)
        quadratic = _RestQuadratic.from_structure(
            P, np.asarray(support, dtype=np.intp), structure
        )
        d = rng.uniform(0.5, 2.0, n)
        if tight:
            d[2 * 4 : 2 * 4 + 3] = 1e-12  # three rows' slack weights vanish
        with patch.object(
            sparse_hsd,
            "_block_inverse",
            wraps=sparse_hsd._block_inverse if block_inverse else lambda K: None,
        ) as spy:
            normal = _NormalEquations(structure, A, d, quadratic)
        self.assertEqual(normal.space, "row" if tight is None else "split")
        self.assertEqual(spy.called, tight is None)
        if tight is not None:
            self.assertEqual(normal.num_tight, 3 if tight else 0)
        K = np.diag(1.0 / d) + P.toarray()
        A_dense = A.toarray()
        kkt = np.block([[K, -A_dense.T], [A_dense, np.zeros((p, p))]])
        f = rng.standard_normal(n)
        e = rng.standard_normal(p)
        x, z = normal.augmented_solve(f, e)
        expected = np.linalg.solve(kkt, np.concatenate([f, e]))
        np.testing.assert_allclose(x, expected[:n], rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(z, expected[n:], rtol=1e-7, atol=1e-9)
        with self.assertRaises(NotImplementedError):
            normal.apply(z)


def _sparse_qp(seed: int, bounds: bool = False) -> Problem:
    """min 1/2 x'Px + c'x s.t. [G, -G, I] x = b, x >= 0: sparse G, dense P.

    The nonnegativity is the HSD cone, or with ``bounds`` an explicit layer.
    """
    rng = np.random.default_rng(seed)
    m, k = 15, 8
    G = rng.standard_normal((m, k))
    G[rng.uniform(size=(m, k)) < 0.5] = 0.0
    A = _diagnosis_form(G)
    n = A.shape[1]
    b = A @ rng.uniform(0.5, 1.5, n)
    F = rng.standard_normal((k, k))
    P = np.zeros((n, n))
    P[:k, :k] = F @ F.T
    return Problem.minimize(
        QuadraticObjective(
            c=rng.standard_normal(n) + 1.0, hessian_contribution=DenseSystem(P)
        )
    ).subject_to(
        eq=EqualityConstraintLayer(A, b),
        ineq=(
            [BoundsConstraintLayer(lb=np.zeros(n), ub=np.full(n, np.inf))]
            if bounds
            else []
        ),
    )


class QuadraticStepTest(unittest.TestCase):
    """A QP with equality rows never factors K = W^{-2} + P on its own (#103)."""

    @parameterized.expand([(0,), (1,), (2,)])
    def test_no_k_factorization_and_matches_dense(self, seed: int) -> None:
        problem = _sparse_qp(seed)
        with patch.object(
            sparse_hsd._QuadraticWeight,
            "__init__",
            autospec=True,
            side_effect=sparse_hsd._QuadraticWeight.__init__,
        ) as init:
            sparse = _solve(problem, _SparseNonnegHsdEmbedding)
        init.assert_not_called()
        # The dense embedding takes no quadratic objective: compare with the
        # primal-dual solver on the same program.
        reference = _sparse_qp(seed, bounds=True).solve(solver=PrimalDualSolver())
        self.assertEqual(sparse.status, SolveStatus.OPTIMAL)
        self.assertEqual(reference.status, SolveStatus.OPTIMAL)
        self.assertAlmostEqual(
            sparse.objective_value,
            reference.objective_value,
            delta=1e-6 * (1.0 + abs(reference.objective_value)),
        )


class BorderSolveRefinementTest(unittest.TestCase):
    """The bordering solve (x_2, z_2) is refined, not used as solved (#102)."""

    @parameterized.expand([(0,), (1,), (2,)])
    def test_border_solve_is_refined(self, seed: int) -> None:
        """Each augmented solve is off by 1e-6 relative, yet A x_2 = b to 1e-12.

        Without refining (x_2, z_2), the step's primal residual keeps Δτ times
        its error, b - A x_2, which the step's own refinement cannot remove: on
        RadOptLIB rt-qp-0062 that error grew tenfold per iteration near the
        optimum, and the primal residual stalled at 1e-7. Here the solve's error
        is injected instead.
        """
        rng = np.random.default_rng(100 + seed)
        original_solve = _NormalEquations.augmented_solve
        original_factors = _SparseNonnegHsdEmbedding._iterate_factors_quadratic
        relative_residuals: list[float] = []

        def inexact(
            self: _NormalEquations,
            f: npt.NDArray[np.float64],
            e: npt.NDArray[np.float64],
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            x, z = original_solve(self, f, e)
            x = x * (1.0 + 1e-6 * rng.standard_normal(x.shape))
            z = z * (1.0 + 1e-6 * rng.standard_normal(z.shape))
            return x, z

        def recording(
            self: _SparseNonnegHsdEmbedding, d: npt.NDArray[np.float64]
        ) -> sparse_hsd._IterateFactors:
            factors = original_factors(self, d)
            r_b = self._b - self._A @ factors.x2
            relative_residuals.append(
                float(np.linalg.norm(r_b))
                / float(np.linalg.norm(self._A @ np.abs(factors.x2)))
            )
            return factors

        problem = _sparse_qp(seed)
        with (
            patch.object(_NormalEquations, "augmented_solve", inexact),
            patch.object(
                _SparseNonnegHsdEmbedding, "_iterate_factors_quadratic", recording
            ),
        ):
            result = _solve(problem, _SparseNonnegHsdEmbedding)
        self.assertEqual(result.status, SolveStatus.OPTIMAL)
        self.assertTrue(relative_residuals)
        self.assertLess(max(relative_residuals), 1e-12)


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
        for result in results:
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


def _core_and_low_columns(
    rng: np.random.Generator, rows: int, core: int, low: int
) -> scipy.sparse.csc_matrix:
    """R with ``core`` columns of 20 nonzeros, and ``low`` columns with two each: one
    in a row of their own and one in row 0 (a budget row coupling them all)."""
    core_part = scipy.sparse.random(
        rows, core, density=20 / rows, random_state=rng, data_rvs=rng.standard_normal
    )
    own = scipy.sparse.csc_matrix(
        (np.ones(low), (1 + np.arange(low) % (rows - 1), np.arange(low))),
        shape=(rows, low),
    )
    budget = scipy.sparse.csc_matrix(
        (np.ones(low), (np.zeros(low, dtype=int), np.arange(low))), shape=(rows, low)
    )
    return scipy.sparse.csc_matrix(scipy.sparse.hstack([core_part, own + budget]))


class LowDegreeEliminationTest(unittest.TestCase):
    """Issue #95: low-degree columns are eliminated before the dense core."""

    def test_finds_low_columns_and_their_coupling_row(self) -> None:
        """The two-nonzero columns are low-degree, and row 0 couples them all."""
        rng = np.random.default_rng(0)
        R = _core_and_low_columns(rng, rows=300, core=40, low=200)
        low, coupling = _low_degree_split(R)
        np.testing.assert_array_equal(low, 40 + np.arange(200))
        np.testing.assert_array_equal(coupling, [0])

    def test_skips_when_low_columns_are_few(self) -> None:
        """A handful of low-degree columns is not worth a split."""
        rng = np.random.default_rng(1)
        R = _core_and_low_columns(rng, rows=300, core=200, low=5)
        low, coupling = _low_degree_split(R)
        self.assertEqual(low.size, 0)
        self.assertEqual(coupling.size, 0)

    def test_skips_when_too_many_rows_couple(self) -> None:
        """Past COUPLING_ROWS_MAX coupling rows the split is abandoned."""
        rng = np.random.default_rng(2)
        R = _core_and_low_columns(rng, rows=300, core=40, low=200)
        with patch.object(sparse_hsd, "COUPLING_ROWS_MAX", 0):
            low, _ = _low_degree_split(R)
        self.assertEqual(low.size, 0)

    def test_partitioned_factor_matches_a_dense_solve(self) -> None:
        """Block elimination solves S z = rhs, with a diagonal and with a coupled
        low block."""
        rng = np.random.default_rng(3)
        k, low = 60, np.arange(20, 60)
        for coupled in (False, True):
            with self.subTest(coupled=coupled):
                B = rng.standard_normal((k, k))
                S = B @ B.T + k * np.eye(k)
                if not coupled:
                    S[np.ix_(low, low)] = np.diag(np.diag(S)[low])
                solve = _factor_spd_partitioned(scipy.sparse.csc_matrix(S), low)
                rhs = rng.standard_normal((k, 2))
                np.testing.assert_allclose(S @ solve(rhs), rhs, atol=1e-9)

    def test_diagnosis_with_epigraph_slacks(self) -> None:
        """A radiotherapy-shaped problem (dense beamlet rows, one slack per penalty
        row, a budget over the slacks, one opposed pair): the sparse HSD uses the
        split, keeps the budget row explicit, and names the same rows as HiGHS."""
        rng = np.random.default_rng(4)
        n_beam, n_slack, n_dose = 25, 300, 60
        n = n_beam + n_slack
        dose = np.hstack(
            [rng.uniform(0.0, 1.0, (n_dose, n_beam)), np.zeros((n_dose, n_slack))]
        )
        penalty = np.hstack(
            [
                rng.uniform(0.0, 1.0, (n_slack, n_beam))
                * (rng.uniform(size=(n_slack, n_beam)) < 0.2),
                -np.eye(n_slack),
            ]
        )
        budget = np.r_[np.zeros(n_beam), np.ones(n_slack)][None, :]
        fixed = rng.uniform(0.0, 1.0, n_beam)
        pair = np.vstack(
            [np.r_[fixed, np.zeros(n_slack)], -np.r_[fixed, np.zeros(n_slack)]]
        )
        x0 = np.r_[rng.uniform(0.1, 1.0, n_beam), rng.uniform(1.0, 2.0, n_slack)]
        G = np.vstack([dose, penalty, budget, pair])
        h = G @ x0 + np.r_[np.full(n_dose + n_slack + 1, 0.5), 0.0, 0.0]
        problem = Problem.subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(n)),
                LinearInequalityConstraintLayer(scipy.sparse.csr_matrix(G), cu=h),
            ]
        )
        structures: list[_ColumnStructure] = []
        original = _ColumnStructure.from_matrix

        def spy(
            A: scipy.sparse.csr_matrix, pinned: npt.NDArray[np.bool_] | None = None
        ) -> _ColumnStructure:
            structure = original(A, pinned)
            structures.append(structure)
            return structure

        with patch.object(_ColumnStructure, "from_matrix", staticmethod(spy)):
            hsd = find_implicit_equalities(problem, method="hsd")
        highs = find_implicit_equalities(problem, method="highs")
        self.assertEqual(hsd.method, "hsd")
        self.assertGreaterEqual(structures[0].low.size, n_slack)
        budget_row = n + n_dose + n_slack  # bound rows come first
        self.assertIn(budget_row, structures[0].coupling_rows.tolist())
        pair_rows = [n_dose + n_slack + 1, n_dose + n_slack + 2]
        np.testing.assert_array_equal(hsd.rows[1], pair_rows)
        np.testing.assert_array_equal(highs.rows[1], pair_rows)


def _media_form(
    rng: np.random.Generator, placements: int, segments: int
) -> scipy.sparse.csr_matrix:
    """A media plan in standard form (issue #121): bound rows x + s = u, one per
    placement, and dense coverage rows R x - s' = r, one per segment."""
    cover = scipy.sparse.csr_matrix(rng.dirichlet(np.full(segments, 0.5), placements).T)
    eye = scipy.sparse.identity(placements, format="csr")
    bounds = scipy.sparse.hstack(
        [eye, eye, scipy.sparse.csr_matrix((placements, segments))]
    )
    coverage = scipy.sparse.hstack(
        [
            cover,
            scipy.sparse.csr_matrix((segments, placements)),
            -scipy.sparse.identity(segments),
        ]
    )
    return scipy.sparse.csr_matrix(scipy.sparse.vstack([bounds, coverage]))


class DenseRowTest(unittest.TestCase):
    """Issue #121: without the low-degree split, dense rows stay explicit, so
    neither S_L nor the row-space M is factored with their fill."""

    placements, segments = 200, 5

    def test_dense_rows_are_kept_explicit(self) -> None:
        """Past DENSE_FACTOR_MAX rest columns the coverage rows are coupling rows,
        and below it none is."""
        A = _media_form(np.random.default_rng(0), self.placements, self.segments)
        coverage = self.placements + np.arange(self.segments)
        with patch.object(sparse_hsd, "DENSE_FACTOR_MAX", 50):
            structure = _ColumnStructure.from_matrix(A)
        self.assertEqual(structure.low.size, 0)
        np.testing.assert_array_equal(structure.coupling_rows, coverage)
        self.assertEqual(_ColumnStructure.from_matrix(A).coupling_rows.size, 0)

    @parameterized.expand([(0,), (150,)])
    def test_normal_equations_solve(self, num_tight_bounds: int) -> None:
        """M z = rhs is solved in both spaces: the split when few bound rows are
        tight, and the row space, factored around the dense rows, when many are."""
        rng = np.random.default_rng(1)
        A = _media_form(rng, self.placements, self.segments)
        n = int(A.shape[1])
        d = rng.uniform(0.5, 2.0, n)
        slack = self.placements + np.arange(num_tight_bounds)
        d[slack] = 1e-9  # upper bound active: the slack's weight vanishes
        with (
            patch.object(sparse_hsd, "DENSE_FACTOR_MAX", 50),
            patch.object(
                sparse_hsd,
                "_factor_spd_partitioned",
                wraps=sparse_hsd._factor_spd_partitioned,
            ) as partitioned,
        ):
            structure = _ColumnStructure.from_matrix(A)
            normal = _NormalEquations(structure, A, d)
        self.assertEqual(normal.space, "row" if num_tight_bounds else "split")
        self.assertEqual(partitioned.called, bool(num_tight_bounds))
        M = np.asarray((A @ scipy.sparse.diags(d) @ A.T).toarray(), dtype=np.float64)
        rhs = rng.standard_normal(int(A.shape[0]))
        z = normal.approx_solve(rhs)
        np.testing.assert_allclose(M @ z, rhs, atol=1e-8 * float(np.linalg.norm(rhs)))

    def test_media_plan_solves(self) -> None:
        """The media plan solves to the same optimum with dense rows explicit."""
        rng = np.random.default_rng(2)
        m, k = self.placements, self.segments
        cover = rng.dirichlet(np.full(k, 0.5), size=m).T
        u = rng.uniform(50.0, 150.0, m)
        cost = rng.lognormal(np.log(5.0), 0.5, m)
        problem = Problem.minimize(LinearObjective(cost / 1e3)).subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(m), ub=u),
                LinearInequalityConstraintLayer(cover, cl=0.3 * (cover @ u)),
            ]
        )
        reference = problem.solve(solver=HsdSolver())
        with patch.object(sparse_hsd, "DENSE_FACTOR_MAX", 50):
            result = problem.solve(solver=HsdSolver())
        self.assertEqual(result.status, SolveStatus.OPTIMAL)
        self.assertAlmostEqual(
            result.objective_value, reference.objective_value, places=6
        )


class BlockInverseTest(unittest.TestCase):
    """Issue #122: K_R^{-1} is formed block by block when its blocks are small."""

    def test_matches_a_dense_inverse(self) -> None:
        """Blocks of sizes 1, 2 and 3, their columns interleaved."""
        rng = np.random.default_rng(0)
        sizes = [1, 1, 2, 3, 2, 1, 3]
        r = sum(sizes)
        perm = rng.permutation(r)
        K = np.zeros((r, r))
        start = 0
        for b in sizes:
            idx = perm[start : start + b]
            F = rng.standard_normal((b, b))
            K[np.ix_(idx, idx)] = F @ F.T + b * np.eye(b)
            start += b
        K_inv = sparse_hsd._block_inverse(scipy.sparse.csr_matrix(K))
        assert K_inv is not None
        self.assertEqual(K_inv.nnz, sum(b * b for b in sizes))
        np.testing.assert_allclose(K_inv.toarray(), np.linalg.inv(K), atol=1e-12)

    def test_declines_large_blocks(self) -> None:
        """A block above DENSE_FACTOR_MAX columns would make K_R^{-1} dense."""
        K = scipy.sparse.csr_matrix(np.eye(6) + np.ones((6, 6)))
        with patch.object(sparse_hsd, "DENSE_FACTOR_MAX", 5):
            self.assertIsNone(sparse_hsd._block_inverse(K))
        self.assertIsNotNone(sparse_hsd._block_inverse(K))

    def test_rejects_an_indefinite_block(self) -> None:
        for K in (np.diag([1.0, -1.0]), np.array([[1.0, 2.0], [2.0, 1.0]])):
            with self.assertRaises(np.linalg.LinAlgError):
                sparse_hsd._block_inverse(scipy.sparse.csr_matrix(K))

    def test_media_plan_with_a_quadratic_cost(self) -> None:
        """The media plan with a diagonal quadratic cost, with dense rows explicit,
        reaches the row space without a dense M and the primal-dual optimum.
        Unpatched, at 20,000 placements, this ran out of memory."""
        rng = np.random.default_rng(3)
        m, k = 200, 5
        cover = rng.dirichlet(np.full(k, 0.5), size=m).T
        u = rng.uniform(50.0, 150.0, m)
        cost = rng.lognormal(np.log(5.0), 0.5, m)

        def problem() -> Problem:
            return Problem.minimize(
                QuadraticObjective(
                    c=cost / 1e3,
                    hessian_contribution=DiagonalSystem(rng.uniform(0.5, 1.5, m) / 1e5),
                )
            ).subject_to(
                ineq=[
                    BoundsConstraintLayer(lb=np.zeros(m), ub=u),
                    LinearInequalityConstraintLayer(cover, cl=0.3 * (cover @ u)),
                ]
            )

        spaces: list[str] = []
        original = _NormalEquations.__init__

        def spy(self: _NormalEquations, *args: Any, **kwargs: Any) -> None:
            original(self, *args, **kwargs)
            spaces.append(self.space)

        inverses: list[scipy.sparse.csr_matrix | None] = []
        block_inverse = sparse_hsd._block_inverse

        def record(K: scipy.sparse.spmatrix) -> scipy.sparse.csr_matrix | None:
            inverses.append(block_inverse(K))
            return inverses[-1]

        qp = problem()
        with (
            patch.object(sparse_hsd, "DENSE_FACTOR_MAX", 20),
            patch.object(_NormalEquations, "__init__", spy),
            patch.object(sparse_hsd, "_block_inverse", record),
        ):
            result = qp.solve(solver=HsdSolver())
        reference = qp.solve(solver=PrimalDualSolver())
        self.assertEqual(len(inverses), spaces.count("row"))
        self.assertTrue(inverses)
        self.assertTrue(all(K_inv is not None for K_inv in inverses))
        self.assertEqual(result.status, SolveStatus.OPTIMAL)
        self.assertAlmostEqual(
            result.objective_value,
            reference.objective_value,
            delta=1e-6 * (1.0 + abs(reference.objective_value)),
        )


class DenseOrderDispatchTest(unittest.TestCase):
    """find_implicit_equalities sizes HSD by its dense core, not by M (#95)."""

    def test_low_degree_variables_do_not_count(self) -> None:
        """200 two-row slacks beside 40 dense columns leave a core of 40, so
        "auto" takes HSD under a threshold of 100 although M = 240."""
        rng = np.random.default_rng(5)
        R = _core_and_low_columns(rng, rows=300, core=40, low=200)
        G = scipy.sparse.csr_matrix(R)
        h = np.asarray(G @ rng.uniform(0.5, 1.0, 240)).ravel() + 1.0
        self.assertEqual(presolve_module._hsd_dense_order(G, None), 40)
        problem = Problem.subject_to(ineq=[LinearInequalityConstraintLayer(G, cu=h)])
        with patch.object(presolve_module, "HSD_MAX_ORDER", 100):
            self.assertEqual(find_implicit_equalities(problem).method, "hsd")
        dense = scipy.sparse.csr_matrix(rng.standard_normal((300, 240)))
        dense_problem = Problem.subject_to(
            ineq=[LinearInequalityConstraintLayer(dense, cu=np.ones(300))]
        )
        with patch.object(presolve_module, "HSD_MAX_ORDER", 100):
            self.assertEqual(find_implicit_equalities(dense_problem).method, "highs")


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

    def test_dense_a_takes_the_sparse_embedding(self) -> None:
        """An all-Nonneg problem gets the sparse embedding even with a dense A
        (issue #113)."""
        solver = HsdSolver(cones=[Nonneg(2)])
        problem = Problem.minimize(LinearObjective(c=np.ones(2))).subject_to(
            eq=EqualityConstraintLayer(np.array([[1.0, 1.0]]), np.array([1.0]))
        )
        self.assertIs(
            solver._choose_embedding_class(problem), _SparseNonnegHsdEmbedding
        )

    @parameterized.expand([(3, 1e-12), (7, 1e-9)])
    def test_nearly_opposed_rows_with_dense_a(self, seed: int, eta_h: float) -> None:
        """Rows that are opposed up to 1e-6 make M = A W^2 A^T nearly singular
        without an exact zero in its LU. Formed in double, M loses its small
        eigenvalues, and the dense embedding stalled at ACCEPTABLE on both cases
        (Linux, Python 3.13) although an exact solve converges (issue #113); a dense
        A now takes the sparse embedding. Whether the dense embedding survives
        depends on how the rounding of M falls, so it differs by platform and BLAS
        (on CI's Python 3.11 it converged on the first case) and is not asserted."""
        rng = np.random.default_rng(20 + seed)
        m, M = 40, 10
        G = rng.standard_normal((m, M))
        h = G @ rng.standard_normal(M) + rng.uniform(0.1, 1.0, m)
        G = np.vstack(
            [G, np.vstack([-G[0], -G[1]]) + 1e-6 * rng.standard_normal((2, M))]
        )
        h = (
            np.r_[h, -h[0], -h[1]]
            + np.r_[np.zeros(m), eta_h * np.abs(rng.standard_normal(2))]
        )
        A = _diagnosis_form(G).toarray()
        problem = Problem.minimize(LinearObjective(c=np.zeros(A.shape[1]))).subject_to(
            eq=EqualityConstraintLayer(A, h)
        )
        result = HsdSolver(cones=[Nonneg(A.shape[1])]).solve(problem)
        self.assertEqual(result.status, SolveStatus.OPTIMAL, result.message)

    def test_dense_row_space_product_matches_sparse(self) -> None:
        """A dense A in the row space forms M = R W R^T by one dense product; the
        sparse product it replaces gives the same solve."""
        rng = np.random.default_rng(113)
        p, n = 30, 90
        A = rng.uniform(0.1, 1.0, (p, n))
        problem = Problem.minimize(
            LinearObjective(c=rng.uniform(0.1, 1.0, n))
        ).subject_to(eq=EqualityConstraintLayer(A, A @ rng.uniform(0.5, 1.5, n)))
        solver = HsdSolver(cones=[Nonneg(n)])
        dense = solver.solve(problem)
        with patch.object(sparse_hsd, "DENSE_FACTOR_DENSITY", 1.1):
            sparse = solver.solve(problem)
        self.assertEqual(dense.status, SolveStatus.OPTIMAL)
        self.assertEqual(sparse.status, SolveStatus.OPTIMAL)
        self.assertEqual(dense.n_iterations, sparse.n_iterations)
        np.testing.assert_allclose(dense.solution, sparse.solution, atol=1e-10)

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


def _tall_lp(m: int, n: int, infeasible: bool) -> Problem:
    """minimize c'y over D y >= b with m dense rows over n free variables.

    Bounded and strictly feasible, or, with ``infeasible``, with two opposed rows
    -D_1 y >= 1001 and D_1 y >= -1000 that no y meets.
    """
    rng = np.random.default_rng(5)
    D = rng.standard_normal((m, n))
    b = D @ rng.standard_normal(n) - rng.random(m)
    c = D.T @ rng.random(m)
    if infeasible:
        D[0] = -D[1]
        b[0], b[1] = 1001.0, -1000.0
    layer = LinearInequalityConstraintLayer(D, cl=b)
    return Problem.minimize(LinearObjective(c)).subject_to(ineq=[layer])


class ProjectionInverseTest(unittest.TestCase):
    """Issue #128: a tall M = Δ + R W R^T is inverted through an orthonormal basis
    of its update instead of the row space's p × p matrix."""

    @staticmethod
    def _system(explicit: int, log_w_max: float) -> tuple[
        scipy.sparse.csr_matrix,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.intp],
    ]:
        """R of 600 × 10, weights from 1 to 10^log_w_max (a free variable's merged
        halves along a certificate), Δ about 6e-7, ``explicit`` rows without a
        slack."""
        rng = np.random.default_rng(6)
        p, r = 600, 10
        R = scipy.sparse.csr_matrix(rng.standard_normal((p, r)))
        w = 10.0 ** rng.uniform(0.0, log_w_max, r)
        delta = rng.uniform(2e-7, 8e-7, p)
        rows = np.arange(explicit, dtype=np.intp)
        delta[rows] = 0.0
        return R, w, delta, rows

    @staticmethod
    def _residual(
        M: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
        rhs: npt.NDArray[np.float64],
    ) -> float:
        return float(np.linalg.norm(M @ z - rhs) / np.linalg.norm(rhs))

    @parameterized.expand([(0,), (5,)])
    def test_it_is_as_accurate_as_dense_cholesky(self, explicit: int) -> None:
        R, w, delta, rows = self._system(explicit, 9.0)
        M = np.diag(delta) + (R.toarray() * w) @ R.toarray().T
        inverse = _ProjectionInverse(R, w, delta, rows)
        # M's condition number is about 3e18. OpenBLAS's Cholesky factors it, but
        # Accelerate's gives up on a leading minor; LU with partial pivoting, also
        # backward stable, still factors it and serves as the reference there.
        try:
            cholesky = scipy.linalg.cho_factor(M)

            def reference_solve(
                rhs: npt.NDArray[np.float64],
            ) -> npt.NDArray[np.float64]:
                return np.asarray(scipy.linalg.cho_solve(cholesky, rhs))

        except np.linalg.LinAlgError:
            lu = scipy.linalg.lu_factor(M)

            def reference_solve(
                rhs: npt.NDArray[np.float64],
            ) -> npt.NDArray[np.float64]:
                return np.asarray(scipy.linalg.lu_solve(lu, rhs))

        rng = np.random.default_rng(7)
        stiff = np.asarray(R @ (w * rng.standard_normal(R.shape[1])))
        for rhs in (rng.standard_normal(R.shape[0]), stiff):
            reference = self._residual(M, reference_solve(rhs), rhs)
            self.assertLessEqual(
                self._residual(M, inverse(rhs), rhs), 10.0 * reference + 1e-13
            )
        # A block is solved column by column; on this ill-conditioned M the columns
        # may round differently from single solves, so compare residuals.
        block = np.column_stack([stiff, rng.standard_normal(R.shape[0])])
        Z = inverse(block)
        for k in range(2):
            alone = self._residual(M, inverse(block[:, k]), block[:, k])
            self.assertLessEqual(
                self._residual(M, Z[:, k], block[:, k]), 10.0 * alone + 1e-13
            )

    @parameterized.expand([(0,), (5,)])
    def test_stiff_right_hand_sides_stay_accurate(self, explicit: int) -> None:
        # At weights to 1e13 dense Cholesky of M fails outright; a right-hand side
        # in the update's range, like the HSD border u, is still solved to rounding,
        # where a one-pass projection left a relative residual of 5e-3 (issue #128).
        R, w, delta, rows = self._system(explicit, 13.0)
        M = np.diag(delta) + (R.toarray() * w) @ R.toarray().T
        stiff = np.asarray(R @ (w * np.random.default_rng(7).standard_normal(10)))
        z = _ProjectionInverse(R, w, delta, rows)(stiff)
        self.assertLess(self._residual(M, z, stiff), 1e-9)

    def test_only_a_tall_rest_block_takes_it(self) -> None:
        R, w, delta, rows = self._system(0, 6.0)
        coupling = np.zeros(0, dtype=np.intp)
        with patch.object(sparse_hsd, "DENSE_FACTOR_MAX", 100):
            self.assertIsNotNone(sparse_hsd._projection_rows(R, w, delta, coupling))
            wide = scipy.sparse.csr_matrix(np.ones((600, 200)))
            self.assertIsNone(
                sparse_hsd._projection_rows(wide, np.ones(200), delta, coupling)
            )
            no_slack = np.zeros(600)
            self.assertIsNone(sparse_hsd._projection_rows(R, w, no_slack, coupling))
        self.assertIsNone(sparse_hsd._projection_rows(R, w, delta, coupling))

    @parameterized.expand(
        [(False, SolveStatus.OPTIMAL), (True, SolveStatus.INFEASIBLE)]
    )
    def test_tall_lps_solve_through_it(
        self, infeasible: bool, status: SolveStatus
    ) -> None:
        # Along the infeasibility certificate every row fails LOOSE_RATIO, which sent
        # the iterate to the row space: an 80,025^2 array at 80,000 rows.
        problem = _tall_lp(1000, 10, infeasible)
        with (
            patch.object(sparse_hsd, "DENSE_FACTOR_MAX", 100),
            patch.object(
                sparse_hsd, "_ProjectionInverse", wraps=sparse_hsd._ProjectionInverse
            ) as projection,
        ):
            result = HsdSolver().solve(problem)
        self.assertIs(result.status, status, result.message)
        self.assertEqual(projection.called, infeasible)


if __name__ == "__main__":
    unittest.main()
