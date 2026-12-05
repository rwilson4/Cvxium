"""Tests for HsdSolver on problems stated with layers (``hsd_standard_form``).

Reference optima come from Clarabel rather than from another Cvxium solver: the
perf guard counts every Cvxium solve in a test, and PrimalDualSolver's iteration
count on these degenerate LPs with free variables depends on the BLAS kernels
(8 to 51 iterations for one of them across OpenBLAS core types), while
HsdSolver's does not.
"""

import unittest
from typing import TYPE_CHECKING

import clarabel
import numpy as np
import scipy.sparse
from parameterized import parameterized

from cvxium import (
    BoundsConstraintLayer,
    DenseSystem,
    EqualityConstraintLayer,
    HsdSolver,
    LinearInequalityConstraintLayer,
    LinearObjective,
    OptimizationSettings,
    OuterSettings,
    Problem,
    QuadraticObjective,
    SolveStatus,
)
from cvxium.problems.presolve import _affine_form
from cvxium.problems.problem import Problem as ProblemType
from cvxium.problems.quadratic_constraints import SquaredNormConstraintLayer
from cvxium.problems.result import SolveResult
from cvxium.solvers.hsd_standard_form import quadratic_matrix

if TYPE_CHECKING:
    from cvxium.problems.constraint_layers import ConstraintLayer

TIGHT = OptimizationSettings(outer=OuterSettings(tolerance=1e-9))


def _stacked(problem: ProblemType) -> tuple[np.ndarray, np.ndarray]:
    """The problem's inequality layers as G w <= h, in the multipliers' order."""
    M = problem.dimension
    forms = []
    for layer in problem.ineq:
        form = _affine_form(layer, M)
        assert form is not None
        forms.append(form)
    G = scipy.sparse.vstack([form[0] for form in forms]).toarray()
    h = np.concatenate([form[1] for form in forms])
    return G, h


def _clarabel_optimum(problem: ProblemType, sign: float = 1.0) -> float:
    """The optimal value of the problem by Clarabel, for an objective sign * f0.

    Parameters
    ----------
     problem : ProblemType
        The problem, built with ``minimize`` from the objective f0 (``sign`` -1 to
        maximize it).
     sign : float
        1 to minimize f0, -1 to maximize it.

    Returns
    -------
     value : float
        The optimal value of f0.

    """
    G, h = _stacked(problem)
    M = problem.dimension
    obj = problem.obj
    assert obj is not None
    c = sign * np.asarray(obj.gradient(np.zeros(M)))
    P = scipy.sparse.csc_matrix((M, M))
    if isinstance(obj, QuadraticObjective):
        P = scipy.sparse.csc_matrix(
            sign * quadratic_matrix(obj.hessian_contribution(np.zeros(M)))
        )
    rows, rhs, cones = [], [], []
    if problem.eq is not None:
        A = np.asarray(problem.eq.A, dtype=np.float64)
        rows.append(A)
        rhs.append(np.asarray(problem.eq.b, dtype=np.float64))
        cones.append(clarabel.ZeroConeT(A.shape[0]))
    rows.append(G)
    rhs.append(h)
    cones.append(clarabel.NonnegativeConeT(G.shape[0]))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    solution = clarabel.DefaultSolver(
        scipy.sparse.triu(P).tocsc(),
        c,
        scipy.sparse.csc_matrix(np.vstack(rows)),
        np.concatenate(rhs),
        cones,
        settings,
    ).solve()
    assert str(solution.status) == "Solved", solution.status
    return sign * float(solution.obj_val)


def _kkt_residuals(problem: ProblemType, result: SolveResult) -> tuple[float, ...]:
    """Relative stationarity, worst negative λ, complementarity and violation."""
    G, h = _stacked(problem)
    x = result.solution
    lmbda = result.inequality_multipliers
    f = G @ x - h
    assert problem.obj is not None
    gradient = problem.obj.gradient(x)
    stationarity = gradient + G.T @ lmbda
    if problem.eq is not None:
        stationarity = stationarity + np.asarray(problem.eq.A).T @ (
            result.equality_multipliers
        )
    scale = 1.0 + float(np.linalg.norm(gradient))
    return (
        float(np.linalg.norm(stationarity)) / scale,
        max(0.0, -float(lmbda.min())),
        float(np.max(np.abs(lmbda * f))) / scale,
        max(0.0, float(f.max())),
    )


def _random_problem(seed: int, quadratic: bool, equality: bool) -> ProblemType:
    """Variables bounded below, above, on both sides and free; two-sided rows."""
    rng = np.random.default_rng(seed)
    n, m = 8, 6
    kind = np.arange(n) % 4  # 0 lower, 1 upper, 2 boxed, 3 free
    lb = np.where((kind == 0) | (kind == 2), rng.uniform(-1.0, 0.0, n), -np.inf)
    ub = np.where((kind == 1) | (kind == 2), rng.uniform(1.0, 2.0, n), np.inf)
    x0 = np.clip(
        rng.standard_normal(n),
        np.where(np.isfinite(lb), lb + 0.1, -5.0),
        np.where(np.isfinite(ub), ub - 0.1, 5.0),
    )
    G = rng.standard_normal((m, n))
    rows = G @ x0
    cl = np.where(np.arange(m) % 2 == 0, rows - rng.uniform(0.1, 1.0, m), -np.inf)
    cu = rows + rng.uniform(0.1, 1.0, m)
    # A box on the free variables too, so the linear objective is bounded; they
    # stay free in the bounds layer and become split columns in the standard form.
    box = LinearInequalityConstraintLayer(
        np.eye(n)[kind == 3],
        cl=np.full(int((kind == 3).sum()), -10.0),
        cu=np.full(int((kind == 3).sum()), 10.0),
    )
    c = rng.standard_normal(n)
    F = rng.standard_normal((n, n))
    obj = (
        QuadraticObjective(c=c, hessian_contribution=DenseSystem(F @ F.T))
        if quadratic
        else LinearObjective(c=c)
    )
    eq = None
    if equality:
        a = rng.standard_normal((1, n))
        eq = EqualityConstraintLayer(a, a @ x0)
    return Problem.minimize(obj).subject_to(
        eq=eq,
        ineq=[
            BoundsConstraintLayer(lb=lb, ub=ub),
            LinearInequalityConstraintLayer(G, cl=cl, cu=cu),
            box,
        ],
    )


class LayeredSolveTest(unittest.TestCase):
    """Solutions and multipliers in the layered problem's terms."""

    @parameterized.expand(
        [
            (seed, quadratic, equality)
            for seed in range(3)
            for quadratic in (False, True)
            for equality in (False, True)
        ]
    )
    def test_matches_clarabel_with_valid_multipliers(
        self, seed: int, quadratic: bool, equality: bool
    ) -> None:
        problem = _random_problem(seed, quadratic, equality)
        reference = _clarabel_optimum(problem)
        result = problem.solve(solver=HsdSolver(TIGHT))
        self.assertIs(result.status, SolveStatus.OPTIMAL, result.message)
        self.assertAlmostEqual(
            result.objective_value, reference, delta=1e-7 * (1.0 + abs(reference))
        )
        stationarity, negative, complementarity, violation = _kkt_residuals(
            problem, result
        )
        self.assertLess(stationarity, 1e-7)
        self.assertLess(negative, 1e-7)
        self.assertLess(complementarity, 1e-6)
        self.assertLess(violation, 1e-7)

    def test_maximization(self) -> None:
        rng = np.random.default_rng(3)
        G = rng.standard_normal((5, 3))
        h = G @ np.full(3, 0.5) + 1.0
        layers: list[ConstraintLayer] = [
            BoundsConstraintLayer(lb=np.zeros(3), ub=np.full(3, 4.0)),
            LinearInequalityConstraintLayer(G, cu=h),
        ]
        c = np.array([1.0, 2.0, 0.5])
        problem = Problem.maximize(LinearObjective(c=c)).subject_to(ineq=layers)
        result = problem.solve(solver=HsdSolver(TIGHT))
        reference = _clarabel_optimum(
            Problem.minimize(LinearObjective(c=c)).subject_to(ineq=layers), sign=-1.0
        )
        self.assertIs(result.status, SolveStatus.OPTIMAL)
        self.assertAlmostEqual(result.objective_value, reference, places=6)
        self.assertAlmostEqual(result.objective_value, float(c @ result.solution))

    def test_opposed_rows_go_through_the_presolve(self) -> None:
        """An equality written as two rows: presolved, and the multipliers restored."""
        g = np.array([1.0, 2.0, -1.0])
        G = np.vstack([np.eye(3), g, -g])
        h = np.r_[np.full(3, 2.0), 1.0, -1.0]
        layers: list[ConstraintLayer] = [
            BoundsConstraintLayer(lb=np.zeros(3)),
            LinearInequalityConstraintLayer(G, cu=h),
        ]
        problem = Problem.minimize(LinearObjective(c=np.array([1.0, 1.0, 1.0])))
        problem = problem.subject_to(ineq=layers)
        result = problem.solve(solver=HsdSolver(TIGHT))
        self.assertIs(result.status, SolveStatus.OPTIMAL)
        self.assertAlmostEqual(float(g @ result.solution), 1.0, places=7)
        self.assertEqual(result.inequality_multipliers.size, 3 + 5)

    def test_feasibility_problem_reports_feasible(self) -> None:
        rng = np.random.default_rng(5)
        G = rng.standard_normal((6, 4))
        h = G @ np.ones(4) + 0.5
        problem = Problem(
            obj=None,
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(4)),
                LinearInequalityConstraintLayer(G, cu=h),
            ],
        )
        result = problem.solve(solver=HsdSolver())
        self.assertIs(result.status, SolveStatus.FEASIBLE)
        self.assertIsNone(result.objective)
        self.assertLessEqual(float(np.max(G @ result.solution - h)), 1e-8)
        self.assertGreaterEqual(float(result.solution.min()), -1e-8)


class LayeredCertificateTest(unittest.TestCase):
    """Certificates mapped back to the layers and to w."""

    def test_infeasible_gives_a_farkas_certificate(self) -> None:
        g = np.array([1.0, -1.0, 2.0])
        G = np.vstack([g, -g])
        h = np.array([-1.0, -1.0])  # g^T w <= -1 and g^T w >= 1
        a = np.ones((1, 3))
        problem = Problem.minimize(LinearObjective(c=np.ones(3))).subject_to(
            eq=EqualityConstraintLayer(a, np.array([0.5])),
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(3)),
                LinearInequalityConstraintLayer(G, cu=h),
            ],
        )
        result = problem.solve(solver=HsdSolver(), presolve=False)
        self.assertIs(result.status, SolveStatus.INFEASIBLE)
        assert result.certificate is not None
        lmbda = result.certificate.dual_witness
        assert lmbda is not None
        nu = result.equality_multipliers
        G_all, h_all = _stacked(problem)
        self.assertGreaterEqual(float(lmbda.min()), 0.0)
        scale = float(np.abs(lmbda).sum())
        self.assertLess(float(np.linalg.norm(G_all.T @ lmbda + a.T @ nu)), 1e-6 * scale)
        self.assertLess(float(h_all @ lmbda + 0.5 * nu[0]), -1e-3 * scale)

    def test_unbounded_gives_a_direction_in_w(self) -> None:
        # minimize -w_0 - w_1 subject to w >= 0, w_0 - w_1 <= 1: unbounded along
        # (1, 1).
        problem = Problem.minimize(LinearObjective(c=np.array([-1.0, -1.0])))
        problem = problem.subject_to(
            ineq=[
                BoundsConstraintLayer(lb=np.zeros(2)),
                LinearInequalityConstraintLayer(
                    np.array([[1.0, -1.0]]), cu=np.array([1.0])
                ),
            ]
        )
        result = problem.solve(solver=HsdSolver())
        self.assertIs(result.status, SolveStatus.UNBOUNDED)
        assert result.certificate is not None
        d = result.certificate.primal_witness
        assert d is not None
        G_all, _ = _stacked(problem)
        self.assertLess(float(np.array([-1.0, -1.0]) @ d), 0.0)
        self.assertLessEqual(float(np.max(G_all @ d)), 1e-8 * float(np.linalg.norm(d)))


class LayeredRejectionTest(unittest.TestCase):
    """Problems the standard form cannot express are refused with a reason."""

    def test_curved_layer_is_rejected(self) -> None:
        problem = Problem.minimize(LinearObjective(c=np.ones(2))).subject_to(
            ineq=[SquaredNormConstraintLayer(phi=1.0, dimension=2)]
        )
        with self.assertRaisesRegex(ValueError, "affine inequality layers"):
            problem.solve(solver=HsdSolver())

    def test_maximizing_a_convex_quadratic_is_rejected(self) -> None:
        problem = Problem.maximize(
            QuadraticObjective(
                c=np.ones(2), hessian_contribution=DenseSystem(np.eye(2))
            )
        ).subject_to(ineq=[BoundsConstraintLayer(lb=np.zeros(2), ub=np.ones(2))])
        with self.assertRaisesRegex(ValueError, "not a convex problem"):
            problem.solve(solver=HsdSolver())

    def test_settings_can_be_passed_positionally(self) -> None:
        solver = HsdSolver(TIGHT)
        self.assertIs(solver.settings, TIGHT)
        with self.assertRaises(TypeError):
            HsdSolver(TIGHT, settings=TIGHT)


if __name__ == "__main__":
    unittest.main()
