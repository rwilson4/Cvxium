"""Tests for the slack-form curved rows of ``PrimalDualSolver`` (issue #80)."""

import unittest
from dataclasses import replace

import clarabel
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from parameterized import parameterized

from cvxium._typing import none_throws
from cvxium.linalg.systems import DiagonalSystem
from cvxium.problems.linear_constraints import (
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from cvxium.problems.objective import QuadraticObjective
from cvxium.problems.problem import Problem
from cvxium.problems.quadratic_constraints import (
    NormConstraintLayer,
    ObjectiveConstraintLayer,
    SquaredNormConstraintLayer,
)
from cvxium.problems.result import SolveStatus
from cvxium.solvers.optimization import ProblemCertifiablyInfeasibleError
from cvxium.solvers.primal_dual_solver import (
    _INFEASIBLE_WINDOW,
    PrimalDualSolver,
    _FeasibleAnchor,
    _InfeasibilityWatch,
    _InfeasibleStartError,
    _PrimalDualKernel,
    _SlackRows,
)
from cvxium.solvers.settings import ArmijoSettings, OptimizationSettings


def _clarabel_optimum(
    q: npt.NDArray[np.float64],
    c: npt.NDArray[np.float64],
    B: npt.NDArray[np.float64],
    d: npt.NDArray[np.float64],
    radius: float,
    G: npt.NDArray[np.float64] | None = None,
    h: npt.NDArray[np.float64] | None = None,
    A: npt.NDArray[np.float64] | None = None,
    b: npt.NDArray[np.float64] | None = None,
) -> float:
    """Return the optimum of 1/2 x^T diag(q) x + c^T x over ‖B x - d‖ ≤ radius."""
    n = len(c)
    blocks: list[sp.csc_matrix] = []
    rhs: list[npt.NDArray[np.float64]] = []
    cones: list[object] = []
    if A is not None and b is not None:
        blocks.append(sp.csc_matrix(A))
        rhs.append(b)
        cones.append(clarabel.ZeroConeT(A.shape[0]))
    if G is not None and h is not None:
        blocks.append(sp.csc_matrix(G))
        rhs.append(h)
        cones.append(clarabel.NonnegativeConeT(G.shape[0]))
    blocks += [sp.csc_matrix((1, n)), sp.csc_matrix(-B)]
    rhs += [np.array([radius]), -d]
    cones.append(clarabel.SecondOrderConeT(1 + B.shape[0]))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solution = clarabel.DefaultSolver(
        sp.diags(q).tocsc(),
        c,
        sp.vstack(blocks).tocsc(),
        np.concatenate(rhs),
        cones,
        settings,
    ).solve()
    return float(solution.obj_val)


def _ball_qp(
    n: int, seed: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return (q, c, x0) of issue #80's ball QP family."""
    rng = np.random.default_rng(seed)
    c = 10 * rng.standard_normal(n)
    q = rng.uniform(0.1, 2.0, n)
    x0 = rng.uniform(-0.3, 0.3, n)
    return q, c, x0


class SlackFormTest(unittest.TestCase):
    """The library's curved layers converge in slack form where the boundary pinned."""

    def assert_solved(
        self, problem: Problem, x0: npt.NDArray[np.float64] | None, optimum: float
    ) -> int:
        result = problem.solve(solver=PrimalDualSolver(), x0=x0)
        self.assertIs(result.status, SolveStatus.OPTIMAL, result.message)
        self.assertLessEqual(
            abs(result.objective_value - optimum), 1e-6 * max(1.0, abs(optimum))
        )
        # The pull-back keeps the strictly feasible solution contract.
        self.assertTrue(problem.is_feasible(result.solution))
        return result.n_iterations

    # The first four pinned to the boundary before #80 (iteration cap or a broken
    # Newton system); the rest are controls.
    @parameterized.expand([(5, 4), (5, 7), (10, 9), (20, 2), (1, 0), (3, 1), (20, 5)])
    def test_ball_qp(self, n: int, seed: int) -> None:
        """Issue #80's ball QPs solve in a few iterations."""
        q, c, x0 = _ball_qp(n, seed)
        problem = Problem.minimize(
            QuadraticObjective(c=c, hessian_contribution=DiagonalSystem(q))
        ).subject_to(ineq=[SquaredNormConstraintLayer(phi=1.0, dimension=n)])
        optimum = _clarabel_optimum(q, c, np.eye(n), np.zeros(n), 1.0)
        self.assertLessEqual(self.assert_solved(problem, x0, optimum), 30)

    @parameterized.expand([(10, 0), (20, 3)])
    def test_ball_qp_with_equality(self, n: int, seed: int) -> None:
        """The equality path carries the slacks too."""
        q, c, _ = _ball_qp(n, seed)
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((1, n))
        b = np.array([0.1])
        problem = Problem.minimize(
            QuadraticObjective(c=c, hessian_contribution=DiagonalSystem(q))
        ).subject_to(
            eq=EqualityConstraintLayer(A=A, b=b),
            ineq=[SquaredNormConstraintLayer(phi=1.0, dimension=n)],
        )
        optimum = _clarabel_optimum(q, c, np.eye(n), np.zeros(n), 1.0, A=A, b=b)
        self.assertLessEqual(
            self.assert_solved(problem, np.linalg.pinv(A) @ b, optimum), 30
        )

    @parameterized.expand(
        [(ms, x0) for ms in (0.45, 0.5, 0.9) for x0 in (-0.9, -0.5, -0.2)]
    )
    def test_one_dimensional_grid(self, min_step: float, x0: float) -> None:
        """Issue #80's grid: min x^2 / 2 - 10 x over x^2 ≤ 1, at coarse step floors."""
        problem = Problem.minimize(
            QuadraticObjective(
                c=np.array([-10.0]), hessian_contribution=DiagonalSystem(np.ones(1))
            )
        ).subject_to(ineq=[SquaredNormConstraintLayer(phi=1.0, dimension=1)])
        settings = OptimizationSettings(armijo=ArmijoSettings(min_step=min_step))
        result = PrimalDualSolver(settings).solve(problem, np.array([x0]))
        self.assertIs(result.status, SolveStatus.OPTIMAL, result.message)
        np.testing.assert_allclose(result.solution, [1.0], atol=1e-6)
        self.assertLess(result.solution[0], 1.0)

    @parameterized.expand([("ball", 20, 1), ("ball", 50, 0), ("norm", 20, 4)])
    def test_curved_layer_with_linear_rows(self, kind: str, n: int, seed: int) -> None:
        """Curved rows mixed with linear rows on the strictly feasible path."""
        rng = np.random.default_rng(seed)
        q = rng.uniform(0.1, 2.0, n)
        c = 10 * rng.standard_normal(n)
        G = rng.standard_normal((2 * n, n))
        h = rng.uniform(0.5, 1.5, 2 * n)
        if kind == "ball":
            B, d = np.eye(n), np.zeros(n)
            phi = 1.0 + 0.2 * n**0.5
            curved: SquaredNormConstraintLayer | NormConstraintLayer = (
                SquaredNormConstraintLayer(phi=phi, dimension=n)
            )
            radius = phi**0.5
        else:
            k = n // 2
            B, d = rng.standard_normal((k, n)), rng.standard_normal(k)
            radius = 2.0 * n**0.5
            curved = NormConstraintLayer(B=B, c=d, phi=radius)
        problem = Problem.minimize(
            QuadraticObjective(c=c, hessian_contribution=DiagonalSystem(q))
        ).subject_to(ineq=[LinearInequalityConstraintLayer(G, cu=h), curved])
        optimum = _clarabel_optimum(q, c, B, d, radius, G=G, h=h)
        self.assertLessEqual(self.assert_solved(problem, np.full(n, 5.0), optimum), 30)

    def test_objective_constraint(self) -> None:
        """``ObjectiveConstraintLayer`` takes the slack form as well."""
        n = 10
        q, c, x0 = _ball_qp(n, 4)
        norm_squared = QuadraticObjective(
            c=np.zeros(n), hessian_contribution=DiagonalSystem(2.0 * np.ones(n))
        )
        layer = ObjectiveConstraintLayer(norm_squared, upper_bound=1.0)
        self.assertTrue(layer.supports_slack_form)
        problem = Problem.minimize(
            QuadraticObjective(c=c, hessian_contribution=DiagonalSystem(q))
        ).subject_to(ineq=[layer])
        optimum = _clarabel_optimum(q, c, np.eye(n), np.zeros(n), 1.0)
        self.assertLessEqual(self.assert_solved(problem, x0, optimum), 30)


class SlackRowsTest(unittest.TestCase):
    """Which rows ``_SlackRows`` carries in slack form."""

    def test_only_slack_form_layers_are_soft(self) -> None:
        """Linear rows stay on the strictly feasible path."""
        problem = Problem.minimize(
            QuadraticObjective(
                c=np.ones(2), hessian_contribution=DiagonalSystem(np.ones(2))
            )
        ).subject_to(
            ineq=[
                LinearInequalityConstraintLayer(np.eye(2), cu=np.ones(2)),
                SquaredNormConstraintLayer(phi=1.0, dimension=2),
            ]
        )
        rows = _SlackRows(problem)
        self.assertTrue(rows.active)
        np.testing.assert_array_equal(rows.mask, [False, False, True])

    def test_phase1_carries_no_slack_rows(self) -> None:
        """A Phase I problem must end strictly feasible, so it stays on that path."""
        # Direct form: the last layer becomes the objective, with a feasibility
        # threshold, and the first stays a constraint as it is.
        problem = Problem.minimize(
            QuadraticObjective(
                c=np.ones(2), hessian_contribution=DiagonalSystem(np.ones(2))
            )
        ).subject_to(
            ineq=[
                SquaredNormConstraintLayer(phi=4.0, dimension=2),
                NormConstraintLayer(B=np.eye(2), c=np.zeros(2), phi=1.0),
            ]
        )
        phase1, _ = problem.make_phase1(np.array([1.5, 0.0]))
        # As ``Solver._solve_phase1`` marks it.
        phase1 = replace(
            phase1, obj=none_throws(phase1.obj).with_feasibility_threshold(0.0)
        )
        self.assertTrue(any(layer.supports_slack_form for layer in phase1.ineq))
        self.assertFalse(_SlackRows(phase1).active)


class PullBackTest(unittest.TestCase):
    """``_FeasibleAnchor`` restores strict feasibility by a small, costed move."""

    def setUp(self) -> None:
        self.problem = Problem.minimize(
            QuadraticObjective(
                c=np.ones(2), hessian_contribution=DiagonalSystem(np.ones(2))
            )
        ).subject_to(ineq=[SquaredNormConstraintLayer(phi=1.0, dimension=2)])

    def test_strictly_feasible_point_is_kept(self) -> None:
        x = np.array([0.5, 0.5])
        self.assertIs(_FeasibleAnchor(self.problem, np.zeros(2)).pull_back(x), x)

    def test_rounding_scale_violation_moves_by_rounding_scale(self) -> None:
        x = np.array([1.0 + 1e-9, 0.0])
        pulled = _FeasibleAnchor(self.problem, np.zeros(2)).pull_back(x)
        self.assertTrue(self.problem.is_feasible(pulled))
        self.assertLess(float(np.linalg.norm(pulled - x)), 1e-8)

    def test_boundary_point_is_pulled_inside(self) -> None:
        x = np.array([1.0, 0.0])
        pulled = _FeasibleAnchor(self.problem, np.zeros(2)).pull_back(x)
        self.assertTrue(self.problem.is_feasible(pulled))

    def test_cost_bounds_the_objective_given_up(self) -> None:
        """``cost`` bounds the objective increase of ``pull_back`` (convexity)."""
        objective = self.problem.obj
        assert objective is not None
        anchor = _FeasibleAnchor(self.problem, np.array([0.0, 0.5]))
        x = np.array([-1.0 - 1e-6, 0.0])
        f = _PrimalDualKernel.concat_constraints(self.problem, x)
        pulled = anchor.pull_back(x)
        increase = objective.evaluate(pulled) - objective.evaluate(x)
        self.assertGreater(increase, 0.0)
        self.assertLessEqual(increase, anchor.cost(x, f))
        self.assertLess(anchor.cost(x, f), 1e-5)


class InfeasibilityWatchTest(unittest.TestCase):
    """An infeasible start gives up for Phase I once its residual stalls (#101)."""

    def setUp(self) -> None:
        self.problem = Problem.minimize(
            QuadraticObjective(
                c=np.ones(2), hessian_contribution=DiagonalSystem(np.ones(2))
            )
        ).subject_to(ineq=[SquaredNormConstraintLayer(phi=1.0, dimension=2)])

    def _observe(self, norms: list[float], anchor: _FeasibleAnchor) -> None:
        watch = _InfeasibilityWatch()
        for norm in norms:
            watch.observe(norm, anchor)

    def test_a_flat_residual_gives_up_after_the_window(self) -> None:
        anchor = _FeasibleAnchor(self.problem, np.array([2.0, 0.0]))
        self.assertFalse(anchor.valid)
        self._observe([1.0] * _INFEASIBLE_WINDOW, anchor)
        with self.assertRaises(_InfeasibleStartError):
            self._observe([1.0] * (_INFEASIBLE_WINDOW + 1), anchor)

    def test_a_shrinking_residual_carries_on(self) -> None:
        anchor = _FeasibleAnchor(self.problem, np.array([2.0, 0.0]))
        self._observe([0.9**k for k in range(5 * _INFEASIBLE_WINDOW)], anchor)

    def test_a_feasible_iterate_stands_the_watch_down(self) -> None:
        anchor = _FeasibleAnchor(self.problem, np.array([2.0, 0.0]))
        anchor.offer(np.zeros(2), np.array([-1.0]))
        self._observe([1.0] * (3 * _INFEASIBLE_WINDOW), anchor)

    @parameterized.expand([("no_equality", False), ("equality", True)])
    def test_an_infeasible_problem_is_still_certified(
        self, _name: str, with_equality: bool
    ) -> None:
        """The default infeasible start falls back to Phase I, which certifies."""
        n = 6
        problem = Problem.minimize(
            QuadraticObjective(
                c=np.ones(n), hessian_contribution=DiagonalSystem(np.ones(n))
            )
        ).subject_to(
            eq=(
                EqualityConstraintLayer(A=np.ones((1, n)), b=np.array([0.0]))
                if with_equality
                else None
            ),
            ineq=[
                BoundsConstraintLayer(lb=-1.0, ub=1.0, dimension=n),
                LinearInequalityConstraintLayer(
                    np.ones((1, n)), cl=np.array([3.0 * n])
                ),
            ],
        )
        with self.assertRaises(ProblemCertifiablyInfeasibleError):
            problem.solve(solver=PrimalDualSolver(), x0=np.full(n, 5.0))
