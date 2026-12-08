"""Farkas certificates on the infeasibility verdicts of Phase I (issue #55)."""

import unittest

import numpy as np
import scipy.sparse
from parameterized import parameterized

from cvxium.problems.linear_constraints import (
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from cvxium.problems.objective import LinearObjective
from cvxium.problems.presolve import _affine_form
from cvxium.problems.problem import Problem
from cvxium.solvers.barrier_solver import BarrierSolver
from cvxium.solvers.optimization import ProblemCertifiablyInfeasibleError
from cvxium.solvers.primal_dual_solver import PrimalDualSolver
from cvxium.solvers.solver import Solver


def _stacked(problem: Problem) -> tuple[np.ndarray, np.ndarray]:
    """The problem's inequality layers as G w <= h, in the multipliers' order."""
    forms = [_affine_form(layer, problem.dimension) for layer in problem.ineq]
    G = scipy.sparse.vstack([form[0] for form in forms if form is not None])
    h = np.concatenate([form[1] for form in forms if form is not None])
    return G.toarray(), h


def _assert_farkas(
    case: unittest.TestCase, problem: Problem, error: ProblemCertifiablyInfeasibleError
) -> np.ndarray:
    """Check that the error's certificate proves the problem infeasible."""
    certificate = error.result.certificate
    assert certificate is not None
    case.assertEqual(certificate.kind, "infeasible")
    lmbda = certificate.dual_witness
    assert lmbda is not None
    G, h = _stacked(problem)
    case.assertEqual(lmbda.shape, (G.shape[0],))
    case.assertGreaterEqual(float(lmbda.min()), 0.0)
    stationarity = G.T @ lmbda
    value = float(h @ lmbda)
    scale = np.abs(G).T @ lmbda
    if problem.eq is not None:
        nu = error.result.equality_multipliers
        A = np.asarray(problem.eq.A)
        stationarity = stationarity + A.T @ nu
        scale = scale + np.abs(A).T @ np.abs(nu)
        value += float(np.asarray(problem.eq.b) @ nu)
    case.assertLessEqual(float(np.abs(stationarity).max()), 1e-6 * float(scale.max()))
    case.assertLess(value, 0.0)
    np.testing.assert_array_equal(error.result.inequality_multipliers, lmbda)
    case.assertEqual(np.asarray(error.result.solution).size, problem.dimension)
    return lmbda


def _opposed_rows(with_equality: bool) -> Problem:
    """g^T w <= -1 and g^T w >= 1 with w >= 0, optionally with 1^T w = 1/2."""
    g = np.array([1.0, -1.0, 2.0])
    return Problem.minimize(LinearObjective(c=np.ones(3))).subject_to(
        eq=(
            EqualityConstraintLayer(np.ones((1, 3)), np.array([0.5]))
            if with_equality
            else None
        ),
        ineq=[
            BoundsConstraintLayer(lb=np.zeros(3)),
            LinearInequalityConstraintLayer(
                np.vstack([g, -g]), cu=np.array([-1.0, -1.0])
            ),
        ],
    )


class Phase1CertificateTest(unittest.TestCase):
    """Barrier and primal-dual Phase I verdicts carry Farkas multipliers."""

    @parameterized.expand(
        [
            (BarrierSolver, False),
            (BarrierSolver, True),
            (PrimalDualSolver, False),
            (PrimalDualSolver, True),
        ]
    )
    def test_infeasible_lp_gives_a_farkas_certificate(
        self, solver_type: type[Solver], with_equality: bool
    ) -> None:
        # The barrier's equality-free case takes the boxed retry (the bounds leave a
        # flat ray): its certificate, the box's multipliers dropped, still proves
        # the problem infeasible, where it used to be only a marginal verdict.
        problem = _opposed_rows(with_equality)
        with self.assertRaises(ProblemCertifiablyInfeasibleError) as ctx:
            problem.solve(solver=solver_type(), presolve=False)
        _assert_farkas(self, problem, ctx.exception)

    @parameterized.expand([(BarrierSolver,), (PrimalDualSolver,)])
    def test_infeasible_background_pads_the_active_layer(
        self, solver_type: type[Solver]
    ) -> None:
        # The background layers alone are infeasible, so the cascade's verdict
        # comes from their own Phase I; the active (last) layer, which they would
        # satisfy, takes zero multipliers.
        g = np.array([1.0, -1.0])
        bounds = BoundsConstraintLayer(lb=np.zeros(2), ub=np.full(2, 5.0))
        rows = LinearInequalityConstraintLayer(
            np.vstack([g, -g]), cu=np.array([-1.0, -1.0])
        )
        active = LinearInequalityConstraintLayer(
            np.array([[1.0, 1.0]]), cu=np.array([20.0])
        )
        problem = Problem.minimize(LinearObjective(c=np.ones(2))).subject_to(
            ineq=[bounds, rows, active]
        )
        with self.assertRaises(ProblemCertifiablyInfeasibleError) as ctx:
            problem.solve(solver=solver_type(), presolve=False)
        lmbda = _assert_farkas(self, problem, ctx.exception)
        np.testing.assert_array_equal(lmbda[-1:], np.zeros(1))
        self.assertGreater(float(lmbda[4:6].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
