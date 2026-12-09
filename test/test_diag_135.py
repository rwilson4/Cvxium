"""Temporary CI diagnostic for issue #135; never merge."""

# mypy: ignore-errors

import traceback

import numpy as np
import numpy.typing as npt

from cvxium.linalg.systems import SaddleSystem
from cvxium.solvers import optimization
from cvxium.solvers.barrier_solver import BarrierSolver, _BarrierAdapter
from test.solvers.test_primal_dual_solver import _minimize_max_imbalance


def test_diagnose_seed_7() -> None:
    lines: list[str] = []
    state: dict[str, float] = {"t": 0.0}
    orig_ns = _BarrierAdapter.calculate_newton_step
    orig_solve = _BarrierAdapter._solve_newton_system
    orig_center = optimization.InteriorPointMethodSolver.centering_step
    orig_refined = SaddleSystem.solve_refined

    def ns(self, x, t):
        state["t"] = t
        return orig_ns(self, x, t)

    def refined(self, b_top, b_bottom=None, **kw):
        dx0, nu0 = self.solve(b_top, b_bottom)
        dx, nu = orig_refined(self, b_top, b_bottom, **kw)
        A, H = self.A, self.hessian
        bb = np.zeros(A.shape[0]) if b_bottom is None else b_bottom
        n = float(np.hypot(np.linalg.norm(b_top), np.linalg.norm(bb)))

        def rel(a: npt.NDArray[np.float64], v: npt.NDArray[np.float64]) -> float:
            rt = b_top - H.multiply(a) - A.T @ v
            return float(np.hypot(np.linalg.norm(rt), np.linalg.norm(bb - A @ a))) / n

        state["r0"], state["r1"] = rel(dx0, nu0), rel(dx, nu)
        return dx, nu

    def probe(self, system, rhs, x):
        dx, nu = orig_solve(self, system, rhs, x)
        t = state["t"]
        if t >= 1e7 and self._problem.eq is not None:
            M = system.dimension
            H = np.column_stack([system.multiply(e) for e in np.eye(M)])
            A = self.A
            p = A.shape[0]
            K = np.block([[H, A.T], [A, np.zeros((p, p))]])
            full = np.concatenate([rhs, self.b - A @ x])
            ref = np.linalg.solve(K, full)
            ref_rel = np.linalg.norm(K @ ref - full) / np.linalg.norm(full)
            err = np.linalg.norm(dx - ref[:M]) / np.linalg.norm(ref[:M])
            lines.append(
                f"t={t:.0e} unrefined {state.get('r0', -1):.1e} refined "
                f"{state.get('r1', -1):.1e} denseLU {ref_rel:.1e} step err {err:.1e} "
                f"grad.dx {float(-rhs @ dx):+.3e} (exact {float(-rhs @ ref[:M]):+.3e})"
            )
        return dx, nu

    def center(self, x, t, *a, **k):
        try:
            return orig_center(self, x, t, *a, **k)
        except Exception as e:
            lines.append(f"t={t:g} raised {type(e).__name__}: {e}"[:600])
            lines.append("".join(traceback.format_exc(limit=-3))[-1500:])
            raise

    _BarrierAdapter.calculate_newton_step = ns
    _BarrierAdapter._solve_newton_system = probe
    SaddleSystem.solve_refined = refined
    optimization.InteriorPointMethodSolver.centering_step = center
    try:
        res = BarrierSolver().solve(_minimize_max_imbalance(7))
        lines.append(f"{res.status.name}: {res.message}")
        lines.append(f"inner_nits {list(getattr(res.diagnostics, 'inner_nits', []))}")
    finally:
        _BarrierAdapter.calculate_newton_step = orig_ns
        _BarrierAdapter._solve_newton_system = orig_solve
        SaddleSystem.solve_refined = orig_refined
        optimization.InteriorPointMethodSolver.centering_step = orig_center
    raise AssertionError("DIAG135\n" + "\n".join(lines))
