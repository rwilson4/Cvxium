"""Certify that a linear program is unbounded below through its dual's infeasibility.

A linear program
   minimize    cᵀ w
   subject to  G w ≤ h,   A w = b,   l ≤ w ≤ u,
with a feasible point is unbounded below exactly when its dual is infeasible, and the
Farkas certificate of that infeasibility is a recession ray d of the primal:
   G d ≤ 0,   A d = 0,   d_i ≥ 0 where l_i is finite,   d_i ≤ 0 where u_i is finite,
   cᵀ d < 0.
So Cvxium's infeasibility detection, applied to the dual, finds the ray.

The dual's feasibility system needs no objective and no multipliers for the coordinate
bounds. With multipliers λ ≥ 0 for the general rows G w ≤ h and ν for A w = b, the
reduced costs r = c + Gᵀ λ + Aᵀ ν must satisfy, coordinate by coordinate,
   no bound:          r_i = 0,
   lower bound only:  r_i ≥ 0,
   upper bound only:  r_i ≤ 0,
   both bounds:       nothing,
since a bound multiplier absorbs any r_i of the sign its side allows. This leaves one
variable per general row and per equality, and one constraint per coordinate without
a full box (``DualFeasibilityProblem``). It is an ordinary Cvxium ``Problem``, so any
solver decides it: a strictly feasible (λ, ν) gives the certified lower bound
   p* ≥ -hᵀ λ - bᵀ ν + Σ_i inf over [l_i, u_i] of r_i w_i,
and an infeasibility certificate maps, row for row, onto the ray d
(``DualFeasibilityProblem.ray``). ``find_unbounded_ray`` runs the check and verifies
the ray against the original problem before it claims anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse
import scipy.sparse.linalg

from .._typing import none_throws
from .linear_constraints import (
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from .presolve import _affine_form
from .problem import Problem

if TYPE_CHECKING:
    from ..solvers.solver import Solver
    from .result import SolveResult

_RAY_RTOL: float = 1e-9
"""Relative tolerance to which ``find_unbounded_ray`` verifies a ray.

A row (G d)_i may exceed zero, and (A d)_j differ from it, by at most this fraction of
the magnitudes the product cancels, (|G| |d|)_i or (|A| |d|)_j; and cᵀ d must be below
minus this fraction of |c|ᵀ |d|. Entries of d below this fraction of its largest are
set to zero first.
"""

_RAY_REPAIR_RTOL: float = 1e-6
"""Largest correction ``verify_ray`` makes to a candidate, relative to its size.

A certificate from an interior-point solve meets its equations only to the solve's
tolerance, so its rows may miss tightness by that much; a larger correction would
replace the candidate rather than clean it.
"""

_DUAL_RTOL: float = 1e-6
"""Relative equality residual at which a dual point's lower bound is still reported.

A free coordinate needs r_i = 0 exactly for its term inf r_i w_i to be finite; a dual
point from an iterative solve meets that only to its tolerance. The bound is reported
when |r_i| is within this fraction of the magnitudes it cancels, and the residual is
reported beside it (``UnboundednessDiagnosis.dual_residual``).
"""


_DENSE_EQUALITY_ENTRIES: int = 1_000_000
"""Largest equality block of the dual system, in entries, that is stored dense.

``BarrierSolver``'s equality projection needs a dense A; a larger block stays sparse
for the solvers with a sparse KKT path.
"""


@dataclass(frozen=True, eq=False)
class DualFeasibilityProblem:
    """The feasibility system of a linear program's dual, and its maps back.

    Built by ``Problem.make_dual_feasibility``. The variable is y = [λ; ν], with λ of
    length m (one per general inequality row, in the order of the layers' rows) and ν
    of length p. The layers of ``problem`` are, in order:
    - λ ≥ 0, a ``BoundsConstraintLayer`` (absent when m = 0);
    - r_i ≥ 0 for the coordinates bounded only below (absent when there are none);
    - r_i ≤ 0 for the coordinates bounded only above (absent when there are none);
    and r_i = 0 for the unbounded coordinates is its equality layer. The rows of all
    three use D = [G_genᵀ  Aᵀ], so that r = c + D y.

    Fields
    ------
     problem : Problem | None
        The feasibility problem in y; ``None`` when it has no variables (no general
        rows and no equalities), where r = c and the check needs no solve.
     c : npt.NDArray[np.float64]
        The objective's linear coefficients, of length M.
     constant : float
        The objective's value at the origin.
     layer_rows : tuple[tuple[int, bool], ...]
        For each inequality layer of the original problem, its row count and whether
        its rows are general rows (``True``) or coordinate bounds (``False``); maps a
        solver's multipliers onto λ (``dual_point``).
     G : scipy.sparse.csr_matrix
        The general inequality rows, of shape (m, M): every affine layer but the
        coordinate bounds, stacked as G w ≤ h.
     h : npt.NDArray[np.float64]
        Their right-hand side, of length m.
     A : scipy.sparse.csr_matrix | None
        The equality rows, or ``None``.
     b : npt.NDArray[np.float64] | None
        Their right-hand side, or ``None``.
     lower : npt.NDArray[np.float64]
        The tightest coordinate lower bound l, -inf where there is none.
     upper : npt.NDArray[np.float64]
        The tightest coordinate upper bound u, +inf where there is none.
     free : npt.NDArray[np.intp]
        The coordinates with neither bound.
     lower_only : npt.NDArray[np.intp]
        The coordinates with only a lower bound.
     upper_only : npt.NDArray[np.intp]
        The coordinates with only an upper bound.

    """

    problem: Problem | None
    c: npt.NDArray[np.float64]
    constant: float
    layer_rows: tuple[tuple[int, bool], ...]
    G: scipy.sparse.csr_matrix
    h: npt.NDArray[np.float64]
    A: scipy.sparse.csr_matrix | None
    b: npt.NDArray[np.float64] | None
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    free: npt.NDArray[np.intp]
    lower_only: npt.NDArray[np.intp]
    upper_only: npt.NDArray[np.intp]

    @staticmethod
    def from_problem(problem: Problem) -> DualFeasibilityProblem:
        """Build the dual feasibility system of a linear program.

        Parameters
        ----------
         problem : Problem
            A linear program: a linear objective (``is_linear``; its gradient at the
            origin is c) and affine inequality layers (``BoundsConstraintLayer``,
            ``LinearInequalityConstraintLayer`` and its subclasses,
            ``ImbalanceConstraintLayer``).

        Returns
        -------
         dual : DualFeasibilityProblem
            The system and the data its maps need.

        Raises
        ------
         ValueError
            When there is no objective, it is not linear, or some layer is not
            affine.

        """
        obj = problem.obj
        if obj is None or not obj.is_linear:
            raise ValueError(
                "make_dual_feasibility needs a linear objective; got "
                f"{type(obj).__name__}."
            )
        M = problem.dimension
        origin = np.zeros(M)
        c = np.asarray(obj.gradient(origin), dtype=np.float64).ravel()
        constant = float(obj.evaluate(origin))
        lower = np.full(M, -np.inf)
        upper = np.full(M, np.inf)
        rows: list[scipy.sparse.csr_matrix] = []
        rhs: list[npt.NDArray[np.float64]] = []
        layer_rows: list[tuple[int, bool]] = []
        for layer in problem.ineq:
            count = layer.num_constraints(M)
            if isinstance(layer, BoundsConstraintLayer):
                if layer.lb is not None:
                    lower = np.maximum(lower, layer._lb_array(M))
                if layer.ub is not None:
                    upper = np.minimum(upper, layer._ub_array(M))
                layer_rows.append((count, False))
                continue
            layer_rows.append((count, True))
            form = _affine_form(layer, M)
            if form is None:
                raise ValueError(
                    "make_dual_feasibility needs affine inequality layers; "
                    f"{type(layer).__name__} is not one."
                )
            rows.append(form[0])
            rhs.append(form[1])
        G = (
            scipy.sparse.vstack(rows, format="csr")
            if rows
            else scipy.sparse.csr_matrix((0, M))
        )
        h = np.concatenate(rhs) if rhs else np.zeros(0)
        A = None if problem.eq is None else scipy.sparse.csr_matrix(problem.eq.A)
        b = (
            None
            if problem.eq is None
            else np.asarray(problem.eq.b, dtype=np.float64).ravel()
        )
        has_lower = np.isfinite(lower)
        has_upper = np.isfinite(upper)
        free = np.flatnonzero(~has_lower & ~has_upper).astype(np.intp)
        lower_only = np.flatnonzero(has_lower & ~has_upper).astype(np.intp)
        upper_only = np.flatnonzero(~has_lower & has_upper).astype(np.intp)

        m = G.shape[0]
        p = 0 if A is None else A.shape[0]
        dual_problem: Problem | None = None
        if m + p > 0:
            # D = [G^T A^T], so that r = c + D y; row i is coordinate i.
            blocks = [G.T] if A is None else [G.T, A.T]
            D = scipy.sparse.hstack(blocks, format="csr")
            ineq: list[BoundsConstraintLayer | LinearInequalityConstraintLayer] = []
            if m > 0:
                lb = np.concatenate([np.zeros(m), np.full(p, -np.inf)])
                ineq.append(BoundsConstraintLayer(lb=lb))
            if lower_only.size:
                # r_i >= 0  <=>  D_i y >= -c_i.
                ineq.append(
                    LinearInequalityConstraintLayer(D[lower_only], cl=-c[lower_only])
                )
            if upper_only.size:
                # r_i <= 0  <=>  D_i y <= -c_i.
                ineq.append(
                    LinearInequalityConstraintLayer(D[upper_only], cu=-c[upper_only])
                )
            # The barrier's equality projection is dense-only, so a small equality
            # block stays dense; a large one keeps D's sparsity.
            D_free = D[free]
            eq_matrix = (
                D_free.toarray()
                if D_free.shape[0] * D_free.shape[1] <= _DENSE_EQUALITY_ENTRIES
                else D_free
            )
            eq = EqualityConstraintLayer(eq_matrix, -c[free]) if free.size else None
            if ineq or eq is not None:
                dual_problem = Problem(obj=None, ineq=list(ineq), eq=eq)
        return DualFeasibilityProblem(
            problem=dual_problem,
            c=c,
            constant=constant,
            layer_rows=tuple(layer_rows),
            G=G,
            h=h,
            A=A,
            b=b,
            lower=lower,
            upper=upper,
            free=free,
            lower_only=lower_only,
            upper_only=upper_only,
        )

    @property
    def num_general_rows(self) -> int:
        """Return m, the number of general inequality rows (the length of λ).

        Returns
        -------
         m : int
            The number of rows of ``G``.

        """
        return int(self.G.shape[0])

    def reduced_costs(self, y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return r = c + G_genᵀ λ + Aᵀ ν for y = [λ; ν].

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, of length m + p.

        Returns
        -------
         r : npt.NDArray[np.float64]
            The reduced costs, of length M.

        """
        m = self.num_general_rows
        r = self.c + np.asarray(self.G.T @ y[:m]).ravel()
        if self.A is not None:
            r = r + np.asarray(self.A.T @ y[m:]).ravel()
        return r

    def lower_bound(self, y: npt.NDArray[np.float64]) -> tuple[float, float]:
        """Return the dual bound at y = [λ; ν] and the free coordinates' residual.

        For λ ≥ 0 and reduced costs r = c + Gᵀ λ + Aᵀ ν of the right sign on every
        one-sided coordinate,
           p* ≥ f(0) - hᵀ λ - bᵀ ν + Σ_i inf over [l_i, u_i] of r_i w_i,
        each term r_i l_i or r_i u_i by the sign of r_i, with f(0) the objective's
        constant. A free coordinate's term is
        finite only when r_i = 0; it is taken as zero here, and the largest |r_i| over
        the free coordinates, relative to the magnitudes it cancels, is returned with
        the bound so the caller can judge it.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, of length m + p.

        Returns
        -------
         bound : float
            The bound; -inf when λ has a negative entry or a one-sided coordinate's
            r_i has the wrong sign.
         residual : float
            max over free i of |r_i| / (|c_i| + (|G|ᵀ |λ| + |A|ᵀ |ν|)_i), or 0.

        """
        m = self.num_general_rows
        lmbda, nu = y[:m], y[m:]
        if np.any(lmbda < 0.0):
            return -np.inf, 0.0
        r = self.reduced_costs(y)
        if np.any(r[self.lower_only] < 0.0) or np.any(r[self.upper_only] > 0.0):
            return -np.inf, 0.0
        bound = self.constant - float(self.h @ lmbda)
        if self.b is not None:
            bound -= float(self.b @ nu)
        lo, hi = self.lower, self.upper
        positive = (r > 0.0) & np.isfinite(lo)
        negative = (r < 0.0) & np.isfinite(hi)
        bound += float(r[positive] @ lo[positive]) + float(r[negative] @ hi[negative])
        residual = 0.0
        if self.free.size:
            scale = np.abs(self.c) + np.asarray(abs(self.G).T @ np.abs(lmbda)).ravel()
            if self.A is not None:
                scale = scale + np.asarray(abs(self.A).T @ np.abs(nu)).ravel()
            f = self.free
            residual = float(np.max(np.abs(r[f]) / np.maximum(scale[f], 1e-300)))
        return bound, residual

    def dual_point(
        self,
        inequality_multipliers: npt.NDArray[np.float64] | None,
        equality_multipliers: npt.NDArray[np.float64] | None,
    ) -> npt.NDArray[np.float64] | None:
        """Map a solver's multipliers for the original problem onto y = [λ; ν].

        The bounds layers' multipliers are dropped (the reduced costs absorb them) and
        the general rows' kept, in order.

        Parameters
        ----------
         inequality_multipliers : npt.NDArray[np.float64] | None
            Multipliers for every row of the original problem's inequality layers,
            concatenated in layer order, or ``None``.
         equality_multipliers : npt.NDArray[np.float64] | None
            The equality multipliers, or ``None``.

        Returns
        -------
         y : npt.NDArray[np.float64] | None
            The dual point, of length m + p; ``None`` when the multipliers do not
            match the problem's rows.

        """
        p = 0 if self.b is None else self.b.size
        total = sum(count for count, _ in self.layer_rows)
        lmbda_all = (
            np.zeros(0)
            if inequality_multipliers is None
            else np.asarray(inequality_multipliers, dtype=np.float64).ravel()
        )
        if lmbda_all.size != total:
            return None
        nu = (
            np.zeros(p)
            if equality_multipliers is None
            else np.asarray(equality_multipliers, dtype=np.float64).ravel()
        )
        if nu.size != p:
            return None
        parts = []
        offset = 0
        for count, general in self.layer_rows:
            if general:
                parts.append(lmbda_all[offset : offset + count])
            offset += count
        lmbda = np.concatenate(parts) if parts else np.zeros(0)
        if lmbda.size != self.num_general_rows:
            return None
        return np.concatenate([np.maximum(lmbda, 0.0), nu])

    def violation(self, y: npt.NDArray[np.float64]) -> float:
        """Return how far y = [λ; ν] is from dual feasibility, relative to its scale.

        The largest, over the coordinates, of the reduced cost's wrong-signed part
        (|r_i| for a free coordinate, max(0, -r_i) bounded only below, max(0, r_i)
        bounded only above) divided by the magnitudes r_i cancels,
        |c_i| + (|G|ᵀ λ + |A|ᵀ |ν|)_i. A value near 1 means some coordinate's cost has
        the wrong sign with nothing to offset it, the signature of a descending ray;
        a value at the level of a solve's tolerance is centering error.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, of length m + p, with λ ≥ 0.

        Returns
        -------
         violation : float
            The relative violation, 0 for a dual-feasible point.

        """
        m = self.num_general_rows
        lmbda, nu = y[:m], y[m:]
        r = self.reduced_costs(y)
        scale = np.abs(self.c) + np.asarray(abs(self.G).T @ np.abs(lmbda)).ravel()
        if self.A is not None:
            scale = scale + np.asarray(abs(self.A).T @ np.abs(nu)).ravel()
        wrong = np.zeros(r.size)
        wrong[self.free] = np.abs(r[self.free])
        wrong[self.lower_only] = np.maximum(-r[self.lower_only], 0.0)
        wrong[self.upper_only] = np.maximum(r[self.upper_only], 0.0)
        hit = wrong > 0.0
        if not hit.any():
            return 0.0
        return float(np.max(wrong[hit] / np.maximum(scale[hit], 1e-300)))

    def ray(
        self,
        multipliers: npt.NDArray[np.float64],
        equality_multipliers: npt.NDArray[np.float64] | None,
    ) -> npt.NDArray[np.float64]:
        """Map a Farkas certificate of the dual system onto a primal direction d.

        The certificate gives multipliers μ ≥ 0 for the rows of ``problem.ineq`` (λ ≥ 0
        first, then the lower-only rows, then the upper-only rows) and η for its
        equality rows. Stationarity of μ and η in λ and ν reads G d ≤ 0 and A d = 0,
        and their positive Lagrangian reads cᵀ d < 0, for
           d_i = μ_i (lower only),   d_i = -μ_i (upper only),   d_i = -η_i (free),
        and d_i = 0 on the boxed coordinates.

        Parameters
        ----------
         multipliers : npt.NDArray[np.float64]
            μ, the certificate's inequality multipliers in the problem's layer order.
         equality_multipliers : npt.NDArray[np.float64] | None
            η, its equality multipliers, or ``None`` when there are none.

        Returns
        -------
         d : npt.NDArray[np.float64]
            The direction, of length M. It is a ray only once verified
            (``find_unbounded_ray``).

        """
        d = np.zeros(self.c.size)
        offset = self.num_general_rows
        n_lo, n_hi = self.lower_only.size, self.upper_only.size
        d[self.lower_only] = multipliers[offset : offset + n_lo]
        d[self.upper_only] = -multipliers[offset + n_lo : offset + n_lo + n_hi]
        if self.free.size and equality_multipliers is not None:
            d[self.free] = -np.asarray(equality_multipliers, dtype=np.float64)
        return d

    def least_squares_ray(self) -> npt.NDArray[np.float64]:
        """Return the ray of an equality-only dual system, the free part of -c off D.

        Without general rows and one-sided coordinates the dual system is
        D_F y = -c_F, infeasible exactly when c_F has a component in the null space of
        D_Fᵀ = [G_F; A_F] restricted to the free coordinates. That component, with its
        sign flipped, is the candidate d_F.

        Returns
        -------
         d : npt.NDArray[np.float64]
            The candidate direction, of length M, zero off the free coordinates.

        """
        d = np.zeros(self.c.size)
        f = self.free
        cf = self.c[f]
        blocks = [self.G[:, f]] if self.A is None else [self.G[:, f], self.A[:, f]]
        B = scipy.sparse.vstack(blocks, format="csr")
        if B.shape[0] == 0:
            d[f] = -cf
            return d
        # Project c_F onto the row space of B and keep the rest.
        z = scipy.sparse.linalg.lsqr(B.T, cf, atol=1e-14, btol=1e-14)[0]
        d[f] = -(cf - np.asarray(B.T @ z).ravel())
        return d


Outcome = Literal["unbounded", "bounded", "infeasible", "inconclusive"]


@dataclass(frozen=True, eq=False)
class UnboundednessDiagnosis:
    """The result of ``find_unbounded_ray``.

    Fields
    ------
     outcome : Literal["unbounded", "bounded", "infeasible", "inconclusive"]
        ``"unbounded"``: ``ray`` is a verified recession ray with cᵀ d < 0 and
        ``point`` a feasible point, so the objective falls without bound along
        point + t ray. ``"bounded"``: the dual system is feasible, and
        ``lower_bound`` bounds the optimal value. ``"infeasible"``: the dual system
        is infeasible but the problem has no feasible point, so it is not unbounded.
        ``"inconclusive"``: neither was established; ``message`` says why.
     ray : npt.NDArray[np.float64] | None
        The ray, scaled so that cᵀ d = -1, or the unverified candidate when the
        outcome is ``"inconclusive"`` and one was found.
     point : npt.NDArray[np.float64] | None
        A feasible point, when the outcome is ``"unbounded"``.
     lower_bound : float | None
        The dual bound, when the outcome is ``"bounded"``.
     dual_point : npt.NDArray[np.float64] | None
        The dual point y = [λ; ν] the bound comes from.
     dual_residual : float
        The relative residual of the free coordinates' reduced costs at
        ``dual_point`` (``DualFeasibilityProblem.lower_bound``); the bound is exact
        when it is zero.
     message : str
        A human-readable account of the outcome.

    """

    outcome: Outcome
    ray: npt.NDArray[np.float64] | None = None
    point: npt.NDArray[np.float64] | None = None
    lower_bound: float | None = None
    dual_point: npt.NDArray[np.float64] | None = None
    dual_residual: float = 0.0
    message: str = ""


def verify_ray(
    dual: DualFeasibilityProblem, d: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64] | None:
    """Clean a candidate direction and check that it is a descending recession ray.

    Entries below ``_RAY_RTOL`` of the largest are set to zero and the sign of each
    one-sided coordinate is enforced (a wrong-signed entry fails). Rows that are
    nearly tight, (G d)_i ≥ -``_RAY_RTOL`` (|G| |d|)_i, and the equality rows are then
    made exactly tight to rounding by the smallest correction on the support of d
    (LSQR), which may change no entry by more than ``_RAY_REPAIR_RTOL`` of the
    largest; the result must satisfy every condition to ``_RAY_RTOL``.

    Parameters
    ----------
     dual : DualFeasibilityProblem
        The system the candidate came from; it holds the primal data.
     d : npt.NDArray[np.float64]
        The candidate direction, of length M.

    Returns
    -------
     ray : npt.NDArray[np.float64] | None
        The verified ray, scaled so that cᵀ d = -1; ``None`` when d fails.

    """
    d = np.asarray(d, dtype=np.float64).copy()
    size = float(np.max(np.abs(d), initial=0.0))
    if not (np.isfinite(size) and size > 0.0):
        return None
    d[np.abs(d) < _RAY_RTOL * size] = 0.0
    boxed = np.isfinite(dual.lower) & np.isfinite(dual.upper)
    if np.any(d[boxed] != 0.0):
        return None
    if np.any(d[dual.lower_only] < 0.0) or np.any(d[dual.upper_only] > 0.0):
        return None

    def violations(v: npt.NDArray[np.float64]) -> tuple[bool, npt.NDArray[np.bool_]]:
        gd = np.asarray(dual.G @ v).ravel()
        g_scale = np.asarray(abs(dual.G) @ np.abs(v)).ravel()
        ok = bool(np.all(gd <= _RAY_RTOL * g_scale))
        if dual.A is not None:
            ad = np.asarray(dual.A @ v).ravel()
            a_scale = np.asarray(abs(dual.A) @ np.abs(v)).ravel()
            ok = ok and bool(np.all(np.abs(ad) <= _RAY_RTOL * a_scale))
        slope = float(dual.c @ v)
        ok = ok and slope < -_RAY_RTOL * float(np.abs(dual.c) @ np.abs(v))
        tight = gd >= -_RAY_RTOL * g_scale
        return ok, tight

    ok, tight = violations(d)
    if not ok:
        # Make the nearly tight rows and the equalities exact on the support of d.
        support = np.flatnonzero(d)
        blocks = [dual.G[tight][:, support]]
        if dual.A is not None:
            blocks.append(dual.A[:, support])
        T = scipy.sparse.vstack(blocks, format="csr")
        target = -np.asarray(T @ d[support]).ravel()
        if T.shape[0] > 0:
            step = scipy.sparse.linalg.lsqr(T, target, atol=1e-15, btol=1e-15)[0]
            if float(np.max(np.abs(step), initial=0.0)) > _RAY_REPAIR_RTOL * size:
                return None
            d[support] = d[support] + step
        if np.any(d[dual.lower_only] < 0.0) or np.any(d[dual.upper_only] > 0.0):
            return None
        ok, _ = violations(d)
        if not ok:
            return None
    return d / -float(dual.c @ d)


def find_unbounded_ray(
    problem: Problem,
    solver: Solver | None = None,
    x0: npt.NDArray[np.float64] | None = None,
) -> UnboundednessDiagnosis:
    """Decide whether a linear program is unbounded below through its dual.

    Builds the dual feasibility system (``Problem.make_dual_feasibility``) and solves
    it with ``solver``:
    - A dual point proves the problem bounded below, with the bound
      ``DualFeasibilityProblem.lower_bound``.
    - A certificate of the system's infeasibility maps onto a candidate ray
      (``DualFeasibilityProblem.ray``), checked against the original rows
      (``verify_ray``). A verified ray proves unboundedness once the problem has a
      feasible point: ``x0`` when it is strictly feasible, else one found by
      ``solver``. Without one the problem is infeasible, not unbounded.
    Anything else (a solve that breaks down, an infeasibility verdict without a
    certificate, a candidate that fails verification) is inconclusive.

    Parameters
    ----------
     problem : Problem
        A linear program: a linear objective and affine layers.
     solver : Solver | None
        The solver for the dual system and the primal feasibility solve; ``None``
        uses ``PrimalDualSolver``, whose Phase I certificates decide the nearly
        dual-feasible cases that ``HsdSolver`` accepts as feasible to tolerance.
     x0 : npt.NDArray[np.float64] | None
        A candidate feasible point, of length M.

    Returns
    -------
     diagnosis : UnboundednessDiagnosis
        The outcome and its evidence.

    Raises
    ------
     ValueError
        When the problem is not a linear program (``make_dual_feasibility``).

    """
    # Imported lazily: the solvers import this package at top level.
    from ..solvers.primal_dual_solver import PrimalDualSolver

    engine: Solver = PrimalDualSolver() if solver is None else solver
    return _diagnose(problem, problem.make_dual_feasibility(), engine, x0)


def _diagnose(
    problem: Problem,
    dual: DualFeasibilityProblem,
    engine: Solver,
    x0: npt.NDArray[np.float64] | None,
) -> UnboundednessDiagnosis:
    """Run ``find_unbounded_ray`` on a dual system already built.

    Parameters
    ----------
     problem : Problem
        The linear program.
     dual : DualFeasibilityProblem
        Its dual feasibility system.
     engine : Solver
        The solver for the dual system and the primal feasibility solve.
     x0 : npt.NDArray[np.float64] | None
        A candidate feasible point.

    Returns
    -------
     diagnosis : UnboundednessDiagnosis
        As for ``find_unbounded_ray``.

    """
    # Imported lazily: the solvers import this package at top level.
    from ..exceptions import (
        BacktrackingLineSearchError,
        NewtonStepError,
        OptimizationError,
    )
    from ..solvers.optimization import (
        ProblemCertifiablyInfeasibleError,
        ProblemMarginallyFeasibleError,
    )
    from .result import SolveStatus

    candidate: npt.NDArray[np.float64] | None = None
    if dual.problem is None:
        # No dual variables: r = c, so the sign conditions are checked directly.
        r = dual.c
        wrong = np.zeros(r.size, dtype=bool)
        wrong[dual.free] = r[dual.free] != 0.0
        wrong[dual.lower_only] = r[dual.lower_only] < 0.0
        wrong[dual.upper_only] = r[dual.upper_only] > 0.0
        if not wrong.any():
            bound, residual = dual.lower_bound(np.zeros(0))
            return UnboundednessDiagnosis(
                outcome="bounded",
                lower_bound=bound,
                dual_point=np.zeros(0),
                dual_residual=residual,
                message="Every coordinate's cost has the sign its bounds allow.",
            )
        candidate = np.where(wrong, -r, 0.0)
    elif not dual.problem.ineq:
        candidate = dual.least_squares_ray()
        if verify_ray(dual, candidate) is None:
            candidate = None
    if candidate is None and dual.problem is not None:
        result: SolveResult | None = None
        try:
            result = engine.solve(dual.problem)
        except ProblemCertifiablyInfeasibleError as e:
            result = e.result
        except ProblemMarginallyFeasibleError as e:
            return UnboundednessDiagnosis(
                outcome="inconclusive",
                message=f"The dual feasibility solve was marginal: {e}",
            )
        except (
            OptimizationError,
            NewtonStepError,
            BacktrackingLineSearchError,
        ) as e:
            return UnboundednessDiagnosis(
                outcome="inconclusive",
                message=(
                    "The dual feasibility solve broke down "
                    f"({type(e).__name__}: {e})."
                ),
            )
        certificate = result.certificate
        if certificate is None:
            if result.status in (
                SolveStatus.FEASIBLE,
                SolveStatus.OPTIMAL,
                SolveStatus.ACCEPTABLE,
            ):
                y = np.asarray(result.solution, dtype=np.float64)
                bound, residual = dual.lower_bound(y)
                if np.isfinite(bound) and residual <= _DUAL_RTOL:
                    return UnboundednessDiagnosis(
                        outcome="bounded",
                        lower_bound=bound,
                        dual_point=y,
                        dual_residual=residual,
                        message="The dual feasibility system has a solution.",
                    )
            return UnboundednessDiagnosis(
                outcome="inconclusive",
                message=(
                    "The dual feasibility solve ended with status "
                    f"{result.status.name} and no certificate: {result.message}"
                ),
            )
        if certificate.kind != "infeasible" or certificate.dual_witness is None:
            return UnboundednessDiagnosis(
                outcome="inconclusive",
                message="The dual feasibility solve gave no Farkas multipliers.",
            )
        eta = None if result.duals is None else result.duals.equality_multipliers
        candidate = dual.ray(np.asarray(certificate.dual_witness), eta)

    assert candidate is not None
    ray = verify_ray(dual, candidate)
    if ray is None:
        return UnboundednessDiagnosis(
            outcome="inconclusive",
            ray=candidate,
            message=(
                "The dual feasibility system is infeasible, but the direction its "
                "certificate gives failed verification against the problem's rows."
            ),
        )
    point = _feasible_point(problem, engine, x0)
    if point is None:
        return UnboundednessDiagnosis(
            outcome="infeasible",
            ray=ray,
            message=(
                "The dual is infeasible and the recession ray verifies, but no "
                "feasible point was found: the problem is infeasible, not unbounded."
            ),
        )
    return UnboundednessDiagnosis(
        outcome="unbounded",
        ray=ray,
        point=point,
        message=(
            "The dual is infeasible; its certificate is a verified recession ray "
            "along which the objective decreases, and the problem has a feasible "
            "point."
        ),
    )


def _feasible_point(
    problem: Problem,
    solver: Solver,
    x0: npt.NDArray[np.float64] | None,
) -> npt.NDArray[np.float64] | None:
    """Return a feasible point of the problem's constraints, or ``None``.

    Parameters
    ----------
     problem : Problem
        The problem whose constraints to satisfy.
     solver : Solver
        The solver for the feasibility solve.
     x0 : npt.NDArray[np.float64] | None
        A candidate, returned when strictly feasible and on the equality manifold.

    Returns
    -------
     point : npt.NDArray[np.float64] | None
        A feasible point, or ``None`` when the solve found none.

    """
    # Imported lazily: the solvers import this package at top level.
    from ..exceptions import ProblemInfeasibleError
    from .result import SolveStatus

    if x0 is not None:
        x = np.asarray(x0, dtype=np.float64)
        if problem.is_feasible(x) and (
            problem.eq is None or bool(problem.eq.is_satisfied(x))
        ):
            return x
    if not problem.ineq:
        if problem.eq is None:
            return np.zeros(problem.dimension)
        # Equality only: one projection, which no inequality solver accepts.
        from ..solvers.solver import EqualitySolver

        start = np.zeros(problem.dimension) if x0 is None else x0
        try:
            projected = EqualitySolver(constraint=problem.eq).solve(x0=start)
        except ProblemInfeasibleError:
            return None
        return np.asarray(projected.solution, dtype=np.float64)
    feasibility = Problem(obj=None, ineq=list(problem.ineq), eq=problem.eq)
    try:
        result = solver.solve(feasibility, x0=x0)
    except ProblemInfeasibleError:
        return None
    if result.status not in (
        SolveStatus.FEASIBLE,
        SolveStatus.OPTIMAL,
        SolveStatus.ACCEPTABLE,
    ):
        return None
    x = np.asarray(result.solution, dtype=np.float64)
    if not problem.is_feasible(x):
        return None
    return x


_GATE_RTOL: float = 1e-3
"""Relative violation of the solver's own multipliers that triggers the dual check.

A converged solve's multipliers miss dual feasibility by centering error, far below
this. A cost of the wrong sign that nothing offsets misses it by order 1 (see
``DualFeasibilityProblem.violation``): the signature of a descending ray too slight for
the solver's own tests, which ``Problem.solve`` then checks through the dual
(``certify_unbounded``).
"""


def _needs_dual_check(dual: DualFeasibilityProblem, result: SolveResult) -> bool:
    """Whether a solver's result leaves boundedness in doubt.

    Parameters
    ----------
     dual : DualFeasibilityProblem
        The problem's dual feasibility system.
     result : SolveResult
        The solver's result for the problem.

    Returns
    -------
     needed : bool
        True for a result that stopped short (``MAX_ITERATIONS``), one whose dual
        value certifies nothing (absent or -inf), and one whose multipliers violate the
        dual's sign conditions by more than ``_GATE_RTOL``; False for a certificate
        (``UNBOUNDED`` or ``INFEASIBLE``) and otherwise.

    """
    from .result import SolveStatus

    if result.status in (SolveStatus.UNBOUNDED, SolveStatus.INFEASIBLE):
        return False
    if result.status is SolveStatus.MAX_ITERATIONS:
        return True
    objective = result.objective
    if (
        objective is None
        or objective.dual_value is None
        or not np.isfinite(objective.dual_value)
    ):
        return True
    duals = result.duals
    y = dual.dual_point(
        None if duals is None else duals.inequality_multipliers,
        None if duals is None else duals.equality_multipliers,
    )
    return y is not None and dual.violation(y) > _GATE_RTOL


def certify_unbounded(
    problem: Problem,
    solver: Solver,
    result: SolveResult | None = None,
    error: BaseException | None = None,
) -> SolveResult | None:
    """Turn a doubtful solve of a linear program into ``UNBOUNDED`` when the dual proves it.

    ``Problem.solve`` calls this after its solver returns ``result`` or fails with a
    numerical ``error``. For a linear program whose outcome leaves boundedness in doubt
    (``_needs_dual_check``; any such failure does), it runs ``find_unbounded_ray`` with
    a ``PrimalDualSolver`` on ``solver``'s settings, starting the feasible-point search
    from the solver's own last iterate. Only a verified ray with a feasible point
    changes the outcome: the returned result keeps the solver's diagnostics and Phase I
    record but reports status ``UNBOUNDED``, the feasible point as its solution, and the
    ray as ``certificate.primal_witness``. Anything else returns ``None`` and leaves the
    solver's outcome standing; so does a failure inside the check itself, which is
    advisory and must not replace what the solver found.

    Parameters
    ----------
     problem : Problem
        The problem as written (after the solver's result is restored from presolve).
     solver : Solver
        The solver that ran; its settings are reused.
     result : SolveResult | None
        The solver's result, when it returned one.
     error : BaseException | None
        The solver's failure, when it raised (an ``OptimizationError``,
        ``NewtonStepError`` or ``BacktrackingLineSearchError``).

    Returns
    -------
     unbounded : SolveResult | None
        The ``UNBOUNDED`` result, or ``None``.

    """
    from dataclasses import replace

    from .result import (
        InfeasibilityCertificate,
        ObjectiveOutcome,
        SolveResult,
        SolveStatus,
    )

    obj = problem.obj
    if obj is None or not obj.is_linear:
        return None
    # A solver outside Cvxium (or a test double) may hand back something else; only a
    # real result can be judged.
    if result is not None and not isinstance(cast("object", result), SolveResult):
        return None
    try:
        dual = problem.make_dual_feasibility()
    except ValueError:
        return None
    if result is not None and not _needs_dual_check(dual, result):
        return None
    base = result if result is not None else getattr(error, "result", None)
    last = getattr(error, "last_iterate", None)
    start = None
    if base is not None:
        start = np.asarray(base.solution, dtype=np.float64)
    elif last is not None:
        start = np.asarray(last, dtype=np.float64)
    if start is not None and (
        start.shape != (problem.dimension,) or not np.all(np.isfinite(start))
    ):
        start = None
    # Imported lazily: the solvers import this package at top level.
    from ..solvers.primal_dual_solver import PrimalDualSolver

    try:
        diagnosis = _diagnose(
            problem, dual, PrimalDualSolver(settings=solver.settings), start
        )
    except Exception:
        return None
    if diagnosis.outcome != "unbounded":
        return None
    point = none_throws(diagnosis.point)
    ray = none_throws(diagnosis.ray)
    reason = (
        "the solver stopped short"
        if error is not None
        or (result is not None and result.status is SolveStatus.MAX_ITERATIONS)
        else "the solver's multipliers left a cost of the wrong sign unoffset"
    )
    message = (
        f"Certified unbounded through the dual ({reason}): the dual feasibility "
        "system is infeasible, and its certificate is a verified recession ray, "
        "attached as the certificate's primal_witness (scaled so that c'd = -1)."
    )
    outcome = ObjectiveOutcome(
        value=float(obj.evaluate(point)),
        suboptimality=float("inf"),
        dual_value=float("-inf"),
    )
    certificate = InfeasibilityCertificate(kind="unbounded", primal_witness=ray)
    if base is not None:
        return replace(
            base,
            solution=point,
            status=SolveStatus.UNBOUNDED,
            message=message,
            objective=outcome,
            duals=None,
            certificate=certificate,
        )
    return SolveResult(
        solution=point,
        status=SolveStatus.UNBOUNDED,
        message=message,
        solver=type(solver).__name__,
        n_iterations=0,
        objective=outcome,
        certificate=certificate,
    )
