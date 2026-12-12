"""Path-following ADMM warm start for ``HsdSolver`` over the nonnegative orthant.

``HsdSolver`` writes a QP or LP in the standard form
   minimize (1/2) x^T P x + c^T x   subject to   A x = b,   x ≥ 0,
and starts its embedding at x = s = e, y = 0, τ = κ = 1. Following (Aslani, Tefagh,
Jhanwar and Zarepisheh, 2026), this module instead runs ADMM on the barrier problem
   minimize (1/2) x^T P x + c^T x - μ Σ log w_i   subject to   A x = b,   x = w,
splitting x (which carries the quadratic and A x = b) from w (which carries the
barrier), with multiplier λ for x = w and penalty ρ. One iteration is
   x-update: (P + ρ I) x - A^T z = -c - λ + ρ w,   A x = b,
   w-update: w = (r + sqrt(r^2 + 4 μ / ρ)) / 2,   r = x + λ / ρ   (componentwise),
   λ-update: λ = λ + ρ (x - w).
The w-update is the positive root of the barrier's optimality condition
-μ / w - λ - ρ (x - w) = 0, and with the λ-update that condition reads λ = -μ / w. So
with s = -λ every iterate satisfies
   w ∘ s = μ e,   w > 0,   s > 0
exactly: it sits on the central path of the problem perturbed by its own residuals,
which is the kind of point an infeasible-start interior-point method moves from with
long steps. The x-update's stationarity gives the equality multipliers, y = z, in the
embedding's sign convention s = c + P x - A^T y.

The x-update matrix (P + ρ I) with A bordered is the embedding's own reduced system
with W^2 = I / ρ, so it is factored by the same ``_NormalEquations`` (merged parallel
columns, low-degree elimination, dense core) that the interior-point steps use, once
per value of ρ; between changes of ρ each iteration is two solves with that
factorization. μ enters only the w-update, so it can follow the objective's scale
without a refactorization.

ADMM stops when the point (w, y, s) has relative primal and dual residuals, measured
as ``HsdSolver`` measures them, below a tolerance, and μ is kept so that its relative
total gap n μ / (1 + |p|) equals that tolerance too: the warm start's three measures
are balanced. The embedding then starts at x = w, y, s, τ = 1, κ = μ.

This is an experimental, opt-in start (``HsdSolver(warm_start="admm")``).

References
----------
Aslani, Babak, Tefagh, Mojtaba, Jhanwar, Gourav and Zarepisheh, Masoud, Warm-IP: A
Path-Following ADMM Warm Start for Interior-Point Quadratic Programming,
arXiv:2610.13805, 2026.

Stellato, Bartolomeo, Banjac, Goran, Goulart, Paul, Bemporad, Alberto and Boyd,
Stephen, OSQP: An Operator Splitting Solver for Quadratic Programs, Mathematical
Programming Computation 12, 2020.

"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import scipy.sparse

if TYPE_CHECKING:
    from .sparse_hsd import _SparseNonnegHsdEmbedding

XSolve = Callable[
    [npt.NDArray[np.float64], npt.NDArray[np.float64]],
    tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
]
"""Solves (P + ρ I) x - A^T z = f, A x = e for (x, z), given (f, e)."""


@dataclass(frozen=True)
class AdmmSettings:
    """Knobs of the path-following ADMM warm start.

    Fields
    ------
     tolerance : float
        ADMM stops once the relative primal and dual residuals of (w, y, s) fall
        below it; μ is set so that the relative gap equals it as well.
     max_iterations : int
        Cap on ADMM iterations; the last iterate is used when it is reached.
     rho : float
        Initial penalty ρ.
     rho_update_ratio : float
        ρ is rebalanced, and the x-update refactored, only when the primal and
        dual residuals differ by more than this factor (OSQP's adaptive rule).
     max_refactorizations : int
        Cap on the number of factorizations, the first included.
     check_every : int
        Iterations between residual checks and ρ updates.
     gap_factor : float
        μ is kept so that the relative gap is ``gap_factor * tolerance``: above 1,
        the warm start sits further inside the orthant than its residuals alone
        would call for.

    """

    tolerance: float = 1e-2
    max_iterations: int = 400
    rho: float = 1.0
    rho_update_ratio: float = 5.0
    max_refactorizations: int = 6
    check_every: int = 5
    gap_factor: float = 1.0


@dataclass(frozen=True)
class AdmmWarmStart:
    """The warm start ADMM produced, and how it got there.

    Fields
    ------
     x : npt.NDArray[np.float64]
        Primal point w, strictly positive.
     y : npt.NDArray[np.float64]
        Equality multipliers, in the embedding's convention.
     s : npt.NDArray[np.float64]
        Dual slacks μ / w, strictly positive.
     mu : float
        The barrier weight; w ∘ s = μ e.
     iterations : int
        ADMM iterations taken.
     factorizations : int
        Factorizations of the x-update system.
     rel_pres : float
        Relative primal residual ‖b - A w‖ / (1 + ‖b‖) at the returned point.
     rel_dres : float
        Relative dual residual ‖A^T y + s - c - P w‖ / (1 + ‖c‖) there.
     rel_gap : float
        Relative total gap n μ / (1 + |p|), p the primal objective at w.
     rho : float
        The final penalty.
     elapsed : float
        Wall time in seconds.
     history : list[tuple[int, float, float, float, float]]
        (iteration, ρ, rel_pres, rel_dres, rel_gap) at each residual check.

    """

    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]
    s: npt.NDArray[np.float64]
    mu: float
    iterations: int
    factorizations: int
    rel_pres: float
    rel_dres: float
    rel_gap: float
    rho: float
    elapsed: float
    history: list[tuple[int, float, float, float, float]]


def ruiz_column_scaling(
    P: scipy.sparse.spmatrix | None,
    A: scipy.sparse.spmatrix,
    iterations: int = 15,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the scaling (D, E) of a Ruiz equilibration of [[P, A^T], [A, 0]].

    Alternately divides each column of the symmetric matrix, and so each row, by the
    square root of its largest magnitude (Ruiz, 2001), as OSQP does before it runs
    ADMM, so that diag(D, E) [[P, A^T], [A, 0]] diag(D, E) has columns of largest
    magnitude near 1. ADMM's penalty in the scaled coordinates x~ = D^{-1} x is
    uniform, which is a penalty ρ / D_j^2 on column j in the original ones; E only
    rescales the rows of A x = b, which the x-update enforces exactly.

    Parameters
    ----------
     P : scipy.sparse.spmatrix | None
        The quadratic objective's matrix, of order n, or ``None``.
     A : scipy.sparse.spmatrix
        The equality matrix, (p, n).
     iterations : int
        Number of equilibration passes.

    Returns
    -------
     D : npt.NDArray[np.float64]
        Positive column scaling, of length n.
     E : npt.NDArray[np.float64]
        Positive row scaling, of length p.

    """
    n = int(A.shape[1])
    p = int(A.shape[0])
    D = np.ones(n)
    E = np.ones(p)
    A = scipy.sparse.csc_matrix(A)
    P_abs = None if P is None else scipy.sparse.csc_matrix(abs(P))
    A_abs = abs(A)
    for _ in range(iterations):
        # Column maxima of [D P D; E A D] and row maxima of E A D.
        AD = scipy.sparse.csc_matrix(A_abs @ scipy.sparse.diags(D))
        EAD = scipy.sparse.csr_matrix(scipy.sparse.diags(E) @ AD)
        col = np.asarray(EAD.max(axis=0).todense()).ravel() if p else np.zeros(n)
        if P_abs is not None:
            DPD = scipy.sparse.diags(D) @ P_abs @ scipy.sparse.diags(D)
            col = np.maximum(col, np.asarray(DPD.max(axis=0).todense()).ravel())
        row = np.asarray(EAD.max(axis=1).todense()).ravel() if p else np.zeros(0)
        col[col <= 0.0] = 1.0
        row[row <= 0.0] = 1.0
        D = D / np.sqrt(col)
        E = E / np.sqrt(row)
    return D, E


def path_following_admm(
    embedding: _SparseNonnegHsdEmbedding,
    settings: AdmmSettings | None = None,
) -> AdmmWarmStart:
    """Run path-following ADMM on an embedding's standard-form program.

    The penalty is diagonal, ρ_j = ρ / D_j^2 with D a Ruiz column scaling
    (``ruiz_column_scaling``); the w- and λ-updates are componentwise, so
    w ∘ (-λ) = μ e holds with any positive diagonal penalty. ρ is rebalanced on the
    relative residuals, within [1e-4, 1e4] times its initial value, at most
    ``max_refactorizations`` times. The iterate with the smallest
    max(rel_pres, rel_dres) is returned, so a run that drifts or diverges (in
    floating point, as the x-update grows ill-conditioned) returns its best point.

    Parameters
    ----------
     embedding : _SparseNonnegHsdEmbedding
        The embedding whose (P, c, A, b) define the program; its iterate is not
        read or changed.
     settings : AdmmSettings | None
        The knobs; ``None`` uses the defaults.

    Returns
    -------
     warm : AdmmWarmStart
        The point and its measures.

    Raises
    ------
     np.linalg.LinAlgError
        Propagated from the factorization of the x-update system.

    """
    settings = AdmmSettings() if settings is None else settings
    start = time.time()
    P, c, A, b = embedding._P, embedding._c, embedding._A, embedding._b
    n = int(c.size)
    b_scale = 1.0 + float(np.linalg.norm(b))
    c_scale = 1.0 + float(np.linalg.norm(c))
    tol = settings.tolerance

    def measures(
        w: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        s: npt.NDArray[np.float64],
        mu: float,
    ) -> tuple[float, float, float, float]:
        Pw = np.zeros(n) if P is None else np.asarray(P @ w).ravel()
        primal = float(c @ w) + 0.5 * float(w @ Pw)
        r_d = s - c - Pw
        if b.size:
            r_p = b - np.asarray(A @ w).ravel()
            r_d = r_d + np.asarray(A.T @ y).ravel()
        else:
            r_p = np.zeros(0)
        rel_pres = float(np.linalg.norm(r_p)) / b_scale
        rel_dres = float(np.linalg.norm(r_d)) / c_scale
        rel_gap = n * mu / (1.0 + abs(primal))
        return rel_pres, rel_dres, rel_gap, primal

    D, _ = ruiz_column_scaling(P, A)
    shape = 1.0 / (D * D)
    shape = shape / float(np.exp(np.mean(np.log(shape))))  # geometric mean 1
    rho = settings.rho
    rho_min, rho_max = 1e-4 * rho, 1e4 * rho
    x_solve = embedding.admm_x_solver(rho * shape)
    factorizations = 1
    w = np.ones(n)
    lam = np.zeros(n)
    y = np.zeros(int(b.size))
    mu = settings.gap_factor * tol
    mu_used = mu  # the μ of the latest w-update, for which w ∘ (-λ) = μ e
    best: tuple[float, ...] | None = None
    best_point: tuple[npt.NDArray[np.float64], ...] | None = None
    iterations = 0
    history: list[tuple[int, float, float, float, float]] = []
    for k in range(1, settings.max_iterations + 1):
        iterations = k
        r_vec = rho * shape
        x, y = x_solve(-c - lam + r_vec * w, b)
        r = x + lam / r_vec
        w = 0.5 * (r + np.sqrt(r * r + 4.0 * mu / r_vec))
        mu_used = mu
        lam = lam + r_vec * (x - w)
        if k % settings.check_every:
            continue
        rel_pres, rel_dres, rel_gap, primal = measures(w, y, -lam, mu_used)
        history.append((k, rho, rel_pres, rel_dres, rel_gap))
        merit = max(rel_pres, rel_dres)
        if not np.isfinite(merit):
            break
        if best is None or merit < best[0]:
            best = (merit, rel_pres, rel_dres, rel_gap, mu_used)
            best_point = (w.copy(), y.copy(), -lam)
        elif merit > 1e3 * best[0]:
            break  # diverging in floating point
        if rel_pres < tol and rel_dres < tol:
            break
        # Keep the gap balanced against the residual target; only the w-update
        # reads μ, so this costs no factorization.
        mu = settings.gap_factor * tol * (1.0 + abs(primal)) / n
        # OSQP-style penalty balancing, on the measures the warm start is judged
        # by: a large ρ drives x - w (and so b - A w) down and leaves stationarity
        # behind, a small one the reverse.
        if factorizations < settings.max_refactorizations and rel_dres > 0.0:
            ratio = float(np.sqrt(max(rel_pres, 1e-300) / rel_dres))
            if (
                ratio > settings.rho_update_ratio
                or ratio < 1.0 / settings.rho_update_ratio
            ):
                new_rho = float(np.clip(rho * ratio, rho_min, rho_max))
                if new_rho != rho:
                    # s = -λ = μ / w does not depend on ρ, so λ carries over.
                    rho = new_rho
                    x_solve = embedding.admm_x_solver(rho * shape)
                    factorizations += 1
    if best is None or best_point is None:
        s = -lam
        rel_pres, rel_dres, rel_gap, _ = measures(w, y, s, mu_used)
        best = (max(rel_pres, rel_dres), rel_pres, rel_dres, rel_gap, mu_used)
        best_point = (w, y, s)
    w, y, s = best_point
    return AdmmWarmStart(
        x=w,
        y=y,
        s=s,
        mu=float(best[4]),
        iterations=iterations,
        factorizations=factorizations,
        rel_pres=float(best[1]),
        rel_dres=float(best[2]),
        rel_gap=float(best[3]),
        rho=rho,
        elapsed=time.time() - start,
        history=history,
    )
