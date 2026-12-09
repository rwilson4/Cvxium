"""Certify that a linear or convex quadratic program is unbounded below via its dual.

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

A convex quadratic objective (1/2) wᵀ Q w + cᵀ w over the same polyhedron is unbounded
below exactly when some recession ray d has Q d = 0 and cᵀ d < 0 (Eaves; otherwise
the minimum is attained). The ray gains the equations Q d = 0, so the dual gains
free variables for them: r = c + Gᵀ λ + Aᵀ ν + Nᵀ η with N d = 0 equivalent to
Q d = 0, and the lower bound gains -(1/2) ηᵀ W η. ``_hessian_pieces`` reads Q's
structure so that N stays small: Q = P + F Fᵀ splits into a sparse part and the Gram
factor of a low-rank update (one dual variable per column, not a dense block), and a
coordinate whose only curvature is its own diagonal entry needs no variable at all:
like a boxed one, it absorbs any reduced cost and a ray cannot move along it.

A convex quadratic constraint (1/2) wᵀ Qᵢ w + qᵢᵀ w + sᵢ ≤ 0 (``_quadratic_form``)
enters the same way: its recession cone is {d : Qᵢ d = 0, qᵢᵀ d ≤ 0}, so it adds the
row qᵢ ≤ -sᵢ to G, with multiplier λᵢ ≥ 0, and its nullspace equations to N. The
system stays an LP, but it is only the closure of the Lagrangian dual: the dual may use
the curvature Qᵢ (through ηᵢ) only where λᵢ > 0, and then the bound gains the
perspective term -(1/2) ηᵢᵀ Wᵢ ηᵢ / λᵢ. So an infeasibility certificate is still a
verified ray, and a solution with λᵢ > 0 wherever it uses Qᵢ still bounds the optimal
value, but a solution that needs λᵢ = 0 bounds nothing: minimizing x over x² ≤ y has no
descending ray, yet falls without bound along (-t, t²). That case can arise only when
qᵢ is not in the range of Qᵢ (a paraboloid rather than a cylinder over a compact
section); otherwise λᵢ can always be raised, by moving qᵢ into ηᵢ, and the check is
complete.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import numpy.typing as npt
import scipy.sparse
import scipy.sparse.linalg

from .._typing import none_throws
from ..linalg.systems import (
    BandedSystem,
    BlockDiagonalSystem,
    DenseSystem,
    DiagonalSystem,
    LowRankUpdatedSystem,
    MatrixSystem,
    ZeroSystem,
)
from .linear_constraints import (
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from .objective import Objective, QuadraticObjective
from .presolve import _affine_form
from .problem import Problem
from .quadratic_constraints import (
    NormConstraintLayer,
    ObjectiveConstraintLayer,
    SquaredNormConstraintLayer,
)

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


_SAFE_MARGIN: float = 1e-12
"""Margin, relative to the magnitudes it cancels, that ``repair`` gives a reduced cost.

A one-sided coordinate whose reduced cost has the wrong sign is corrected to this
fraction of (|c| + |D| |y|)_i on the right side of zero rather than to zero itself, so
that the rounding in recomputing r cannot flip it back; the bound loses
r_i l_i, nothing when the bound is zero.
"""

_SAFE_RESIDUAL: float = 1e-9
"""Largest free-coordinate residual at which ``safe_bound`` reports a finite bound.

``lower_bound`` takes a free coordinate's term r_i w_i as zero and returns the
relative residual beside it. ``repair`` drives that residual to rounding level when
the free rows can be met at all; one above this is a failed repair (the free rows have
no solution with λ ≥ 0), and the bound it would give is no bound.
"""

_DENSE_EQUALITY_ENTRIES: int = 1_000_000
"""Largest equality block of the dual system, in entries, that is stored dense.

``BarrierSolver``'s equality projection needs a dense A; a larger block stays sparse
for the solvers with a sparse KKT path.
"""

_FREE_ROWS_COLUMNS: int = 4_000
"""Most dual variables for which ``_reduce_free_rows`` forms the n_y × n_y Gram matrix."""

_FREE_ROWS_RTOL: float = 1e-13
"""Smallest eigenvalue of D_Fᵀ D_F, relative to the largest, kept as a direction.

The eigenvalues are squared singular values, so this keeps singular values above about
3e-7 of the largest; dropping a nearly dependent direction can only make the dual
system easier to satisfy, and its verdicts are checked on the original data.
"""

_DENSE_HESSIAN_DIMENSION: int = 2_000
"""Largest order of an unstructured Hessian that ``_hessian_pieces`` multiplies out.

A Hessian whose structure it cannot read is materialized column block by column block
(``quadratic_matrix``); past this order that could cost a dense M × M array, so the
dual check declines instead.
"""


def _objective_hessian(obj: Objective, M: int) -> MatrixSystem | None:
    """Return a convex quadratic objective's Hessian, or ``None`` for a linear one.

    Parameters
    ----------
     obj : Objective
        The problem's objective, as minimized (a maximization's ``NegatedObjective``).
     M : int
        The problem's dimension.

    Returns
    -------
     hessian : MatrixSystem | None
        Q of a ``QuadraticObjective`` (1/2) wᵀ Q w + cᵀ w; ``None`` when ``is_linear``.

    Raises
    ------
     ValueError
        For any other objective, including a negated quadratic: maximizing
        (1/2) wᵀ Q w + cᵀ w with Q positive semidefinite is not a convex problem.

    """
    if obj.is_linear:
        return None
    if isinstance(obj, QuadraticObjective) and obj.dimension == M:
        return obj._hessian_contribution
    raise ValueError(
        "make_dual_feasibility needs a linear or convex quadratic objective; got "
        f"{type(obj).__name__}."
    )


def _hessian_pieces(
    system: MatrixSystem,
) -> tuple[scipy.sparse.csr_matrix, scipy.sparse.csr_matrix]:
    """Split a positive semidefinite Hessian Q into a sparse part and a Gram factor.

    Returns P and F with Q = P + F Fᵀ, P sparse and positive semidefinite, and F an
    M × k factor that keeps a low-rank update low rank: the dual system takes one
    variable per column of F rather than a dense block. Reads ``ZeroSystem``,
    ``DiagonalSystem``, ``DenseSystem``, ``BandedSystem``, ``BlockDiagonalSystem``
    and ``LowRankUpdatedSystem`` (with nonnegative weights) directly; any other
    system of order at most ``_DENSE_HESSIAN_DIMENSION`` is multiplied out. Only the
    soundness of an "unbounded" verdict matters downstream, and that is checked on
    the ray (P d = 0, Fᵀ d = 0); a negative weight is refused rather than folded in,
    because a too-large range of Q could make the dual look feasible.

    Parameters
    ----------
     system : MatrixSystem
        The Hessian Q.

    Returns
    -------
     P : scipy.sparse.csr_matrix
        The sparse part, M × M.
     F : scipy.sparse.csr_matrix
        The Gram factor, M × k.

    Raises
    ------
     ValueError
        For a negative weight or diagonal entry, or an unreadable large system.

    """
    M = system.dimension
    empty = scipy.sparse.csr_matrix((M, 0))
    if isinstance(system, ZeroSystem):
        return scipy.sparse.csr_matrix((M, M)), empty
    if isinstance(system, DiagonalSystem):
        eta = np.broadcast_to(np.asarray(system.eta, dtype=np.float64), (M,))
        if np.any(eta < 0.0):
            raise ValueError("The quadratic objective has a negative diagonal entry.")
        return scipy.sparse.diags(eta, format="csr"), empty
    if isinstance(system, DenseSystem):
        return scipy.sparse.csr_matrix(np.asarray(system._matrix)), empty
    if isinstance(system, BandedSystem):
        ab = np.asarray(system._ab, dtype=np.float64)
        u = ab.shape[0] - 1
        diagonals, offsets = [], []
        for k in range(u + 1):
            # Lower storage: ab[k, j] = a[j + k, j]; upper: ab[u - k, j] = a[j - k, j].
            band = ab[k, : M - k] if system._lower else ab[u - k, k:]
            diagonals.append(band)
            offsets.append(-k)
        lower = scipy.sparse.diags(diagonals, offsets, shape=(M, M), format="csr")
        strict = scipy.sparse.tril(lower, k=-1)
        return scipy.sparse.csr_matrix(lower + strict.T), empty
    if isinstance(system, BlockDiagonalSystem):
        pieces = [_hessian_pieces(block) for block in system._blocks]
        P = scipy.sparse.block_diag([piece[0] for piece in pieces], format="csr")
        F = scipy.sparse.block_diag([piece[1] for piece in pieces], format="csr")
        return P, scipy.sparse.csr_matrix(F)
    if isinstance(system, LowRankUpdatedSystem):
        kappa = np.asarray(system._kappa, dtype=np.float64).reshape(M, -1)
        weights = system._d
        if weights is not None:
            weights = np.broadcast_to(
                np.asarray(weights, dtype=np.float64), (kappa.shape[1],)
            )
            if np.any(weights < 0.0):
                raise ValueError(
                    "The quadratic objective's low-rank update has a negative weight."
                )
            kappa = kappa * np.sqrt(weights)
        P, F = _hessian_pieces(system._base)
        F = scipy.sparse.hstack([F, scipy.sparse.csr_matrix(kappa)], format="csr")
        return P, F
    if M <= _DENSE_HESSIAN_DIMENSION:
        from ..solvers.hsd_standard_form import quadratic_matrix

        return quadratic_matrix(system), empty
    raise ValueError(
        f"Cannot read the structure of a {type(system).__name__} Hessian of order "
        f"{M}."
    )


def _quadratic_form(
    layer: object, M: int
) -> tuple[MatrixSystem | None, npt.NDArray[np.float64], float] | None:
    """Read a convex quadratic constraint (1/2) wᵀ Q w + qᵀ w + s ≤ 0 off a layer.

    Parameters
    ----------
     layer : object
        An inequality layer.
     M : int
        The problem's dimension.

    Returns
    -------
     form : tuple[MatrixSystem | None, npt.NDArray[np.float64], float] | None
        (Q, q, s), with Q ``None`` for an affine constraint, for a
        ``NormConstraintLayer`` (‖B w - c‖² - φ² ≤ 0: Q = 2 Bᵀ B, q = -2 Bᵀ c), a
        ``SquaredNormConstraintLayer`` (wᵀ w - φ ≤ 0: Q = 2 I) or an
        ``ObjectiveConstraintLayer`` around a linear or ``QuadraticObjective``;
        ``None`` for any other layer.

    Raises
    ------
     ValueError
        For an ``ObjectiveConstraintLayer`` around any other objective.

    """
    if isinstance(layer, NormConstraintLayer):
        B = np.asarray(layer.B, dtype=np.float64)
        target = np.asarray(layer.c, dtype=np.float64)
        hessian = ZeroSystem(M).low_rank_update(np.sqrt(2.0) * B.T)
        q = -2.0 * (B.T @ target)
        return hessian, q, float(target @ target) - layer.phi_squared
    if isinstance(layer, SquaredNormConstraintLayer):
        return DiagonalSystem(np.full(M, 2.0)), np.zeros(M), -layer.phi
    if isinstance(layer, ObjectiveConstraintLayer):
        objective = layer._f
        # Classify first: the origin need not lie in a general objective's domain.
        curvature = _objective_hessian(objective, M)
        origin = np.zeros(M)
        q = np.asarray(objective.gradient(origin), dtype=np.float64).ravel()
        offset = float(objective.evaluate(origin)) - layer._phi
        return curvature, q, offset
    return None


def _nullspace_rows(
    blocks: list[tuple[int, scipy.sparse.csr_matrix, scipy.sparse.csr_matrix]],
    M: int,
) -> tuple[
    scipy.sparse.csr_matrix,
    scipy.sparse.csr_matrix,
    tuple[tuple[int, int, int, npt.NDArray[np.intp]], ...],
]:
    """Stack the nullspace equations and weights of each curvature term.

    A term (row, P, F) with Q = P + F Fᵀ contributes the rows [P[S]; Fᵀ], S the
    support of P, so that a ray must have P d = 0 and Fᵀ d = 0, that is Q d = 0, and
    the weight diag(P[S, S], I).

    Parameters
    ----------
     blocks : list[tuple[int, scipy.sparse.csr_matrix, scipy.sparse.csr_matrix]]
        (row, P, F) per curvature term, ``row`` as in ``eta_blocks``.
     M : int
        The problem's dimension.

    Returns
    -------
     N : scipy.sparse.csr_matrix
        The stacked rows, k × M.
     W : scipy.sparse.csr_matrix
        The block-diagonal weight, k × k.
     eta_blocks : tuple[tuple[int, int, int, npt.NDArray[np.intp]], ...]
        (start, stop, row, S) per nonempty term.

    """
    rows: list[scipy.sparse.csr_matrix] = []
    weights: list[scipy.sparse.csr_matrix] = []
    segments: list[tuple[int, int, int, npt.NDArray[np.intp]]] = []
    start = 0
    for row, P, F in blocks:
        support = np.flatnonzero(np.asarray(abs(P).sum(axis=0)).ravel() > 0.0).astype(
            np.intp
        )
        size = support.size + F.shape[1]
        if size == 0:
            continue
        rows.append(scipy.sparse.vstack([P[support], F.T], format="csr"))
        weights.append(
            scipy.sparse.block_diag(
                [P[support][:, support], scipy.sparse.identity(F.shape[1])],
                format="csr",
            )
        )
        segments.append((start, start + size, row, support))
        start += size
    if not rows:
        return (
            scipy.sparse.csr_matrix((0, M)),
            scipy.sparse.csr_matrix((0, 0)),
            (),
        )
    N = scipy.sparse.vstack(rows, format="csr")
    W = scipy.sparse.block_diag(weights, format="csr")
    return N, W, tuple(segments)


def _reduce_free_rows(
    D_free: scipy.sparse.csr_matrix, c_free: npt.NDArray[np.float64]
) -> (
    tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]
    | None
):
    """Replace the free coordinates' equations D_F y = -c_F by independent rows.

    Every free coordinate gives an equation, but at most rank(D_F) ≤ n_y of them are
    independent; carried as they are, n_free rows over n_y dual variables make the
    solvers' KKT systems n_free wide (issue #55: 10,000 free coordinates over 25
    variables). With the eigendecomposition D_Fᵀ D_F = V Λ Vᵀ, restricted to its k
    eigenvalues above ``_FREE_ROWS_RTOL`` of the largest, U = D_F V Λ^(-1/2) is an
    orthonormal basis of range(D_F), and Uᵀ (D_F y + c_F) = 0 reads
       Λ^(1/2) Vᵀ y = -Λ^(-1/2) Vᵀ D_Fᵀ c_F,
    k rows. It is equivalent to D_F y = -c_F when c_F lies in range(D_F); the part of
    c_F outside it is itself a descending ray, which ``least_squares_ray`` finds and
    ``_diagnose`` tries first. Nothing here is trusted: a ray is verified on the
    original rows and a bound carries the original residual.

    Parameters
    ----------
     D_free : scipy.sparse.csr_matrix
        The free coordinates' rows of D, n_free × n_y.
     c_free : npt.NDArray[np.float64]
        Their costs.

    Returns
    -------
     reduced : tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None
        (E, rhs, Z): the k × n_y rows Λ^(1/2) Vᵀ, their right-hand side, and the map
        Z = V Λ^(-1/2) with U = D_F Z; ``None`` when n_y exceeds
        ``_FREE_ROWS_COLUMNS`` and the rows stay as they are.

    """
    n_y = D_free.shape[1]
    if n_y > _FREE_ROWS_COLUMNS:
        return None
    gram = np.asarray((D_free.T @ D_free).toarray(), dtype=np.float64)
    values, vectors = np.linalg.eigh(gram)
    top = float(np.max(values, initial=0.0))
    keep = values > _FREE_ROWS_RTOL * top if top > 0.0 else np.zeros(n_y, dtype=bool)
    root = np.sqrt(values[keep])
    V = vectors[:, keep]
    E = root[:, None] * V.T
    rhs = -(V.T @ np.asarray(D_free.T @ c_free).ravel()) / root
    return E, rhs, V / root


@dataclass(frozen=True, eq=False)
class DualFeasibilityProblem:
    """The feasibility system of a linear or convex quadratic program's dual.

    Built by ``Problem.make_dual_feasibility``. The variable is y = [λ; ν; η], with λ
    of length m (one per general inequality row, in the order of the layers' rows), ν
    of length p, and η of length k (one per nullspace equation of a quadratic
    objective, none for a linear one). The layers of ``problem`` are, in order:
    - λ ≥ 0, a ``BoundsConstraintLayer`` (absent when m = 0);
    - r_i ≥ 0 for the coordinates bounded only below (absent when there are none);
    - r_i ≤ 0 for the coordinates bounded only above (absent when there are none);
    and r_i = 0 for the unbounded coordinates is its equality layer. The rows of all
    three use D = [G_genᵀ  Aᵀ  Nᵀ], so that r = c + D y. Boxed and ``curved``
    coordinates take no row.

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
     N : scipy.sparse.csr_matrix
        The nullspace equations of a quadratic objective, of shape (k, M): a direction
        along which the objective can fall without bound must have P d = 0, and
        N d = 0 says so with k rows (``_hessian_pieces``). Empty for a linear
        objective. In the dual they act like equality rows with multipliers η.
     W : scipy.sparse.csr_matrix
        The k × k positive semidefinite weight of η in the lower bound,
        -(1/2) ηᵀ W η.
     curved : npt.NDArray[np.intp]
        Coordinates with curvature of their own and no coupling (an isolated diagonal
        entry of P): like the boxed ones, they absorb any reduced cost, and a ray
        cannot move along them.
     curvature : npt.NDArray[np.float64]
        P_ii on the ``curved`` coordinates.
     eta_blocks : tuple[tuple[int, int, int, npt.NDArray[np.intp]], ...]
        The segments of η, one per curved term: (start, stop, row, support). ``row``
        is -1 for the objective's coupled curvature P_rest and otherwise the index in
        λ of the quadratic constraint whose Hessian the segment covers; ``support`` is
        the coordinate support S of that curvature's sparse part, whose rows open
        the segment (the Gram factor's columns follow).
     free_map : npt.NDArray[np.float64] | None
        When the free coordinates' equations r_F = 0 were reduced to an equivalent
        system with independent rows (``_reduce_free_rows``), the n_y × k map Z with
        U = D_F Z the orthonormal basis of range(D_F) the reduced rows Uᵀ come from;
        ``None`` when the equality layer holds D_F itself.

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
    N: scipy.sparse.csr_matrix
    W: scipy.sparse.csr_matrix
    curved: npt.NDArray[np.intp]
    curvature: npt.NDArray[np.float64]
    eta_blocks: tuple[tuple[int, int, int, npt.NDArray[np.intp]], ...]
    free_map: npt.NDArray[np.float64] | None = None

    @staticmethod
    def from_problem(problem: Problem) -> DualFeasibilityProblem:
        """Build the dual feasibility system of a linear or convex quadratic program.

        Parameters
        ----------
         problem : Problem
            A linear objective (``is_linear``; its gradient at the origin is c) or a
            convex ``QuadraticObjective`` whose Hessian ``_hessian_pieces`` can read,
            and affine inequality layers (``BoundsConstraintLayer``,
            ``LinearInequalityConstraintLayer`` and its subclasses,
            ``ImbalanceConstraintLayer``) or convex quadratic ones
            (``NormConstraintLayer``, ``SquaredNormConstraintLayer``, and
            ``ObjectiveConstraintLayer`` around a linear or quadratic objective;
            ``_quadratic_form``).

        Returns
        -------
         dual : DualFeasibilityProblem
            The system and the data its maps need.

        Raises
        ------
         ValueError
            When there is no objective, it is neither linear nor a convex quadratic
            with a readable Hessian, or some layer is neither affine nor a readable
            convex quadratic.

        """
        obj = problem.obj
        if obj is None:
            raise ValueError("make_dual_feasibility needs an objective; got None.")
        M = problem.dimension
        origin = np.zeros(M)
        # Classify before evaluating: the origin need not lie in a general objective's
        # domain (KL divergence takes log w), and Problem.solve builds this system
        # after every solve for its safe bound.
        hessian = _objective_hessian(obj, M)
        c = np.asarray(obj.gradient(origin), dtype=np.float64).ravel()
        constant = float(obj.evaluate(origin))
        if hessian is None:
            P_mat = scipy.sparse.csr_matrix((M, M))
            F = scipy.sparse.csr_matrix((M, 0))
        else:
            P_mat, F = _hessian_pieces(hessian)
        # A coordinate whose only curvature is its own diagonal entry is "curved":
        # its reduced cost is absorbed, like a boxed coordinate's.
        diagonal = P_mat.diagonal()
        off = P_mat - scipy.sparse.diags(diagonal)
        off.eliminate_zeros()
        coupled_cols = np.asarray((abs(off)).sum(axis=0)).ravel() > 0.0
        in_factor = np.asarray(abs(F).sum(axis=1)).ravel() > 0.0
        curved_mask = (diagonal > 0.0) & ~coupled_cols & ~in_factor
        curved = np.flatnonzero(curved_mask).astype(np.intp)
        keep = scipy.sparse.diags((~curved_mask).astype(np.float64))
        P_rest = scipy.sparse.csr_matrix(keep @ P_mat @ keep)
        P_rest.eliminate_zeros()
        curvature_blocks = [(-1, P_rest, F)]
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
            quadratic = _quadratic_form(layer, M)
            if quadratic is not None:
                layer_hessian, q, offset = quadratic
                row = sum(r.shape[0] for r in rows)
                rows.append(scipy.sparse.csr_matrix(q.reshape(1, M)))
                rhs.append(np.array([-offset]))
                if layer_hessian is not None:
                    P_i, F_i = _hessian_pieces(layer_hessian)
                    curvature_blocks.append((row, P_i, F_i))
                continue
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
        N, W, eta_blocks = _nullspace_rows(curvature_blocks, M)
        has_lower = np.isfinite(lower) | curved_mask
        has_upper = np.isfinite(upper) | curved_mask
        free = np.flatnonzero(~has_lower & ~has_upper).astype(np.intp)
        lower_only = np.flatnonzero(has_lower & ~has_upper).astype(np.intp)
        upper_only = np.flatnonzero(~has_lower & has_upper).astype(np.intp)

        m = G.shape[0]
        p = 0 if A is None else A.shape[0]
        k = N.shape[0]
        dual_problem: Problem | None = None
        free_map: npt.NDArray[np.float64] | None = None
        if m + p + k > 0:
            # D = [G^T A^T N^T], so that r = c + D y; row i is coordinate i.
            blocks = [G.T] if A is None else [G.T, A.T]
            D = scipy.sparse.hstack([*blocks, N.T], format="csr")
            ineq: list[BoundsConstraintLayer | LinearInequalityConstraintLayer] = []
            if m > 0:
                lb = np.concatenate([np.zeros(m), np.full(p + k, -np.inf)])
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
            eq = None
            if free.size:
                D_free = D[free]
                reduced = _reduce_free_rows(D_free, c[free])
                if reduced is not None:
                    E, free_rhs, free_map = reduced
                    if E.shape[0]:
                        eq = EqualityConstraintLayer(E, free_rhs)
                else:
                    # The barrier's equality projection is dense-only, so a small
                    # equality block stays dense; a large one keeps D's sparsity.
                    eq_matrix = (
                        D_free.toarray()
                        if D_free.shape[0] * D_free.shape[1] <= _DENSE_EQUALITY_ENTRIES
                        else D_free
                    )
                    eq = EqualityConstraintLayer(eq_matrix, -c[free])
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
            N=N,
            W=W,
            curved=curved,
            curvature=diagonal[curved],
            eta_blocks=eta_blocks,
            free_map=free_map,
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
        """Return r = c + G_genᵀ λ + Aᵀ ν + Nᵀ η for y = [λ; ν; η].

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, of length m + p + k.

        Returns
        -------
         r : npt.NDArray[np.float64]
            The reduced costs, of length M.

        """
        lmbda, nu, eta = self._split(y)
        r = self.c + np.asarray(self.G.T @ lmbda).ravel()
        if self.A is not None:
            r = r + np.asarray(self.A.T @ nu).ravel()
        if eta.size:
            r = r + np.asarray(self.N.T @ eta).ravel()
        return r

    def _split(
        self, y: npt.NDArray[np.float64]
    ) -> tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
    ]:
        """Split y into λ, ν and η.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, of length m + p + k.

        Returns
        -------
         lmbda : npt.NDArray[np.float64]
            Its first m entries.
         nu : npt.NDArray[np.float64]
            The next p.
         eta : npt.NDArray[np.float64]
            The last k.

        """
        m = self.num_general_rows
        p = 0 if self.b is None else self.b.size
        return y[:m], y[m : m + p], y[m + p :]

    def _scale(self, y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return |c| + |G|ᵀ |λ| + |A|ᵀ |ν| + |N|ᵀ |η|, the magnitudes r cancels.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point.

        Returns
        -------
         scale : npt.NDArray[np.float64]
            Per coordinate, of length M.

        """
        lmbda, nu, eta = self._split(y)
        scale = np.abs(self.c) + np.asarray(abs(self.G).T @ np.abs(lmbda)).ravel()
        if self.A is not None:
            scale = scale + np.asarray(abs(self.A).T @ np.abs(nu)).ravel()
        if eta.size:
            scale = scale + np.asarray(abs(self.N).T @ np.abs(eta)).ravel()
        return scale

    def lower_bound(self, y: npt.NDArray[np.float64]) -> tuple[float, float]:
        """Return the dual bound at y = [λ; ν; η] and the free coordinates' residual.

        For λ ≥ 0 and reduced costs r = c + Gᵀ λ + Aᵀ ν + Nᵀ η of the right sign on
        every one-sided coordinate,
           p* ≥ f(0) - hᵀ λ - bᵀ ν - (1/2) ηᵀ W η + Σ_i inf over [l_i, u_i] of r_i w_i,
        each linear term r_i l_i or r_i u_i by the sign of r_i, with f(0) the
        objective's constant; a curved coordinate's term is the exact minimum of
        (1/2) P_ii w_i² + r_i w_i over [l_i, u_i]. The η term bounds the coupled
        curvature: with P = P_rest + F Fᵀ + diag(curved) and Nᵀ η = P_rest μ + F z,
        (1/2) wᵀ P_rest w - μᵀ P_rest w ≥ -(1/2) μᵀ P_rest μ and
        (1/2) |Fᵀ w|² - zᵀ Fᵀ w ≥ -(1/2) |z|². A free coordinate's term is
        finite only when r_i = 0; it is taken as zero here, and the largest |r_i| over
        the free coordinates, relative to the magnitudes it cancels, is returned with
        the bound so the caller can judge it.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, of length m + p + k.

        Returns
        -------
         bound : float
            The bound; -inf when λ has a negative entry or a one-sided coordinate's
            r_i has the wrong sign.
         residual : float
            max over free i of |r_i| / (|c_i| + (|G|ᵀ |λ| + |A|ᵀ |ν| + |N|ᵀ |η|)_i),
            or 0.

        """
        lmbda, nu, eta = self._split(y)
        if np.any(lmbda < 0.0):
            return -np.inf, 0.0
        r = self.reduced_costs(y)
        if np.any(r[self.lower_only] < 0.0) or np.any(r[self.upper_only] > 0.0):
            return -np.inf, 0.0
        bound = self.constant - float(self.h @ lmbda)
        if self.b is not None:
            bound -= float(self.b @ nu)
        for start, stop, row, _ in self.eta_blocks:
            segment = eta[start:stop]
            weight = self.W[start:stop, start:stop]
            curvature = 0.5 * float(segment @ (weight @ segment))
            if row < 0:
                bound -= curvature
            elif curvature > 0.0:
                # The perspective of a constraint's curvature: finite only where the
                # constraint's multiplier is positive.
                if lmbda[row] <= 0.0:
                    return -np.inf, 0.0
                bound -= curvature / float(lmbda[row])
        lo, hi = self.lower, self.upper
        linear = np.ones(r.size, dtype=bool)
        linear[self.curved] = False
        positive = linear & (r > 0.0) & np.isfinite(lo)
        negative = linear & (r < 0.0) & np.isfinite(hi)
        bound += float(r[positive] @ lo[positive]) + float(r[negative] @ hi[negative])
        if self.curved.size:
            j, q = self.curved, self.curvature
            w = np.clip(-r[j] / q, lo[j], hi[j])
            bound += float(np.sum(0.5 * q * w * w + r[j] * w))
        residual = 0.0
        if self.free.size:
            f = self.free
            scale = self._scale(y)
            residual = float(np.max(np.abs(r[f]) / np.maximum(scale[f], 1e-300)))
        return bound, residual

    def _stacked_rows(self) -> scipy.sparse.csr_matrix:
        """Return D = [G_genᵀ  Aᵀ  Nᵀ], so that r = c + D y.

        Returns
        -------
         D : scipy.sparse.csr_matrix
            Of shape (M, m + p + k).

        """
        blocks = [self.G.T, *([] if self.A is None else [self.A.T]), self.N.T]
        return cast(
            "scipy.sparse.csr_matrix", scipy.sparse.hstack(blocks, format="csr")
        )

    def _signs(self) -> npt.NDArray[np.float64]:
        """Return +1 on the lower-only coordinates, -1 on the upper-only, else 0.

        Returns
        -------
         sign : npt.NDArray[np.float64]
            Of length M: the side of zero each one-sided coordinate's r_i must be on.

        """
        sign = np.zeros(self.c.size)
        sign[self.lower_only] = 1.0
        sign[self.upper_only] = -1.0
        return sign

    def _pin(
        self,
        y: npt.NDArray[np.float64],
        D: scipy.sparse.csr_matrix,
        rows: npt.NDArray[np.bool_],
        movable: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.float64]:
        """Move y by the minimum-norm δ that pins the chosen rows' reduced costs.

        Solves (D δ)_T = t_T - r_T by least squares (``lsqr``, two passes) over the
        rows T: t_i = 0 on a free coordinate and the ``_SAFE_MARGIN`` on the right side
        of zero on a one-sided one. Only the ``movable`` entries of y change; an entry
        of λ that the step would take below zero is set to zero, made immovable, and
        the step recomputed.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, with λ ≥ 0; not modified.
         D : scipy.sparse.csr_matrix
            ``_stacked_rows``.
         rows : npt.NDArray[np.bool_]
            T, as a mask over the M coordinates.
         movable : npt.NDArray[np.bool_]
            The entries of y that may change, as a mask; updated in place.

        Returns
        -------
         y : npt.NDArray[np.float64]
            The moved point.

        """
        y = y.copy()
        m = self.num_general_rows
        T = np.flatnonzero(rows)
        sign = self._signs()[T]
        # Each pass fixes at least one more entry of λ at zero, so this ends.
        for _ in range(m + 1):
            cols = np.flatnonzero(movable)
            if not T.size or not cols.size:
                return y
            r = self.reduced_costs(y)[T]
            rest = sign * _SAFE_MARGIN * self._scale(y)[T] - r
            B = D[T][:, cols]
            delta = np.zeros(cols.size)
            for _ in range(2):
                step = scipy.sparse.linalg.lsqr(B, rest, atol=1e-15, btol=1e-15)[0]
                delta += step
                rest = rest - np.asarray(B @ step).ravel()
            negative = cols[(cols < m) & (y[cols] + delta < 0.0)]
            if not negative.size:
                y[cols] += delta
                return y
            movable[negative] = False
            y[negative] = 0.0
        return y

    def _correction_lp(
        self, y: npt.NDArray[np.float64], D: scipy.sparse.csr_matrix
    ) -> npt.NDArray[np.float64] | None:
        """Return the least 1-norm correction δ that makes y + δ dual feasible, or None.

        The linear program, in δ = δ⁺ - δ⁻ with δ⁺, δ⁻ ≥ 0, is
           minimize    Σ δ⁺ + Σ δ⁻
           subject to  (D δ)_F = -r_F,
                       s_i (D δ)_i ≥ margin_i - s_i r_i  on the one-sided coordinates,
                       δ⁻_j ≤ λ_j                         on the entries of λ,
        with s_i the sign ``_signs`` asks for; it is solved by HiGHS. Its vertex meets
        the constraints only to HiGHS's tolerances, so the caller polishes it.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, with λ ≥ 0.
         D : scipy.sparse.csr_matrix
            ``_stacked_rows``.

        Returns
        -------
         delta : npt.NDArray[np.float64] | None
            The correction; ``None`` when HiGHS finds the program infeasible or fails.

        """
        import scipy.optimize

        n_y = y.size
        m = self.num_general_rows
        r = self.reduced_costs(y)
        sign = self._signs()
        one_sided = np.flatnonzero(sign != 0.0)
        margin = _SAFE_MARGIN * self._scale(y)
        DD = scipy.sparse.hstack([D, -D], format="csr")
        F = self.free
        A_eq = DD[F] if F.size else None
        b_eq = -r[F] if F.size else None
        A_ub = None
        b_ub = None
        if one_sided.size:
            A_ub = -scipy.sparse.diags(sign[one_sided]) @ DD[one_sided]
            b_ub = -(margin[one_sided] - sign[one_sided] * r[one_sided])
        upper = np.full(2 * n_y, np.inf)
        upper[n_y : n_y + m] = y[:m]
        try:
            lp = scipy.optimize.linprog(
                np.ones(2 * n_y),
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=np.column_stack([np.zeros(2 * n_y), upper]),
                method="highs",
                options={
                    "primal_feasibility_tolerance": 1e-10,
                    "dual_feasibility_tolerance": 1e-10,
                },
            )
        except (ValueError, MemoryError):
            return None
        if lp.status != 0:
            return None
        x = np.asarray(lp.x, dtype=np.float64)
        return x[:n_y] - x[n_y:]

    def repair(self, y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return a point near y = [λ; ν; η] at which ``lower_bound`` is finite, if any.

        An interior-point solve meets stationarity only to its tolerance, so its
        multipliers leave the reduced costs r = c + D y of the free coordinates at
        about that size, and those of one-sided coordinates sometimes on the wrong
        side of zero; either makes the bound -inf. Any point that ``lower_bound``
        accepts gives a valid bound, so the repair only chooses one, close to y so that
        the bound stays close to the solver's dual value. In order:
        - the minimum-norm step (``_pin``) that zeroes the free rows' r and puts the
          wrong-signed ones ``_SAFE_MARGIN`` on the right side of zero, which is
          enough when the signs that are off are few and independent;
        - otherwise, when a dual-degenerate solution leaves many reduced costs at
          noise level on either side of zero, the least 1-norm correction that satisfies
          every sign condition as an inequality (``_correction_lp``), followed by the
          same minimum-norm step on its active set (the free rows and the one-sided
          rows it left at the margin, with the entries of λ it took to zero held
          there) to remove HiGHS's tolerance.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, of length m + p + k.

        Returns
        -------
         y : npt.NDArray[np.float64]
            The repaired point; λ ≥ 0 always holds, the sign conditions only if the
            repair succeeded (``lower_bound`` checks them).

        """
        y = np.array(y, dtype=np.float64)
        m = self.num_general_rows
        y[:m] = np.maximum(y[:m], 0.0)
        sign = self._signs()
        if self.free.size == 0 and not np.any(sign * self.reduced_costs(y) < 0.0):
            return y
        D = self._stacked_rows()
        rows = np.zeros(self.c.size, dtype=bool)
        rows[self.free] = True
        rows |= sign * self.reduced_costs(y) < 0.0
        movable = np.ones(y.size, dtype=bool)
        movable[:m] = y[:m] > 0.0
        pinned = self._pin(y, D, rows, movable)
        if np.isfinite(self.lower_bound(pinned)[0]):
            return pinned
        delta = self._correction_lp(y, D)
        if delta is None:
            return pinned
        corrected = y + delta
        corrected[:m] = np.maximum(corrected[:m], 0.0)
        r = self.reduced_costs(corrected)
        margin = _SAFE_MARGIN * self._scale(corrected)
        rows = np.zeros(self.c.size, dtype=bool)
        rows[self.free] = True
        # A one-sided row the program left within its tolerance of the margin is
        # active; the rest have room to spare.
        rows |= (sign != 0.0) & (sign * r < margin + 1e-8 * self._scale(corrected))
        movable = np.ones(y.size, dtype=bool)
        movable[:m] = corrected[:m] > 0.0
        polished = self._pin(corrected, D, rows, movable)
        if np.isfinite(self.lower_bound(polished)[0]):
            return polished
        return corrected

    def safe_bound(self, y: npt.NDArray[np.float64]) -> tuple[float, float]:
        """Return ``lower_bound`` at the ``repair`` of y, -inf unless it is safe.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, of length m + p + k, typically from ``dual_point``.

        Returns
        -------
         bound : float
            The bound; -inf when the repair left a sign wrong or a free coordinate's
            residual above ``_SAFE_RESIDUAL``.
         residual : float
            The free coordinates' relative residual at the repaired point.

        """
        bound, residual = self.lower_bound(self.repair(y))
        if residual > _SAFE_RESIDUAL:
            return -np.inf, residual
        return bound, residual

    def dual_point(
        self,
        inequality_multipliers: npt.NDArray[np.float64] | None,
        equality_multipliers: npt.NDArray[np.float64] | None,
        solution: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64] | None:
        """Map a solver's multipliers for the original problem onto y = [λ; ν; η].

        The bounds layers' multipliers are dropped (the reduced costs absorb them) and
        the general rows' kept, in order. For a quadratic objective, stationarity
        c + P w + Gᵀ λ + Aᵀ ν = (bound multipliers) at the solution w puts the
        curvature term at η = W-weighted coordinates of P w: μ = w on the coupled
        support and z = Fᵀ w, so that Nᵀ η = P_rest w + F Fᵀ w.

        Parameters
        ----------
         inequality_multipliers : npt.NDArray[np.float64] | None
            Multipliers for every row of the original problem's inequality layers,
            concatenated in layer order, or ``None``.
         equality_multipliers : npt.NDArray[np.float64] | None
            The equality multipliers, or ``None``.
         solution : npt.NDArray[np.float64] | None
            The solver's primal point, needed when the objective is quadratic.

        Returns
        -------
         y : npt.NDArray[np.float64] | None
            The dual point, of length m + p + k; ``None`` when the multipliers do not
            match the problem's rows, or a quadratic objective has no solution.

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
        eta = np.zeros(0)
        if self.N.shape[0]:
            if solution is None or np.asarray(solution).shape != self.c.shape:
                return None
            eta = self._eta_from(np.asarray(solution, dtype=np.float64), lmbda)
        return np.concatenate([np.maximum(lmbda, 0.0), nu, eta])

    def zero_weight_curvature(self, y: npt.NDArray[np.float64]) -> bool:
        """Return whether y uses a quadratic constraint's curvature at multiplier ≈ 0.

        Such a point lies in the closure of the dual's feasible set but not in it:
        its bound term -(1/2) ηᵢᵀ Wᵢ ηᵢ / λᵢ is -∞, or, from an interior-point solve
        that only approaches λᵢ = 0, astronomically negative. When it is the only kind
        of solution, the problem has no descending ray but may still be unbounded
        along a curve. The test is a diagnosis for messages, not part of a proof:
        λᵢ counts as zero below ``_DUAL_RTOL`` ² of the largest entry of y.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point.

        Returns
        -------
         zero : bool
            ``True`` when some constraint segment has ηᵢᵀ Wᵢ ηᵢ > 0 and λᵢ ≈ 0.

        """
        lmbda, _, eta = self._split(y)
        zero = _DUAL_RTOL**2 * float(np.max(np.abs(y), initial=0.0))
        for start, stop, row, _ in self.eta_blocks:
            if row < 0:
                continue
            segment = eta[start:stop]
            weight = self.W[start:stop, start:stop]
            if float(segment @ (weight @ segment)) > 0.0 and lmbda[row] <= zero:
                return True
        return False

    def _eta_from(
        self, w: npt.NDArray[np.float64], lmbda: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Return η with Nᵀ η equal to the curvature terms of stationarity at w.

        Each segment of N stacks a curvature's sparse part P on its support S over the
        Gram factor's Fᵀ, with weight diag(P[S, S], I); [w_S; Fᵀ w] gives
        P[:, S] w_S + F Fᵀ w = (P + F Fᵀ) w, since P vanishes off S. The objective's
        segment enters at weight 1 and a quadratic constraint's at its multiplier.

        Parameters
        ----------
         w : npt.NDArray[np.float64]
            A primal point, of length M.
         lmbda : npt.NDArray[np.float64]
            The general rows' multipliers; a quadratic constraint's is its weight.

        Returns
        -------
         eta : npt.NDArray[np.float64]
            The segments, of total length k.

        """
        lmbda = np.maximum(lmbda, 0.0)
        parts = []
        for start, stop, row, support in self.eta_blocks:
            weight = 1.0 if row < 0 else float(lmbda[row])
            z = np.asarray(self.N[start + support.size : stop] @ w).ravel()
            parts.append(weight * np.concatenate([w[support], z]))
        return np.concatenate(parts) if parts else np.zeros(0)

    def violation(self, y: npt.NDArray[np.float64]) -> float:
        """Return how far y = [λ; ν; η] is from dual feasibility, relative to its scale.

        The largest, over the coordinates, of the reduced cost's wrong-signed part
        (|r_i| for a free coordinate, max(0, -r_i) bounded only below, max(0, r_i)
        bounded only above) divided by the magnitudes r_i cancels,
        |c_i| + (|G|ᵀ λ + |A|ᵀ |ν| + |N|ᵀ |η|)_i. A value near 1 means some coordinate's cost has
        the wrong sign with nothing to offset it, the signature of a descending ray;
        a value at the level of a solve's tolerance is centering error.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            The dual point, of length m + p + k, with λ ≥ 0.

        Returns
        -------
         violation : float
            The relative violation, 0 for a dual-feasible point.

        """
        r = self.reduced_costs(y)
        scale = self._scale(y)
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
        and d_i = 0 on the boxed coordinates. With reduced free rows (``free_map``) η
        is first mapped back onto the original ones.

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
            omega = np.asarray(equality_multipliers, dtype=np.float64)
            if self.free_map is not None:
                # The reduced rows are Uᵀ (D_F y + c_F) = 0, so a multiplier ω on them
                # is U ω on the original rows, and U ω = D_F Z ω.
                z = self.free_map @ omega
                omega = (self.reduced_costs(z) - self.c)[self.free]
            d[self.free] = -omega
        return d

    def least_squares_ray(self) -> npt.NDArray[np.float64]:
        """Return the free part of -c off the range of D_F, a candidate ray.

        The free coordinates' equations D_F y = -c_F are infeasible exactly when c_F
        has a component in the null space of D_Fᵀ = [G_F; A_F; N_F] restricted to the
        free coordinates. That component, with its sign flipped, is the candidate d_F:
        G d = 0, A d = 0 and N d = 0, and cᵀ d = -|d_F|² < 0. Without general rows and
        one-sided coordinates it is the only way the dual can fail; otherwise it is a
        sufficient one, tried before the dual is solved.

        Returns
        -------
         d : npt.NDArray[np.float64]
            The candidate direction, of length M, zero off the free coordinates.

        """
        d = np.zeros(self.c.size)
        f = self.free
        cf = self.c[f]
        blocks = [self.G[:, f]] if self.A is None else [self.G[:, f], self.A[:, f]]
        B = scipy.sparse.vstack([*blocks, self.N[:, f]], format="csr")
        if B.shape[0] == 0:
            d[f] = -cf
            return d
        # Project c_F onto the row space of B and keep the rest, twice: a weak
        # descent is a small difference of large terms, and the second pass removes
        # the rounding the first leaves at the scale of |c_F|.
        rest = cf
        for _ in range(2):
            z = scipy.sparse.linalg.lsqr(B.T, rest, atol=1e-14, btol=1e-14)[0]
            rest = rest - np.asarray(B.T @ z).ravel()
        d[f] = -rest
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
    one-sided coordinate is enforced (a wrong-signed entry fails); a boxed or curved
    coordinate must be zero, and a quadratic objective's curvature must vanish,
    N d = 0, so that P d = 0 and the objective is linear along the ray. Rows that are
    nearly tight, (G d)_i ≥ -``_RAY_RTOL`` (|G| |d|)_i, and the equality and
    nullspace rows are then
    made exactly tight to rounding by the smallest correction on the support of d
    (LSQR), which may change no entry by more than ``_RAY_REPAIR_RTOL`` of the
    largest; the result must satisfy every condition to ``_RAY_RTOL``. When that
    fails, it is tried once more with entries below ``_RAY_REPAIR_RTOL`` of the
    largest set to zero: an interior-point certificate carries noise at the level of
    its tolerance on coordinates the ray does not use, and the repair can push that
    noise across a sign condition. Only the final check is relied on, so the
    cleaning cannot make a non-ray pass.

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
    for snap in (_RAY_RTOL, _RAY_REPAIR_RTOL):
        ray = _verify_ray_at(dual, d, snap)
        if ray is not None:
            return ray
    return None


def _verify_ray_at(
    dual: DualFeasibilityProblem, d: npt.NDArray[np.float64], snap: float
) -> npt.NDArray[np.float64] | None:
    """Run ``verify_ray`` with entries below ``snap`` of the largest set to zero.

    Parameters
    ----------
     dual : DualFeasibilityProblem
        The system the candidate came from.
     d : npt.NDArray[np.float64]
        The candidate direction.
     snap : float
        The relative size below which an entry is dropped.

    Returns
    -------
     ray : npt.NDArray[np.float64] | None
        The verified ray, scaled so that cᵀ d = -1, or ``None``.

    """
    d = np.asarray(d, dtype=np.float64).copy()
    size = float(np.max(np.abs(d), initial=0.0))
    if not (np.isfinite(size) and size > 0.0):
        return None
    d[np.abs(d) < snap * size] = 0.0
    boxed = np.isfinite(dual.lower) & np.isfinite(dual.upper)
    boxed[dual.curved] = True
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
        if dual.N.shape[0]:
            nd = np.asarray(dual.N @ v).ravel()
            n_scale = np.asarray(abs(dual.N) @ np.abs(v)).ravel()
            ok = ok and bool(np.all(np.abs(nd) <= _RAY_RTOL * n_scale))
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
        if dual.N.shape[0]:
            blocks.append(dual.N[:, support])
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
    elif dual.free.size:
        # The part of c_F outside the range of D_F is a ray by itself: G_F d_F = 0,
        # A_F d_F = 0 and N_F d_F = 0, with cᵀ d = -|d_F|² < 0.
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
                if dual.zero_weight_curvature(y):
                    return UnboundednessDiagnosis(
                        outcome="inconclusive",
                        dual_point=y,
                        message=(
                            "The dual feasibility system has a solution, but it uses "
                            "a quadratic constraint's curvature at a zero multiplier, "
                            "so it bounds nothing. The polyhedral system is only the "
                            "closure of the dual: the problem has no descending ray, "
                            "yet it may fall without bound along a curve (as x over "
                            "x² ≤ y does)."
                        ),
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
        result.solution,
    )
    return y is not None and dual.violation(y) > _GATE_RTOL


def certify_unbounded(
    problem: Problem,
    solver: Solver,
    result: SolveResult | None = None,
    error: BaseException | None = None,
    dual: DualFeasibilityProblem | None = None,
) -> SolveResult | None:
    """Turn a doubtful solve into ``UNBOUNDED`` when the dual proves it.

    ``Problem.solve`` calls this after its solver returns ``result`` or fails with a
    numerical ``error``. For a linear or convex quadratic program (one that
    ``Problem.make_dual_feasibility`` accepts) whose outcome leaves boundedness in doubt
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
     dual : DualFeasibilityProblem | None
        The problem's dual feasibility system, when already built.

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
    if obj is None:
        return None
    # A solver outside Cvxium (or a test double) may hand back something else; only a
    # real result can be judged.
    if result is not None and not isinstance(cast("object", result), SolveResult):
        return None
    if any(isinstance(layer, SquaredNormConstraintLayer) for layer in problem.ineq):
        # A ball makes the feasible set compact: there is nothing to certify.
        return None
    if dual is None:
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


def attach_safe_bound(
    problem: Problem,
    result: SolveResult,
    dual: DualFeasibilityProblem | None = None,
) -> SolveResult:
    """Return ``result`` with ``objective.safe_bound`` filled in, when it can be.

    The solver's multipliers are mapped onto the dual feasibility system
    (``DualFeasibilityProblem.dual_point``), repaired into a dual-feasible point
    (``repair``) and turned into a bound (``lower_bound``), in the style of
    Neumaier and Shcherbina: weak duality makes any dual-feasible point a lower bound,
    however loosely the solve converged. ``problem`` is the minimization the solver
    ran (``Problem.solve`` negates a maximization's outcome afterwards). A result
    without an objective, without multipliers, or with a certificate (``UNBOUNDED``,
    ``INFEASIBLE``) is returned unchanged, as is every result of a problem the dual
    system does not read; so is any failure inside this function, which is advisory.

    Parameters
    ----------
     problem : Problem
        The problem as written, after the solver's result is restored from presolve.
     result : SolveResult
        The solver's result.
     dual : DualFeasibilityProblem | None
        The problem's dual feasibility system, when already built.

    Returns
    -------
     result : SolveResult
        The result, with ``safe_bound`` and ``safe_bound_residual`` set when computed.

    """
    from dataclasses import replace

    from .result import SolveResult, SolveStatus

    if not isinstance(cast("object", result), SolveResult):
        return result
    objective = result.objective
    if (
        objective is None
        or result.duals is None
        or problem.obj is None
        or result.status in (SolveStatus.UNBOUNDED, SolveStatus.INFEASIBLE)
    ):
        return result
    try:
        if dual is None:
            dual = problem.make_dual_feasibility()
        y = dual.dual_point(
            result.duals.inequality_multipliers,
            result.duals.equality_multipliers,
            result.solution,
        )
        if y is None or not np.all(np.isfinite(y)):
            return result
        bound, residual = dual.safe_bound(y)
    except Exception:
        return result
    return replace(
        result,
        objective=replace(
            objective, safe_bound=float(bound), safe_bound_residual=float(residual)
        ),
    )
