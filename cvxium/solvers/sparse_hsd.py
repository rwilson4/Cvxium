"""Sparse homogeneous self-dual embedding for linear programs over the nonnegative orthant.

``_HsdEmbedding`` forms its normal equations M = A W^2 A^T densely, at O(p^2 n) to
assemble and O(p^3) to factor, so ``HsdSolver`` was limited to small programs (issue
#90). For a program whose cones are all ``Nonneg``, W^2 = diag(x / s) is diagonal, and
this module keeps A sparse and factors the normal equations in whichever space is
cheaper for A's structure:
- Columns equal up to a nonzero scale (the halves u, v of a free variable written
  w = u - v, or duplicated columns) contribute one rank-one term a a^T between them,
  so they are merged, with their weights combined.
- Columns with a single nonzero (slacks) contribute a diagonal Δ to M.
- Rows whose slack weight Δ_i is not small against their coupling (R D R^T)_ii are
  eliminated through Δ_i, as in the Woodbury identity; the other rows (tight
  constraints, whose Δ_i goes to zero, and rows without a slack) stay explicit. What
  is factored is S_L = D^{-1} + R_L^T Δ_L^{-1} R_L, of order r, and the small dense
  Schur complement C = Δ_T + R_T S_L^{-1} R_T^T of the tight rows. Plain Woodbury
  (no tight rows) divides by Δ_i on every row and loses all accuracy once the
  tight rows' Δ_i reach about 1e-15 of the largest; keeping them explicit avoids
  that division. When few rows can be eliminated, M = Δ + R D R^T is factored
  directly in the row space.
- Columns with few nonzeros (epigraph slacks, variables only bounded) couple only
  through the rows they share, so their block of S_L is diagonal once the few rows
  touching many of them (a budget over thousands of slacks) are kept explicit with
  the tight rows. They are eliminated first, and only the Schur complement on the
  remaining dense core is factored densely: on RadOptLIB's rt-qp-0062, an order of
  1,415 instead of 8,665, which cut its diagnosis from 150 s to 17 s (issue #95).
- A tall rest block (many rows, few columns, as in an inequality-form LP with few
  variables) whose row space would be a large p × p matrix is inverted instead
  through an orthonormal basis of the update R W R^T (``_ProjectionInverse``),
  with the rows without a slack kept explicit. Along an infeasibility certificate
  a free variable's merged weight grows without bound, every row then fails the
  elimination ratio, and the row space at 80,000 rows needed 48 GiB (issue #128).
The reduced matrix is factored by dense Cholesky when it is small or dense, and by
SuperLU otherwise. Each Newton step's bordered system is refined against the true M,
applied as A (d ∘ (A^T z)), so the Woodbury identity and any regularization cost no
accuracy.

The augmented (quasi-definite) system [-W^{-2}, A^T; A, 0] was measured and rejected:
on a 27,000 × 5,000 standard-form feasibility problem one LDL^T factorization took 280
seconds (QDLDL) against 0.5 seconds for the column-space normal equations, since a
generic fill-reducing ordering does not find the elimination the structure offers.

"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import scipy.linalg
import scipy.sparse
import scipy.sparse.csgraph
import scipy.sparse.linalg

from ..problems.cone import Nonneg
from .hsd_solver import _HsdEmbedding

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..problems.cone import Cone
    from ..problems.problem import Problem


DENSE_FACTOR_MAX: int = 4000
"""Order up to which the reduced normal-equations matrix is factored densely."""

DENSE_FACTOR_DENSITY: float = 0.1
"""Fill fraction above which a larger reduced matrix is still factored densely."""

LOW_DEGREE_MAX: int = 8
"""Columns of R with at most this many nonzeros are low-degree: eliminated from S_L
through their own (diagonal or sparse) block before the dense core is factored."""

COUPLING_ROW_LOW_COLUMNS: int = 32
"""A row touching more than this many low-degree columns would fill their block of
S_L in (a budget row summing thousands of slacks, say), so it is always kept
explicit with the tight rows instead of being eliminated into S_L."""

HEAVY_ROW_CORE_FRACTION: float = 0.05
"""A row of R with more than this fraction of the dense core's columns is heavy: its
share of the core block of S_L = ... + R_L^T Δ_L^{-1} R_L is formed by one dense
product over all heavy rows instead of SciPy's single-threaded sparse product. On
RadOptLIB rt-qp-0062 2,077 heavy rows (of 31,328) carried nine tenths of that
product's work, and the split took 0.22 s per iterate instead of 0.50 s (issue #66);
the time was flat for fractions from 0.05 to 0.09."""

HEAVY_ROW_MIN_CORE: int = 256
"""Smallest dense core for which heavy rows are split off."""

COUPLING_ROWS_MAX: int = 200
"""Most coupling rows kept explicit; past this the low-degree elimination is
skipped, since the dense Schur complement of the explicit rows would grow too big.
The same cap applies to dense rows (``DENSE_ROW_FRACTION``)."""

DENSE_ROW_FRACTION: float = 0.1
"""Without the low-degree split, a row of R touching more than this fraction of the
r rest columns is dense: eliminated into S_L = ... + R_L^T Δ_L^{-1} R_L, it alone
would fill a block of order its degree. When r exceeds ``DENSE_FACTOR_MAX``, so S_L
would otherwise be sparse, such rows are kept explicit with the tight rows (issue
#121: the 50 coverage rows of the linear-programs guide's media plan, each touching
all 20,000 placements, filled S_L to 20,000 x 20,000, 3 GB, and the solve ran out
of memory; kept explicit, S_L is diagonal and the explicit block 50 x 50). The
row-space M is then factored by eliminating the other rows first, so the dense rows
fill only their own Schur complement (``_factor_spd_partitioned``)."""

PROJECTION_MAX_COLUMNS: int = 2000
"""Most rest columns for which a tall M is inverted by ``_ProjectionInverse``."""

PROJECTION_MIN_ASPECT: int = 4
"""Fewest rows per rest column for ``_ProjectionInverse``: its dense p × r copy of R
and O(p r^2) preparation pay off only when R is much taller than wide."""

PROJECTION_MAX_ENTRIES: int = 50_000_000
"""Largest dense copy of R, in entries (400 MB), that ``_ProjectionInverse`` makes."""

LOOSE_RATIO: float = 1e-6
"""A row is eliminated through its slack when Δ_i ≥ LOOSE_RATIO (R W R^T)_ii; the
pivot Δ_i then amplifies rounding by at most 1 / LOOSE_RATIO. Rows below the ratio
(tight constraints, whose slack weight Δ_i = x_i / s_i goes to zero) stay explicit."""

REFINEMENT_STEPS: int = 4
"""Most iterative-refinement steps per normal-equations solve."""

REFINEMENT_RTOL: float = 1e-14
"""Relative residual at which iterative refinement stops."""

_REGULARIZATION_SHIFTS: tuple[float, ...] = (0.0, 1e-12, 1e-9, 1e-6)
"""Diagonal shifts, relative to the largest diagonal entry, tried in turn when a
factorization fails; refinement against the unshifted M removes their bias."""


@dataclass(frozen=True, eq=False)
class _ColumnStructure:
    """The structure of A that the normal equations exploit, found once per program.

    Fields
    ------
     group : npt.NDArray[np.intp]
        For each column of A, the index of its merged column, or -1 for an empty
        column.
     scale2 : npt.NDArray[np.float64]
        For each column j, α_j^2 where a_j = α_j u_{group[j]}, so its weight d_j
        enters the merged column's weight as α_j^2 d_j.
     num_merged : int
        Number q of merged columns.
     singleton : npt.NDArray[np.intp]
        Merged columns with one nonzero.
     singleton_row : npt.NDArray[np.intp]
        The row of each singleton column's nonzero.
     singleton_value2 : npt.NDArray[np.float64]
        The square of each singleton column's nonzero.
     rest : npt.NDArray[np.intp]
        The other merged columns.
     R : scipy.sparse.csc_matrix
        The rest columns, of shape (p, r).
     low : npt.NDArray[np.intp]
        Indices, among the r rest columns, of the low-degree ones (at most
        ``LOW_DEGREE_MAX`` nonzeros); empty when the elimination does not apply.
     coupling_rows : npt.NDArray[np.intp]
        Rows always kept explicit: with the low-degree split, those touching more
        than ``COUPLING_ROW_LOW_COLUMNS`` low-degree columns; without it, the dense
        rows (``_dense_rows``).
     rest_columns : npt.NDArray[np.intp]
        For each rest column, the column of A it represents.
     heavy : npt.NDArray[np.bool_]
        For each row, whether it is heavy (``HEAVY_ROW_CORE_FRACTION``); all
        False when ``low`` is empty or the core is small.
     R_core_dense_cols : scipy.sparse.csr_matrix | None
        R restricted to the core (non-low rest) columns, in their order; ``None``
        when no row is heavy.
     R_low_only : scipy.sparse.csr_matrix | None
        R with its core columns removed (zeroed), in rest coordinates; ``None``
        when no row is heavy.
     R_core_only : scipy.sparse.csr_matrix | None
        R with its low columns removed (zeroed), in rest coordinates; ``None``
        when no row is heavy.

    """

    group: npt.NDArray[np.intp]
    scale2: npt.NDArray[np.float64]
    num_merged: int
    singleton: npt.NDArray[np.intp]
    singleton_row: npt.NDArray[np.intp]
    singleton_value2: npt.NDArray[np.float64]
    rest: npt.NDArray[np.intp]
    R: scipy.sparse.csc_matrix
    low: npt.NDArray[np.intp]
    coupling_rows: npt.NDArray[np.intp]
    rest_columns: npt.NDArray[np.intp]
    heavy: npt.NDArray[np.bool_]
    R_core_dense_cols: scipy.sparse.csr_matrix | None
    R_low_only: scipy.sparse.csr_matrix | None
    R_core_only: scipy.sparse.csr_matrix | None

    @staticmethod
    def from_matrix(
        A: scipy.sparse.csr_matrix,
        pinned: npt.NDArray[np.bool_] | None = None,
    ) -> _ColumnStructure:
        """Analyze A: merge parallel columns and find the slack columns.

        Parameters
        ----------
         A : scipy.sparse.csr_matrix
            The equality matrix, of shape (p, n).
         pinned : npt.NDArray[np.bool_] | None
            Columns a quadratic objective couples (P's support). Their weight is
            not diagonal, so they are never merged, never treated as slacks, and
            never eliminated as low-degree columns: each is a rest column of its own.

        Returns
        -------
         structure : _ColumnStructure
            The analysis.

        """
        p, n = A.shape
        A_csc = scipy.sparse.csc_matrix(A, dtype=np.float64, copy=True)
        A_csc.eliminate_zeros()
        A_csc.sort_indices()
        indptr, indices, data = A_csc.indptr, A_csc.indices, A_csc.data
        group = np.full(n, -1, dtype=np.intp)
        scale2 = np.zeros(n, dtype=np.float64)
        representatives: list[int] = []
        leads: dict[int, float] = {}
        # Columns are keyed by a digest of their pattern and values scaled by the
        # first nonzero; a column joins a group only after an exact comparison with
        # the group's first column, so a digest collision cannot merge different
        # columns.
        keys: dict[tuple[bytes, int], int] = {}
        for j in range(n):
            start, end = int(indptr[j]), int(indptr[j + 1])
            if start == end and (pinned is None or not pinned[j]):
                # An empty column contributes nothing to A W^2 A^T. A pinned one is
                # kept: P couples it to other columns through K = W^{-2} + P.
                continue
            rows = indices[start:end]
            lead = float(data[start]) if start < end else 1.0
            scaled = data[start:end] / lead
            digest = hashlib.blake2b(rows.tobytes(), digest_size=16)
            digest.update(scaled.tobytes())
            if pinned is not None and pinned[j]:
                digest.update(b"pinned" + j.to_bytes(8, "little"))
            key = (digest.digest(), 0)
            while key in keys:
                first = representatives[keys[key]]
                f0, f1 = int(indptr[first]), int(indptr[first + 1])
                if np.array_equal(indices[f0:f1], rows) and np.array_equal(
                    data[f0:f1] / leads[first], scaled
                ):
                    break
                key = (key[0], key[1] + 1)
            if key not in keys:
                keys[key] = len(representatives)
                representatives.append(j)
                leads[j] = lead
            g = keys[key]
            group[j] = g
            scale2[j] = (lead / leads[representatives[g]]) ** 2
        reps = np.asarray(representatives, dtype=np.intp)
        U = A_csc[:, reps]
        counts = np.diff(U.indptr)
        rep_pinned = np.zeros(reps.size, dtype=bool) if pinned is None else pinned[reps]
        singleton = np.flatnonzero((counts == 1) & ~rep_pinned).astype(np.intp)
        rest = np.flatnonzero((counts > 1) | rep_pinned).astype(np.intp)
        singleton_row = U.indices[U.indptr[singleton]].astype(np.intp)
        singleton_value2 = U.data[U.indptr[singleton]] ** 2
        R = scipy.sparse.csc_matrix(U[:, rest])
        low, coupling_rows = _low_degree_split(R, rep_pinned[rest])
        if low.size == 0:
            coupling_rows = _dense_rows(R)
        return _ColumnStructure(
            group=group,
            scale2=scale2,
            num_merged=int(reps.size),
            singleton=singleton,
            singleton_row=singleton_row,
            singleton_value2=singleton_value2,
            rest=rest,
            R=R,
            low=low,
            coupling_rows=coupling_rows,
            rest_columns=reps[rest],
            **_heavy_rows(R, low),
        )


def _heavy_rows(
    R: scipy.sparse.csc_matrix, low: npt.NDArray[np.intp]
) -> dict[str, Any]:
    """Find the heavy rows of R and the column splits their assembly needs.

    Parameters
    ----------
     R : scipy.sparse.csc_matrix
        The rest columns, of shape (p, r).
     low : npt.NDArray[np.intp]
        The low-degree columns (``_low_degree_split``).

    Returns
    -------
     fields : dict[str, Any]
        ``heavy``, ``R_core_dense_cols``, ``R_low_only`` and ``R_core_only`` for
        ``_ColumnStructure``.

    """
    p, r = R.shape
    none: dict[str, Any] = {
        "heavy": np.zeros(p, dtype=bool),
        "R_core_dense_cols": None,
        "R_low_only": None,
        "R_core_only": None,
    }
    if low.size == 0:
        return none
    is_low = np.zeros(r, dtype=bool)
    is_low[low] = True
    core = np.flatnonzero(~is_low)
    if core.size < HEAVY_ROW_MIN_CORE:
        return none
    R_csr = scipy.sparse.csr_matrix(R)
    R_core = scipy.sparse.csr_matrix(R_csr[:, core])
    heavy = np.diff(R_core.indptr) > HEAVY_ROW_CORE_FRACTION * core.size
    if not heavy.any():
        return none
    keep_low = scipy.sparse.diags(is_low.astype(np.float64))
    keep_core = scipy.sparse.diags((~is_low).astype(np.float64))
    R_low_only = scipy.sparse.csr_matrix(R_csr @ keep_low)
    R_core_only = scipy.sparse.csr_matrix(R_csr @ keep_core)
    R_low_only.eliminate_zeros()
    R_core_only.eliminate_zeros()
    return {
        "heavy": heavy,
        "R_core_dense_cols": R_core,
        "R_low_only": R_low_only,
        "R_core_only": R_core_only,
    }


def _low_degree_split(
    R: scipy.sparse.csc_matrix,
    pinned: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Find the low-degree columns of R and the rows that couple many of them.

    S_L = D^{-1} + R_L^T Δ_L^{-1} R_L couples two columns exactly when they share an
    eliminated row. Low-degree columns (epigraph slacks, bound-only variables) share
    few rows, so their block of S_L is diagonal or nearly so and can be eliminated
    cheaply, leaving a dense factorization of the core alone. A row that touches
    many of them (a budget over thousands of slacks) would make their block dense,
    so it is kept explicit instead. The split applies when low-degree columns are at
    least a tenth of the columns (and 32 or more) and at most ``COUPLING_ROWS_MAX``
    rows need keeping explicit.

    Parameters
    ----------
     R : scipy.sparse.csc_matrix
        The rest columns, of shape (p, r).
     pinned : npt.NDArray[np.bool_] | None
        Rest columns a quadratic objective couples; never low-degree.

    Returns
    -------
     low : npt.NDArray[np.intp]
        The low-degree column indices; empty when the split does not apply.
     coupling_rows : npt.NDArray[np.intp]
        The rows to keep explicit; empty when the split does not apply.

    """
    none = np.empty(0, dtype=np.intp)
    r = int(R.shape[1])
    degree = np.diff(R.indptr)
    is_low = degree <= LOW_DEGREE_MAX
    if pinned is not None:
        is_low &= ~pinned
    low = np.flatnonzero(is_low).astype(np.intp)
    if low.size < max(32, r // 10) or low.size == r:
        return none, none
    per_row = np.diff(scipy.sparse.csr_matrix(R[:, low]).indptr)
    coupling_rows = np.flatnonzero(per_row > COUPLING_ROW_LOW_COLUMNS).astype(np.intp)
    if coupling_rows.size > COUPLING_ROWS_MAX:
        return none, none
    return low, coupling_rows


def _dense_rows(R: scipy.sparse.csc_matrix) -> npt.NDArray[np.intp]:
    """Find the rows of R that would fill a large S_L if eliminated into it.

    Applies only when R has more than ``DENSE_FACTOR_MAX`` columns, so that S_L is
    factored sparsely; a smaller S_L is factored densely and its fill costs
    nothing. A row is dense when it touches more than ``DENSE_ROW_FRACTION`` of
    the columns. When more than ``COUPLING_ROWS_MAX`` rows qualify, none is
    returned: the explicit block would then be too big to factor densely.

    Parameters
    ----------
     R : scipy.sparse.csc_matrix
        The rest columns, of shape (p, r).

    Returns
    -------
     dense_rows : npt.NDArray[np.intp]
        The rows to keep explicit, possibly none.

    """
    none = np.empty(0, dtype=np.intp)
    r = int(R.shape[1])
    if r <= DENSE_FACTOR_MAX:
        return none
    degree = np.diff(scipy.sparse.csr_matrix(R).indptr)
    dense = np.flatnonzero(degree > DENSE_ROW_FRACTION * r).astype(np.intp)
    if dense.size > COUPLING_ROWS_MAX:
        return none
    return dense


def _projection_rows(
    R: scipy.sparse.spmatrix,
    w: npt.NDArray[np.float64],
    delta: npt.NDArray[np.float64],
    coupling_rows: npt.NDArray[np.intp],
) -> npt.NDArray[np.intp] | None:
    """Return the explicit rows of ``_ProjectionInverse``, or ``None`` when it does not apply.

    It applies to a tall R, more rows than ``DENSE_FACTOR_MAX`` and at least
    ``PROJECTION_MIN_ASPECT`` times its columns, at most ``PROJECTION_MAX_COLUMNS``
    of them, whose dense copy fits in
    ``PROJECTION_MAX_ENTRIES``: exactly where the row space would form a p × p
    matrix (issue #128). Rows without a slack (Δ_i = 0) and the coupling rows are
    kept explicit, at most min(p / 2, ``DENSE_FACTOR_MAX``) of them, and the
    others must still outnumber the columns.

    Parameters
    ----------
     R : scipy.sparse.spmatrix
        The rest columns, of shape (p, r).
     w : npt.NDArray[np.float64]
        Their weights.
     delta : npt.NDArray[np.float64]
        The slack weights Δ.
     coupling_rows : npt.NDArray[np.intp]
        Rows that the column analysis keeps explicit.

    Returns
    -------
     explicit : npt.NDArray[np.intp] | None
        The explicit rows, possibly none; ``None`` when the form does not apply.

    """
    p, r = (int(k) for k in R.shape)
    if not (
        p > DENSE_FACTOR_MAX
        and 0 < r <= PROJECTION_MAX_COLUMNS
        and PROJECTION_MIN_ASPECT * r <= p
        and p * r <= PROJECTION_MAX_ENTRIES
        and bool(np.all(w > 0.0))
    ):
        return None
    explicit = delta <= 0.0
    explicit[coupling_rows] = True
    count = int(np.count_nonzero(explicit))
    if count > min(p // 2, DENSE_FACTOR_MAX) or p - count < r:
        return None
    return np.flatnonzero(explicit).astype(np.intp)


class _ProjectionInverse:
    """Invert a tall M = Δ + R W R^T through an orthonormal basis of its update.

    Split the rows into S, with Δ_S > 0, and a few explicit rows E (no slack, or
    coupling rows). With B = Δ_S^{-1/2} R_S W^{1/2}, of shape |S| × r, the block
    M_SS = Δ_S^{1/2} (I + B B^T) Δ_S^{1/2}, and the thin QR factorization B = Q U and
    the SVD U = V Σ V_t^T give, with Q_V = Q V orthonormal,
       M_SS^{-1} = Δ_S^{-1/2} [(I - Q_V Q_V^T) + Q_V diag(1 / (1 + σ^2)) Q_V^T] Δ_S^{-1/2}.
    It is the Woodbury identity, but the large directions of the update are removed
    by an orthogonal projection, applied twice (re-orthogonalization), and their
    small remainder 1 / (1 + σ^2) is applied separately rather than as
    1 - σ^2 / (1 + σ^2); so the error does not grow with the update's weight. That
    weight can be enormous: along an infeasibility certificate the merged weight of
    a free variable's halves reached 1e13 while every Δ_i was about 6e-7, and a
    Woodbury elimination left a relative residual above 1 where this form keeps it
    at rounding (issue #128).
    The explicit rows enter through the same factors, again without a difference
    of large terms:
       W R_S^T M_SS^{-1} = W^{1/2} V_t diag(σ / (1 + σ^2)) Q_V^T Δ_S^{-1/2} =: K,
       C = Δ_E + R_E W^{1/2} V_t diag(1 / (1 + σ^2)) V_t^T W^{1/2} R_E^T,
    the Schur complement of M_SS (by the Woodbury identity), and then
       z_E = C^{-1} (h_E - R_E K h_S),   z_S = M_SS^{-1} h_S - K^T R_E^T z_E.
    It costs O(p r^2 + |E| r^2 + |E|^3) to prepare and O(p r) per solve, against the
    row space's p × p matrix.

    Parameters
    ----------
     R : scipy.sparse.spmatrix
        The rest columns, of shape (p, r).
     w : npt.NDArray[np.float64]
        Their weights W, of length r, positive.
     delta : npt.NDArray[np.float64]
        The slack weights Δ, of length p, positive off ``explicit``.
     explicit : npt.NDArray[np.intp]
        The rows E kept explicit (``_projection_rows``).

    Raises
    ------
     np.linalg.LinAlgError
        Propagated from ``_factor_spd`` when C cannot be factored.

    """

    def __init__(
        self,
        R: scipy.sparse.spmatrix,
        w: npt.NDArray[np.float64],
        delta: npt.NDArray[np.float64],
        explicit: npt.NDArray[np.intp],
    ) -> None:
        p = int(R.shape[0])
        rows = np.ones(p, dtype=bool)
        rows[explicit] = False
        self._S = np.flatnonzero(rows)
        self._E = explicit
        R_csr = scipy.sparse.csr_matrix(R)
        self._root = np.sqrt(delta[self._S])
        self._w_root = np.sqrt(w)
        B = np.asarray(R_csr[self._S].toarray(), dtype=np.float64)
        B *= self._w_root[None, :]
        B /= self._root[:, None]
        Q, U = np.linalg.qr(B)
        V, sigma, Vh = np.linalg.svd(U)
        self._basis = Q @ V
        self._keep = 1.0 / (1.0 + sigma * sigma)
        self._mix = sigma * self._keep
        self._Vt = Vh.T
        self._R_E = R_csr[explicit]
        self._solve_C: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
        if explicit.size:
            F = np.asarray(self._R_E @ (self._w_root[:, None] * self._Vt))
            C = (F * self._keep) @ F.T
            C = 0.5 * (C + C.T)
            C[np.diag_indices_from(C)] += delta[explicit]
            self._solve_C = _factor_spd(C)

    def _solve_S(
        self, h: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return M_SS^{-1} h and Q_V^T Δ_S^{-1/2} h.

        Parameters
        ----------
         h : npt.NDArray[np.float64]
            A vector of length |S|, or a (|S|, j) block.

        Returns
        -------
         z : npt.NDArray[np.float64]
            M_SS^{-1} h.
         a : npt.NDArray[np.float64]
            The coordinates of Δ_S^{-1/2} h in the basis Q_V.

        """
        v = _scale_rows(1.0 / self._root, h)
        Q = self._basis
        a = Q.T @ v
        # (I - Q Q^T) v twice: one pass leaves rounding of order ε |v| in range(Q),
        # which M multiplies by its largest eigenvalue; the second leaves ε times
        # the complement's own size, small when v lies mostly in range(Q).
        rest = v - Q @ a
        rest = rest - Q @ (Q.T @ rest)
        z = _scale_rows(1.0 / self._root, rest + Q @ _scale_rows(self._keep, a))
        return z, a

    def __call__(self, rhs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Apply M^{-1}.

        Parameters
        ----------
         rhs : npt.NDArray[np.float64]
            A vector of length p, or a (p, j) block.

        Returns
        -------
         z : npt.NDArray[np.float64]
            M^{-1} rhs, shaped like ``rhs``.

        """
        S, E = self._S, self._E
        z_S, a = self._solve_S(rhs[S])
        z = np.empty_like(rhs)
        if E.size:
            # K h_S = W^{1/2} V_t diag(σ / (1 + σ^2)) a.
            t = _scale_rows(self._w_root, self._Vt @ _scale_rows(self._mix, a))
            z_E = self._solve_C(rhs[E] - np.asarray(self._R_E @ t))
            # K^T y = Δ_S^{-1/2} Q_V diag(σ / (1 + σ^2)) V_t^T W^{1/2} y.
            y = _scale_rows(self._w_root, np.asarray(self._R_E.T @ z_E))
            back = self._basis @ _scale_rows(self._mix, self._Vt.T @ y)
            z_S = z_S - _scale_rows(1.0 / self._root, back)
            z[E] = z_E
        z[S] = z_S
        return z


def _block_inverse(K: scipy.sparse.spmatrix) -> scipy.sparse.csr_matrix | None:
    """Invert a symmetric positive definite K block by block, when that is cheap.

    The blocks are the connected components of K's sparsity pattern, so K^{-1} has
    the same block structure: a diagonal K gives a diagonal inverse, and a P coupling
    a few columns at a time gives small dense blocks. Components of equal size are
    inverted together, through one batched Cholesky factorization.

    Parameters
    ----------
     K : scipy.sparse.spmatrix
        The SPD matrix, of order r.

    Returns
    -------
     K_inv : scipy.sparse.csr_matrix | None
        K^{-1}, or ``None`` when a component has more than ``DENSE_FACTOR_MAX``
        columns or the blocks together hold more than r + DENSE_FACTOR_MAX^2
        entries: the inverse would then be a large dense matrix.

    Raises
    ------
     np.linalg.LinAlgError
        When a block is not positive definite.

    """
    K_csr = scipy.sparse.csr_matrix(K)
    r = int(K_csr.shape[0])
    num, label = scipy.sparse.csgraph.connected_components(K_csr, directed=False)
    size = np.bincount(label, minlength=num)
    if size.size and (
        int(size.max()) > DENSE_FACTOR_MAX or int(size @ size) > r + DENSE_FACTOR_MAX**2
    ):
        return None
    order = np.argsort(label, kind="stable")
    start = np.concatenate([[0], np.cumsum(size)])
    rows: list[npt.NDArray[np.intp]] = []
    cols: list[npt.NDArray[np.intp]] = []
    vals: list[npt.NDArray[np.float64]] = []
    for b in np.unique(size):
        comps = np.flatnonzero(size == b)
        # members[i, j]: the j-th column of the i-th component of size b.
        members = order[start[comps][:, None] + np.arange(b)[None, :]]
        if b == 1:
            diag = K_csr.diagonal()[members[:, 0]]
            if not np.all(diag > 0.0):
                raise np.linalg.LinAlgError("Block inverse: nonpositive pivot.")
            rows.append(members[:, 0])
            cols.append(members[:, 0])
            vals.append(1.0 / diag)
            continue
        blocks = np.stack(
            [K_csr[idx][:, idx].toarray() for idx in members]
        )  # (k, b, b)
        chol = np.linalg.cholesky(blocks)
        eye = np.broadcast_to(np.eye(b), blocks.shape)
        inv_chol = np.linalg.solve(chol, eye)  # L^{-1}
        inv = np.matmul(np.swapaxes(inv_chol, 1, 2), inv_chol)  # L^{-T} L^{-1}
        rows.append(np.repeat(members, b, axis=1).ravel())
        cols.append(np.tile(members, (1, b)).ravel())
        vals.append(inv.ravel())
    return scipy.sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(r, r),
    )


def _factor_spd(
    matrix: scipy.sparse.spmatrix | npt.NDArray[np.float64],
) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
    """Factor a symmetric positive definite matrix and return its solve.

    Factors densely by Cholesky when the matrix has order at most
    ``DENSE_FACTOR_MAX`` or fill above ``DENSE_FACTOR_DENSITY``, and by SuperLU
    (symmetric mode, minimum-degree ordering on A + A^T, diagonal pivots) otherwise.
    When a factorization fails, as it does when the matrix is singular to working
    precision (a rank-deficient A), it is retried with the diagonal shifts in
    ``_REGULARIZATION_SHIFTS``; the caller's refinement against the unshifted matrix
    removes the shift's bias.

    Parameters
    ----------
     matrix : scipy.sparse.spmatrix | npt.NDArray[np.float64]
        The matrix, of order k; a dense array is factored densely.

    Returns
    -------
     solve : Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
        Applies the (possibly shifted) inverse to a vector or a (k, j) block.

    Raises
    ------
     np.linalg.LinAlgError
        When every shift fails.

    """
    k = int(matrix.shape[0])
    dense_matrix: npt.NDArray[np.float64] | None = None
    if isinstance(matrix, np.ndarray):
        dense_matrix = np.asarray(matrix, dtype=np.float64)
        diag = np.diagonal(dense_matrix)
    else:
        diag = matrix.diagonal()
        if k <= DENSE_FACTOR_MAX or matrix.nnz > DENSE_FACTOR_DENSITY * k * k:
            dense_matrix = np.asarray(matrix.toarray(), dtype=np.float64)
    scale = max(1.0, float(np.max(np.abs(diag)))) if k else 1.0
    # One finiteness check here, so the factor and every solve with it can skip
    # SciPy's: its check of each right-hand-side block cost a tenth of a QP-HSD
    # run on RadOptLIB rt-qp-0062 (issue #66).
    if dense_matrix is not None and not np.all(np.isfinite(dense_matrix)):
        raise np.linalg.LinAlgError("Normal equations are not finite.")
    for shift in _REGULARIZATION_SHIFTS:
        try:
            if dense_matrix is not None:
                if shift == 0.0:
                    shifted = dense_matrix.copy()
                else:
                    shifted = dense_matrix.copy()
                    shifted[np.diag_indices(k)] += shift * scale
                factor = scipy.linalg.cho_factor(
                    shifted, lower=True, overwrite_a=True, check_finite=False
                )
                return _DenseCholesky(factor)
            shifted_sparse = scipy.sparse.csc_matrix(
                matrix + shift * scale * scipy.sparse.identity(k)
            )
            lu = scipy.sparse.linalg.splu(
                shifted_sparse,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )

            def sparse_solve(
                rhs: npt.NDArray[np.float64],
                lu: Any = lu,
            ) -> npt.NDArray[np.float64]:
                return np.asarray(lu.solve(rhs), dtype=np.float64)

            return sparse_solve
        except (np.linalg.LinAlgError, RuntimeError):
            continue
    raise np.linalg.LinAlgError(
        f"Normal equations of order {k} could not be factored, even with a diagonal "
        f"shift of {_REGULARIZATION_SHIFTS[-1]:g} times their largest entry."
    )


class _DenseCholesky:
    """A dense Cholesky factor L L^T of an SPD matrix S, applied as S^{-1}.

    Parameters
    ----------
     factor : tuple[npt.NDArray[np.float64], bool]
        ``scipy.linalg.cho_factor``'s output, lower triangular.

    """

    def __init__(self, factor: tuple[npt.NDArray[np.float64], bool]) -> None:
        self._factor = factor

    def __call__(self, rhs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Apply S^{-1} to a vector or block.

        Parameters
        ----------
         rhs : npt.NDArray[np.float64]
            Vector of length k or (k, j) block.

        Returns
        -------
         z : npt.NDArray[np.float64]
            S^{-1} rhs.

        """
        return np.asarray(
            scipy.linalg.cho_solve(self._factor, rhs, check_finite=False),
            dtype=np.float64,
        )

    def quad_form(
        self, B: npt.NDArray[np.float64] | scipy.sparse.spmatrix
    ) -> npt.NDArray[np.float64]:
        """Return B^T S^{-1} B = (L^{-1} B)^T (L^{-1} B): one triangular solve.

        Parameters
        ----------
         B : npt.NDArray[np.float64] | scipy.sparse.spmatrix
            The (k, j) block, densified when sparse.

        Returns
        -------
         G : npt.NDArray[np.float64]
            The (j, j) product.

        """
        B_dense: npt.NDArray[np.float64] = np.asarray(
            B.toarray() if scipy.sparse.issparse(B) else B,  # type: ignore[union-attr]
            dtype=np.float64,
        )
        W = scipy.linalg.solve_triangular(
            self._factor[0], B_dense, lower=True, check_finite=False
        )
        return np.asarray(W.T @ W, dtype=np.float64)


def _quad_form(
    solve: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    B: scipy.sparse.spmatrix,
) -> npt.NDArray[np.float64]:
    """Return B^T S^{-1} B for a factored S, through its ``quad_form`` if it has one.

    Parameters
    ----------
     solve : Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
        Applies S^{-1}, as returned by ``_factor_spd`` or
        ``_factor_spd_partitioned``.
     B : scipy.sparse.spmatrix
        The (k, j) block.

    Returns
    -------
     G : npt.NDArray[np.float64]
        The (j, j) product.

    """
    quad_form = getattr(solve, "quad_form", None)
    if quad_form is not None:
        return np.asarray(quad_form(B), dtype=np.float64)
    return np.asarray(B.T @ solve(np.asarray(B.toarray())), dtype=np.float64)


class _PartitionedFactor:
    """S^{-1} for S = [S_ll S_lc; S_cl S_cc] with a diagonal low block.

    Built by ``_factor_spd_partitioned``; see there for the solve.

    """

    def __init__(
        self,
        low: npt.NDArray[np.intp],
        core: npt.NDArray[np.intp],
        inv_ll: npt.NDArray[np.float64],
        S_cl: scipy.sparse.csr_matrix,
        solve_cc: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    ) -> None:
        self._low = low
        self._core = core
        self._inv_ll = inv_ll
        self._S_cl = S_cl
        self._solve_cc = solve_cc

    def __call__(self, rhs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Apply S^{-1} to a vector or block.

        Parameters
        ----------
         rhs : npt.NDArray[np.float64]
            Vector of length k or (k, j) block.

        Returns
        -------
         z : npt.NDArray[np.float64]
            S^{-1} rhs.

        """
        low, core, S_cl = self._low, self._core, self._S_cl
        f = rhs[low]
        g = rhs[core]
        b = self._solve_cc(g - np.asarray(S_cl @ _scale_rows(self._inv_ll, f)))
        a = _scale_rows(self._inv_ll, f - np.asarray(S_cl.T @ b))
        z = np.empty_like(rhs)
        z[low] = a
        z[core] = b
        return z

    def quad_form(self, B: scipy.sparse.spmatrix) -> npt.NDArray[np.float64]:
        """Return B^T S^{-1} B without solving with S column by column.

        With B split into its low rows B_l and core rows B_c, and the core's
        Schur complement Σ = S_cc - S_cl D^{-1} S_lc (D the diagonal low block),
           B^T S^{-1} B = B_l^T D^{-1} B_l + Y^T Σ^{-1} Y,   Y = B_c - S_cl D^{-1} B_l,
        and with a dense Cholesky factor of Σ the last term is one triangular solve
        and a symmetric product. On RadOptLIB rt-qp-0062 this replaced a solve with
        S on 2,000 dense columns of length 8,665 (issue #66).

        Parameters
        ----------
         B : scipy.sparse.spmatrix
            The (k, j) block.

        Returns
        -------
         G : npt.NDArray[np.float64]
            The (j, j) product.

        """
        B_csr = scipy.sparse.csr_matrix(B)
        B_l = B_csr[self._low]
        B_c = B_csr[self._core]
        scaled_l = scipy.sparse.diags(self._inv_ll) @ B_l
        low_part = np.asarray((B_l.T @ scaled_l).toarray())
        Y = np.asarray(B_c.toarray()) - np.asarray((self._S_cl @ scaled_l).toarray())
        quad_form = getattr(self._solve_cc, "quad_form", None)
        core_part = quad_form(Y) if quad_form is not None else Y.T @ self._solve_cc(Y)
        return np.asarray(low_part + core_part, dtype=np.float64)


def _factor_spd_partitioned(
    matrix: scipy.sparse.csc_matrix,
    low: npt.NDArray[np.intp],
    core_addition: npt.NDArray[np.float64] | None = None,
) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
    """Factor an SPD matrix by eliminating a sparse block first.

    With the indices split into ``low`` (l) and the rest, the core (c),
       S = [ S_ll  S_lc ]
           [ S_cl  S_cc ],
    the low block is factored on its own (a diagonal, by division; otherwise by
    ``_factor_spd``), and the core through its Schur complement
       S_cc - S_cl S_ll^{-1} S_lc,
    which is SPD and of the core's order. A solve is then
       b = Schur^{-1} (g - S_cl S_ll^{-1} f),   a = S_ll^{-1} (f - S_lc b)
    for the right-hand side (f, g). When the low block is diagonal (the usual case:
    ``_low_degree_split`` keeps the rows that would couple it explicit), the Schur
    complement costs one sparse product.

    Parameters
    ----------
     matrix : scipy.sparse.csc_matrix
        The SPD matrix, of order k.
     low : npt.NDArray[np.intp]
        The indices to eliminate first.
     core_addition : npt.NDArray[np.float64] | None
        A dense term added to the core block S_cc, of the core's order in
        ascending index order: the matrix factored is ``matrix`` plus this term
        on the core. ``None`` for none.

    Returns
    -------
     solve : Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
        Applies the inverse to a vector or a (k, j) block.

    Raises
    ------
     np.linalg.LinAlgError
        Propagated from ``_factor_spd``, or when the diagonal low block has a
        nonpositive entry.

    """
    k = int(matrix.shape[0])
    is_low = np.zeros(k, dtype=bool)
    is_low[low] = True
    core = np.flatnonzero(~is_low)
    S = scipy.sparse.csr_matrix(matrix)
    S_ll = scipy.sparse.csc_matrix(S[low][:, low])
    S_cl = scipy.sparse.csr_matrix(S[core][:, low])
    S_cc = S[core][:, core]
    d_ll = S_ll.diagonal()
    diagonal = S_ll.nnz == np.count_nonzero(d_ll)
    solve_ll: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
    if diagonal:
        if not np.all(d_ll > 0.0):
            raise np.linalg.LinAlgError("Low-degree block has a nonpositive pivot.")
        inv_ll = 1.0 / d_ll
        solve_ll = lambda rhs: _scale_rows(inv_ll, rhs)  # noqa: E731
        schur = S_cc - S_cl @ (scipy.sparse.diags(inv_ll) @ S_cl.T)
    else:
        solve_ll = _factor_spd(S_ll)
        X = solve_ll(np.asarray(S_cl.T.toarray()))
        schur = S_cc.toarray() - np.asarray(S_cl @ X)
    if core.size == 0:
        return solve_ll
    if core_addition is not None:
        dense_schur = schur if isinstance(schur, np.ndarray) else schur.toarray()
        schur = dense_schur + core_addition
    solve_cc = _factor_spd(schur)
    if diagonal:
        return _PartitionedFactor(low, core, inv_ll, S_cl, solve_cc)

    def partitioned(rhs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        f = rhs[low]
        g = rhs[core]
        b = solve_cc(g - np.asarray(S_cl @ solve_ll(f)))
        a = solve_ll(f - np.asarray(S_cl.T @ b))
        z = np.empty_like(rhs)
        z[low] = a
        z[core] = b
        return z

    return partitioned


class _NormalEquations:
    """The factored normal equations M = A diag(d) A^T at one iterate.

    Parameters
    ----------
     structure : _ColumnStructure
        The analysis of A.
     A : scipy.sparse.csr_matrix
        The equality matrix, of shape (p, n).
     d : npt.NDArray[np.float64]
        The diagonal of W^2, of length n, all positive.
     quadratic : _RestQuadratic | None
        With a quadratic objective, the column weight is K^{-1}, K = W^{-2} + P,
        rather than W^2, so M = A K^{-1} A^T. P lives on rest columns only (see
        ``_ColumnStructure.from_matrix``), so in the formulas below the rest
        columns' weight diag(1 / w) becomes diag(1 / w) + P_R. K itself is never
        factored: ``augmented_solve`` carries the step in the column space through
        the same factorizations (issue #103).

    Raises
    ------
     np.linalg.LinAlgError
        Propagated from ``_factor_spd``.

    """

    def __init__(
        self,
        structure: _ColumnStructure,
        A: scipy.sparse.csr_matrix,
        d: npt.NDArray[np.float64],
        quadratic: _RestQuadratic | None = None,
    ) -> None:
        self._A = A
        self._d = d
        self._quadratic = quadratic
        # Solves the reduced augmented system  Δ z + R t = h,  K_R t - R^T z = g
        # for (z, t); set only with a quadratic objective (see ``augmented_solve``).
        self._reduced: (
            Callable[
                [npt.NDArray[np.float64], npt.NDArray[np.float64]],
                tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
            ]
            | None
        ) = None
        p = int(A.shape[0])
        valid = structure.group >= 0
        # ``np.bincount`` returns int64 for empty input, so cast both sums.
        w = np.bincount(
            structure.group[valid],
            weights=(structure.scale2 * d)[valid],
            minlength=structure.num_merged,
        ).astype(np.float64, copy=False)
        delta = np.bincount(
            structure.singleton_row,
            weights=w[structure.singleton] * structure.singleton_value2,
            minlength=p,
        ).astype(np.float64, copy=False)
        w_rest = w[structure.rest]
        R = structure.R
        self._approx: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
        # (R W R^T)_ii: how strongly each row couples through the merged columns.
        coupling = np.asarray(R.multiply(R) @ w_rest).ravel()
        loose = (delta > 0.0) & (delta >= LOOSE_RATIO * coupling)
        loose[structure.coupling_rows] = False
        L = np.flatnonzero(loose)
        T = np.flatnonzero(~loose)
        self.num_tight = int(T.size)
        P_R = None if quadratic is None else quadratic.P_R
        row_space = L.size == 0 or T.size > min(p // 2, DENSE_FACTOR_MAX)
        explicit = (
            _projection_rows(R, w_rest, delta, structure.coupling_rows)
            if row_space and P_R is None
            else None
        )
        if explicit is not None:
            self._approx = _ProjectionInverse(R, w_rest, delta, explicit)
            self.space = "projection"
            return
        if row_space:
            # Row space: few rows can be eliminated through their slacks.
            # The rest columns weigh in through K_R^{-1}: W for an LP, and with a
            # quadratic objective (diag(1 / w) + P_R)^{-1}, formed block by block.
            K_inv: scipy.sparse.csr_matrix | None = None
            if P_R is not None:
                K_R = scipy.sparse.diags(1.0 / w_rest) + P_R
                K_inv = _block_inverse(K_R)
                if K_inv is None:
                    # P couples many columns at once: M is dense anyway.
                    solve_K = _factor_spd(scipy.sparse.csc_matrix(K_R))
                    RK = np.asarray(R @ solve_K(np.asarray(R.T.toarray())))
                    M_dense = np.diag(delta) + RK
                    solve_M = _factor_spd(
                        scipy.sparse.csc_matrix(0.5 * (M_dense + M_dense.T))
                    )
                    self._approx = solve_M

                    def row_reduced(
                        h: npt.NDArray[np.float64], g: npt.NDArray[np.float64]
                    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
                        # t = K_R^{-1} (R^T z + g), so M z = h - R K_R^{-1} g.
                        z = solve_M(h - np.asarray(R @ solve_K(g)))
                        return z, solve_K(np.asarray(R.T @ z) + g)

                    self._reduced = row_reduced
                    self.space = "row"
                    return
                K_inv = 0.5 * (K_inv + K_inv.T)
            if R.nnz > DENSE_FACTOR_DENSITY * R.shape[0] * R.shape[1]:
                # A dense R (a dense A given to an LP, issue #113): one BLAS product.
                # SciPy's sparse product is single-threaded scalar code, 15 times
                # slower than the dense solve it replaces at p = 1000, and the
                # factorization below is dense at this fill anyway.
                R_dense = np.asarray(R.toarray(), dtype=np.float64)
                if K_inv is None:
                    M_dense = (R_dense * w_rest) @ R_dense.T
                else:
                    M_dense = R_dense @ np.asarray(K_inv @ R_dense.T)
                    M_dense = 0.5 * (M_dense + M_dense.T)
                M_dense[np.diag_indices_from(M_dense)] += delta
                self._approx = _factor_spd(M_dense)
            else:
                weight = scipy.sparse.diags(w_rest) if K_inv is None else K_inv
                M = scipy.sparse.csc_matrix(
                    scipy.sparse.diags(delta) + R @ (weight @ R.T)
                )
                if structure.low.size == 0 and structure.coupling_rows.size:
                    # Dense rows (``_dense_rows``) fill M's factor across all its
                    # rows; eliminating the others first leaves them a Schur
                    # complement of their own small order. On the media plan at
                    # 20,000 placements this replaced SuperLU factorizations of
                    # 9-16 s with ones well under a second (issue #121).
                    others = np.ones(p, dtype=bool)
                    others[structure.coupling_rows] = False
                    self._approx = _factor_spd_partitioned(M, np.flatnonzero(others))
                else:
                    self._approx = _factor_spd(M)
            if K_inv is not None:
                solve_rows = self._approx
                K_inv_csr = K_inv

                def block_reduced(
                    h: npt.NDArray[np.float64], g: npt.NDArray[np.float64]
                ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
                    # t = K_R^{-1} (R^T z + g), so M z = h - R K_R^{-1} g; with
                    # K_R^{-1} formed (issue #122), both are products.
                    z = solve_rows(h - np.asarray(R @ (K_inv_csr @ g)))
                    return z, np.asarray(K_inv_csr @ (np.asarray(R.T @ z) + g))

                self._reduced = block_reduced
            self.space = "row"
            return
        self.space = "split"
        R_csr = scipy.sparse.csr_matrix(R)
        R_L = R_csr[L]
        R_T = R_csr[T]
        delta_L_inv = 1.0 / delta[L]
        delta_T = delta[T]
        r = int(R.shape[1])
        if r == 0:
            # No coupling columns: M is diagonal on L, and on T it is Δ_T alone.
            solve_C = _factor_spd(scipy.sparse.diags(delta_T))

            def diagonal(rhs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
                z = np.empty_like(rhs)
                z[L] = _scale_rows(delta_L_inv, rhs[L])
                if T.size:
                    z[T] = solve_C(rhs[T])
                return z

            self._approx = diagonal

            def diagonal_reduced(
                h: npt.NDArray[np.float64], g: npt.NDArray[np.float64]
            ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
                return diagonal(h), np.zeros(0)

            self._reduced = diagonal_reduced
            return
        core_addition: npt.NDArray[np.float64] | None = None
        if structure.R_core_dense_cols is not None and structure.low.size:
            # Heavy rows R_h = H_c + H_l (core and low columns): H_c^T Δ^{-1} H_c is
            # one dense product on the core; the rest of their contribution,
            # R_h^T Δ^{-1} H_l + H_l^T Δ^{-1} H_c, stays sparse with the light rows'.
            heavy_L = structure.heavy[L]
            L_light, L_heavy = L[~heavy_L], L[heavy_L]
            inv_light = 1.0 / delta[L_light]
            inv_heavy = 1.0 / delta[L_heavy]
            R_light = R_csr[L_light]
            S_L = scipy.sparse.diags(1.0 / w_rest) + R_light.T @ (
                scipy.sparse.diags(inv_light) @ R_light
            )
            if L_heavy.size:
                assert structure.R_low_only is not None
                assert structure.R_core_only is not None
                H_l = structure.R_low_only[L_heavy]
                H_l_scaled = scipy.sparse.diags(inv_heavy) @ H_l
                S_L = (
                    S_L
                    + R_csr[L_heavy].T @ H_l_scaled
                    + H_l_scaled.T @ structure.R_core_only[L_heavy]
                )
                H_c = structure.R_core_dense_cols[L_heavy].toarray()
                H_c *= np.sqrt(inv_heavy)[:, None]
                core_addition = H_c.T @ H_c
        else:
            S_L = scipy.sparse.diags(1.0 / w_rest) + R_L.T @ (
                scipy.sparse.diags(delta_L_inv) @ R_L
            )
        if P_R is not None:
            S_L = S_L + P_R
        S_L_csc = scipy.sparse.csc_matrix(S_L)
        solve_S = (
            _factor_spd_partitioned(S_L_csc, structure.low, core_addition)
            if structure.low.size
            else _factor_spd(S_L_csc)
        )
        has_tight = T.size > 0
        if has_tight:
            C = _quad_form(solve_S, R_T.T)  # R_T S_L^{-1} R_T^T
            C = 0.5 * (C + C.T)
            C[np.diag_indices_from(C)] += delta_T
            solve_C = _factor_spd(C)

        def split_reduced(
            rhs: npt.NDArray[np.float64], g: npt.NDArray[np.float64] | None
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            # With t = W R^T z, M z = rhs reads Δ z + R t = rhs, R^T z = W^{-1} t.
            # Eliminating the loose rows, z_L = Δ_L^{-1} (rhs_L - R_L t), leaves
            #   Δ_T z_T + R_T t = rhs_T,   S_L t = R_T^T z_T + R_L^T Δ_L^{-1} rhs_L,
            # and eliminating t, C z_T = rhs_T - R_T S_L^{-1} R_L^T Δ_L^{-1} rhs_L.
            # A column right-hand side g (W^{-1} t - R^T z = g) adds g to the
            # second equation's right side.
            g_L = np.asarray(R_L.T @ _scale_rows(delta_L_inv, rhs[L]))
            if g is not None:
                g_L = g_L + g
            h0 = solve_S(g_L)
            z = np.empty_like(rhs)
            if has_tight:
                z_T = solve_C(rhs[T] - np.asarray(R_T @ h0))
                t = h0 + solve_S(np.asarray(R_T.T @ z_T))
                z[T] = z_T
            else:
                t = h0
            z[L] = _scale_rows(delta_L_inv, rhs[L] - np.asarray(R_L @ t))
            return z, t

        def split(rhs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            return split_reduced(rhs, None)[0]

        self._approx = split
        if quadratic is not None:
            self._reduced = split_reduced

    def approx_solve(self, rhs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Apply the factored inverse, without refinement.

        Callers refine at the level of the whole system they solve: refining each
        solve with M separately would correct each column differently along M's
        near-null directions, which the bordered HSD system needs to see
        consistently (see ``_SparseNonnegHsdEmbedding.kkt_solve``).

        Parameters
        ----------
         rhs : npt.NDArray[np.float64]
            Right-hand side, a vector of length p or a (p, j) block.

        Returns
        -------
         z : npt.NDArray[np.float64]
            The approximate solution, shaped like ``rhs``.

        """
        return self._approx(rhs)

    def apply(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Apply the true M = A diag(d) A^T to a vector or block.

        Parameters
        ----------
         z : npt.NDArray[np.float64]
            Vector of length p, or a (p, j) block.

        Returns
        -------
         Mz : npt.NDArray[np.float64]
            The product.

        """
        if self._quadratic is not None:
            raise NotImplementedError(
                "M = A K^{-1} A^T is not formed with a quadratic objective; "
                "use augmented_solve."
            )
        ATz = np.asarray(self._A.T @ z)
        return np.asarray(self._A @ _scale_rows(self._d, ATz))

    def augmented_solve(
        self,
        f: npt.NDArray[np.float64],
        e: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Solve K x - A^T z = f, A x = e approximately, without refinement.

        Only with a quadratic objective, K = W^{-2} + P. Off P's support S, K is
        diagonal, so x_j = d_j (a_j^T z + f_j) there; substituting into A x = e
        leaves, in rest-column coordinates, with t = x_S on S's columns and
        t = W R^T z on the other rest columns (whose f-part moves into h),
           Δ z + R t = h,   K_R t - R^T z = g,
        where h = e - A diag(d) f off S and g is f_S placed on S's rest columns:
        the split normal-equations elimination with a column right-hand side, so
        it runs through the factorizations of S_L and C that M already needs, and
        K_SS is never factored (issue #103).
        Off S, x is recomputed from z even on rest columns, where t would also
        give it: z_j-based values carry a relative error in each component, so a
        column near its bound (small d_j) gets a small, accurate Δx_j, whereas t
        carries the split elimination's absolute error. Taking every rest column
        from t left smaller residual norms but stalled at pres 1.7e-7 on two of
        six perturbed copies of RadOptLIB rt-qp-0062.

        Parameters
        ----------
         f : npt.NDArray[np.float64]
            Column right-hand side, of length n.
         e : npt.NDArray[np.float64]
            Row right-hand side, of length p.

        Returns
        -------
         x : npt.NDArray[np.float64]
            Of length n.
         z : npt.NDArray[np.float64]
            Of length p.

        """
        quadratic = self._quadratic
        assert quadratic is not None and self._reduced is not None
        A, d = self._A, self._d
        df = d * f
        df[quadratic.support] = 0.0
        g = np.zeros(quadratic.num_rest)
        g[quadratic.support_rest] = f[quadratic.support]
        z, t = self._reduced(e - np.asarray(A @ df).ravel(), g)
        x = d * (np.asarray(A.T @ z).ravel() + f)
        x[quadratic.support] = t[quadratic.support_rest]
        return x, z


class _QuadraticWeight:
    """The column weight K = W^{-2} + P of a QP at one iterate, factored.

    K is diagonal off P's support S, so K^{-1} is d = diag(W^2) there and
    (diag(1 / d_S) + P_SS)^{-1} on S, one dense Cholesky of order |S|.

    Parameters
    ----------
     P : scipy.sparse.csr_matrix
        The quadratic objective's matrix, of order n.
     support : npt.NDArray[np.intp]
        P's support S: the columns its nonzeros touch.
     d : npt.NDArray[np.float64]
        The diagonal of W^2, of length n.

    Raises
    ------
     np.linalg.LinAlgError
        Propagated from ``_factor_spd``.

    """

    def __init__(
        self,
        P: scipy.sparse.csr_matrix,
        support: npt.NDArray[np.intp],
        d: npt.NDArray[np.float64],
    ) -> None:
        self.P = P
        self.support = support
        self.d = d
        P_SS = scipy.sparse.csr_matrix(P[support][:, support])
        self._solve_S = _factor_spd(
            scipy.sparse.csc_matrix(scipy.sparse.diags(1.0 / d[support]) + P_SS)
        )

    def solve(self, v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Apply K^{-1} to a vector of length n or an (n, j) block.

        Parameters
        ----------
         v : npt.NDArray[np.float64]
            The vector or block.

        Returns
        -------
         z : npt.NDArray[np.float64]
            K^{-1} v.

        """
        z = _scale_rows(self.d, v)
        z[self.support] = self._solve_S(v[self.support])
        return z


@dataclass(frozen=True, eq=False)
class _RestQuadratic:
    """A quadratic objective's matrix P on the rest columns, found once per program.

    Fields
    ------
     P_R : scipy.sparse.csr_matrix
        P restricted to the rest columns, in their order, of order r.
     support : npt.NDArray[np.intp]
        P's support S: the columns of A its nonzeros touch. Every one is a rest
        column of its own (``_ColumnStructure.from_matrix`` pins them).
     support_rest : npt.NDArray[np.intp]
        For each column in ``support``, its index among the rest columns.
     num_rest : int
        Number r of rest columns.

    """

    P_R: scipy.sparse.csr_matrix
    support: npt.NDArray[np.intp]
    support_rest: npt.NDArray[np.intp]
    num_rest: int

    @staticmethod
    def from_structure(
        P: scipy.sparse.csr_matrix,
        support: npt.NDArray[np.intp],
        structure: _ColumnStructure,
    ) -> _RestQuadratic:
        """Restrict P to the rest columns and locate its support among them.

        Parameters
        ----------
         P : scipy.sparse.csr_matrix
            The quadratic objective's matrix, of order n.
         support : npt.NDArray[np.intp]
            P's support, sorted.
         structure : _ColumnStructure
            The analysis of A, built with P's support pinned.

        Returns
        -------
         quadratic : _RestQuadratic
            The restriction.

        """
        cols = structure.rest_columns
        position = np.full(int(P.shape[0]), -1, dtype=np.intp)
        position[cols] = np.arange(cols.size, dtype=np.intp)
        support_rest = position[support]
        assert np.all(support_rest >= 0), "P's support must be pinned rest columns."
        return _RestQuadratic(
            P_R=scipy.sparse.csr_matrix(P[cols][:, cols]),
            support=support,
            support_rest=support_rest,
            num_rest=int(cols.size),
        )


def _scale_rows(
    scale: npt.NDArray[np.float64], block: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Multiply the rows of a vector or block by ``scale``.

    Parameters
    ----------
     scale : npt.NDArray[np.float64]
        Row scales, of length k.
     block : npt.NDArray[np.float64]
        Vector of length k or (k, j) block.

    Returns
    -------
     scaled : npt.NDArray[np.float64]
        ``diag(scale) block``.

    """
    return scale * block if block.ndim == 1 else scale[:, None] * block


@dataclass(frozen=True, eq=False)
class _IterateFactors:
    """What the sparse embedding's Newton solves share at one iterate.

    Fields
    ------
     d : npt.NDArray[np.float64]
        The diagonal of W^2.
     u : npt.NDArray[np.float64] | None
        The border column A W^2 c + b; ``None`` for a QP with equality rows,
        whose step (``_kkt_solve_quadratic``) does not form the bordered system.
     v : npt.NDArray[np.float64] | None
        The border row b - A W^2 c; ``None`` when ``u`` is.
     omega : float | None
        The corner c^T W^2 c + κ / τ; ``None`` when ``u`` is.
     normal : _NormalEquations | None
        The factored normal equations; ``None`` without equality rows.
     z2 : npt.NDArray[np.float64]
        M^{-1} u, unrefined; for a QP with equality rows, the z-part of the
        augmented solve K x_2 - A^T z_2 = -c, A x_2 = b, which is the same vector.
     pivot : float
        The bordered system's pivot ω + v^T z_2.
     x2 : npt.NDArray[np.float64]
        K^{-1} (A^T z_2 - c), the x-part of the second solve.
     c_hat : npt.NDArray[np.float64]
        The gap row's gradient c + 2 P x / τ (c without a quadratic objective).
     quadratic : _QuadraticWeight | None
        The factored column weight K for a QP without equality rows, or ``None``
        (with equality rows K is never factored: see
        ``_NormalEquations.augmented_solve``).

    """

    d: npt.NDArray[np.float64]
    u: npt.NDArray[np.float64] | None
    v: npt.NDArray[np.float64] | None
    omega: float | None
    normal: _NormalEquations | None
    z2: npt.NDArray[np.float64]
    pivot: float
    x2: npt.NDArray[np.float64]
    c_hat: npt.NDArray[np.float64]
    quadratic: _QuadraticWeight | None

    def solve_k(self, v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Apply the column weight K^{-1} (W^2 without a quadratic objective).

        Parameters
        ----------
         v : npt.NDArray[np.float64]
            Vector of length n.

        Returns
        -------
         z : npt.NDArray[np.float64]
            K^{-1} v.

        """
        if self.quadratic is None:
            return self.d * v
        return self.quadratic.solve(v)


class _SparseNonnegHsdEmbedding(_HsdEmbedding):
    """HSD embedding of a nonnegative-orthant LP that keeps A sparse.

    Inherits the embedding, residuals, step length and certificates from
    ``_HsdEmbedding`` (which use A only through products, so they work on a sparse
    A), and overrides how A is stored and how the Newton system is solved: the
    normal equations are factored by eliminating the loose rows through their slacks
    (``_NormalEquations``), and each Newton step is refined against the true
    A W^2 A^T.
    ``HsdSolver`` chooses this class when every cone is ``Nonneg`` and the equality
    matrix is scipy sparse.

    Parameters
    ----------
     problem : Problem
        The program, with a ``LinearObjective``.
     cones : list[Cone]
        The cone blocks; every one must be ``Nonneg``, or the constructor raises
        ``ValueError``.

    """

    _supports_quadratic = True

    def __init__(
        self,
        problem: Problem,
        cones: list[Cone],
        quadratic: scipy.sparse.csr_matrix | None = None,
    ) -> None:
        if not all(isinstance(cone, Nonneg) for cone in cones):
            raise ValueError(
                "_SparseNonnegHsdEmbedding requires every cone to be Nonneg; got "
                + ", ".join(type(cone).__name__ for cone in cones)
                + "."
            )
        super().__init__(problem=problem, cones=cones, quadratic=quadratic)
        if not scipy.sparse.issparse(self._A):
            self._A = scipy.sparse.csr_matrix(self._A, dtype=np.float64)
        self._support: npt.NDArray[np.intp] | None = None
        pinned: npt.NDArray[np.bool_] | None = None
        if self._P is not None:
            self._P = scipy.sparse.csr_matrix(self._P)
            P_coo = self._P.tocoo()
            self._support = np.unique(np.concatenate([P_coo.row, P_coo.col])).astype(
                np.intp
            )
            pinned = np.zeros(problem.dimension, dtype=bool)
            pinned[self._support] = True
        self._structure: _ColumnStructure = _ColumnStructure.from_matrix(
            self._A, pinned
        )
        self._rest_quadratic: _RestQuadratic | None = None
        if self._P is not None and self._num_eq > 0:
            assert self._support is not None
            self._rest_quadratic = _RestQuadratic.from_structure(
                self._P, self._support, self._structure
            )

    def _store_equality_matrix(self, A: Any) -> Any:
        """Keep the equality matrix sparse, in CSR.

        Parameters
        ----------
         A : Any
            The equality matrix, dense or scipy sparse.

        Returns
        -------
         A : scipy.sparse.csr_matrix
            A as float64 CSR.

        """
        return scipy.sparse.csr_matrix(A, dtype=np.float64)

    def _iterate_factors(self) -> _IterateFactors:
        """Return the iterate's W^2, border and factored normal equations, cached.

        Everything here depends only on the iterate, so it is computed once per
        iterate (keyed on ``_version``) and shared by every solve at it: the Mehrotra
        predictor and corrector of one ``HsdSolver`` iteration factor once.

        Returns
        -------
         factors : _IterateFactors
            The cached factors.

        Raises
        ------
         ConeBoundaryError
            Propagated from ``Nonneg.prepare_w_squared`` when x or s is not strictly
            positive.
         np.linalg.LinAlgError
            When M cannot be factored or the pivot ω + v^T z_2 vanishes.

        """
        cache = self._kkt_cache
        if cache is not None and cache[0] == self._version:
            factors: _IterateFactors = cache[1]
            return factors
        x = self._x
        s = self._s
        tau = self._tau
        kappa = self._kappa
        assert x is not None and s is not None
        assert tau is not None and kappa is not None
        A = self._A
        b = self._b
        c = self._c
        d = np.concatenate(
            [
                cone.prepare_w_squared(x[sl], s[sl]).w_sq  # type: ignore[attr-defined]
                for cone, sl in zip(self._cones, self._cone_slices, strict=True)
            ]
        )
        if self._P is not None and self._num_eq > 0:
            factors = self._iterate_factors_quadratic(d)
            self._kkt_cache = (self._version, factors)
            return factors
        quadratic: _QuadraticWeight | None = None
        c_hat = c
        corner = 0.0
        if self._P is not None:
            # No equality rows: K is factored directly, on P's support.
            assert self._support is not None
            quadratic = _QuadraticWeight(self._P, self._support, d)
            Px = np.asarray(self._P @ x).ravel()
            # Linearizing the gap row's x^T P x / τ adds 2 P x / τ to its gradient
            # in x and -x^T P x / τ^2 in τ (the latter moved to the left side).
            c_hat = c + (2.0 / tau) * Px
            corner = float(x @ Px) / tau**2
        Kc = d * c if quadratic is None else quadratic.solve(c)
        Kc_hat = Kc if quadratic is None else quadratic.solve(c_hat)
        u = np.asarray(A @ Kc).ravel() + b
        v = b - np.asarray(A @ Kc_hat).ravel()
        omega = float(c_hat @ Kc) + kappa / tau + corner
        normal: _NormalEquations | None = None
        if self._num_eq > 0:
            normal = _NormalEquations(self._structure, A, d)
            z2 = normal.approx_solve(u)
        else:
            z2 = np.zeros(0)
        # The pivot ω + v^T z_2 is a difference of two terms that both grow like
        # W^2 as the iterate nears the boundary: on RadOptLIB rt-qp-0062 they reached
        # 5e11 while their sum fell to 4e-3, and one step later it rounded to 0.
        # With x_2 = K^{-1} (A^T z_2 - c), the x-part of the second solve, A x_2 = b
        # gives b^T z_2 = x_2^T K x_2 + c^T x_2, and with ξ = x / τ the pivot is
        #    κ / τ + x_2^T W^{-2} x_2 + (x_2 - ξ)^T P (x_2 - ξ),
        # a sum of nonnegative terms (Goulart and Chen's Clarabel uses the same
        # form). For an LP it is κ / τ + ‖A^T z_2 - c‖^2 in the W^2 norm. z_2 comes
        # from the factored approximation of M, so A x_2 = b holds only to its
        # accuracy; the exact identity adds (b - A x_2)^T z_2, a small residual
        # vector dotted with z_2, which keeps the pivot consistent with the system
        # the elimination inverts (without it, refinement stopped contracting once
        # the pivot was small).
        ATz2_c = (np.asarray(A.T @ z2).ravel() if self._num_eq > 0 else 0.0) - c
        x2 = d * ATz2_c if quadratic is None else quadratic.solve(ATz2_c)
        pivot = kappa / tau + float(x2 @ (x2 / d))
        if self._P is not None:
            e = x2 - x / tau
            pivot += float(e @ (self._P @ e))
        if self._num_eq > 0:
            pivot += float((b - np.asarray(A @ x2).ravel()) @ z2)
        if not np.isfinite(pivot) or pivot == 0.0:
            raise np.linalg.LinAlgError(
                f"HSD bordered system is singular (pivot {pivot!r})."
            )
        factors = _IterateFactors(
            d=d,
            u=u,
            v=v,
            omega=omega,
            normal=normal,
            z2=z2,
            pivot=pivot,
            x2=x2,
            c_hat=c_hat,
            quadratic=quadratic,
        )
        self._kkt_cache = (self._version, factors)
        return factors

    def _iterate_factors_quadratic(self, d: npt.NDArray[np.float64]) -> _IterateFactors:
        """Build the iterate factors of a QP with equality rows.

        The normal equations are factored with P on the rest columns, and the
        second solve is the augmented one, K x_2 - A^T z_2 = -c, A x_2 = b, which
        is z_2 = M^{-1} (A K^{-1} c + b) and x_2 = K^{-1} (A^T z_2 - c) without
        ever applying K^{-1} (``_NormalEquations.augmented_solve``).

        Parameters
        ----------
         d : npt.NDArray[np.float64]
            The diagonal of W^2.

        Returns
        -------
         factors : _IterateFactors
            The factors, not yet cached.

        Raises
        ------
         np.linalg.LinAlgError
            When M cannot be factored or the pivot vanishes.

        """
        x, tau, kappa = self._x, self._tau, self._kappa
        P = self._P
        assert x is not None and tau is not None and kappa is not None
        assert P is not None and self._rest_quadratic is not None
        A, b, c = self._A, self._b, self._c
        Px = np.asarray(P @ x).ravel()
        # Linearizing the gap row's x^T P x / τ adds 2 P x / τ to its gradient in
        # x and -x^T P x / τ^2 in τ (the latter moved to the left side).
        c_hat = c + (2.0 / tau) * Px
        normal = _NormalEquations(self._structure, A, d, self._rest_quadratic)
        x2, z2 = normal.augmented_solve(-c, b)

        def residuals(
            x2: npt.NDArray[np.float64], z2: npt.NDArray[np.float64]
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
            r_b = b - np.asarray(A @ x2).ravel()
            r_c = -c - (
                x2 / d + np.asarray(P @ x2).ravel() - np.asarray(A.T @ z2).ravel()
            )
            return r_b, r_c, float(np.linalg.norm(r_b) + np.sqrt(r_c @ (d * r_c)))

        # Refine (x_2, z_2) before it enters every step of this iterate: the step's
        # primal residual is Δτ (b - A x_2) plus the first solve's, and its own
        # refinement reuses x_2 and so cannot remove it (issue #102). Near the
        # optimum of RadOptLIB rt-qp-0062 the unrefined b - A x_2 grew tenfold per
        # iteration, to 0.1 by iteration 23; one correction brought it to 1e-12.
        r_b, r_c, best = residuals(x2, z2)
        b_norm = float(np.linalg.norm(b) + np.sqrt(c @ (d * c)))
        for _ in range(REFINEMENT_STEPS):
            if best <= REFINEMENT_RTOL * max(b_norm, 1e-300):
                break
            cx, cz = normal.augmented_solve(r_c, r_b)
            cand_x, cand_z = x2 + cx, z2 + cz
            cand_b, cand_c, cand_norm = residuals(cand_x, cand_z)
            if not cand_norm < best:
                break
            x2, z2, r_b, r_c, best = cand_x, cand_z, cand_b, cand_c, cand_norm
        # The pivot κ / τ + x^T P x / τ^2 + b^T z_2 - c_hat^T x_2 in the stable
        # form of ``_iterate_factors``: with the residuals r_b = b - A x_2 and
        # r_c = -c - (K x_2 - A^T z_2) of the approximate solve, the identity is
        #    κ / τ + x_2^T W^{-2} x_2 + (x_2 - ξ)^T P (x_2 - ξ)
        #        + r_b^T z_2 + r_c^T x_2,
        # ξ = x / τ; the residual terms keep the pivot consistent with (x_2, z_2).
        x2_w = x2 / d
        e = x2 - x / tau
        pivot = (
            kappa / tau
            + float(x2 @ x2_w)
            + float(e @ (P @ e))
            + float(r_b @ z2)
            + float(r_c @ x2)
        )
        if not np.isfinite(pivot) or pivot == 0.0:
            raise np.linalg.LinAlgError(
                f"HSD bordered system is singular (pivot {pivot!r})."
            )
        return _IterateFactors(
            d=d,
            u=None,
            v=None,
            omega=None,
            normal=normal,
            z2=z2,
            pivot=pivot,
            x2=x2,
            c_hat=c_hat,
            quadratic=None,
        )

    def _solve_bordered(
        self,
        factors: _IterateFactors,
        rhs_y: npt.NDArray[np.float64],
        rhs_tau: float,
    ) -> tuple[npt.NDArray[np.float64], float]:
        """Solve the bordered system for (Δy, Δτ), refined against the true M.

        Solves
           [ M     -u ] [ Δy ]   [ rhs_y   ]
           [ v^T    ω ] [ Δτ ] = [ rhs_tau ]
        with the iterate's factored M and z_2 = M^{-1} u (``_iterate_factors``): for
        each right-hand side z_1 = M^{-1} rhs_y and
           Δτ = (rhs_tau - v^T z_1) / (ω + v^T z_2),   Δy = z_1 + Δτ z_2.
        Near convergence M is nearly singular along directions the border controls
        (on a problem without a strict interior, along the Farkas certificate of its
        implicit equalities), and z_1 and z_2 are large there but cancel in Δy as
        long as both come from the same inverse. Refinement therefore acts on the
        whole bordered system: the residual is formed with the true M and corrected
        by the same procedure, up to ``REFINEMENT_STEPS`` times, keeping the best
        solution seen.

        Parameters
        ----------
         factors : _IterateFactors
            The iterate's cached factors.
         rhs_y : npt.NDArray[np.float64]
            Right-hand side of the first block row, of length p.
         rhs_tau : float
            Right-hand side of the last row.

        Returns
        -------
         delta_y : npt.NDArray[np.float64]
            Δy, of length p.
         delta_tau : float
            Δτ.

        """
        p = self._num_eq
        u, v, omega = factors.u, factors.v, factors.omega
        assert u is not None and v is not None and omega is not None
        z2, pivot = factors.z2, factors.pivot
        if p == 0 or factors.normal is None:
            return np.zeros(0), rhs_tau / pivot
        normal = factors.normal

        def step(
            ry: npt.NDArray[np.float64], rt: float
        ) -> tuple[npt.NDArray[np.float64], float]:
            z1 = normal.approx_solve(ry)
            dt = (rt - float(v @ z1)) / pivot
            return z1 + dt * z2, dt

        def residual(
            dy: npt.NDArray[np.float64], dt: float
        ) -> tuple[npt.NDArray[np.float64], float, float]:
            ry = rhs_y - (normal.apply(dy) - u * dt)
            rt = rhs_tau - (float(v @ dy) + omega * dt)
            return ry, rt, float(np.hypot(np.linalg.norm(ry), rt))

        rhs_norm = float(np.hypot(np.linalg.norm(rhs_y), rhs_tau))
        if rhs_norm == 0.0:
            return np.zeros(p), 0.0
        delta_y, delta_tau = step(rhs_y, rhs_tau)
        ry, rt, best = residual(delta_y, delta_tau)
        for _ in range(REFINEMENT_STEPS):
            if best <= REFINEMENT_RTOL * rhs_norm:
                break
            cy, ct = step(ry, rt)
            candidate_y, candidate_t = delta_y + cy, delta_tau + ct
            cry, crt, candidate_norm = residual(candidate_y, candidate_t)
            if not candidate_norm < best:
                break
            delta_y, delta_tau, ry, rt, best = (
                candidate_y,
                candidate_t,
                cry,
                crt,
                candidate_norm,
            )
        return delta_y, delta_tau

    def admm_x_solver(self, rho: npt.NDArray[np.float64]) -> Callable[
        [npt.NDArray[np.float64], npt.NDArray[np.float64]],
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ]:
        """Factor the ADMM x-update system and return a refined solver for it.

        The system, for the path-following ADMM warm start (``admm_warm_start``), is
           (P + diag(ρ)) x - A^T z = f,   A x = e,
        the reduced interior-point system with W^2 = diag(1 / ρ), so it is factored by
        the same ``_NormalEquations`` (or, without equality rows, the same
        ``_QuadraticWeight``) as the Newton steps. Each solve is refined against the
        true system, as ``_iterate_factors_quadratic`` refines its second solve.

        Parameters
        ----------
         rho : npt.NDArray[np.float64]
            The ADMM penalties, one per column, positive.

        Returns
        -------
         solve : Callable
            Maps (f, e) to (x, z).

        Raises
        ------
         np.linalg.LinAlgError
            Propagated from the factorization.

        """
        d = 1.0 / rho
        A, P = self._A, self._P
        p = self._num_eq
        if p == 0:
            if P is None:
                return lambda f, e: (f / rho, np.zeros(0))
            assert self._support is not None
            weight = _QuadraticWeight(P, self._support, d)
            return lambda f, e: (weight.solve(f), np.zeros(0))
        normal = _NormalEquations(self._structure, A, d, self._rest_quadratic)

        def raw(
            f: npt.NDArray[np.float64], e: npt.NDArray[np.float64]
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            if P is not None:
                return normal.augmented_solve(f, e)
            z = normal.approx_solve(e - np.asarray(A @ (d * f)).ravel())
            return d * (np.asarray(A.T @ z).ravel() + f), z

        def residual(
            x: npt.NDArray[np.float64],
            z: npt.NDArray[np.float64],
            f: npt.NDArray[np.float64],
            e: npt.NDArray[np.float64],
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
            Kx = rho * x
            if P is not None:
                Kx = Kx + np.asarray(P @ x).ravel()
            r_f = f - (Kx - np.asarray(A.T @ z).ravel())
            r_e = e - np.asarray(A @ x).ravel()
            return r_f, r_e, float(np.linalg.norm(r_f) + np.linalg.norm(r_e))

        def solve(
            f: npt.NDArray[np.float64], e: npt.NDArray[np.float64]
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            x, z = raw(f, e)
            r_f, r_e, best = residual(x, z, f, e)
            scale = float(np.linalg.norm(f) + np.linalg.norm(e))
            for _ in range(REFINEMENT_STEPS):
                if best <= 1e-10 * max(scale, 1e-300):
                    break
                cx, cz = raw(r_f, r_e)
                cand_x, cand_z = x + cx, z + cz
                cand_f, cand_e, cand = residual(cand_x, cand_z, f, e)
                if not cand < best:
                    break
                x, z, r_f, r_e, best = cand_x, cand_z, cand_f, cand_e, cand
            return x, z

        return solve

    def kkt_solve(
        self,
        rhs_p: npt.NDArray[np.float64],
        rhs_d: npt.NDArray[np.float64],
        rhs_g: float,
        rhs_xs: npt.NDArray[np.float64],
        rhs_tk: float,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float,
        npt.NDArray[np.float64],
        float,
    ]:
        """Solve the embedded Newton system with the sparse normal equations.

        Solves the system of ``_HsdEmbedding.kkt_solve`` by the same reduction, with
        M = A W^2 A^T applied and inverted through ``_NormalEquations``. The bordered
        (p + 1) × (p + 1) system
           [ M     -u ] [ Δy ]   [ rhs_y   ]
           [ v^T    ω ] [ Δτ ] = [ rhs_tau ]
        is solved by two solves with M, z_1 = M^{-1} rhs_y and z_2 = M^{-1} u, then
           Δτ = (rhs_tau - v^T z_1) / (ω + v^T z_2),   Δy = z_1 + Δτ z_2.

        Parameters
        ----------
         rhs_p : npt.NDArray[np.float64]
            Right-hand side of the primal equation, of length p.
         rhs_d : npt.NDArray[np.float64]
            Right-hand side of the dual equation, of length n.
         rhs_g : float
            Right-hand side of the gap equation.
         rhs_xs : npt.NDArray[np.float64]
            Right-hand side of the scaled complementarity equation, of length n.
         rhs_tk : float
            Right-hand side of the τ κ equation.

        Returns
        -------
         delta_x : npt.NDArray[np.float64]
            Step Δx, of length n.
         delta_y : npt.NDArray[np.float64]
            Step Δy, of length p.
         delta_tau : float
            Step Δτ.
         delta_s : npt.NDArray[np.float64]
            Step Δs, of length n.
         delta_kappa : float
            Step Δκ.

        Raises
        ------
         RuntimeError
            When ``initial_iterate`` has not been called.
         ConeBoundaryError
            Propagated from ``Nonneg.prepare_w_squared`` when x or s is not strictly
            positive.
         np.linalg.LinAlgError
            When the normal equations cannot be factored, or the bordered system's
            pivot ω + v^T z_2 vanishes.

        """
        if self._x is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        tau = self._tau
        kappa = self._kappa
        assert tau is not None and kappa is not None
        A = self._A
        c = self._c

        factors = self._iterate_factors()
        if self._P is not None and factors.normal is not None:
            return self._kkt_solve_quadratic(
                factors, rhs_p, rhs_d, rhs_g, rhs_xs, rhs_tk
            )

        # With a quadratic objective, equation (II) gains P Δx and (III) gains the
        # linearized x^T P x / τ, so W^{-2} is replaced by K = W^{-2} + P and the
        # gap row's c by c_hat (``_iterate_factors``).
        p_term = rhs_d + rhs_xs
        Wp = factors.solve_k(p_term)
        rhs_y = rhs_p - np.asarray(A @ Wp).ravel()
        rhs_tau = rhs_g + float(factors.c_hat @ Wp) + rhs_tk / tau

        delta_y, delta_tau = self._solve_bordered(factors, rhs_y, rhs_tau)

        ATdy = np.asarray(A.T @ delta_y).ravel()
        delta_x = factors.solve_k(ATdy - c * delta_tau + p_term)
        delta_s = -ATdy + c * delta_tau - rhs_d
        if self._P is not None:
            delta_s = delta_s + np.asarray(self._P @ delta_x).ravel()
        delta_kappa = (rhs_tk - kappa * delta_tau) / tau
        return delta_x, delta_y, delta_tau, delta_s, delta_kappa

    def _kkt_solve_quadratic(
        self,
        factors: _IterateFactors,
        rhs_p: npt.NDArray[np.float64],
        rhs_d: npt.NDArray[np.float64],
        rhs_g: float,
        rhs_xs: npt.NDArray[np.float64],
        rhs_tk: float,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float,
        npt.NDArray[np.float64],
        float,
    ]:
        """Solve the Newton system of a QP, refined against (I), (II) + (IV) and (III).

        The bordered elimination of ``_solve_bordered`` divides r_τ - v^T z_1, a
        difference of terms that grow like W^2, by a pivot that does not (see
        ``_iterate_factors``); near the boundary its rounding swamped Δτ and the
        primal equation (I) lost all accuracy (RadOptLIB rt-qp-0062, from iteration
        20). Here (x_1, z_1) solves K x_1 - A^T z_1 = p, A x_1 = rhs_p, with
        p = rhs_d + rhs_xs, through ``_NormalEquations.augmented_solve`` (which
        never factors K, issue #103), and
           Δτ = (rhs_g + rhs_tk / τ + c_hat^T x_1 - b^T z_1) / pivot,
           Δy = z_1 + Δτ z_2,   Δx = x_1 + Δτ x_2,
        which forms the vectors before taking inner products, and then Δs and Δκ by
        back-substitution, which satisfies (II) and (V) exactly. The augmented
        solve takes x on P's support from the split elimination rather than from
        K^{-1}, so (II) + (IV), K Δx - A^T Δy + c Δτ = p, now holds only to that
        elimination's accuracy as well. Refinement recomputes the residuals of the
        unreduced (I), (II) + (IV) and (III), which carry no ω, and solves for a
        correction with them as the right-hand sides, up to
        ``REFINEMENT_STEPS`` times, keeping the best step.

        Parameters
        ----------
         factors : _IterateFactors
            The iterate's cached factors, with normal equations.
         rhs_p : npt.NDArray[np.float64]
            Right-hand side of (I).
         rhs_d : npt.NDArray[np.float64]
            Right-hand side of (II).
         rhs_g : float
            Right-hand side of (III).
         rhs_xs : npt.NDArray[np.float64]
            Right-hand side of (IV).
         rhs_tk : float
            Right-hand side of (V).

        Returns
        -------
         step : tuple
            (Δx, Δy, Δτ, Δs, Δκ).

        """
        tau = self._tau
        kappa = self._kappa
        x = self._x
        P = self._P
        assert tau is not None and kappa is not None and x is not None
        assert P is not None and factors.normal is not None
        A, b, c = self._A, self._b, self._c
        normal = factors.normal
        d = factors.d
        c_hat, x2, z2, pivot = factors.c_hat, factors.x2, factors.z2, factors.pivot
        corner = float(x @ (P @ x)) / tau**2
        p_rhs = rhs_d + rhs_xs

        def solve(
            rp: npt.NDArray[np.float64],
            p: npt.NDArray[np.float64],
            rg: float,
            rtk: float,
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
            x1, z1 = normal.augmented_solve(p, rp)
            dt = (rg + rtk / tau + float(c_hat @ x1) - float(b @ z1)) / pivot
            return x1 + dt * x2, z1 + dt * z2, dt

        def residual(
            dx: npt.NDArray[np.float64], dy: npt.NDArray[np.float64], dt: float
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float, float]:
            dk = (rhs_tk - kappa * dt) / tau
            e1 = rhs_p - (np.asarray(A @ dx).ravel() - b * dt)
            e2 = p_rhs - (
                dx / d
                + np.asarray(P @ dx).ravel()
                - np.asarray(A.T @ dy).ravel()
                + c * dt
            )
            e3 = rhs_g - (float(b @ dy) - float(c_hat @ dx) - dk + corner * dt)
            # (II) + (IV) is measured in the W^2 norm, the size of the error it
            # leaves in the scaled complementarity W Δs + W^{-1} Δx.
            e2_norm = float(np.sqrt(e2 @ (d * e2)))
            return e1, e2, e3, float(np.linalg.norm([*e1, e3]) + e2_norm)

        dx, dy, dt = solve(rhs_p, p_rhs, rhs_g, rhs_tk)
        rhs_norm = float(np.linalg.norm([*rhs_p, rhs_g]) + np.sqrt(p_rhs @ (d * p_rhs)))
        e1, e2, e3, best = residual(dx, dy, dt)
        for _ in range(REFINEMENT_STEPS):
            if best <= REFINEMENT_RTOL * max(rhs_norm, 1e-300):
                break
            cx, cy, ct = solve(e1, e2, e3, 0.0)
            cand = (dx + cx, dy + cy, dt + ct)
            ce1, ce2, ce3, cnorm = residual(*cand)
            if not cnorm < best:
                break
            (dx, dy, dt), e1, e2, e3, best = cand, ce1, ce2, ce3, cnorm
        ATdy = np.asarray(A.T @ dy).ravel()
        ds = -ATdy + c * dt - rhs_d + np.asarray(P @ dx).ravel()
        dk = (rhs_tk - kappa * dt) / tau
        return dx, dy, dt, ds, dk
