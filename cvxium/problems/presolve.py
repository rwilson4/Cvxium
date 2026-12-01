"""Implicit equalities: inequality rows that leave a problem with no strict interior.

Interior-point methods need a strictly feasible start, so a feasible set with an empty
interior defeats them even when it is nonempty: Phase I can only drive its slack to zero,
never below, and reports a marginal verdict. The most common cause is an equality written
as two opposed inequalities, g^T w ≤ h and -g^T w ≤ -h, which exporters and file
formats produce routinely (MPS ``L``/``G`` row pairs, ``cl = cu`` ranges split in two).
This module handles both halves of the problem (issue #63):
- ``presolve`` finds groups of rows of a ``LinearInequalityConstraintLayer`` (or one of
  its structured subclasses) whose coefficients agree up to scale and whose bounds
  coincide, and moves each group to the equality constraint as one row. The returned
  ``PresolvedProblem`` maps a solve of the reduced problem back to the original:
  ``Problem.solve`` does this by default.
- ``find_implicit_equalities`` diagnoses the general case, an equality implied by a
  combination of rows, over the problem's affine layers: with one ``HsdSolver`` solve,
  which also certifies each tight row, or, for problems with too many variables, with
  a sequence of HiGHS linear programs.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import scipy.optimize
import scipy.sparse

from ..linalg.systems import SchurComplementSaddleFactory, SparseSaddleFactory
from .linear_constraints import (
    EQUALITY_RTOL,
    BoundsConstraintLayer,
    EqualityConstraintLayer,
    ImbalanceConstraintLayer,
    LinearInequalityConstraintLayer,
)
from .result import Duals, SolveStatus

if TYPE_CHECKING:
    from .constraint_layers import ConstraintLayer
    from .problem import Problem
    from .result import SolveResult

logger: logging.Logger = logging.getLogger("cvxium.presolve")


IMPLICIT_EQUALITY_TOL: float = 1e-7
"""Slack, on rows scaled to unit max-norm, above which the HiGHS path of
``find_implicit_equalities`` counts a constraint as strictly satisfiable; HiGHS's
default feasibility tolerance."""

_HSD_CHECK_RTOL: float = 1e-5
"""Relative tolerance of the checks ``_tight_by_hsd`` makes on HSD's answer: ten times
``HsdSolver``'s default convergence tolerance."""

HSD_MAX_ORDER: int = 10000
"""Largest order of the dense matrix HSD factors per iteration for which
``find_implicit_equalities(method="auto")`` uses ``HsdSolver``. On the sparse standard
form the inequality rows fold into a diagonal, the split halves of each variable merge,
and variables that appear in only a few rows (epigraph slacks, say) are eliminated
first (``sparse_hsd``), so the dense matrix has the order of the remaining variables
(``_hsd_dense_order``) plus the equality rows. Measured: on random sparse problems
with signed entries, which have no low-degree variables, M = 2000 with 10,000 rows
takes 5 s, where HiGHS does not finish its first linear program in 300 s; on
RadOptLIB's rt-qp-0062 (8,665 variables, of which 7,250 appear in at most four rows,
so a dense core of 1,415; 27,313 rows) HSD finds and certifies the opposed pair in
17 s and HiGHS in 368 s. (On nonnegative random data HiGHS's presolve removes every
row through forcing columns and finishes in 0.5 s, so data with sign structure can
favor it.) A dense factorization of order 10,000 costs about 10 s per iteration;
past that, HiGHS."""


@dataclass(frozen=True, eq=False)
class ImplicitEquality:
    """An equality a^T w = v that ``presolve`` moved out of an inequality layer.

    Fields
    ------
     layer : int
        Index, in the original ``Problem.ineq``, of the layer the rows came from.
     rows : npt.NDArray[np.intp]
        Rows of that layer's A whose bounds together pin a^T w, in increasing order.
        Their coefficients are nonzero multiples of a = A[rows[0]].
     value : float
        The right-hand side v, in the units of a = A[rows[0]].

    """

    layer: int
    rows: npt.NDArray[np.intp]
    value: float


@dataclass(frozen=True, eq=False)
class _DualRoute:
    """Where a multiplier ν of one moved equality goes in the original problem.

    ν > 0 goes to ``upper`` as ν / ``upper_scale``, ν < 0 to ``lower`` as
    ν / ``lower_scale``; both indices are global, over the original problem's stacked
    inequality constraints.

    """

    upper: int
    upper_scale: float
    lower: int
    lower_scale: float


@dataclass(frozen=True, eq=False)
class PresolvedProblem:
    """A problem with its implicit equalities moved to the equality constraint.

    Produced by ``presolve``. ``problem`` has the same variable, objective and feasible
    set as ``original``; only the representation differs. Solve ``problem`` and pass
    the result to ``restore`` to read the multipliers in the original problem's terms.

    Fields
    ------
     original : Problem
        The problem as given.
     problem : Problem
        The reduced problem: ``original`` itself when nothing was found.
     equalities : tuple[ImplicitEquality, ...]
        The moved equalities, in the order of the rows appended to the equality
        constraint (after the original equality rows).

    """

    original: Problem
    problem: Problem
    equalities: tuple[ImplicitEquality, ...] = ()
    _num_original_eq: int = 0
    _ineq_map: npt.NDArray[np.intp] = field(
        default_factory=lambda: np.empty(0, dtype=np.intp)
    )
    _routes: tuple[_DualRoute, ...] = ()

    @property
    def changed(self) -> bool:
        """Return whether the presolve moved any equality.

        Returns
        -------
         changed : bool
            True when ``problem`` differs from ``original``.

        """
        return bool(self.equalities)

    def restore(self, result: SolveResult) -> SolveResult:
        """Map a result of the reduced problem back to the original problem.

        The solution is unchanged, since both problems share the variable. The
        multipliers are rewritten: the reduced problem's inequality multipliers return
        to their constraints' original positions, the original equality rows keep
        theirs, and the multiplier ν of each moved equality a^T w = v goes to one of its
        rows. Every constraint of a group has gradient κ a, so ν a is reproduced by
        ν / κ on the tightest constraint with κ of the sign of ν, which keeps the
        multiplier nonnegative and the stationarity residual unchanged. The objective
        and dual value are unchanged (the Lagrangians agree), and ``diagnostics``,
        ``certificate`` and ``phase1`` are left as the solver produced them, in the
        reduced problem's terms.

        Parameters
        ----------
         result : SolveResult
            A result of solving ``problem``.

        Returns
        -------
         result : SolveResult
            The result in the original problem's terms; ``result`` itself when nothing
            was moved or the result carries no multipliers.

        """
        if not self.changed or result.duals is None:
            return result
        nu_reduced = result.duals.equality_multipliers
        lam_reduced = result.duals.inequality_multipliers
        m = self.original.num_inequality_constraints()
        lam = np.zeros(m, dtype=np.float64)
        if lam_reduced is not None:
            lam[self._ineq_map] = lam_reduced
        nu: npt.NDArray[np.float64] | None = None
        if nu_reduced is not None:
            p = self._num_original_eq
            nu = np.asarray(nu_reduced[:p], dtype=np.float64) if p > 0 else None
            for route, nu_j in zip(self._routes, nu_reduced[p:], strict=True):
                if nu_j > 0.0:
                    lam[route.upper] += nu_j / route.upper_scale
                elif nu_j < 0.0:
                    lam[route.lower] += nu_j / route.lower_scale
        return replace(
            result,
            duals=Duals(
                equality_multipliers=nu,
                inequality_multipliers=lam if m > 0 else None,
            ),
        )


def presolve(problem: Problem, rtol: float = EQUALITY_RTOL) -> PresolvedProblem:
    """Move the implicit equalities of a problem's linear layers to its equalities.

    Scans every ``LinearInequalityConstraintLayer`` in ``problem.ineq`` (including
    ``BandedLinearInequalityLayer`` and ``ArrowLinearInequalityLayer``) with
    ``implicit_equalities``, which groups rows equal up to a nonzero scale and flags the
    groups whose bounds pin a^T w to one value. Each flagged group leaves its layer and
    becomes one dense row a^T w = v appended to the equality constraint; a layer left
    with no rows is dropped. The feasible set is unchanged (up to the ``rtol`` gap
    between bounds that the scan treats as zero), but the reduced problem has a strict
    relative interior along those rows, so Phase I and the interior-point methods can
    start.

    The appended rows are dense, so the new equality uses the default dense Schur
    complement saddle when the problem had none, and stacks onto an existing equality
    with its own saddle factory when that is ``SchurComplementSaddleFactory`` or
    ``SparseSaddleFactory``. Any other factory (banded, arrow) exploits an ordering of
    A that appended rows would break, so the presolve then logs a warning and leaves the
    problem unchanged. A layer subclass that does not implement
    ``restricted_to_rows`` (``can_restrict_rows`` is False) is likewise left whole,
    with a warning that names the rows and the remedy. An appended row that duplicates an
    existing equality is harmless: the equality projection and the saddle solves work
    through rank-deficient A.

    Parameters
    ----------
     problem : Problem
        The problem to presolve.
     rtol : float
        Relative tolerance on the gap between a group's bounds, forwarded to
        ``LinearInequalityConstraintLayer.implicit_equalities``.

    Returns
    -------
     presolved : PresolvedProblem
        The reduced problem and the map back; ``presolved.problem is problem`` when
        nothing was moved.

    """
    M = problem.dimension
    new_ineq: list[ConstraintLayer] = []
    ineq_map: list[npt.NDArray[np.intp]] = []
    rows: list[npt.NDArray[np.float64]] = []
    values: list[float] = []
    found: list[ImplicitEquality] = []
    routes: list[_DualRoute] = []
    offset = 0
    for index, layer in enumerate(problem.ineq):
        n_c = layer.num_constraints(M)
        positions = offset + np.arange(n_c, dtype=np.intp)
        equalities = (
            layer.implicit_equalities(rtol)
            if isinstance(layer, LinearInequalityConstraintLayer)
            else ()
        )
        if not equalities:
            new_ineq.append(layer)
            ineq_map.append(positions)
            offset += n_c
            continue
        assert isinstance(layer, LinearInequalityConstraintLayer)
        moved = np.concatenate([e.rows for e in equalities])
        keep = np.setdiff1d(np.arange(layer.num_rows, dtype=np.intp), moved).astype(
            np.intp
        )
        if not layer.can_restrict_rows():
            logger.warning(
                "Layer %d (%s) has %d implicit equalities (rows %s) but cannot be "
                "rebuilt on a subset of its rows, so they stay and its strict interior "
                "stays empty. Implement %s.restricted_to_rows(keep) so the presolve "
                "can move them, or move them to the EqualityConstraintLayer yourself.",
                index,
                type(layer).__name__,
                len(equalities),
                "; ".join(str(e.rows.tolist()) for e in equalities[:5]),
                type(layer).__name__,
            )
            new_ineq.append(layer)
            ineq_map.append(positions)
            offset += n_c
            continue
        restricted = layer.restricted_to_rows(keep)
        if restricted is not None:
            new_ineq.append(restricted)
            kept_rows = np.isin(layer.constraint_rows(), keep)
            ineq_map.append(positions[kept_rows])
        reps = np.asarray([e.representative for e in equalities], dtype=np.intp)
        A_reps = layer.rows_of_A(reps)
        A_reps = (
            A_reps.toarray() if scipy.sparse.issparse(A_reps) else np.asarray(A_reps)
        )
        for e, a in zip(equalities, A_reps, strict=True):
            rows.append(np.asarray(a, dtype=np.float64))
            values.append(e.value)
            found.append(ImplicitEquality(layer=index, rows=e.rows, value=e.value))
            routes.append(
                _DualRoute(
                    upper=offset + e.upper_constraint,
                    upper_scale=e.upper_scale,
                    lower=offset + e.lower_constraint,
                    lower_scale=e.lower_scale,
                )
            )
        offset += n_c

    if not found:
        return PresolvedProblem(original=problem, problem=problem)

    eq = problem.eq
    if eq is not None and not isinstance(
        eq.saddle_factory, SchurComplementSaddleFactory | SparseSaddleFactory
    ):
        logger.warning(
            "Found %d implicit equalities (opposed inequality rows), but the equality "
            "constraint's %s cannot take appended rows; leaving the problem unchanged, "
            "so its strict interior stays empty. Move the rows to the equality "
            "constraint yourself.",
            len(found),
            type(eq.saddle_factory).__name__,
        )
        return PresolvedProblem(original=problem, problem=problem)

    A_new = np.vstack(rows)
    b_new = np.asarray(values, dtype=np.float64)
    if eq is None:
        new_eq = EqualityConstraintLayer(A=A_new, b=b_new)
        num_original_eq = 0
    else:
        num_original_eq = eq.num_eq_constraints
        A_old = eq.A
        A_stacked = (
            scipy.sparse.vstack([A_old, scipy.sparse.csr_matrix(A_new)], format="csr")
            if scipy.sparse.issparse(A_old)
            else np.vstack([np.asarray(A_old, dtype=np.float64), A_new])
        )
        new_eq = EqualityConstraintLayer(
            A=A_stacked,
            b=np.concatenate([eq.b, b_new]),
            saddle_factory=eq.saddle_factory,
        )
    logger.info(
        "Presolve moved %d implicit equalities to the equality constraint: %s.",
        len(found),
        "; ".join(f"layer {e.layer} rows {e.rows.tolist()}" for e in found),
    )
    reduced = replace(problem, eq=new_eq, ineq=new_ineq)
    return PresolvedProblem(
        original=problem,
        problem=reduced,
        equalities=tuple(found),
        _num_original_eq=num_original_eq,
        _ineq_map=(
            np.concatenate(ineq_map).astype(np.intp)
            if ineq_map
            else np.empty(0, dtype=np.intp)
        ),
        _routes=tuple(routes),
    )


@dataclass(frozen=True, eq=False)
class ImplicitEqualityDiagnosis:
    """The inequality constraints that hold with equality at every feasible point.

    Produced by ``find_implicit_equalities``.

    Fields
    ------
     feasible : bool
        Whether the affine constraints admit any point at all. When False the other
        fields are empty: the problem is infeasible, not marginal.
     constraints : dict[int, npt.NDArray[np.intp]]
        For each layer index (into ``Problem.ineq``) with tight constraints, the indices
        of those constraints in the layer's constraint order. Empty when the affine
        constraints have a strict interior.
     rows : dict[int, npt.NDArray[np.intp]]
        For each ``LinearInequalityConstraintLayer`` among them, the rows of its A
        behind the tight constraints (``constraint_rows``), unique and sorted.
     skipped_layers : tuple[int, ...]
        Layers the linear programs could not represent (curved constraints). The
        diagnosis is then over a relaxation: a constraint reported tight is tight in the
        original problem too (if it is feasible), but the skipped layers may make more
        constraints tight, or leave none strictly satisfiable.
     method : str
        ``"hsd"`` or ``"highs"``: which method produced the diagnosis.
     multipliers : dict[int, npt.NDArray[np.float64]] | None
        A certificate of tightness, from the HSD method (``None`` from HiGHS): for each
        layer with tight constraints, multipliers y_k ≥ 0 over all its constraints,
        positive exactly on the tight ones, with
           ∑_k G_k^T y_k + A^T ν ≈ 0,   ∑_k h_k^T y_k + b^T ν ≈ 0,
        where layer k reads G_k w ≤ h_k. At any feasible w the sum of
        y_k^T (h_k - G_k w) is then zero with every term nonnegative, so each
        constraint with a positive multiplier is tight.
     equality_multipliers : npt.NDArray[np.float64] | None
        The ν of the certificate, when the problem has equality constraints and a
        certificate was produced.

    """

    feasible: bool
    constraints: dict[int, npt.NDArray[np.intp]]
    rows: dict[int, npt.NDArray[np.intp]]
    skipped_layers: tuple[int, ...]
    method: str = "highs"
    multipliers: dict[int, npt.NDArray[np.float64]] | None = None
    equality_multipliers: npt.NDArray[np.float64] | None = None

    @property
    def has_interior(self) -> bool:
        """Return whether some point strictly satisfies every examined constraint.

        Returns
        -------
         has_interior : bool
            True when the problem is feasible and no examined constraint is tight.

        """
        return self.feasible and not self.constraints


def _affine_form(
    layer: ConstraintLayer, M: int
) -> tuple[scipy.sparse.csr_matrix, npt.NDArray[np.float64]] | None:
    """Write an affine layer as G w ≤ h, in the layer's constraint order.

    Parameters
    ----------
     layer : ConstraintLayer
        The layer.
     M : int
        The decision-variable dimension.

    Returns
    -------
     form : tuple[scipy.sparse.csr_matrix, npt.NDArray[np.float64]] | None
        The pair (G, h), or ``None`` when the layer is not one of the affine kinds.

    """
    h = -np.asarray(layer.constraints(np.zeros(M)), dtype=np.float64)
    if isinstance(layer, LinearInequalityConstraintLayer):
        cl, cu = layer.row_bounds()
        upper = np.flatnonzero(np.isfinite(cu)).astype(np.intp)
        lower = np.flatnonzero(np.isfinite(cl)).astype(np.intp)
        A = scipy.sparse.csr_matrix(layer.rows_of_A(np.arange(layer.num_rows)))
        G = scipy.sparse.vstack([A[upper], -A[lower]], format="csr")
    elif isinstance(layer, BoundsConstraintLayer):
        lo, hi = layer._bounded(M)
        n_lo, n_hi = lo.size, hi.size
        G = scipy.sparse.csr_matrix(
            (
                np.concatenate([-np.ones(n_lo), np.ones(n_hi)]),
                (np.arange(n_lo + n_hi), np.concatenate([lo, hi])),
            ),
            shape=(n_lo + n_hi, M),
        )
    elif isinstance(layer, ImbalanceConstraintLayer):
        B = scipy.sparse.csr_matrix(np.asarray(layer.B, dtype=np.float64))
        G = scipy.sparse.vstack([-B, B], format="csr")
    else:
        return None
    return G, h


def _hsd_dense_order(
    G: scipy.sparse.csr_matrix, A: scipy.sparse.csr_matrix | None
) -> int:
    """Estimate the order of the dense matrix HSD factors for the diagnosis.

    The sparse embedding eliminates low-degree columns (variables in only a few
    rows, such as epigraph slacks) before its dense factorization
    (``sparse_hsd._low_degree_split``), so the dense core is the variables that
    remain. The same split, applied to the variables' columns over the inequality
    and equality rows, gives that count.

    Parameters
    ----------
     G : scipy.sparse.csr_matrix
        The stacked affine inequality rows, of shape (m, M).
     A : scipy.sparse.csr_matrix | None
        The equality rows, or ``None``.

    Returns
    -------
     order : int
        M less the low-degree variables the split would eliminate.

    """
    # Imported lazily: the solvers import this package at top level.
    from ..solvers.sparse_hsd import _low_degree_split

    rows = G if A is None else scipy.sparse.vstack([G, A], format="csr")
    low, _ = _low_degree_split(scipy.sparse.csc_matrix(rows))
    return int(G.shape[1]) - int(low.size)


@dataclass(frozen=True, eq=False)
class _HsdSplit:
    """The result of ``_tight_by_hsd``.

    Fields
    ------
     feasible : bool
        Whether the system is feasible.
     tight : npt.NDArray[np.bool_]
        The rows tight at every feasible point.
     y : npt.NDArray[np.float64]
        The certificate's row multipliers, zero off the tight rows.
     nu : npt.NDArray[np.float64] | None
        The certificate's equality multipliers; ``None`` without equalities or tight
        rows.

    """

    feasible: bool
    tight: npt.NDArray[np.bool_]
    y: npt.NDArray[np.float64]
    nu: npt.NDArray[np.float64] | None


def _tight_by_hsd(
    G: scipy.sparse.csr_matrix,
    h: npt.NDArray[np.float64],
    A: scipy.sparse.csr_matrix | None,
    b: npt.NDArray[np.float64] | None,
) -> _HsdSplit | None:
    """Split the rows of G w ≤ h, A w = b with one homogeneous self-dual solve.

    Writes the feasibility problem in standard form, w = u - v and slack
    s = h - G w, with c = 0:
       [G  -G  I] [u; v; s] = h,   [A  -A  0] [u; v; s] = b,   (u, v, s) ≥ 0.
    ``HsdSolver`` needs no strictly feasible start, and an interior-point method
    converges to the relative interior of the optimal face, here the whole feasible
    set: its limit is the Goldman-Tucker strictly complementary partition. Each row
    has either s_i > 0 (some feasible point satisfies it strictly) or a dual slack
    y_i > 0 (it is tight at every feasible point), never both, so row i is classed
    tight when y_i > s_i. The dual slacks on s are the Farkas multipliers of the rows.

    The answer is checked before it is trusted, and ``None`` hands the problem to
    HiGHS when either check fails. The recovered point must satisfy the standard-form
    equations to ``_HSD_CHECK_RTOL``: before issue #91 was fixed, ``HsdSolver``
    tested convergence on the embedded iterate and could report OPTIMAL on an
    infeasible system whose τ collapsed, and the check keeps the diagnosis safe from
    any such regression.
    And the multipliers, zeroed off the tight rows, must certify them:
       G^T y + A^T ν ≈ 0,   h^T y + b^T ν ≈ 0,
    with ν the least-squares solution of the first, relative to ‖y‖_1.

    Parameters
    ----------
     G : scipy.sparse.csr_matrix
        Inequality matrix, of shape (m, M), rows scaled to unit max-norm.
     h : npt.NDArray[np.float64]
        Inequality right-hand side, scaled with G.
     A : scipy.sparse.csr_matrix | None
        Equality matrix, or ``None``.
     b : npt.NDArray[np.float64] | None
        Equality right-hand side, or ``None``.

    Returns
    -------
     split : _HsdSplit | None
        The split, with the certificate's row multipliers y in the scaled units, zero
        off the tight rows. ``None`` when the solve did not converge or its answer
        failed a check, so the caller can fall back to HiGHS.

    """
    # Imported lazily: the solvers import this package at top level.
    from ..solvers.hsd_solver import HsdSolver
    from .cone import Nonneg
    from .objective import LinearObjective
    from .problem import Problem

    m, M = G.shape
    blocks = [scipy.sparse.hstack([G, -G, scipy.sparse.identity(m)], format="csr")]
    rhs = [h]
    if A is not None and b is not None:
        blocks.append(
            scipy.sparse.hstack(
                [A, -A, scipy.sparse.csr_matrix((A.shape[0], m))], format="csr"
            )
        )
        rhs.append(b)
    # A sparse standard form, so ``HsdSolver`` takes its sparse nonnegative-orthant
    # embedding (issue #90): the split halves u, v merge into one column, the
    # slacks fold into a diagonal, and the normal equations are factored at order M.
    A_std = scipy.sparse.vstack(blocks, format="csr")
    n = int(A_std.shape[1])
    standard = Problem.minimize(LinearObjective(c=np.zeros(n))).subject_to(
        eq=EqualityConstraintLayer(A_std, np.concatenate(rhs))
    )
    result = HsdSolver(cones=[Nonneg(n)]).solve(standard)
    if result.status is SolveStatus.INFEASIBLE:
        return _HsdSplit(
            feasible=False, tight=np.zeros(m, dtype=bool), y=np.zeros(m), nu=None
        )
    if result.status not in (SolveStatus.OPTIMAL, SolveStatus.ACCEPTABLE):
        logger.info(
            "find_implicit_equalities: HSD ended with %s; falling back to HiGHS.",
            result.status.name,
        )
        return None
    x = np.asarray(result.solution, dtype=np.float64)
    b_std = np.concatenate(rhs)
    primal_residual = float(np.linalg.norm(np.asarray(A_std @ x).ravel() - b_std))
    if primal_residual > _HSD_CHECK_RTOL * (1.0 + float(np.linalg.norm(b_std))):
        logger.info(
            "find_implicit_equalities: HSD's recovered point misses the constraints "
            "by %.2e; falling back to HiGHS.",
            primal_residual,
        )
        return None
    s = x[2 * M :]
    y_raw = np.asarray(result.inequality_multipliers[2 * M :], dtype=np.float64)
    tight = y_raw > s
    y = np.where(tight, np.maximum(y_raw, 0.0), 0.0)
    nu: npt.NDArray[np.float64] | None = None
    y_norm = float(np.sum(y))
    if y_norm > 0.0:
        GTy = np.asarray(G.T @ y).ravel()
        stationarity = GTy
        value = float(h @ y)
        if A is not None and b is not None:
            # The least-squares ν, independent of HSD's sign convention.
            nu = np.asarray(
                np.linalg.lstsq(A.T.toarray(), -GTy, rcond=None)[0], dtype=np.float64
            )
            stationarity = GTy + np.asarray(A.T @ nu).ravel()
            value += float(b @ nu)
        h_scale = 1.0 + float(np.max(np.abs(h)))
        if (
            float(np.linalg.norm(stationarity)) > _HSD_CHECK_RTOL * y_norm
            or abs(value) > _HSD_CHECK_RTOL * y_norm * h_scale
        ):
            logger.info(
                "find_implicit_equalities: HSD's multipliers do not certify the rows "
                "it classed tight; falling back to HiGHS."
            )
            return None
    return _HsdSplit(feasible=True, tight=tight, y=y, nu=nu)


def _tight_by_highs(
    G: scipy.sparse.csr_matrix,
    h: npt.NDArray[np.float64],
    A: scipy.sparse.csr_matrix | None,
    b: npt.NDArray[np.float64] | None,
    tol: float,
) -> tuple[bool, npt.NDArray[np.bool_]]:
    """Split the rows of G w ≤ h, A w = b with a sequence of HiGHS linear programs.

    Solves
       maximize    ∑_{i ∈ R} t_i
       subject to  G w + t ≤ h,   A w = b,   0 ≤ t_i ≤ 1 (i ∈ R),   t_i = 0 (i ∉ R),
    starting with R every row. Each row with t_i > ``tol`` at the optimum is strictly
    satisfiable and leaves R; when none does, every row left in R is tight at every
    feasible point, since a feasible point strictly satisfying any of them would give a
    positive objective. Each round removes at least one row, and averaging the points
    found gives one that strictly satisfies every removed row at once, so the
    remaining set is exactly the implicit equalities.

    Parameters
    ----------
     G : scipy.sparse.csr_matrix
        Inequality matrix, of shape (m, M), rows scaled to unit max-norm.
     h : npt.NDArray[np.float64]
        Inequality right-hand side, scaled with G.
     A : scipy.sparse.csr_matrix | None
        Equality matrix, or ``None``.
     b : npt.NDArray[np.float64] | None
        Equality right-hand side, or ``None``.
     tol : float
        Slack above which a row counts as strictly satisfiable.

    Returns
    -------
     split : tuple[bool, npt.NDArray[np.bool_]]
        Whether the system is feasible, and the tight rows.

    Raises
    ------
     RuntimeError
        When HiGHS fails for a reason other than infeasibility.

    """
    m, M = G.shape
    A_ub = scipy.sparse.hstack([G, scipy.sparse.identity(m)], format="csr")
    A_eq = None
    if A is not None:
        A_eq = scipy.sparse.hstack(
            [A, scipy.sparse.csr_matrix((A.shape[0], m))], format="csr"
        )
    candidate = np.ones(m, dtype=bool)
    while True:
        c = np.concatenate([np.zeros(M), -candidate.astype(np.float64)])
        bounds = [(None, None)] * M + [
            (0.0, 1.0) if candidate[i] else (0.0, 0.0) for i in range(m)
        ]
        lp = scipy.optimize.linprog(
            c, A_ub=A_ub, b_ub=h, A_eq=A_eq, b_eq=b, bounds=bounds, method="highs"
        )
        if lp.status == 2:
            return False, np.zeros(m, dtype=bool)
        if lp.status != 0:
            raise RuntimeError(
                f"find_implicit_equalities: HiGHS failed with status {lp.status} "
                f"({lp.message})."
            )
        strict = candidate & (lp.x[M:] > tol)
        if not np.any(strict):
            return True, candidate
        candidate &= ~strict


def find_implicit_equalities(
    problem: Problem,
    method: Literal["auto", "hsd", "highs"] = "auto",
    tol: float = IMPLICIT_EQUALITY_TOL,
) -> ImplicitEqualityDiagnosis:
    """Find the inequality constraints that are tight at every feasible point.

    A feasible set has an empty strict interior exactly when some inequality holds with
    equality at every feasible point. Opposed row pairs are the common case, and
    ``presolve`` removes them; this function also finds equalities implied by
    combinations of rows (x ≤ y, y ≤ z, z ≤ x), and names them. It examines the affine
    layers, written G w ≤ h with rows scaled to unit max-norm, together with the
    equality constraints, by one of two methods:
    - ``"hsd"``: one ``HsdSolver`` solve of the zero-objective program in standard
      form (see ``_tight_by_hsd``). The barrier and primal-dual solvers cannot do this,
      since they need the strict interior that is missing, but the homogeneous
      self-dual embedding starts anywhere and converges to the strictly complementary
      partition, which separates the tight constraints from the rest in one solve and
      returns multipliers that certify each tight constraint (``multipliers``). The
      standard form is sparse, and ``HsdSolver``'s sparse embedding factors a dense
      matrix whose order is the number of variables that appear in more than a few
      rows, plus the equality rows.
    - ``"highs"``: a sequence of linear programs by HiGHS's sparse simplex
      (``scipy.optimize.linprog``; see ``_tight_by_highs``), usually one or two. It
      scales to large sparse problems but gives no certificate.
    ``"auto"`` (the default) uses HSD when that order is at most ``HSD_MAX_ORDER``
    and HiGHS otherwise; HSD falls back to HiGHS when it does not converge or its
    answer fails a check.

    Only the affine layers enter: ``LinearInequalityConstraintLayer`` and its
    subclasses, ``BoundsConstraintLayer`` and ``ImbalanceConstraintLayer``. Any other
    layer is left out and listed in ``skipped_layers``.

    Parameters
    ----------
     problem : Problem
        The problem to examine; its objective is ignored.
     method : Literal["auto", "hsd", "highs"]
        Which method to use, as above.
     tol : float
        For the HiGHS method, the slack (on rows scaled to unit max-norm) above which a
        constraint counts as strictly satisfiable. The HSD method needs no tolerance.

    Returns
    -------
     diagnosis : ImplicitEqualityDiagnosis
        The tight constraints by layer, or ``feasible=False`` when the affine
        constraints are infeasible.

    Raises
    ------
     ValueError
        When ``method`` is not one of the three names.
     RuntimeError
        When HiGHS fails for a reason other than infeasibility.

    """
    if method not in ("auto", "hsd", "highs"):
        raise ValueError(f"method must be 'auto', 'hsd' or 'highs'; got {method!r}.")
    M = problem.dimension
    blocks: list[scipy.sparse.csr_matrix] = []
    rhs: list[npt.NDArray[np.float64]] = []
    owners: list[tuple[int, int]] = []  # (layer index, constraint count)
    skipped: list[int] = []
    for index, layer in enumerate(problem.ineq):
        form = _affine_form(layer, M)
        if form is None:
            skipped.append(index)
            continue
        G, h = form
        blocks.append(G)
        rhs.append(h)
        owners.append((index, int(h.size)))

    if not blocks:
        return ImplicitEqualityDiagnosis(
            feasible=True, constraints={}, rows={}, skipped_layers=tuple(skipped)
        )
    G_raw = scipy.sparse.vstack(blocks, format="csr")
    h_raw = np.concatenate(rhs)
    m = h_raw.size
    # Scale rows to unit max-norm so one slack tolerance fits every row. An all-zero
    # row (0 ≤ h_i) keeps scale 1: with h_i = 0 it is tight, as it should be.
    norms = np.asarray(abs(G_raw).max(axis=1).todense()).ravel()
    norms = np.where(norms > 0.0, norms, 1.0)
    G_all = scipy.sparse.csr_matrix(scipy.sparse.diags(1.0 / norms) @ G_raw)
    h_all = h_raw / norms
    eq = problem.eq
    p = m + (0 if eq is None else eq.num_eq_constraints)
    b_eq = None if eq is None else np.asarray(eq.b, dtype=np.float64)

    A_sparse_eq = None if eq is None else scipy.sparse.csr_matrix(eq.A)
    use_hsd = method == "hsd" or (
        method == "auto"
        and _hsd_dense_order(G_all, A_sparse_eq) + (p - m) <= HSD_MAX_ORDER
    )
    split = None
    if use_hsd:
        split = _tight_by_hsd(G_all, h_all, A_sparse_eq, b_eq)
    y_all: npt.NDArray[np.float64] | None = None
    nu: npt.NDArray[np.float64] | None = None
    if split is not None:
        feasible, candidate, nu = split.feasible, split.tight, split.nu
        used = "hsd"
        y_all = split.y / norms  # Row i of G_all is G_raw[i] / norms[i].
    else:
        feasible, candidate = _tight_by_highs(G_all, h_all, A_sparse_eq, b_eq, tol)
        used = "highs"
    if not feasible:
        return ImplicitEqualityDiagnosis(
            feasible=False,
            constraints={},
            rows={},
            skipped_layers=tuple(skipped),
            method=used,
        )

    constraints: dict[int, npt.NDArray[np.intp]] = {}
    rows: dict[int, npt.NDArray[np.intp]] = {}
    multipliers: dict[int, npt.NDArray[np.float64]] | None = (
        None if y_all is None else {}
    )
    start = 0
    for index, count in owners:
        block = slice(start, start + count)
        start += count
        tight = np.flatnonzero(candidate[block]).astype(np.intp)
        if tight.size == 0:
            continue
        constraints[index] = tight
        if multipliers is not None and y_all is not None:
            multipliers[index] = y_all[block]
        layer = problem.ineq[index]
        if isinstance(layer, LinearInequalityConstraintLayer):
            rows[index] = np.unique(layer.constraint_rows()[tight]).astype(np.intp)
    return ImplicitEqualityDiagnosis(
        feasible=True,
        constraints=constraints,
        rows=rows,
        skipped_layers=tuple(skipped),
        method=used,
        multipliers=multipliers if constraints else None,
        equality_multipliers=nu if constraints else None,
    )
