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
  combination of rows, with a sequence of linear programs over the problem's affine
  layers.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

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
from .result import Duals

if TYPE_CHECKING:
    from .constraint_layers import ConstraintLayer
    from .problem import Problem
    from .result import SolveResult

logger: logging.Logger = logging.getLogger("cvxium.presolve")


IMPLICIT_EQUALITY_TOL: float = 1e-7
"""Slack, on rows scaled to unit max-norm, above which ``find_implicit_equalities``
counts a constraint as strictly satisfiable; HiGHS's default feasibility tolerance."""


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
    ``restricted_to_rows`` is likewise left whole. An appended row that duplicates an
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
        try:
            restricted = layer.restricted_to_rows(keep)
        except NotImplementedError:
            logger.warning(
                "Layer %d (%s) has %d implicit equalities but cannot be rebuilt on a "
                "subset of its rows; leaving it whole, so its strict interior stays "
                "empty.",
                index,
                type(layer).__name__,
                len(equalities),
            )
            new_ineq.append(layer)
            ineq_map.append(positions)
            offset += n_c
            continue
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

    """

    feasible: bool
    constraints: dict[int, npt.NDArray[np.intp]]
    rows: dict[int, npt.NDArray[np.intp]]
    skipped_layers: tuple[int, ...]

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


def find_implicit_equalities(
    problem: Problem, tol: float = IMPLICIT_EQUALITY_TOL
) -> ImplicitEqualityDiagnosis:
    """Find the inequality constraints that are tight at every feasible point.

    A feasible set has an empty strict interior exactly when some inequality holds with
    equality at every feasible point. Opposed row pairs are the common case, and
    ``presolve`` removes them; this function also finds equalities implied by
    combinations of rows (x ≤ y, y ≤ z, z ≤ x), and names them. It solves, with HiGHS
    (``scipy.optimize.linprog``), the linear programs
       maximize    ∑_{i ∈ R} t_i
       subject to  G w + t ≤ h,   A w = b,   0 ≤ t_i ≤ 1 (i ∈ R),   t_i = 0 (i ∉ R),
    over the affine layers G w ≤ h, rows scaled to unit max-norm, starting with R every
    constraint. Each constraint with t_i > ``tol`` at the optimum is strictly
    satisfiable and leaves R; when none does, every constraint left in R is tight at
    every feasible point, since a feasible point strictly satisfying any of them would
    give a positive objective. Each round removes at least one constraint, and averaging
    the points found gives one that strictly satisfies every removed constraint at
    once, so the remaining set is exactly the implicit equalities. Most problems need
    one or two rounds.

    Only the affine layers enter the linear programs:
    ``LinearInequalityConstraintLayer`` and its subclasses, ``BoundsConstraintLayer``
    and ``ImbalanceConstraintLayer``. Any other layer is left out and listed in
    ``skipped_layers``.

    Parameters
    ----------
     problem : Problem
        The problem to examine; its objective is ignored.
     tol : float
        Slack, on rows scaled to unit max-norm, above which a constraint counts as
        strictly satisfiable.

    Returns
    -------
     diagnosis : ImplicitEqualityDiagnosis
        The tight constraints by layer, or ``feasible=False`` when the affine
        constraints are infeasible.

    Raises
    ------
     RuntimeError
        When HiGHS fails for a reason other than infeasibility.

    """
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
    G_all = scipy.sparse.vstack(blocks, format="csr")
    h_all = np.concatenate(rhs)
    m = h_all.size
    # Scale rows to unit max-norm so one slack tolerance fits every row. An all-zero
    # row (0 ≤ h_i) keeps scale 1: with h_i = 0 it is tight, as it should be.
    norms = np.asarray(abs(G_all).max(axis=1).todense()).ravel()
    norms = np.where(norms > 0.0, norms, 1.0)
    D = scipy.sparse.diags(1.0 / norms)
    G_all = scipy.sparse.csr_matrix(D @ G_all)
    h_all = h_all / norms

    A_ub = scipy.sparse.hstack([G_all, scipy.sparse.identity(m)], format="csr")
    A_eq = None
    b_eq = None
    if problem.eq is not None:
        A_eq = scipy.sparse.hstack(
            [
                scipy.sparse.csr_matrix(problem.eq.A),
                scipy.sparse.csr_matrix((problem.eq.num_eq_constraints, m)),
            ],
            format="csr",
        )
        b_eq = np.asarray(problem.eq.b, dtype=np.float64)

    candidate = np.ones(m, dtype=bool)
    while True:
        c = np.concatenate([np.zeros(M), -candidate.astype(np.float64)])
        bounds = [(None, None)] * M + [
            (0.0, 1.0) if candidate[i] else (0.0, 0.0) for i in range(m)
        ]
        lp = scipy.optimize.linprog(
            c,
            A_ub=A_ub,
            b_ub=h_all,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        if lp.status == 2:
            return ImplicitEqualityDiagnosis(
                feasible=False, constraints={}, rows={}, skipped_layers=tuple(skipped)
            )
        if lp.status != 0:
            raise RuntimeError(
                f"find_implicit_equalities: HiGHS failed with status {lp.status} "
                f"({lp.message})."
            )
        strict = candidate & (lp.x[M:] > tol)
        if not np.any(strict):
            break
        candidate &= ~strict

    constraints: dict[int, npt.NDArray[np.intp]] = {}
    rows: dict[int, npt.NDArray[np.intp]] = {}
    start = 0
    for index, count in owners:
        tight = np.flatnonzero(candidate[start : start + count]).astype(np.intp)
        start += count
        if tight.size == 0:
            continue
        constraints[index] = tight
        layer = problem.ineq[index]
        if isinstance(layer, LinearInequalityConstraintLayer):
            rows[index] = np.unique(layer.constraint_rows()[tight]).astype(np.intp)
    return ImplicitEqualityDiagnosis(
        feasible=True,
        constraints=constraints,
        rows=rows,
        skipped_layers=tuple(skipped),
    )
