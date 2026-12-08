"""Solver abstraction: an algorithm that consumes a Problem and produces a Result.

Defines ``Solver``, the abstract base for Cvxium's algorithms (``NewtonSolver``,
``BarrierSolver``, ``PrimalDualSolver``, ``HsdSolver``). Each takes a ``Problem``, the
mathematical statement, and returns a ``SolveResult``. The base also carries the
feasibility machinery the interior-point solvers share: ``_solve_feasibility`` finds a
strictly feasible starting point, building a Phase I problem with
``Problem.make_phase1`` and solving it through the same solver with ``_solve_phase1``,
and ``_feasible_result`` lifts a point that needed no Phase I into a full result.

``EqualitySolver`` handles the linear equality constraints A x = b: it projects a point
onto the affine set, through an SVD for a dense A or a KKT saddle system for a sparse
one, and supplies the equality-aware initial barrier parameter.

"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse
import scipy.sparse.linalg

from .._typing import none_throws
from ..exceptions import (
    BacktrackingLineSearchError,
    InteriorPointMethodError,
    NewtonStepError,
    ProblemInfeasibleError,
    RecessionDirectionError,
)
from ..linalg.numerical_helpers import (
    tikhonov_filter,
)
from ..linalg.systems import DiagonalSystem
from ..problems.constraint_layers import (
    ConstraintLayer,
    DirectConstraintLayer,
)
from ..problems.linear_constraints import (
    EqualityConstraintLayer,
    LinearInequalityConstraintLayer,
)
from ..problems.presolve import _affine_form
from ..problems.problem import (
    OnInfeasible,
    Problem,
)
from ..problems.result import (
    BarrierDiagnostics,
    InfeasibilityCertificate,
    ObjectiveOutcome,
    SolveResult,
    SolveStatus,
)
from ..solvers.optimization import (
    FeasibilitySolver,
    ProblemCertifiablyInfeasibleError,
    ProblemMarginallyFeasibleError,
    _certifies_infeasibility,
    _configure_verbose_logging,
    _duals_from,
)
from ..solvers.phase1 import (
    LiftedConstraintLayer,
    _SlackActiveLayer,
    _SlackUpperBoundLayer,
)
from ..solvers.settings import (
    OptimizationSettings,
)

_PHASE1_BOX_SCALE: float = 10.0
"""Half-width of the first Phase I box, in units of max(1, ‖seed‖∞)."""

_PHASE1_BOX_GROWTH: float = 100.0
"""Factor by which the Phase I box widens after an infeasible boxed solve."""

_PHASE1_BOX_ATTEMPTS: int = 3
"""Boxed Phase I solves tried before giving up on the flat-ray retry."""

_PHASE1_BOX_INTERIOR: float = 0.9
"""Fraction of the box half-width within which a boxed Phase I point is interior.

A boxed Phase I verdict whose point lies within this fraction of R of the box
center, in every coordinate, did not come from the box, so it stands for the
original problem (see ``Solver._solve_phase1_from``).
"""


def _follows_flat_ray(error: BaseException) -> bool:
    """Whether a failure was caused by a flat recession direction.

    Walks the exception's cause chain for a ``RecessionDirectionError`` along which
    the objective is constant (not ``unbounded``).

    Parameters
    ----------
     error : BaseException
        The failure to inspect.

    Returns
    -------
     flat : bool
        True when a flat recession direction caused the failure.

    """
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, RecessionDirectionError):
            return not cause.unbounded
        cause = cause.__cause__
    return False


_FARKAS_RTOL: float = 1e-6
"""Relative stationarity tolerance for an affine Farkas certificate.

A mapped certificate (λ, ν) for affine layers G w ≤ h and A w = b is kept when
v = hᵀ λ + bᵀ ν < 0 and the residual r = Gᵀ λ + Aᵀ ν has ‖r‖∞ at most this
fraction of max(‖|G|ᵀ λ + |A|ᵀ |ν|‖∞, |v|) (see ``_affine_farkas``). Since
λᵀ (G w - h) + νᵀ (A w - b) = rᵀ w - v, such a certificate proves that no feasible
w has ‖w‖₁ < |v| / ‖r‖∞: far outside the region of interest when r is at this
level. Taking |v| into the scale admits certificates carried by rows that vanish
identically (0 ≤ -1, say), whose cancelling magnitudes are all zero.
"""


_FARKAS_NOISE: float = 1e-9
"""Multipliers below this fraction of the largest are also tried at zero.

See ``_affine_farkas``: an interior-point iterate leaves every multiplier positive,
and the smallest are noise rather than part of the certificate.
"""


def _farkas_certificate(
    result: SolveResult,
    source: Problem,
    target: Problem,
    direct_active: ConstraintLayer | None = None,
) -> SolveResult:
    """Attach a Farkas certificate over ``target``'s layers to an infeasibility result.

    The certificate follows ``HsdSolver``'s convention: ``certificate.dual_witness``
    holds nonnegative multipliers λ for the rows of ``target.ineq``, concatenated in
    layer order, and ``duals`` holds λ and the equality multipliers ν. For convex
    layers f_i and equality rows A w = b they prove infeasibility through
       inf_w  λᵀ f(w) + νᵀ (A w - b) > 0.
    The result's multipliers belong to ``source``, a problem whose layers are
    ``target``'s own or wrap them:
    - When ``result`` already carries an infeasibility certificate (raised by a
      deeper level of the feasibility cascade), its λ is remapped by layer identity.
    - Otherwise ``result.duals`` holds the raw multipliers of ``source``, a Phase I
      problem. Its lifted background layers and its relaxed active layer map onto the
      layers they wrap. The slack bound s ≤ s_max is dropped: s-stationarity gives
      Σ λ_active = 1 + μ, so the Phase I dual value is inf_w (λᵀ f + νᵀ (A w - b))
      - μ s_max, and s_max > 0 (the seed violates the active layer) makes the
      remaining Lagrangian positive whenever the dual value is. A direct-form Phase
      I minimizes ``direct_active`` itself, which takes multiplier 1.
    Any other layer of ``source`` (the box of a boxed retry, say) is not one of
    ``target``'s. When ``target`` is all affine its multipliers are dropped and the
    check below decides whether the rest still proves ``target`` infeasible, so a
    box that took no part in the verdict does not void it; otherwise the layer leaves
    ``result`` without a certificate. When every layer of ``target`` is affine the
    certificate is also checked against the rows
    (``_FARKAS_RTOL``), after the stationarity correction of ``_affine_farkas``,
    and dropped if it fails.

    Parameters
    ----------
     result : SolveResult
        The result an infeasibility error carries.
     source : Problem
        The problem whose multipliers ``result`` holds.
     target : Problem
        The problem the certificate should speak for.
     direct_active : ConstraintLayer | None
        The active layer of a direct-form Phase I, whose value was the objective; only
        used with raw multipliers.

    Returns
    -------
     result : SolveResult
        ``result`` with the certificate, its multipliers as ``duals`` and its solution
        truncated to ``target``'s dimension; ``result`` unchanged when no certificate
        could be formed.

    """
    certificate = result.certificate
    duals = result.duals
    raw = certificate is None
    if certificate is not None:
        if certificate.kind != "infeasible" or certificate.dual_witness is None:
            return result
        lmbda_src = np.asarray(certificate.dual_witness, dtype=np.float64)
    elif duals is not None and duals.inequality_multipliers is not None:
        lmbda_src = np.asarray(duals.inequality_multipliers, dtype=np.float64)
    else:
        return result
    nu_src = (
        np.zeros(0)
        if duals is None or duals.equality_multipliers is None
        else np.asarray(duals.equality_multipliers, dtype=np.float64)
    )
    counts = [layer.num_constraints(source.dimension) for layer in source.ineq]
    if sum(counts) != lmbda_src.size:
        return result
    index = {id(layer): k for k, layer in enumerate(target.ineq)}
    parts = [np.zeros(layer.num_constraints(target.dimension)) for layer in target.ineq]
    offset = 0
    for layer, count in zip(source.ineq, counts, strict=True):
        segment = lmbda_src[offset : offset + count]
        offset += count
        base: ConstraintLayer = layer
        if raw and isinstance(layer, LiftedConstraintLayer | _SlackActiveLayer):
            base = layer._base
        k = index.get(id(base))
        if k is None:
            if raw and isinstance(layer, _SlackUpperBoundLayer):
                continue
            if not _all_affine(target):
                return result
            # A layer of the Phase I problem alone, such as the box of a boxed
            # retry: its multipliers are dropped, and the affine check below decides
            # whether what remains still proves ``target`` infeasible.
            continue
        if parts[k].size != count:
            return result
        parts[k] = parts[k] + segment
    if raw and direct_active is not None:
        k_active = index.get(id(direct_active))
        if k_active is None or parts[k_active].size != 1:
            return result
        parts[k_active] = parts[k_active] + 1.0
    lmbda = np.maximum(np.concatenate(parts) if parts else np.zeros(0), 0.0)
    if target.eq is None:
        nu = np.zeros(0)
    elif nu_src.size == target.eq.b.size:
        nu = nu_src
    elif source.eq is None:
        nu = np.zeros(target.eq.b.size)
    else:
        return result
    checked = _affine_farkas(target, lmbda, nu) if lmbda.any() else None
    if checked is None:
        return result
    lmbda, nu = checked
    return replace(
        result,
        solution=np.asarray(result.solution)[: target.dimension],
        certificate=InfeasibilityCertificate(kind="infeasible", dual_witness=lmbda),
        duals=_duals_from(nu, lmbda),
    )


def _all_affine(problem: Problem) -> bool:
    """Whether every inequality layer of the problem has an affine form.

    Parameters
    ----------
     problem : Problem
        The problem.

    Returns
    -------
     affine : bool
        True when ``_affine_form`` writes every layer as G w ≤ h.

    """
    M = problem.dimension
    return all(_affine_form(layer, M) is not None for layer in problem.ineq)


def _affine_farkas(
    problem: Problem,
    lmbda: npt.NDArray[np.float64],
    nu: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Check, and if need be correct, an affine Farkas certificate (λ, ν).

    For affine layers G w ≤ h and A w = b, nonnegative (λ, ν) prove infeasibility when
    Gᵀ λ + Aᵀ ν = 0 and hᵀ λ + bᵀ ν < 0. Interior-point multipliers are stationary
    only to the centering error; the barrier's dual bound corrects them first
    (``_BarrierAdapter._corrected_dual``) but reports the uncorrected ones. The same
    correction is applied here: the smallest change δλ = Λ^{1/2} z, δν in the norm
    ‖z‖² + ‖δν‖² that cancels the residual r, found by LSQR on
       Gᵀ Λ^{1/2} z + Aᵀ δν = -r,
    which leaves zero multipliers at zero and changes each λ_i in proportion to its
    size. The corrected λ is clamped at zero and the conditions are rechecked. Each
    step is tried on λ as given and on λ with the entries below ``_FARKAS_NOISE`` of
    the largest set to zero.

    Parameters
    ----------
     problem : Problem
        The feasibility problem.
     lmbda : npt.NDArray[np.float64]
        Nonnegative multipliers for the rows of ``problem.ineq``, in layer order.
     nu : npt.NDArray[np.float64]
        Equality multipliers (empty without an equality layer).

    Returns
    -------
     certificate : tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None
        (λ, ν), corrected when needed, that satisfy the conditions to
        ``_FARKAS_RTOL`` (of the magnitudes they cancel, or of |hᵀ λ + bᵀ ν| when
        larger); the inputs unchanged when
        some layer is not affine, which this check cannot examine; ``None`` when no
        correction passes.

    """
    M = problem.dimension
    forms = [_affine_form(layer, M) for layer in problem.ineq]
    if any(form is None for form in forms):
        return lmbda, nu
    G = scipy.sparse.vstack([none_throws(form)[0] for form in forms], format="csr")
    h = np.concatenate([none_throws(form)[1] for form in forms])
    A = None if problem.eq is None else scipy.sparse.csr_matrix(problem.eq.A)
    b = None if problem.eq is None else np.asarray(problem.eq.b, dtype=np.float64)

    def residual(
        lm: npt.NDArray[np.float64], n: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        r = np.asarray(G.T @ lm).ravel()
        if A is not None:
            r = r + np.asarray(A.T @ n).ravel()
        return r

    def holds(lm: npt.NDArray[np.float64], n: npt.NDArray[np.float64]) -> bool:
        scale = np.asarray(abs(G).T @ lm).ravel()
        value = float(h @ lm)
        if A is not None and b is not None:
            scale = scale + np.asarray(abs(A).T @ np.abs(n)).ravel()
            value += float(b @ n)
        size = max(float(np.max(scale, initial=0.0)), -value)
        gap = float(np.max(np.abs(residual(lm, n)), initial=0.0))
        return value < 0.0 and gap <= _FARKAS_RTOL * size

    # Multipliers far below the largest are centering noise; on rows that cannot
    # cancel one another (bounds of one sign on one coordinate, say) they leave a
    # residual that no correction at nonnegative λ removes, so they are also tried
    # at zero.
    floor = _FARKAS_NOISE * float(np.max(lmbda, initial=0.0))
    trimmed = np.where(lmbda < floor, 0.0, lmbda)
    candidates = [lmbda] if not np.any(trimmed != lmbda) else [lmbda, trimmed]
    for lm in candidates:
        if holds(lm, nu):
            return lm, nu
    for lm in candidates:
        root = np.sqrt(lm)
        K = G.T @ scipy.sparse.diags(root)
        if A is not None:
            K = scipy.sparse.hstack([K, A.T], format="csr")
        step = scipy.sparse.linalg.lsqr(
            scipy.sparse.csr_matrix(K), -residual(lm, nu), atol=1e-14, btol=1e-14
        )[0]
        corrected = np.maximum(lm + root * step[: lm.size], 0.0)
        corrected_nu = nu + step[lm.size :] if A is not None else nu
        if holds(corrected, corrected_nu):
            return corrected, corrected_nu
    return None


def _numerical_breakdown(
    error: InteriorPointMethodError,
) -> NewtonStepError | BacktrackingLineSearchError | None:
    """The numerical breakdown that caused a barrier failure, if one did.

    The barrier engine wraps a breakdown in its centering step as
    ``InteriorPointMethodError`` from ``CenteringStepError`` from the breakdown
    itself. Walks the cause chain for a ``NewtonStepError`` or a
    ``BacktrackingLineSearchError``, stopping at a ``RecessionDirectionError``: a
    recession ray is a finding about the region, not a breakdown, and a flat one is
    what ``Solver._solve_phase1_from`` boxes.

    Parameters
    ----------
     error : InteriorPointMethodError
        The failure to inspect.

    Returns
    -------
     breakdown : NewtonStepError | BacktrackingLineSearchError | None
        The breakdown in the cause chain, or ``None`` when there is none or a
        recession ray comes first.

    """
    cause: BaseException | None = error.__cause__
    while cause is not None:
        if isinstance(cause, RecessionDirectionError):
            return None
        if isinstance(cause, NewtonStepError | BacktrackingLineSearchError):
            return cause
        cause = cause.__cause__
    return None


class Solver(ABC):
    """Abstract algorithm that solves a ``Problem``.

    A ``Solver`` encapsulates an optimization algorithm (Newton's method, the barrier
    method, primal-dual, the homogeneous self-dual method). It is decoupled from the
    mathematical statement of the problem, which lives on a ``Problem`` (objective,
    inequality layers, and equality constraints).

    Concrete subclasses implement a single ``solve(problem, x0)`` entry point. The same
    ``Problem`` can be handed to different solvers without modification, and the same
    solver can be applied to any ``Problem`` whose shape it supports; a subclass raises
    ``ValueError`` when handed a ``Problem`` it cannot solve.

    Parameters
    ----------
     settings : OptimizationSettings | None
        Algorithm-level settings (tolerances, iteration limits, line-search parameters).
        ``None`` uses the solver's defaults.

    """

    def __init__(self, settings: OptimizationSettings | None = None) -> None:
        self.settings: OptimizationSettings | None = settings

    @abstractmethod
    def solve(
        self,
        problem: Problem,
        x0: npt.NDArray[np.float64] | None = None,
        on_infeasible: OnInfeasible = "raise",
    ) -> SolveResult:
        """Solve ``problem`` starting from the initial guess ``x0``.

        Parameters
        ----------
         problem : Problem
            The mathematical problem to solve.
         x0 : npt.NDArray[np.float64] | None
            Initial guess of length ``problem.dimension``, or ``None`` to let the solver
            choose a start. The barrier and primal-dual solvers accept ``None`` or an
            infeasible ``x0`` and construct a strictly feasible start with
            ``_solve_feasibility``; ``HsdSolver`` ignores ``x0`` and builds its own;
            ``NewtonSolver`` requires an explicit start and raises ``ValueError`` when
            ``x0`` is ``None``.
         on_infeasible : OnInfeasible
            How a feasibility solve responds to an infeasibility certificate:
            ``"raise"`` as soon as it appears, or ``"continue"`` to the slack optimum
            first. Solvers that cannot honor ``"continue"`` raise
            ``NotImplementedError``.

        Returns
        -------
         result : SolveResult
            Solver result, including the final iterate and diagnostic data.

        Raises
        ------
         ValueError
            When the solver does not support the shape of ``problem`` (for example, a
            ``NewtonSolver`` handed inequality constraints, or a ``BarrierSolver``
            handed none).
         NotImplementedError
            When ``on_infeasible="continue"`` and the solver cannot honor it
            (``NewtonSolver``, ``PrimalDualSolver`` and ``HsdSolver``).
         ProblemInfeasibleError
            When a feasibility solve shows the problem infeasible
            (``ProblemCertifiablyInfeasibleError``) or cannot locate a feasible point
            (``ProblemMarginallyFeasibleError``).

        """
        ...

    def _validate_x0(
        self,
        problem: Problem,
        x0: npt.NDArray[np.float64],
    ) -> None:
        """Reject a supplied ``x0`` the solver cannot start from.

        ``_solve_feasibility`` calls this hook before testing whether a supplied ``x0``
        is already feasible. The default accepts every ``x0``, and no solver in Cvxium
        overrides it: ``BarrierSolver``, whose feasible-start barrier maintains A x = b
        but never corrects it, projects a supplied ``x0`` onto the equality manifold in
        its ``solve`` instead, and the primal-dual solver carries the equality residual
        in its Newton step and drives it to zero. An override should raise
        ``ValueError`` for an unusable ``x0``.

        Parameters
        ----------
         problem : Problem
            The problem being solved.
         x0 : npt.NDArray[np.float64]
            The supplied starting point, of length M.

        """
        return

    def _solve_feasibility(
        self,
        problem: Problem,
        x0: npt.NDArray[np.float64] | None = None,
        on_infeasible: OnInfeasible = "raise",
    ) -> SolveResult:
        """Find a strictly feasible point for a problem with no objective.

        A feasibility problem asks for any point satisfying the constraints. The
        technique follows from its structure, tried in order:
        1. Equality only (no inequality layers): one projection of ``x0`` onto
           A x = b by ``EqualitySolver.solve``, with no barrier and no iteration.
        2. A supplied ``x0`` that strictly satisfies every inequality layer and lies on
           the equality manifold (``EqualityConstraintLayer.is_satisfied``, the gate
           ``EqualitySolver.solve`` uses) is returned as is.
        3. When the active layer is the only inequality layer and is a
           ``DirectConstraintLayer`` whose ``interior_point`` supplies a point (given
           the equality constraints), that point is returned after the inequality and
           the equality residual are rechecked.
        4. Otherwise Phase I runs on the active layer, the last in ``problem.ineq``: a
           direct-form problem when it is a ``DirectConstraintLayer`` and a slack-form
           problem when it is a ``SlackConstraintLayer``, built by
           ``Problem.make_phase1`` and solved by ``_solve_phase1``. A Phase I solve
           that fails along a flat recession direction is retried inside a box
           around its seed (``_solve_phase1_from``).

        Parameters
        ----------
         problem : Problem
            The feasibility problem (``obj`` is ``None``), with at least one constraint.
         x0 : npt.NDArray[np.float64] | None
            Starting point of length M, which need not be feasible. ``None`` starts from
            the minimum-norm solution of A x = b in the equality-only case, and from the
            origin (projected onto A x = b when equality constraints are present)
            otherwise.
         on_infeasible : OnInfeasible
            How Phase I responds to an infeasibility certificate, forwarded to
            ``_solve_phase1`` and the inner solves.

        Returns
        -------
         result : SolveResult
            A result whose ``solution`` is strictly feasible. Phase I returns the full
            result of its solve, with any slack removed; cases 1 to 3 return a bare
            FEASIBLE result with no objective, which ``BarrierSolver`` and
            ``PrimalDualSolver`` lift with ``_feasible_result``.

        Raises
        ------
         ValueError
            When ``problem`` has an objective or no constraints.
         ProblemInfeasibleError
            When the equality constraints are inconsistent. Propagated from
            ``EqualitySolver.solve``, directly or through ``Problem.make_phase1``.
         ProblemCertifiablyInfeasibleError
            When Phase I cannot reach a strictly feasible point. Raised by
            ``_solve_phase1`` or propagated from the inner solve. Raising keeps an
            infeasible iterate out of a main loop, where the λ / (-f) weights or the log
            barrier go non-finite.
         ProblemMarginallyFeasibleError
            When Phase I breaks down numerically under ``on_infeasible="raise"``.
            Propagated from ``_solve_phase1``.
         NewtonStepError
            When Phase I breaks down numerically under ``on_infeasible="continue"``.
            Propagated from ``_solve_phase1``.
         BacktrackingLineSearchError
            As for ``NewtonStepError``.

        Notes
        -----
        Phase I solves through ``self``, the technique the caller chose (barrier or
        primal-dual). Both honor the zero feasibility threshold that ``_solve_phase1``
        attaches to the Phase I objective, so the solve stops at the first strictly
        feasible iterate rather than chasing the optimum.

        The recursion terminates by reducing the layer count. With a
        ``DirectConstraintLayer`` active, ``make_phase1`` hoists the layer to the
        objective and keeps the other (background) layers as constraints; ``self.solve``
        then seeds that problem with its own feasibility solve, a recursion on one fewer
        layer. With a ``SlackConstraintLayer`` active, the background layers stay hard
        constraints, so they are made feasible first, here, by a recursion on one fewer
        layer; the slack-form problem built from that point has a strictly feasible
        augmented start by construction. Case 2 also ends the recursion: when
        ``self.solve`` seeds a Phase I problem whose start is already feasible, the call
        back here returns at once.

        Case 3 skips a Phase I solve when the layer knows a point in closed form. A
        sole ``DirectConstraintLayer`` without one takes the slack form in
        ``Problem.make_phase1`` (issue #107), since the direct form would leave no
        inequality layer, a shape the barrier and primal-dual solvers reject. A layer
        with background layers cannot use case 3, since its own interior point need
        not satisfy them.

        """
        if problem.obj is not None:
            raise ValueError(
                "_solve_feasibility requires a feasibility problem (obj=None); got "
                "a problem with an objective."
            )
        if not problem.ineq and problem.eq is None:
            raise ValueError(
                "_solve_feasibility requires at least one constraint to satisfy."
            )
        # Equality only: a single projection onto the manifold.
        if not problem.ineq:
            return EqualitySolver(
                constraint=none_throws(problem.eq), settings=self.settings
            ).solve(x0=x0)
        # A strictly feasible warm start needs no Phase I. This short-circuit also
        # terminates the recursion: when ``self.solve`` seeds its own Phase I by
        # calling back here on the already-feasible augmented start, this returns
        # immediately instead of transforming the problem again.
        if x0 is not None:
            self._validate_x0(problem, x0)
            # ``Problem.is_feasible`` checks only the inequality layers, so also
            # require ``x0`` to lie on the equality manifold ``A x = b`` before
            # short-circuiting. Otherwise an inequality-feasible but off-manifold
            # ``x0`` (which infeasible-start solvers like primal-dual accept) would
            # be returned verbatim as a "feasible" solution that violates the
            # equality constraints, skipping the solve that drives the residual to
            # zero.
            # Use the same gate ``EqualitySolver.solve`` applies when deciding
            # ``x0`` already lies on the manifold (``is_satisfied``: relative to
            # each row's scale, so it can pass at any |b|), not ``np.allclose``'s
            # looser defaults. Otherwise this gate could accept an ``x0`` that
            # ``EqualitySolver`` would still refine, returning a point with a larger
            # equality residual than an actual solve would.
            on_manifold = problem.eq is None or bool(problem.eq.is_satisfied(x0))
            if problem.is_feasible(x0) and on_manifold:
                return SolveResult(
                    solution=x0,
                    status=SolveStatus.FEASIBLE,
                    message="",
                    solver="",
                    n_iterations=0,
                )
        active = problem.ineq[-1]
        # When the active layer is the *only inequality* it may know a strictly
        # interior point in closed form (an ellipsoid's center, or an imbalance band's
        # center on the equality manifold). Taking that point certifies feasibility
        # with no Phase I solve, and sidesteps a Phase I shape that is hard to solve:
        # a low-rank slack layer alone has no curvature off its own rows, so its
        # Newton system is singular. (A direct layer alone takes the slack form, see
        # ``Problem.make_phase1``, issue #107.) The equality
        # manifold is handed to the layer so it can return a point on it;
        # ``is_feasible`` checks only the inequalities, so the manifold residual is
        # re-checked here (the same ``is_satisfied`` gate as the x0 short-circuit)
        # before accepting. Fall through to the iterative Phase I when the layer offers no
        # such point. With background inequalities the layer's own point need not
        # satisfy them, so it cannot be returned verbatim.
        if len(problem.ineq) == 1:
            interior = active.interior_point(problem.eq)
            if interior is not None and problem.is_feasible(interior):
                on_manifold = problem.eq is None or bool(
                    problem.eq.is_satisfied(interior)
                )
                if on_manifold:
                    return SolveResult(
                        solution=interior,
                        status=SolveStatus.FEASIBLE,
                        message="Active layer provided strictly feasible point",
                        solver="hook",
                        n_iterations=0,
                    )
        if isinstance(active, DirectConstraintLayer):
            # Direct form: ``make_phase1`` hoists the active layer to the objective;
            # ``self.solve`` then cascades the backgrounds via its own feasibility
            # seeding (a recursion on one fewer layer). With no background layers,
            # ``make_phase1`` builds the slack form instead (issue #107).
            return self._solve_active_phase1(
                problem,
                x0 if x0 is not None else np.zeros(problem.dimension),
                on_infeasible=on_infeasible,
            )
        # Slack form: the backgrounds stay hard, so feasibilize them first (a
        # recursion on one fewer layer), then build the slack problem -- whose
        # augmented start is feasible by construction -- and solve it.
        background = problem.ineq[:-1]
        background_result: SolveResult | None = None
        if background:
            background_problem = Problem(eq=problem.eq, ineq=background)
            try:
                background_result = self._solve_feasibility(
                    background_problem, x0, on_infeasible=on_infeasible
                )
            except ProblemCertifiablyInfeasibleError as e:
                # The background layers alone are infeasible: the same certificate,
                # with zero multipliers on the active layer, speaks for ``problem``.
                if e.result.certificate is not None:
                    e.result = _farkas_certificate(
                        e.result, background_problem, problem
                    )
                raise
            seed = np.asarray(background_result.solution)
        else:
            seed = x0 if x0 is not None else np.zeros(problem.dimension)
        # The background solve is this layer's own Phase I seed, so its result nests
        # under this layer's: result.phase1 is the background cascade, one level per
        # layer (``_phase1_part`` drops it when no Phase I ran there).
        background_phase1 = (
            None if background_result is None else self._phase1_part(background_result)
        )
        # The background solve may already have landed inside the active layer: its
        # point is the background's analytic center, or a step past its threshold,
        # either of which can satisfy the active layer too. Then the slack problem
        # has nothing to do, and solving it anyway can do harm, since its barrier
        # need not be bounded below (see ``_SlackObjective``).
        if background:
            on_manifold = problem.eq is None or bool(problem.eq.is_satisfied(seed))
            if problem.is_feasible(seed) and on_manifold:
                return SolveResult(
                    solution=seed,
                    status=SolveStatus.FEASIBLE,
                    message="The background layers' feasible point satisfies every layer",
                    solver="",
                    n_iterations=0,
                    phase1=background_phase1,
                )
        result = self._solve_active_phase1(problem, seed, on_infeasible=on_infeasible)
        if result.phase1 is None and background_phase1 is not None:
            result = replace(result, phase1=background_phase1)
        return result

    def _solve_active_phase1(
        self,
        problem: Problem,
        seed: npt.NDArray[np.float64],
        on_infeasible: OnInfeasible,
    ) -> SolveResult:
        """Run the active layer's Phase I, explaining a marginal verdict.

        Delegates to ``_solve_phase1_from``. A ``ProblemMarginallyFeasibleError`` is
        re-raised with a hint about an empty interior appended to its message
        (``_add_empty_interior_hint``), naming any opposed rows of the problem's linear
        layers.

        Parameters
        ----------
         problem : Problem
            The feasibility problem whose active layer Phase I targets.
         seed : npt.NDArray[np.float64]
            The Phase I seed, of length M.
         on_infeasible : OnInfeasible
            Forwarded to ``_solve_phase1_from``.

        Returns
        -------
         result : SolveResult
            The Phase I result.

        Raises
        ------
         ProblemMarginallyFeasibleError
            Propagated from ``_solve_phase1_from``, with the hint added.

        """
        try:
            return self._solve_phase1_from(problem, seed, on_infeasible=on_infeasible)
        except ProblemMarginallyFeasibleError as e:
            _add_empty_interior_hint(e, problem)
            raise

    @staticmethod
    def _phase1_part(result: SolveResult) -> SolveResult | None:
        """Return a feasibility result for a ``phase1`` part, or ``None`` if no Phase I ran.

        ``_solve_feasibility`` returns a full Phase I result (it carries an
        objective, the Phase I problem's) when a Phase I solve ran, and a bare
        FEASIBLE result (no objective) when it found a point without one: a supplied
        ``x0`` that was already feasible, the equality-only projection, or a layer's
        closed-form interior point. A bare result that itself carries a ``phase1``
        (the background layers needed a Phase I, the active layer none) is kept, so
        that cascade is not lost.

        Parameters
        ----------
         result : SolveResult
            A result returned by ``_solve_feasibility``.

        Returns
        -------
         phase1 : SolveResult | None
            ``result`` when it records a Phase I solve, otherwise ``None``.

        """
        if result.objective is None and result.phase1 is None:
            return None
        return result

    def _solve_phase1_from(
        self,
        problem: Problem,
        seed: npt.NDArray[np.float64],
        on_infeasible: OnInfeasible = "raise",
    ) -> SolveResult:
        """Build and solve the Phase I problem from a seed, boxing it if it is flat.

        A barrier Phase I has no center when its region has a recession direction
        along which its objective is constant and some constraint strictly
        decreases: the log barrier falls without bound along the ray. The barrier's
        ray watch reports this as a ``RecessionDirectionError`` that is not
        ``unbounded``, chained under ``InteriorPointMethodError``. The original
        problem may be perfectly well behaved (issue #28's linear program: a
        variable bounded only below, which no constraint of the active layer
        involves). Phase I is then rebuilt with the box |w_j - seed_j| ≤ R as a
        background layer, which makes its region compact so the central path
        exists. Phase I stops at its first strictly feasible point, which is
        strictly feasible for the original problem whether or not it is in the box.

        The box can make a feasible problem look infeasible when R is too small, so
        a certificate of infeasibility from a boxed solve is no verdict on the
        original: R grows by ``_PHASE1_BOX_GROWTH`` and Phase I runs again, up to
        ``_PHASE1_BOX_ATTEMPTS`` boxed solves in all. R starts at
        ``_PHASE1_BOX_SCALE`` times max(1, ‖seed‖∞), well clear of the seed's own
        scale. Phase I problems without a flat ray never see the box, so they are
        solved exactly as before.

        A marginal verdict (the slack's minimum over the box is about zero) whose
        point lies well inside the box, within ``_PHASE1_BOX_INTERIOR`` R of its
        center in every coordinate, is raised at once. The box only ever raises the
        minimum slack, so the original problem's minimum is about zero or less, and
        the box did not hold the point back; a wider box would repeat the same solve
        (issue #58: an equality written as two opposed inequalities, beside variables
        bounded only below, ran the identical Phase I four times). A marginal verdict
        from a numerical breakdown carries no computed point and grows the box like
        a certificate.

        When every boxed solve ends with an infeasibility verdict, a
        ``ProblemMarginallyFeasibleError`` chained from the last one is raised: no
        feasible point was found within the largest box, but a box's certificate
        does not prove the original problem infeasible. When a boxed solve fails
        some other way, the original flat-ray failure is raised.

        Parameters
        ----------
         problem : Problem
            The feasibility problem (``obj`` is ``None``).
         seed : npt.NDArray[np.float64]
            The Phase I seed, of length M, satisfying the background layers.
         on_infeasible : OnInfeasible
            Forwarded to ``_solve_phase1``.

        Returns
        -------
         result : SolveResult
            The Phase I result, as from ``_solve_phase1``.

        Raises
        ------
         InteriorPointMethodError
            When Phase I fails other than along a flat ray, or along one and a boxed
            solve fails other than with an infeasibility verdict.
         ProblemInfeasibleError
            Propagated from the unboxed solve.
         ProblemCertifiablyInfeasibleError
            Propagated from a boxed solve whose certificate, with the box's
            multipliers dropped, still proves ``problem`` infeasible (an affine
            problem only; see ``_farkas_certificate``).
         ProblemMarginallyFeasibleError
            Propagated from a boxed solve whose point lies well inside the box, or
            raised when every boxed solve ends with an infeasibility verdict. (Any
            other boxed certificate is not propagated, since the box may be what
            made the problem infeasible.)

        """
        phase1_problem, x0_phase1 = problem.make_phase1(seed)
        try:
            return self._solve_phase1(
                problem, phase1_problem, x0_phase1, on_infeasible=on_infeasible
            )
        except InteriorPointMethodError as e:
            if not _follows_flat_ray(e):
                raise
            failure = e
        radius = _PHASE1_BOX_SCALE * max(1.0, float(np.max(np.abs(seed), initial=0.0)))
        verdict: (
            ProblemCertifiablyInfeasibleError | ProblemMarginallyFeasibleError | None
        ) = None
        for _ in range(_PHASE1_BOX_ATTEMPTS):
            phase1_problem, x0_phase1 = problem.make_phase1(seed, radius=radius)
            # ``make_phase1`` centers the box on the (projected) seed it returns.
            center = np.asarray(x0_phase1)[: problem.dimension]
            try:
                return self._solve_phase1(
                    problem, phase1_problem, x0_phase1, on_infeasible=on_infeasible
                )
            except ProblemMarginallyFeasibleError as e:
                if self._inside_box(e.result, center, radius):
                    raise
                verdict = e
            except ProblemCertifiablyInfeasibleError as e:
                if e.result.certificate is not None:
                    # A certificate restated over ``problem``'s own layers, the box's
                    # multipliers dropped, and checked against its rows: the box
                    # did not make the problem infeasible.
                    raise
                verdict = e
            except ProblemInfeasibleError:
                pass
            radius *= _PHASE1_BOX_GROWTH
        if verdict is None:
            raise failure
        raise ProblemMarginallyFeasibleError(
            message=(
                "Phase I could not find a feasible point. Its region has a flat "
                "recession direction, and inside the box |w - seed| <= "
                f"{radius / _PHASE1_BOX_GROWTH:.3g} it found none ({verdict}). A "
                "boxed verdict does not prove the problem infeasible."
            ),
            result=verdict.result,
        ) from verdict

    @staticmethod
    def _inside_box(
        result: SolveResult, center: npt.NDArray[np.float64], radius: float
    ) -> bool:
        """Whether a boxed Phase I result is a computed point well inside its box.

        Parameters
        ----------
         result : SolveResult
            The result a boxed Phase I verdict carries.
         center : npt.NDArray[np.float64]
            The box center, of the original dimension.
         radius : float
            The box half-width R.

        Returns
        -------
         inside : bool
            True when ``result`` holds a computed point (it has an objective; the
            results of a numerical breakdown hold the untouched seed and none) within
            ``_PHASE1_BOX_INTERIOR`` R of ``center`` in every coordinate.

        """
        if result.objective is None:
            return False
        x = np.asarray(result.solution)[: center.size]
        offset = float(np.max(np.abs(x - center), initial=0.0))
        return offset <= _PHASE1_BOX_INTERIOR * radius

    @staticmethod
    def _phase1_start_is_accepted(
        phase1_problem: Problem, x0_phase1: npt.NDArray[np.float64]
    ) -> bool:
        """Whether the feasibility short-circuit accepts a Phase I start.

        The same test ``_solve_feasibility`` applies to a supplied start: strictly
        feasible for every inequality layer and on the equality manifold.

        Parameters
        ----------
         phase1_problem : Problem
            The Phase I problem.
         x0_phase1 : npt.NDArray[np.float64]
            Its start.

        Returns
        -------
         accepted : bool
            True when the start short-circuits the inner feasibility solve.

        """
        on_manifold = phase1_problem.eq is None or phase1_problem.eq.is_satisfied(
            x0_phase1
        )
        return bool(phase1_problem.is_feasible(x0_phase1) and on_manifold)

    def _solve_phase1(
        self,
        problem: Problem,
        phase1_problem: Problem,
        x0_phase1: npt.NDArray[np.float64],
        on_infeasible: OnInfeasible = "raise",
    ) -> SolveResult:
        """Solve a Phase I problem as a feasibility solve and recover the result.

        Attaches a zero feasibility threshold to the Phase I objective (so the solve
        stops at the first strictly feasible iterate), solves through ``self``, drops
        any augmenting slack from the solution, and raises an infeasibility error when
        the recovered point is not strictly feasible for the original problem: the
        certified variant when the Phase I dual value is positive, the marginal one
        otherwise.

        Parameters
        ----------
         problem : Problem
            The original feasibility problem, used to drop the slack and to check the
            recovered point.
         phase1_problem : Problem
            The Phase I problem from ``Problem.make_phase1``; it must carry an
            objective.
         x0_phase1 : npt.NDArray[np.float64]
            Starting point for ``phase1_problem``. The slack form appends the slack, so
            its length is M + 1; the direct form's is M.
         on_infeasible : OnInfeasible
            How the solve responds to an infeasibility certificate; it also decides
            whether a numerical breakdown is converted (see Notes).

        Returns
        -------
         result : SolveResult
            The Phase I result, with ``solution`` truncated to the original dimension M.

        Raises
        ------
         ProblemMarginallyFeasibleError
            When the Phase I solve breaks down numerically (``NewtonStepError`` or
            ``BacktrackingLineSearchError``, bare or as the cause of the barrier's
            ``InteriorPointMethodError``) under ``on_infeasible="raise"``, or when
            the recovered point is not strictly feasible but the Phase I dual value is
            not positive by more than rounding (as for a feasible set with empty
            interior; see ``_certifies_infeasibility``).
         NewtonStepError
            Propagated unchanged from the Phase I solve under
            ``on_infeasible="continue"``.
         BacktrackingLineSearchError
            Propagated unchanged from the Phase I solve under
            ``on_infeasible="continue"``.
         InteriorPointMethodError
            Propagated unchanged from the Phase I solve when it was not caused by a
            breakdown (a recession ray, say, which ``_solve_phase1_from`` handles), or
            under ``on_infeasible="continue"``.
         ProblemCertifiablyInfeasibleError
            When the recovered point is not strictly feasible for ``problem`` and the
            Phase I dual value is positive by more than rounding
            (``_certifies_infeasibility``); also propagated unchanged when the inner
            solve raises it.
         ValueError
            Propagated unchanged from the inner solve, for a problem the solver cannot
            represent.

        Notes
        -----
        Under ``on_infeasible="raise"``, a Phase I solve that breaks down numerically
        raises ``ProblemMarginallyFeasibleError`` rather than propagating the low-level
        failure. Phase I's whole contract is to answer feasible-or-not, so a breakdown
        here is the answer "could not find a feasible point". Such breakdowns cluster
        just inside the infeasible side, where the feasible set is empty or vanishingly
        thin and the iterates are driven onto the boundary; without the conversion,
        callers would see an internal error about slack signs or a descent direction,
        several layers below anything they control. The conversion deliberately does not
        claim a certificate: the marginal variant says the problem may be infeasible
        without proving it.

        The primal-dual solver raises the breakdown bare. The barrier engine wraps it
        as ``InteriorPointMethodError`` from ``CenteringStepError`` from the breakdown,
        so a barrier failure is converted when its cause chain reaches a breakdown
        before any recession ray (``_numerical_breakdown``; issue #72). A flat ray
        must reach ``_solve_phase1_from``, which retries it inside a box.

        The ``SolveResult`` that exception carries exists to satisfy its contract. For
        a bare breakdown it holds the Phase I seed, not a computed point, since the
        numerical exceptions carry no iterate to attach; for a barrier failure, the
        last Phase I iterate. Either way its ``solution`` is not a minimum-violation
        answer, and it has no ``objective``.

        That is also why the conversion does not apply under
        ``on_infeasible="continue"``: there the caller has asked for a best-effort point
        and will consume ``solve_result.solution`` as one, possibly returning it as its
        own answer. Rather than pass off an untouched seed as a minimum-violation
        solution, that path lets the breakdown propagate unchanged.

        Only the numerical-failure family is converted. A ``ValueError`` reports a
        problem the solver cannot represent, such as a layer shape it does not support;
        that is a caller error, not a verdict about the feasible set, and relabelling it
        would hide a real defect behind a plausible-looking infeasibility. An
        infeasibility verdict raised by the inner solve is already the answer and
        propagates untouched. The conversion is also scoped to Phase I: the same
        breakdown in the optimization path surfaces as itself.

        """
        transformed = replace(
            phase1_problem,
            obj=none_throws(phase1_problem.obj).with_feasibility_threshold(0.0),
        )
        # A slack-form start (the variable gains a trailing slack) is feasible by
        # construction, so the inner solve's own feasibility seeding returns it at
        # once. A start that fails that test, from rounding the construction could
        # not absorb, would instead be transformed again, each level adding a slack,
        # without end (issue #48): stop here. A direct-form start need only satisfy
        # the background layers, which the inner solve cascades with one layer fewer.
        slack_form = np.asarray(x0_phase1).size > problem.dimension
        if slack_form and not self._phase1_start_is_accepted(transformed, x0_phase1):
            raise ProblemMarginallyFeasibleError(
                message=(
                    "Phase I could not find a feasible point: its constructed start "
                    "is not strictly feasible to working precision."
                ),
                result=SolveResult(
                    solution=np.asarray(x0_phase1)[: problem.dimension],
                    status=SolveStatus.INFEASIBLE,
                    message="Phase I's start failed its own feasibility test.",
                    solver=type(self).__name__,
                    n_iterations=0,
                ),
            )
        # The active layer of a direct-form Phase I is the objective itself.
        direct_active = None if slack_form else problem.ineq[-1]
        try:
            result = self.solve(transformed, x0_phase1, on_infeasible=on_infeasible)
        except ProblemCertifiablyInfeasibleError as e:
            # Raised inside the solve: by the engine's own dual test on this Phase
            # I, or by a deeper level of the cascade, whose certificate (if any) is
            # remapped by layer. A slack-form start is feasible by construction, so
            # there a verdict without one is this Phase I's and its raw multipliers
            # are read as such. A direct-form solve seeds its background layers
            # first, so there a verdict without a certificate may be theirs, and its
            # multipliers are not reinterpreted.
            if slack_form or e.result.certificate is not None:
                e.result = _farkas_certificate(
                    e.result,
                    transformed,
                    problem,
                    direct_active=direct_active,
                )
            raise
        except (
            NewtonStepError,
            BacktrackingLineSearchError,
            InteriorPointMethodError,
        ) as e:
            breakdown = (
                _numerical_breakdown(e)
                if isinstance(e, InteriorPointMethodError)
                else e
            )
            if breakdown is None:
                raise
            if on_infeasible != "raise":
                # The caller asked to continue to a best-effort point, and Phase
                # I has none to give: these exceptions carry only a message, no
                # iterate. Manufacturing one would hand back the untouched seed
                # -- for the direct form often just zeros -- and consumers read
                # ``solve_result.solution`` as a minimum-violation answer
                # (a caller may return it as its own result). A
                # breakdown that speaks for itself beats a verdict carrying a
                # point nobody computed.
                raise

            last = (
                np.asarray(e.last_iterate)
                if isinstance(e, InteriorPointMethodError)
                else None
            )
            if last is not None and (
                last.size != np.asarray(x0_phase1).size or not np.all(np.isfinite(last))
            ):
                last = None
            raise ProblemMarginallyFeasibleError(
                message=(
                    "Phase I could not find a feasible point: the solve broke down "
                    f"numerically ({type(breakdown).__name__}: {breakdown}). The "
                    "problem may be infeasible, or feasible by too thin a margin to "
                    "locate."
                ),
                result=SolveResult(
                    solution=(np.asarray(x0_phase1) if last is None else last)[
                        : problem.dimension
                    ],
                    status=SolveStatus.INFEASIBLE,
                    message=(
                        "Phase I broke down numerically; this result carries the "
                        + (
                            "Phase I seed, not a computed point."
                            if last is None
                            else "last Phase I iterate, not a minimum-violation point."
                        )
                    ),
                    solver=type(self).__name__,
                    n_iterations=0,
                ),
            ) from e
        # Slack-form augments the variable with a trailing slack; drop it. The
        # direct form's solution already has the original dimension, so the slice
        # is a no-op there. (This de-augments the *return* path for every solver,
        # including primal-dual, whose ``finalize_solution`` is the identity; the
        # barrier adapter additionally de-augments its ``on_infeasible``
        # exception/best-effort results, which are raised from inside the IPM loop
        # and never reach this line.)
        recovered = np.asarray(result.solution)[: problem.dimension]
        if not problem.is_feasible(recovered):
            # A Phase I transform always carries inequalities, so solving it
            # always yields a result with an objective and a dual value; use
            # none_throws so a violated invariant fails loudly at the source
            # rather than embedding nan in the infeasibility message.
            dual_value = none_throws(none_throws(result.objective).dual_value)
            # Only a positive dual value bounds the minimal slack away from zero
            # and so proves infeasibility, and it must be positive by more than
            # rounding (``_certifies_infeasibility``, issue #70). Otherwise the
            # slack's optimum may be zero: a feasible set with empty interior (an
            # equality written as two opposed inequalities, issue #57) ends
            # exactly here, with the slack a hair above zero and the dual a hair
            # either side of it. That is the barrier engine's marginal verdict too.
            if _certifies_infeasibility(
                dual_value, none_throws(result.objective).value
            ):
                raise ProblemCertifiablyInfeasibleError(
                    message=(
                        "Phase I converged but the recovered point is not strictly "
                        "feasible for the original problem; the problem is "
                        f"infeasible (Phase I dual value: {dual_value:.3e} > 0)."
                    ),
                    result=_farkas_certificate(
                        result, transformed, problem, direct_active=direct_active
                    ),
                )
            raise ProblemMarginallyFeasibleError(
                message=(
                    "Phase I converged but the recovered point is not strictly "
                    "feasible for the original problem. The dual value "
                    f"{dual_value:.3e} does not certify infeasibility: the problem "
                    "may be infeasible, or feasible with an empty interior."
                ),
                result=result,
            )
        return replace(result, solution=recovered)

    def _feasible_result(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
    ) -> SolveResult:
        """Wrap an already-feasible iterate as a zero-iteration feasibility result.

        ``_solve_feasibility`` returns a bare ``SolveResult`` with no objective when no
        Phase I runs: the supplied iterate was already feasible, or a sole direct layer
        supplied an interior point. ``BarrierSolver`` and ``PrimalDualSolver``, whose
        feasibility solves otherwise return a full result, lift that point here.

        The objective value reported is the largest constraint value of the active
        (last) layer at x, which is negative for a strictly feasible point, or 0.0 when
        there is no constraint value. The result carries zero multipliers, an infinite
        suboptimality, a dual value of -inf, empty ``BarrierDiagnostics``, and
        ``solver`` set to ``"barrier"``; ``PrimalDualSolver`` replaces the last two.

        Parameters
        ----------
         problem : Problem
            The feasibility problem that x satisfies.
         x : npt.NDArray[np.float64]
            A strictly feasible point, of length M.

        Returns
        -------
         result : SolveResult
            A FEASIBLE result at x with zero iterations.

        """
        # ``problem.ineq`` is non-empty here, but a layer may yield a zero-length
        # constraint vector at ``x``; ``np.max`` of an empty array raises, so treat
        # "no constraint values" the same as "no inequalities" (boundary 0.0).
        last_constraints = (
            problem.ineq[-1].constraints(x) if problem.ineq else np.empty(0)
        )
        objective_value = (
            float(np.max(last_constraints)) if last_constraints.size > 0 else 0.0
        )
        num_eq = problem.eq.num_eq_constraints if problem.eq is not None else 0
        return SolveResult(
            solution=np.asarray(x),
            status=SolveStatus.FEASIBLE,
            message="Starting iterate is already feasible; no Phase I needed.",
            solver="barrier",
            n_iterations=0,
            objective=ObjectiveOutcome(
                value=objective_value,
                suboptimality=float("inf"),
                dual_value=float("-inf"),
            ),
            duals=_duals_from(
                np.zeros(num_eq),
                np.zeros(problem.num_inequality_constraints()),
            ),
            diagnostics=BarrierDiagnostics(),
            phase1=None,
        )


class EqualitySolver(FeasibilitySolver):
    """Feasibility solver for linear equality constraints A x = b.

    Projects onto the affine set {x : A x = b}: it returns the nearest point to a
    supplied x0, or the minimum-norm point when none is given. A dense A is handled
    through its SVD, a sparse A through the KKT saddle system of the constraint layer.
    The equality data and the cached SVD live on an ``EqualityConstraintLayer``, so
    several solvers can share one layer and its warm SVD; ``A``, ``b`` and ``svd_A``
    delegate to it. ``initialize_barrier_parameter`` serves barrier solvers with
    equality constraints.

    Parameters
    ----------
     A : npt.NDArray[np.float64] | None
        Equality constraint matrix, of shape (p, M). Give either ``A`` and ``b`` or
        ``constraint``: passing ``constraint`` together with either of them, or neither
        form, makes the constructor raise ``ValueError``.
     b : npt.NDArray[np.float64] | None
        Equality right-hand side, of length p. A length that does not match ``A`` fails
        an assertion in ``EqualityConstraintLayer``.
     settings : OptimizationSettings | None
        Solver settings, read for the trace and verbosity; ``None`` uses the defaults.
     constraint : EqualityConstraintLayer | None
        A prebuilt equality layer, possibly shared with other solvers.

    """

    def __init__(
        self,
        A: npt.NDArray[np.float64] | None = None,
        b: npt.NDArray[np.float64] | None = None,
        settings: OptimizationSettings | None = None,
        constraint: EqualityConstraintLayer | None = None,
    ) -> None:
        if settings is None:
            self.settings: OptimizationSettings = OptimizationSettings()
        else:
            self.settings = settings
        if self.settings.observability.verbose:
            _configure_verbose_logging()

        # Accept either a pre-built ``EqualityConstraintLayer`` (so several
        # solvers can share one layer and its warm SVD) or the raw ``(A, b)``.
        if constraint is not None:
            if A is not None or b is not None:
                raise ValueError(
                    "EqualitySolver accepts either `constraint` or `(A, b)`, not both."
                )
            self.constraint: EqualityConstraintLayer = constraint
        elif A is not None and b is not None:
            self.constraint = EqualityConstraintLayer(A, b)
        else:
            raise ValueError(
                "EqualitySolver requires either a `constraint` layer or both "
                "`A` and `b`."
            )

    @property
    def A(self) -> npt.NDArray[np.float64]:
        """Return the equality matrix A, delegated to the constraint layer.

        Returns
        -------
         A : npt.NDArray[np.float64]
            The matrix, of shape (p, M); dense, or ``scipy.sparse`` when the layer holds
            a sparse matrix.

        """
        return self.constraint.A

    @property
    def b(self) -> npt.NDArray[np.float64]:
        """Return the equality right-hand side b, delegated to the constraint layer.

        Returns
        -------
         b : npt.NDArray[np.float64]
            The right-hand side, of length p.

        """
        return self.constraint.b

    @property
    def num_eq_constraints(self) -> int:
        """Return the number of equality constraints.

        Returns
        -------
         p : int
            The row count of A.

        """
        return self.constraint.num_eq_constraints

    @property
    def num_ineq_constraints(self) -> int:
        """Return the number of inequality constraints, which is zero.

        Returns
        -------
         m : int
            Always 0.

        """
        return 0

    def solve(
        self,
        x0: npt.NDArray[np.float64] | None = None,
        **kwargs: Any,
    ) -> SolveResult:
        """Solve A x = b, projecting x0 onto the solution set when one is given.

        A supplied x0 that already satisfies A x = b to rounding
        (``EqualityConstraintLayer.is_satisfied``) is returned unchanged. Otherwise the
        result is the
        Euclidean projection of x0 onto {x : A x = b}, or the minimum-norm solution when
        x0 is ``None``. A dense A uses the cached SVD (see Notes); a sparse A goes
        through ``_project_via_saddle``.

        Parameters
        ----------
         x0 : npt.NDArray[np.float64] | None
            Point to project, of length M, or ``None``.
         **kwargs : Any
            Ignored; accepted for the ``FeasibilitySolver.solve`` signature.

        Returns
        -------
         res : SolveResult
            A FEASIBLE result with zero iterations, whose ``solution`` satisfies the
            equality.

        Raises
        ------
         ProblemInfeasibleError
            When b is not in the range of A. For a dense A the test is relative,
               ‖U_r U_r^T b - b‖ > 1e-8 max(1, ‖b‖),
            where U_r holds the retained left singular vectors; for a sparse A it is
            propagated from ``_project_via_saddle``.

        Notes
        -----
        With x0 given, the projection solves
           minimize    ‖x - x0‖^2
           subject to  A x = b.
        The Lagrangian is
           L(x, ν) = ‖x - x0‖^2 + ν^T (A x - b),
        and setting its gradient in x to zero gives
           2 (x - x0) + A^T ν = 0,   so   x = x0 - (1/2) A^T ν.
        Substituting gives the dual function
           g(ν) = -(1/4) ν^T A A^T ν + ν^T (A x0 - b),
        which is maximized where
           A A^T ν_star = 2 (A x0 - b).
        The solution is then
           x_star = x0 - (1/2) A^T ν_star.

        A need not have full rank. With the thin SVD A = U diag(s) V^T, (A A^T)^{-1} is
        applied as
           U diag(1 / (s^2 + δ^2)) U^T,
        a Tikhonov-damped inverse (``numerical_helpers.tikhonov_filter``) that drops
        singular values at or below δ = 1e-12 s_max and damps those just above it, so a
        redundant row is ignored and a nearly redundant one is not amplified. Without
        x0, the minimum-norm solution is
           x = V diag(s / (s^2 + δ^2)) U^T b.
        The damping perturbs each retained mode by a relative δ^2 / (s^2 + δ^2),
        negligible unless s is near the floor.

        Both branches reuse the SVD cached on the layer. Given it, the minimum-norm
        branch costs O(k (p + M)), with k = min(p, M), and the x0 branch adds two
        products with A, O(p M).

        """
        if x0 is not None and self.constraint.is_satisfied(x0):
            self.settings.trace.on_feasible_initial_guess()
            return SolveResult(
                solution=x0,
                status=SolveStatus.FEASIBLE,
                message="",
                solver="",
                n_iterations=0,
            )

        # A sparse A has no SVD path (svd_A is dense-only); project through the
        # injected saddle instead, which keeps A sparse when the layer carries a
        # SparseSaddleFactory.
        if scipy.sparse.issparse(self.A):
            return self._project_via_saddle(x0)

        # If A = U * s * Vh, then we seek to solve:
        # U * s * Vh * x = b
        #
        # Then s * Vh * x = U^T * b
        # Vh * x = (U^T * b) / s
        # x = Vh^T * (U^T * b) / s
        svd_start = time.time()

        U, s, Vh = self.svd_A()
        b = self.b
        # Tikhonov-damped SVD pseudo-inverse (see
        # ``numerical_helpers.tikhonov_filter``) rather than a hard rank cut then
        # ``1 / s^2``: a redundant constraint row (zero singular value) is
        # dropped, and a singular value that lands just above the floor is damped
        # instead of amplified, so a rank-deficient ``A`` stays numerically
        # stable. ``power == 2`` filters ``(A A^T)^{-1}``; ``power == 1`` the
        # pseudo-inverse of ``A`` for the min-norm branch.
        filt_aat, rank = tikhonov_filter(s, power=2)
        U_r = U[:, 0:rank]
        # Range test: ``b`` must lie in range(A) = range(U_r). Use a relative
        # residual (scaled by ``||b||``) rather than ``np.allclose``'s default
        # tolerances, which mis-fire for a poorly-scaled ``b``.
        residual = float(np.linalg.norm(U_r @ (U_r.T @ b) - b))
        if residual > 1e-8 * max(1.0, float(np.linalg.norm(b))):
            raise ProblemInfeasibleError("b was not in the range of A.")

        if x0 is not None:
            # Step 1: find nu such that (A A^T) nu = 2 (A x0 - b) =: rhs. With
            # A = U diag(s) V^T, the Tikhonov-regularized (A A^T + lmbda^2 I)^{-1}
            # acting on the range is U diag(1 / (s^2 + lmbda^2)) U^T (the
            # ``power == 2`` filter, zero outside the retained span). Up to the
            # negligible damping this is exact when A is full rank, and it stays
            # stable when A is not.
            rhs = 2.0 * (self.A @ x0 - b)
            nu_star = U @ (filt_aat * (U.T @ rhs))

            # Step 2: Calculate x as x0 - (1/2) * A^T nu_star.
            x = x0 - 0.5 * (self.A.T @ nu_star)
        else:
            filt_a, _ = tikhonov_filter(s, power=1)
            x = Vh.T @ (filt_a * (U.T @ b))

        svd_elapsed = 1000 * (time.time() - svd_start)
        self.settings.trace.on_svd_done(svd_elapsed)

        return SolveResult(
            solution=x,
            status=SolveStatus.FEASIBLE,
            message="",
            solver="",
            n_iterations=0,
        )

    def _project_via_saddle(self, x0: npt.NDArray[np.float64] | None) -> SolveResult:
        """Project onto A x = b for a sparse A, through the injected saddle system.

        Solves the same projection as ``solve``,
           minimize    ‖x - x0‖^2
           subject to  A x = b,
        with x0 = 0 when it is ``None`` (the minimum-norm solution), through its KKT
        system
           | 2 I  A^T | | x |   | 2 x0 |
           |  A    0  | | ν | = |  b   |.
        Routing it through ``EqualityConstraintLayer.saddle_system`` reuses the injected
        ``SaddleFactory``, so a ``SparseSaddleFactory`` keeps A sparse throughout and no
        SVD of A is formed. The solution is then checked directly, since a
        borderline-singular Schur complement can pass the Cholesky factorization with a
        bogus multiplier.

        Parameters
        ----------
         x0 : npt.NDArray[np.float64] | None
            Point to project, of length M, or ``None``.

        Returns
        -------
         res : SolveResult
            A FEASIBLE result with zero iterations, whose ``solution`` satisfies the
            equality.

        Raises
        ------
         ProblemInfeasibleError
            When b is not in the range of A: translated from the ``NewtonStepError`` the
            saddle solve raises, or detected by the relative residual test
               ‖A x - b‖ > 1e-8 max(1, ‖b‖).

        """
        projection_start = time.time()
        M = self.constraint.dimension
        hessian = DiagonalSystem(2.0 * np.ones(M))
        b_top = 2.0 * x0 if x0 is not None else np.zeros(M)
        try:
            x, _ = self.constraint.saddle_system(hessian).solve(b_top, self.b)
        except NewtonStepError as e:
            raise ProblemInfeasibleError("b was not in the range of A.") from e
        # The Schur solve only flags infeasibility when its Cholesky falls
        # through to the SVD range test; a borderline-singular Schur complement
        # can slip past Cholesky with a bogus multiplier. Verify feasibility
        # directly and unconditionally.
        residual = float(np.linalg.norm(self.A @ x - self.b))
        if residual > 1e-8 * max(1.0, float(np.linalg.norm(self.b))):
            raise ProblemInfeasibleError("b was not in the range of A.")
        # on_svd_done is reused as a generic "projection done" bucket; no SVD
        # is formed in this path.
        self.settings.trace.on_svd_done(1000 * (time.time() - projection_start))
        return SolveResult(
            solution=x,
            status=SolveStatus.FEASIBLE,
            message="",
            solver="",
            n_iterations=0,
        )

    def svd_A(
        self,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Return the thin SVD of A, cached on the constraint layer.

        Returns
        -------
         U : npt.NDArray[np.float64]
            Left singular vectors, of shape (p, k), with k = min(p, M).
         s : npt.NDArray[np.float64]
            Singular values in descending order, of length k.
         Vh : npt.NDArray[np.float64]
            Transposed right singular vectors, of shape (k, M).

        Raises
        ------
         NotImplementedError
            When A is sparse. Propagated from ``EqualityConstraintLayer.svd_A``.

        """
        return self.constraint.svd_A()

    def initialize_barrier_parameter(
        self,
        gradient: npt.NDArray[np.float64],
        grad_phi: npt.NDArray[np.float64],
        num_ineq: int,
        outer_tol: float,
        super_init: float,
    ) -> float:
        """Compute an equality-aware initial barrier parameter t0.

        Serves any barrier solver that holds an ``EqualitySolver``; ``BarrierSolver``
        calls it under its ``EQUALITY_SCHUR`` strategy, the default when equality
        constraints are present.

        Following (Boyd and Vandenberghe, 2004, section 11.3.1), it picks the t that
        best centers x0, the least-squares solution over t and ν of
           minimize ‖t ∇f0(x0) + ∇φ(x0) + A^T ν‖,
        where φ is the log barrier. Eliminating ν projects onto the null space of A
        through
           P = I - A^T (A A^T)^{-1} A,
        which gives
           t_ls = -∇f0^T P ∇φ / (∇f0^T P ∇f0).
        The result is
           t0 = min(m / ε, max(super_init, t_ls)),
        where the cap m / ε is the value at which the duality-gap bound m / t already
        meets the outer tolerance ε.

        Parameters
        ----------
         gradient : npt.NDArray[np.float64]
            Objective gradient ∇f0(x0) at the initial iterate, of length M.
         grad_phi : npt.NDArray[np.float64]
            Barrier gradient ∇φ(x0) at the initial iterate, of length M.
         num_ineq : int
            Number of inequality constraints, m.
         outer_tol : float
            Outer duality-gap tolerance, ε.
         super_init : float
            Fallback value and lower bound for t0, from the caller's equality-unaware
            initializer.

        Returns
        -------
         t0 : float
            The initial barrier parameter.

        Raises
        ------
         NotImplementedError
            When A is sparse. Propagated from ``svd_A``.

        Notes
        -----
        (A A^T)^{-1} is applied through the same Tikhonov-damped SVD inverse as
        ``solve``. The denominator ∇f0^T P ∇f0, a Schur complement, is floored at 1e-16,
        so a gradient in the row space of A yields a huge t_ls that the cap then bounds.
        When t_ls is not finite (an extreme scale of A or of the gradients), super_init
        replaces it, so a non-finite t never reaches the barrier loop.

        References
        ----------
        Boyd, Stephen and Vandenberghe, Lieven, Convex Optimization, Cambridge
        University Press, 2004.

        """
        A_grad = self.A @ gradient
        A_grad_phi = self.A @ grad_phi
        U, s, _ = self.svd_A()
        # Tikhonov-damped ``(A A^T)^{-1}`` (see
        # ``numerical_helpers.tikhonov_filter``, ``power == 2``). Damping bounds
        # the ``1 / s^2`` amplification, so the same relative floor as the
        # projection path is safe here, and no equality information is dropped
        # for a merely poorly-scaled ``A``.
        filt_aat, _ = tikhonov_filter(s, power=2)
        z_phi = U @ (filt_aat * (U.T @ A_grad_phi))
        z_grad = U @ (filt_aat * (U.T @ A_grad))
        schur_complement = float(np.dot(gradient, gradient) - np.dot(A_grad, z_grad))
        t_star_s = float(-np.dot(gradient, grad_phi) + np.dot(A_grad, z_phi))
        # Overflow guard: the Tikhonov filter bounds the reciprocal, but a
        # pathological ``A`` / gradient scale can still drive the dot products
        # into ``schur_complement`` / ``t_star_s`` to ``+/- inf`` (or ``nan``
        # from ``inf / inf`` cancellation in the schur term). Falling
        # through to ``min(num_ineq/outer_tol, max(super_init, t_candidate))``
        # then poisons the IPM with a non-finite ``t``. Detect the
        # non-finite case at the cause site and fall back to ``super_init``,
        # the inequality-only Schur initializer the caller already supplied.
        t_candidate = t_star_s / max(schur_complement, 1e-16)
        if not np.isfinite(t_candidate):
            t_candidate = super_init
        return min(num_ineq / outer_tol, max(super_init, t_candidate))


_EMPTY_INTERIOR_HINT: str = (
    "If the problem is feasible, its feasible set may have no strict interior: "
    "cvxium.find_implicit_equalities(problem) names the inequalities that hold with "
    "equality at every feasible point; move them to the EqualityConstraintLayer."
)

_SPECIFIC_HINT_MARKER: str = "implicit equalities (groups of rows whose bounds"


def _add_empty_interior_hint(
    error: ProblemMarginallyFeasibleError, problem: Problem
) -> None:
    """Append a diagnosis of a possibly empty interior to a marginal verdict.

    A marginal Phase I verdict (slack driven to about zero, no certificate) is what a
    feasible set without a strict interior produces (issue #63). When the problem's
    linear layers contain rows that pin a^T w (an equality written as opposed
    inequalities, found by ``LinearInequalityConstraintLayer.implicit_equalities``),
    the hint names them and points at ``Problem.solve``, which presolves them;
    otherwise it points at ``cvxium.find_implicit_equalities``. Phase I nests, so the
    same error can pass through several levels: a level with a specific diagnosis
    replaces the generic hint, and a specific hint is never replaced.

    Parameters
    ----------
     error : ProblemMarginallyFeasibleError
        The verdict to annotate, in place.
     problem : Problem
        The feasibility problem at this level of the cascade.

    """
    if _SPECIFIC_HINT_MARKER in error.message:
        return  # Already carries a specific diagnosis.
    found: list[str] = []
    fixed: list[str] = []  # layers the presolve cannot rebuild
    for index, layer in enumerate(problem.ineq):
        if isinstance(layer, LinearInequalityConstraintLayer):
            equalities = layer.implicit_equalities()
            found.extend(f"layer {index} rows {e.rows.tolist()}" for e in equalities)
            if equalities and not layer.can_restrict_rows():
                fixed.append(f"layer {index} ({type(layer).__name__})")
    if not found:
        if _EMPTY_INTERIOR_HINT not in error.message:
            error.message = f"{error.message} {_EMPTY_INTERIOR_HINT}"
        return
    shown = "; ".join(found[:5]) + ("; ..." if len(found) > 5 else "")
    if fixed:
        remedy = (
            f"The presolve in Problem.solve cannot move them out of {', '.join(fixed)}, "
            "which does not implement restricted_to_rows: implement it (rebuild the "
            "layer on the rows it is given), or move the rows to the "
            "EqualityConstraintLayer yourself."
        )
    else:
        remedy = (
            "Problem.solve moves them to the equality constraint (cvxium.presolve); "
            "calling solver.solve directly does not."
        )
    specific = (
        f"The inequality layers contain {_SPECIFIC_HINT_MARKER} "
        f"pin a^T w, such as opposed pairs g^T w <= h, -g^T w <= -h): {shown}. "
        f"They leave the feasible set with no strict interior. {remedy}"
    )
    base = error.message.replace(f" {_EMPTY_INTERIOR_HINT}", "")
    error.message = f"{base} {specific}"
