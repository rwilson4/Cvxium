"""Primal-dual interior-point solver for a ``Problem`` with inequality constraints.

Defines ``PrimalDualSolver``, which minimizes f0(w) subject to f_i(w) ≤ 0 and optional
equality constraints A w = b by the primal-dual interior-point method (Boyd and
Vandenberghe, 2004, section 11.7). Unlike the barrier method (``BarrierSolver``), it
carries the inequality duals λ as explicit state, follows the central path with Newton
steps on the perturbed KKT residual rather than nested centering, and sets the barrier
parameter adaptively from the surrogate duality gap η = -f^T λ,
   t = μ m / η.

After eliminating Δλ, the modified KKT Hessian is
   H_pd = ∇^2 f0 + ∑ λ_i C_i,   C_i = ∇^2 f_i - (1 / f_i) ∇f_i ∇f_i^T,
which is exactly ``Problem.build_hessian_system`` at objective scale 1 with the duals as
the weights. Each layer's ``hessian_contribution`` already supplies the atom C_i, so the
primal-dual method reuses the structured assembly the barrier method uses.

``PrimalDualSolver.solve`` dispatches on ``problem.eq``:
- No equality constraints: a Mehrotra predictor-corrector step per iteration
  (``_run``).
- Equality constraints: the infeasible-start form of the same Mehrotra step
  (``_run_equality``), which drives A x - b to zero along with the other residuals.
Both paths need a strictly inequality-feasible start. When ``x0`` is omitted or
infeasible, ``Solver._solve_feasibility`` builds one through ``Problem.make_phase1``,
cascading through this same solver. Both paths fall back to adaptive Levenberg-Marquardt
damping when the undamped step admits no feasible move.

The module also holds the private pieces the two paths share: ``_PrimalDualKernel``
(stacked constraint values and Jacobian products), ``_StallWatch`` (stall detection),
``_clamp_dual_after_update`` (dual-positivity repair), ``_PdStepInfo`` (per-step
diagnostics), and ``_pd_solveresult`` (result assembly).

References
----------
Boyd, Stephen and Vandenberghe, Lieven, Convex Optimization, Cambridge University Press,
2004.

"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt

from .._typing import none_throws
from ..exceptions import (
    BacktrackingLineSearchError,
    NewtonStepError,
    OptimizationError,
    ProblemInfeasibleError,
)
from ..linalg.systems import DiagonalSystem, MatrixSystem
from ..problems.result import (
    InfeasibilityCertificate,
    ObjectiveOutcome,
    PrimalDualDiagnostics,
    SolveResult,
    SolveStatus,
)
from ..solvers.barrier_solver import (
    _BarrierAdapter,
)
from ..solvers.line_search import (
    ResidualNormMerit,
    fraction_to_boundary,
    mehrotra_boundary_factor,
    mehrotra_step_cap,
)
from ..solvers.optimization import (
    _RAY_GROWTH,
    _RAY_PATIENCE,
    ProblemCertifiablyInfeasibleError,
    _certifies_infeasibility,
    _dual_scale,
    _duals_from,
    _gap_scale,
    _legacy_solve_status,
    _primal_scale,
    _weak_duality_slack,
)
from ..solvers.settings import (
    LevenbergSettings,
    OptimizationSettings,
    OuterSettings,
)
from ..solvers.solver import Solver

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..problems.problem import (
        OnInfeasible,
        Problem,
    )

# Adaptive Levenberg-Marquardt damping for the PD Newton step. The undamped
# step (``damping = 0``) is tried first every iteration, so well-conditioned
# problems are solved with no regularization. Damping engages only when that
# step cannot produce a feasible move (``_feasible_step`` returns ``None``): the
# modified Hessian is regularized with ``damping * I`` so that ``||dx||`` is
# bounded, curing the near-singular-objective-Hessian failure (e.g. an objective
# whose curvature vanishes along some directions). After a successful step, a
# predicted-vs-actual residual-reduction ratio test relaxes the damping back
# toward zero. The schedule constants are configurable via
# ``OptimizationSettings.primal_dual.damping`` (``LevenbergSettings``); the
# no-equality solver takes a Mehrotra predictor-corrector step on this
# (optionally damped) factorization, the equality solver a single damped Newton
# step with a residual line search.


# Initial damping after a singular modified Hessian in the no-equality MPC step,
# relative to the usual initial damping (see ``PrimalDualSolver._mpc_solve_step``).
_SINGULAR_DAMPING: float = 1e-8

# Components of a recession candidate below this fraction of its largest are snapped to
# zero for a second, exactly verified candidate (``_verify_recession_direction``).
_RAY_SNAP_RTOL: float = 1.5e-8


# The unit dual start is rescaled when its constraint force ‖G^T 1‖ and the
# objective's ‖∇f0‖ differ by more than this factor either way (see
# ``PrimalDualSolver._central_path_duals``). A heuristic threshold: a ratio of 0.04
# (a one-dimensional test problem whose unit start is fine) must not trigger it, and
# 1e-3 (an LP with its objective scaled by 1e3) must.
_DUAL_SCALE_RANGE: float = 100.0

# Sufficient decrease a Mehrotra step must make in the dual residual: the step is
# rejected when ‖r_dual‖ at the trial point exceeds (1 - this * step) ‖r_dual‖
# (issue #142); see ``PrimalDualSolver._safeguarded_mehrotra_step``.
_DUAL_RESIDUAL_DECREASE: float = 1e-2


class _StallWatch:
    """Stall detector for a primal-dual iteration that has stopped making progress.

    The loops exit only when the surrogate gap η and the residual norms are below
    tolerance at the same time, and that conjunction can become unreachable: the step
    length collapses to its floor, and the iterate creeps, with the gap inching down
    while dual feasibility drifts back up. Without a guard the loop spends its whole
    iteration budget there. In one observed case the solve was healthy for its first 12
    iterations (unit step, gap 5.9e-4, ‖r_dual‖ 1.7e-9), then spent 986 iterations at
    the floor, ending with the gap at 3.1e-6 and ‖r_dual‖ 46,000 times worse than it had
    already achieved. ``BarrierSolver`` guards the analogous Newton stall the same way.

    Progress is judged on the worst of the quantities the convergence test must drive
    below tolerance (max(η, ‖r_dual‖), plus ‖r_pri‖ on the equality path). Unlike the
    KKT residual r_t, which is measured at the current t, that metric is comparable
    across iterations. A run that keeps improving it never trips the guard, however
    small its steps, so the guard cannot cut short a solve that is still converging. Two
    safeguards, shared with the barrier detector:
    - Only a relative drop of ``rel_improvement`` counts as progress. A bare "did it
      improve at all" test is defeated by exactly the creep this exists to catch: the
      observed stall improved the gap about 0.1% per iteration.
    - The stall fires only once the best metric is below ``soft_tolerance``. Short of
      that there is no answer worth returning, so the loop keeps going to its budget.

    The best iterate (``best_x``, ``best_lmbda``, ``best_nu``, ``best_nit``) is recorded
    on any improvement, however small, so a stalled run can hand it back.

    Parameters
    ----------
     patience : int
        Number of consecutive iterations without relative improvement that count as a
        stall (``InnerSettings.stall_patience``).
     rel_improvement : float
        Relative drop in the metric that counts as progress
        (``InnerSettings.stall_rel_improvement``).
     soft_tolerance : float
        The best metric must be below this before a stall is reported
        (``OuterSettings.tolerance_soft``).

    """

    __slots__ = (
        "_best",
        "_patience",
        "_rel_improvement",
        "_since_best",
        "_soft_tolerance",
        "best_lmbda",
        "best_nit",
        "best_nu",
        "best_x",
    )

    def __init__(
        self, patience: int, rel_improvement: float, soft_tolerance: float
    ) -> None:
        self._patience = patience
        self._rel_improvement = rel_improvement
        self._soft_tolerance = soft_tolerance
        self._best: float = np.inf
        self._since_best: int = 0
        self.best_x: npt.NDArray[np.float64] | None = None
        self.best_lmbda: npt.NDArray[np.float64] | None = None
        # Equality multipliers, carried only by ``_run_equality``; ``None`` on
        # the inequality-only path, where there are none to restore.
        self.best_nu: npt.NDArray[np.float64] | None = None
        self.best_nit: int = 0

    def observe(
        self,
        metric: float,
        nit: int,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        nu: npt.NDArray[np.float64] | None = None,
    ) -> bool:
        """Record an iterate and report whether the run has stalled.

        Call before taking the step, with the metric measured at ``x``.

        Parameters
        ----------
         metric : float
            The progress metric at ``x``: max(η, ‖r_dual‖), plus ‖r_pri‖ on the equality
            path.
         nit : int
            Iteration index of ``x``.
         x : npt.NDArray[np.float64]
            Current primal iterate; copied when it is the best so far.
         lmbda : npt.NDArray[np.float64]
            Current inequality duals; copied when ``x`` is the best so far.
         nu : npt.NDArray[np.float64] | None
            Current equality multipliers, or ``None`` on the inequality-only path.

        Returns
        -------
         stalled : bool
            True when ``patience`` consecutive iterations have passed without a relative
            improvement of ``rel_improvement`` and the best metric is below
            ``soft_tolerance``.

        """
        if metric < self._best * (1.0 - self._rel_improvement):
            self._since_best = 0
        else:
            self._since_best += 1
        # Track the best iterate on any improvement, however small: if the bail
        # does fire, the point of it is to hand back the best thing seen.
        if metric < self._best:
            self._best = metric
            self.best_x = x.copy()
            self.best_lmbda = lmbda.copy()
            self.best_nu = None if nu is None else nu.copy()
            self.best_nit = nit
        return (
            self._since_best >= self._patience
            and self._best < self._soft_tolerance
            and self.best_x is not None
        )

    @property
    def within_soft_tolerance(self) -> bool:
        """Return whether the best iterate seen is good enough to return.

        Returns
        -------
         within : bool
            True when an iterate has been recorded and its metric is below the soft
            tolerance.

        """
        return self.best_x is not None and self._best < self._soft_tolerance

    @property
    def best_metric(self) -> float:
        """Return the best metric seen so far.

        Returns
        -------
         best : float
            The smallest metric passed to ``observe``; inf before the first call.

        """
        return self._best


@dataclass
class _PdStepInfo:
    """Diagnostics for one accepted Mehrotra predictor-corrector step.

    Returned by ``PrimalDualSolver._safeguarded_mehrotra_step`` (through
    ``_mpc_solve_step`` and ``_solve_damped_step_equality``); the run loops apply the
    step and pass the diagnostics to the trace.

    Fields
    ------
     delta_x : npt.NDArray[np.float64]
        Primal search direction, of length M.
     delta_lmbda : npt.NDArray[np.float64]
        Dual search direction, of length m.
     step : float
        Accepted step length along (``delta_x``, ``delta_lmbda``).
     next_damping : float
        Levenberg damping carried to the next iteration, after relaxation; 0 when the
        step was undamped.
     sigma : float
        The Mehrotra centering parameter.
     rho : float | None
        Predicted-versus-actual residual-reduction ratio, or ``None`` when the step was
        undamped and the ratio test was skipped.
     damping_used : float
        Levenberg damping of the accepted solve.
     attempts : int
        Number of damping growths before a feasible step was found (0 when the first try
        was accepted).
     delta_nu : npt.NDArray[np.float64]
        Equality-multiplier direction, of length p (empty without equalities).
     delta_s : npt.NDArray[np.float64] | None
        Direction of the row slacks z, of length m, when some rows are in slack form
        (``_SoftStep``); ``None`` otherwise.
     mehrotra_delta_x : npt.NDArray[np.float64] | None
        The Mehrotra corrector's primal direction at the accepted damping, before any
        fallback replaced it; the recession test reads it. ``None`` means
        ``delta_x``.
     kind : str
        Which step was taken: "mehrotra", "scaled" (the corrector with its
        second-order term scaled by the affine step) or "centering" (the fallback).

    """

    delta_x: npt.NDArray[np.float64]
    delta_lmbda: npt.NDArray[np.float64]
    step: float
    next_damping: float
    sigma: float
    rho: float | None
    damping_used: float
    attempts: int
    delta_nu: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    mehrotra_delta_x: npt.NDArray[np.float64] | None = None
    kind: Literal["mehrotra", "scaled", "centering"] = "mehrotra"
    delta_s: npt.NDArray[np.float64] | None = None

    @property
    def ray_candidate(self) -> npt.NDArray[np.float64]:
        """The direction the recession test reads: the Mehrotra direction."""
        return self.delta_x if self.mehrotra_delta_x is None else self.mehrotra_delta_x


# Largest fraction-to-boundary factor once slack-form rows are present. A soft row's
# slack moves linearly, z + s Δz, so the Mehrotra factor's approach to 1 would set it
# to rounding-scale zero in one step, far ahead of its residual f(x) + z.
_SOFT_BOUNDARY_FACTOR_MAX = 0.995

# κ of ``_SoftStep.target``: a soft row's complementarity target is at least
# κ λ_i |f_i(x) + z_i|, which keeps its slack near κ times its residual.
_SOFT_TARGET_FACTOR = 0.1

# Growth cap of ``_SoftStep.admissible``: a step may not raise the soft rows'
# residual ‖f(x) + z‖ past this multiple of max(‖f(x) + z‖, ‖z‖) at the iterate.
_SOFT_RESIDUAL_GROWTH = 3.0


class _InfeasibleStartError(Exception):
    """An infeasible-start solve (#101) gave up; ``solve`` falls back to Phase I."""


# An infeasible start (#101) gives up for Phase I when, with no strictly feasible
# iterate seen yet, the slack-form residual has not shrunk by ``_INFEASIBLE_DECAY``
# over the last ``_INFEASIBLE_WINDOW`` iterations.
_INFEASIBLE_WINDOW = 10
_INFEASIBLE_DECAY = 0.5


class _InfeasibilityWatch:
    """Abandon an infeasible start whose primal residual stops shrinking (#101).

    On a feasible problem the slack-form residual r_p = f(x) + z shrinks by the
    factor 1 - α on affine rows at every step and nearly so on curved ones, and it
    reaches the feasible set long before the gap closes. On an infeasible problem
    the steps shorten and r_p plateaus while λ grows. Once an iterate is strictly
    feasible the watch stands down: the loop then finishes like a feasible start.
    The fallback is today's Phase I, which certifies infeasibility.

    """

    def __init__(self) -> None:
        self._history: list[float] = []

    def observe(self, pri_norm: float, anchor: _FeasibleAnchor) -> None:
        """Record this iteration's slack-form residual norm.

        Parameters
        ----------
         pri_norm : float
            ||r_p|| over the slack-form rows.
         anchor : _FeasibleAnchor
            The loop's anchor; once it is valid the watch no longer fires.

        Raises
        ------
         _InfeasibleStartError
            When no strictly feasible iterate has been seen and ||r_p|| has not
            fallen below ``_INFEASIBLE_DECAY`` times its value
            ``_INFEASIBLE_WINDOW`` iterations ago.

        """
        if anchor.valid:
            return
        self._history.append(pri_norm)
        if len(self._history) <= _INFEASIBLE_WINDOW:
            return
        past = self._history[-1 - _INFEASIBLE_WINDOW]
        if not pri_norm < _INFEASIBLE_DECAY * past:
            raise _InfeasibleStartError(
                f"slack-form residual {pri_norm:.3e} has not fallen below "
                f"{_INFEASIBLE_DECAY} x {past:.3e} over {_INFEASIBLE_WINDOW} "
                "iterations with no strictly feasible iterate"
            )


class _SlackRows:
    """Which inequality rows the primal-dual loop carries in slack form (issue #80).

    A row of a layer with ``supports_slack_form`` keeps a slack s_i > 0 of its own,
    with f_i(x) + s_i = 0 a residual the iteration drives to zero, instead of the
    primal iterate keeping f_i(x) < 0. On a curved constraint the strictly feasible
    path lets the boundary's geometry truncate every step, which pins the iterate to
    the boundary with λ short of λ* (#80); in slack form the curvature shows up in the
    residual instead. Every other row stays on the strictly feasible path. A Phase I
    problem (an objective with a feasibility threshold) carries none: it must return
    a strictly feasible point.

    An affine layer opts in too (#101), but its rows need a slack only when the start
    violates them: a strictly feasible affine row has no residual to carry, and on
    the strictly feasible path its iterates are the established ones. It is soft only
    for an infeasible start (``x0``) that does not strictly satisfy it.

    Parameters
    ----------
     problem : Problem
        The problem, with an objective.
     x0 : npt.NDArray[np.float64] | None
        The infeasible start, of length M; ``None`` for a strictly feasible one, where
        no affine layer is soft.

    """

    def __init__(
        self, problem: Problem, x0: npt.NDArray[np.float64] | None = None
    ) -> None:
        M = problem.dimension
        enabled = none_throws(problem.obj).feasibility_threshold is None
        self.slices: list[slice | None] = []
        masks: list[npt.NDArray[np.bool_]] = []
        offset = 0
        for layer in problem.ineq:
            n_c = layer.num_constraints(M)
            soft = (
                enabled
                and layer.supports_slack_form
                and (
                    not layer.is_linear
                    or (x0 is not None and not layer.is_satisfied(x0))
                )
            )
            self.slices.append(slice(offset, offset + n_c) if soft else None)
            masks.append(np.full(n_c, soft))
            offset += n_c
        self.mask: npt.NDArray[np.bool_] = (
            np.concatenate(masks) if masks else np.zeros(0, dtype=bool)
        )
        self.active = bool(np.any(self.mask))
        self._layers = list(problem.ineq)

    def per_layer(
        self, z: npt.NDArray[np.float64]
    ) -> list[npt.NDArray[np.float64] | None]:
        """Split the row slacks into ``build_hessian_system``'s per-layer form.

        Parameters
        ----------
         z : npt.NDArray[np.float64]
            Row slacks, of length m.

        Returns
        -------
         slacks : list[npt.NDArray[np.float64] | None]
            Each soft layer's slice of z; ``None`` for a layer on the usual path.

        """
        return [None if sl is None else z[sl] for sl in self.slices]

    def domain_step(
        self, x: npt.NDArray[np.float64], dx: npt.NDArray[np.float64]
    ) -> float:
        """Return the largest step keeping x in the domain of every soft layer.

        Parameters
        ----------
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         dx : npt.NDArray[np.float64]
            Primal direction, of length M.

        Returns
        -------
         alpha : float
            The smallest ``slack_max_step`` over the soft layers; inf when none bounds
            the step.

        """
        return min(
            (
                layer.slack_max_step(x, dx)
                for layer, sl in zip(self._layers, self.slices, strict=True)
                if sl is not None
            ),
            default=math.inf,
        )


@dataclass(frozen=True)
class _SoftStep:
    """The slack-form rows at one iterate, for the step computation.

    With z the row slacks (z_i = -f_i(x) on a row on the strictly feasible path, the
    carried s_i on a soft row) and r_p the primal residual (f_i(x) + s_i on a soft row,
    zero elsewhere), the Newton step solves
       H Δx + G^T Δλ (+ A^T Δν) = -r_dual,
       Δz = -G Δx - r_p,
       λ ∘ Δz + z ∘ Δλ = -r_cent.
    The step code is written for strictly feasible rows, in f = -z. It serves both
    kinds unchanged when it is given f = -z and its centering right-hand side carries
    λ ∘ r_p (``solve_rhs``), and when its slack direction is Δz = -G Δx - r_p
    (``delta_z``). A trial point's slacks advance linearly on the soft rows and are
    re-evaluated on the others (``trial``). Every soft-row slack and multiplier stays
    positive by the fraction-to-boundary rule; only the other rows need f(x) < 0.

    Fields
    ------
     rows : _SlackRows
        Which rows are soft.
     z : npt.NDArray[np.float64]
        Row slacks at the iterate, of length m, positive.
     r_p : npt.NDArray[np.float64]
        Primal residual f(x) + z on the soft rows, zero elsewhere, of length m.

    """

    rows: _SlackRows
    z: npt.NDArray[np.float64]
    r_p: npt.NDArray[np.float64]

    @classmethod
    def at(
        cls,
        rows: _SlackRows,
        f: npt.NDArray[np.float64],
        carried: npt.NDArray[np.float64],
    ) -> _SoftStep:
        """Build the slack state from the constraint values and the carried slacks.

        Parameters
        ----------
         rows : _SlackRows
            Which rows are soft.
         f : npt.NDArray[np.float64]
            Constraint values at the iterate, of length m.
         carried : npt.NDArray[np.float64]
            Row slacks carried from the last step, of length m; read on the soft rows.

        Returns
        -------
         soft : _SoftStep
            The slack state.

        """
        z = np.where(rows.mask, carried, -f)
        return cls(rows=rows, z=z, r_p=np.where(rows.mask, f + z, 0.0))

    def solve_rhs(
        self, lmbda: npt.NDArray[np.float64], e_cent: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Return the centering right-hand side the step code's elimination needs.

        Parameters
        ----------
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         e_cent : npt.NDArray[np.float64]
            The target of λ ∘ Δz + z ∘ Δλ, of length m.

        Returns
        -------
         e_cent : npt.NDArray[np.float64]
            ``e_cent`` plus λ ∘ r_p.

        """
        return e_cent + lmbda * self.r_p

    def target(
        self, lmbda: npt.NDArray[np.float64], sigma_mu: float, mu: float
    ) -> npt.NDArray[np.float64] | float:
        """Return the corrector's complementarity target, floored on the soft rows.

        Mehrotra's target σ μ lets a soft row's slack fall far below its residual:
        the affine step drives it to the boundary while f(x) + z is still large, and
        once z_i ≪ |r_p,i| the elimination by z_i loses Δλ_i to cancellation. On a
        soft row the target is raised to
           min(μ, κ λ_i |r_p,i|),   κ = ``_SOFT_TARGET_FACTOR``,
        which holds z_i near κ |r_p,i| and vanishes with the residual.

        Parameters
        ----------
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         sigma_mu : float
            Mehrotra's target σ μ.
         mu : float
            The gap per row μ.

        Returns
        -------
         target : npt.NDArray[np.float64] | float
            The per-row target, of length m.

        """
        floor = np.minimum(mu, _SOFT_TARGET_FACTOR * lmbda * np.abs(self.r_p))
        return np.where(self.rows.mask, np.maximum(sigma_mu, floor), sigma_mu)

    def delta_z(self, g_dx: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the slack direction Δz = -G Δx - r_p, given G Δx.

        Parameters
        ----------
         g_dx : npt.NDArray[np.float64]
            The product G Δx, of length m.

        Returns
        -------
         dz : npt.NDArray[np.float64]
            The slack direction, of length m.

        """
        return -g_dx - self.r_p

    def trial(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        dx: npt.NDArray[np.float64],
        dz: npt.NDArray[np.float64],
        step: float,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return the constraint values and row slacks at a trial step.

        Parameters
        ----------
         problem : Problem
            The problem whose layers supply f.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         dx : npt.NDArray[np.float64]
            Primal direction, of length M.
         dz : npt.NDArray[np.float64]
            Slack direction, of length m.
         step : float
            Trial step length.

        Returns
        -------
         f : npt.NDArray[np.float64]
            Constraint values at x + step dx, of length m.
         z : npt.NDArray[np.float64]
            Row slacks there: z + step dz on the soft rows, -f elsewhere.

        """
        f = _PrimalDualKernel.concat_constraints(problem, x + step * dx)
        return f, np.where(self.rows.mask, self.z + step * dz, -f)

    def admissible(
        self, f: npt.NDArray[np.float64], z: npt.NDArray[np.float64]
    ) -> bool:
        """Test a trial point: every slack positive, and the hard rows f < 0.

        Parameters
        ----------
         f : npt.NDArray[np.float64]
            Constraint values at the trial point, of length m.
         z : npt.NDArray[np.float64]
            Row slacks at the trial point, of length m.

        Returns
        -------
         ok : bool
            True when the trial point may be taken.

        """
        if not (
            np.all(np.isfinite(f)) and np.all(z > 0) and np.all(f[~self.rows.mask] < 0)
        ):
            return False
        cap = _SOFT_RESIDUAL_GROWTH * max(
            float(np.linalg.norm(self.r_p)),
            float(np.linalg.norm(self.z[self.rows.mask])),
        )
        return self.residual_sq(f, z) <= cap * cap

    def residual_sq(
        self, f: npt.NDArray[np.float64], z: npt.NDArray[np.float64]
    ) -> float:
        """Return ‖r_p‖^2 at a trial point, the soft rows' share of the KKT residual.

        Parameters
        ----------
         f : npt.NDArray[np.float64]
            Constraint values at the trial point, of length m.
         z : npt.NDArray[np.float64]
            Row slacks at the trial point, of length m.

        Returns
        -------
         r_sq : float
            The squared norm of f + z over the soft rows.

        """
        r = (f + z)[self.rows.mask]
        return float(np.dot(r, r))


def _clamp_dual_after_update(
    lmbda: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Clamp roundoff-scale negative duals to zero, raising on real leaks.

    Both ``PrimalDualSolver`` paths cap the step with the Mehrotra fraction-to-boundary
    factor γ = max(τ_min, 1 - η / m), which keeps λ + s Δλ > 0 componentwise in exact
    arithmetic. Floating-point rounding can still leave a component slightly negative,
    and γ relaxes toward 1 in the convergence tail, so such drift is clamped to zero. A
    negative component beyond the drift tolerance
       1e-12 max(1, ‖λ‖_∞)
    means the cap is not doing its job (a bug), so this raises instead. The max(1, ...)
    floor keeps the tolerance meaningful when λ is small.

    Non-finite entries are rejected before any comparison: np.min returns NaN when any
    entry is NaN, and NaN < 0 is False, so a NaN in ``delta_lmbda`` would otherwise pass
    through the clamp silently.

    Parameters
    ----------
     lmbda : npt.NDArray[np.float64]
        Updated inequality duals λ + s Δλ, of length m.

    Returns
    -------
     lmbda : npt.NDArray[np.float64]
        The duals with roundoff-scale negative entries set to zero; the input itself
        when no entry is negative.

    Raises
    ------
     NewtonStepError
        When any entry is NaN or inf, or when some entry is below -1e-12 max(1, ‖λ‖_∞).

    """
    if not np.all(np.isfinite(lmbda)):
        n_bad = int(np.sum(~np.isfinite(lmbda)))
        raise NewtonStepError(
            f"Inequality multipliers contain non-finite entries: "
            f"{n_bad} of {lmbda.size} are NaN or Inf. The BTLS update "
            "almost certainly received a non-finite ``delta_lmbda`` -- "
            "check the upstream Newton step for division by zero or "
            "ill-conditioned solves."
        )
    lmbda_min = float(np.min(lmbda)) if lmbda.size > 0 else 0.0
    if lmbda_min < 0.0:
        lmbda_norm_inf = float(np.max(np.abs(lmbda)))
        scale = max(1.0, lmbda_norm_inf)
        if lmbda_min < -1e-12 * scale:
            raise NewtonStepError(
                f"Inequality multipliers leaked negative beyond drift "
                f"tolerance: min(lmbda) = {lmbda_min:.3e}, "
                f"||lmbda||_inf = {lmbda_norm_inf:.3e}, "
                f"drift tolerance = {1e-12 * scale:.3e} "
                f"(= 1e-12 * max(1, ||lmbda||_inf)). BTLS Stage 1's "
                "dual-positivity cap should have prevented this; the cap "
                "may be miscomputed."
            )
        lmbda = np.maximum(lmbda, 0.0)
    return lmbda


def _ray_steps(
    count: int, x: npt.NDArray[np.float64], step: npt.NDArray[np.float64]
) -> int:
    """Return the run of geometric-growth steps after taking ``step`` from x.

    A primal-dual iterate following a recession ray grows geometrically, as the
    barrier's centering iterate does (``_RAY_GROWTH``); on a bounded problem it
    settles. Checking for a ray only after ``_RAY_PATIENCE`` steps in a row that each
    grow ‖x‖ by ``_RAY_GROWTH`` or more keeps the check, and the auxiliary linear
    program it may run, off bounded solves (issue #46). The trigger only decides when
    to check; the check decides what is certified. Growth is measured against
    max(‖x‖, 1).

    Parameters
    ----------
     count : int
        The run before this step.
     x : npt.NDArray[np.float64]
        The iterate before the step.
     step : npt.NDArray[np.float64]
        The step about to be taken (step length times direction).

    Returns
    -------
     count : int
        The run including this step: count + 1 when it grows ‖x‖ geometrically,
        otherwise 0.

    """
    # Growth from a norm below 1 is a start settling, not a ray: a simplex start at
    # 1/n per coordinate triples in norm on its way to a vertex.
    scale = max(float(np.linalg.norm(x)), 1.0)
    grew = float(np.linalg.norm(x + step)) >= _RAY_GROWTH * scale
    return count + 1 if grew else 0


def _verify_recession_direction(
    adapter: _BarrierAdapter,
    x: npt.NDArray[np.float64],
    delta_x: npt.NDArray[np.float64] | None,
    feasibility_error: float,
    tolerance: float,
) -> npt.NDArray[np.float64] | None:
    """Verify a descending recession ray from a feasible iterate.

    The candidate is the step's primal direction, and then the same direction with
    every component below ``_RAY_SNAP_RTOL`` times its largest set to zero. On an
    unbounded problem the direction's components along the ray grow without bound
    while those on bounded coordinates stay O(1); snapping them to zero tests the ray
    as soon as it dominates, even where the verification would not clean them. Both candidates pass the same test
    (``recession_ray``; for a program the dual check reads, ``verify_ray``'s relative
    tolerance), so the snap only proposes directions; it cannot certify a false one.

    Parameters
    ----------
     adapter : _BarrierAdapter
        The problem's adapter, which verifies a candidate.
     x : npt.NDArray[np.float64]
        Feasible iterate, of length M.
     delta_x : npt.NDArray[np.float64] | None
        Candidate direction, of length M; ``None`` after a breakdown, when only the
        structured search runs.
     feasibility_error : float
        Largest constraint violation at ``x``.
     tolerance : float
        Violation above which no ray is tested.

    Returns
    -------
     d : npt.NDArray[np.float64] | None
        A verified unit recession direction of negative slope, or ``None``.

    """
    if not feasibility_error <= tolerance:
        return None
    candidates = []
    if delta_x is not None:
        delta_x = adapter.prepare_recession_direction(delta_x)
        largest = float(np.max(np.abs(delta_x), initial=0.0))
        candidates.append(delta_x)
    if delta_x is not None and 0.0 < largest < math.inf:
        snapped = np.where(np.abs(delta_x) <= _RAY_SNAP_RTOL * largest, 0.0, delta_x)
        if not np.array_equal(snapped, delta_x):
            candidates.append(snapped)
    for candidate in candidates:
        norm = float(np.linalg.norm(candidate))
        if 0.0 < norm < math.inf:
            verified = adapter.recession_ray(x, candidate / norm)
            if verified is not None and verified[1] < 0.0:
                return verified[0]
    witness = adapter.find_structured_recession_direction(x)
    if witness is not None:
        return witness[0]
    return None


def _pd_scales(
    outer: OuterSettings,
    problem: Problem,
    x: npt.NDArray[np.float64],
    A: npt.NDArray[np.float64] | None = None,
    b: npt.NDArray[np.float64] | None = None,
) -> tuple[float, float, float]:
    """Return the scales of the gap, dual-residual and equality-residual tests.

    All three are 1 under the default absolute ``objective_scale`` (``None``), so
    nothing is evaluated; see ``OuterSettings.objective_scale`` for the others.

    Parameters
    ----------
     outer : OuterSettings
        The settings carrying ``objective_scale``.
     problem : Problem
        The problem, whose objective sets the gap and dual scales.
     x : npt.NDArray[np.float64]
        The iterate.
     A : npt.NDArray[np.float64] | None
        The equality matrix, or ``None`` without equality constraints.
     b : npt.NDArray[np.float64] | None
        The equality right-hand side, or ``None``.

    Returns
    -------
     scales : tuple[float, float, float]
        The gap, dual-residual and equality-residual scales, each positive.

    """
    if outer.objective_scale is None:
        return 1.0, 1.0, 1.0
    obj = none_throws(problem.obj)
    gradient = obj.gradient(x)
    gap = _gap_scale(outer, float(obj.evaluate(x)), gradient, x)
    dual = _dual_scale(outer, gradient)
    if A is None or b is None:
        return gap, dual, 1.0
    row_scale = np.asarray(abs(A) @ np.abs(x), dtype=np.float64)
    return gap, dual, _primal_scale(outer, b, row_scale)


def _soft_scale(outer: OuterSettings, soft: _SoftStep) -> float:
    """Return the scale of the slack-form rows' residual test.

    1 under the default absolute ``objective_scale`` (``None``); otherwise
    max(1, ‖z‖_∞) over the soft rows, the size of the constraint values the residual
    f(x) + z is measured against.

    Parameters
    ----------
     outer : OuterSettings
        The settings carrying ``objective_scale``.
     soft : _SoftStep
        The slack-form rows at the iterate.

    Returns
    -------
     scale : float
        The residual scale, at least 1.

    """
    if outer.objective_scale is None:
        return 1.0
    return max(1.0, float(np.max(soft.z[soft.rows.mask], initial=0.0)))


class _FeasibleAnchor:
    """The latest strictly feasible iterate, the far end of the final pull-back.

    The slack-form rows (``_SlackRows``) end with f_i(x) = r_i - z_i, where the
    residual r_i is below the tolerance but of either sign, so an active curved row
    can finish a rounding-scale distance outside its constraint. For θ in (0, 1] the
    point
       x_θ = (1 - θ) x + θ x_F
    satisfies f_i(x_θ) ≤ (1 - θ) f_i(x) + θ f_i(x_F) by convexity, which is negative
    once θ > f_i(x) / (f_i(x) - f_i(x_F)) on every violated row; convexity of f0
    bounds what the move costs by θ (f0(x_F) - f0(x)). The loops count that bound in
    their gap test (``cost``), so a converged iterate pays at most the tolerance for
    its strict feasibility (``pull_back``).

    Parameters
    ----------
     problem : Problem
        The problem, with an objective.
     x : npt.NDArray[np.float64]
        A strictly feasible point, of length M.

    """

    def __init__(self, problem: Problem, x: npt.NDArray[np.float64]) -> None:
        self._problem = problem
        self.x = x
        self._f = _PrimalDualKernel.concat_constraints(problem, x)
        self._f0: float | None = None
        # False until a strictly feasible point is known: an infeasible start (#101)
        # has none before its iterates enter the feasible set.
        self.valid = bool(np.all(self._f < 0))

    def offer(self, x: npt.NDArray[np.float64], f: npt.NDArray[np.float64]) -> None:
        """Keep an iterate as the anchor when it is strictly feasible.

        Parameters
        ----------
         x : npt.NDArray[np.float64]
            The iterate, of length M.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.

        """
        if np.all(f < 0):
            self.x, self._f, self._f0, self.valid = x, f, None, True

    def _theta(self, f: npt.NDArray[np.float64]) -> float:
        """Return 1.1 times the smallest θ that clears every violated row; 0 if none.

        Parameters
        ----------
         f : npt.NDArray[np.float64]
            Constraint values at the point to pull back, of length m.

        Returns
        -------
         theta : float
            The starting θ, in [0, 1].

        """
        violated = ~(f < 0)
        if not np.any(violated):
            return 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            ratios = f[violated] / (f[violated] - self._f[violated])
        if not np.all(np.isfinite(ratios)):
            return 1.0
        return min(max(1.1 * float(np.max(ratios)), float(np.finfo(float).eps)), 1.0)

    def cost(self, x: npt.NDArray[np.float64], f: npt.NDArray[np.float64]) -> float:
        """Bound what pulling ``x`` back would cost in objective.

        Parameters
        ----------
         x : npt.NDArray[np.float64]
            The iterate, of length M.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.

        Returns
        -------
         cost : float
            θ max(0, f0(x_F) - f0(x)); zero when ``x`` is strictly feasible, and when
            no strictly feasible point is known yet.

        """
        theta = self._theta(f)
        if theta == 0.0 or not self.valid:
            return 0.0
        obj = none_throws(self._problem.obj)
        if self._f0 is None:
            self._f0 = float(obj.evaluate(self.x))
        return theta * max(0.0, self._f0 - float(obj.evaluate(x)))

    def pull_back(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Move ``x`` toward the anchor until it is strictly feasible.

        Starts from ``_theta`` and doubles θ, against rounding, until x_θ is
        strictly feasible.

        Parameters
        ----------
         x : npt.NDArray[np.float64]
            The final iterate, of length M.

        Returns
        -------
         x : npt.NDArray[np.float64]
            ``x`` when already strictly feasible; otherwise the first strictly feasible
            x_θ found, and the anchor itself if no shorter move is.

        """
        f = _PrimalDualKernel.concat_constraints(self._problem, x)
        theta = self._theta(f)
        if theta == 0.0:
            return x
        while theta < 1.0:
            candidate = (1.0 - theta) * x + theta * self.x
            f_candidate = _PrimalDualKernel.concat_constraints(self._problem, candidate)
            if np.all(f_candidate < 0):
                return candidate
            theta = min(2.0 * theta, 1.0)
        return self.x.copy()


def _certify_pd_status(
    status: Literal[0, 1, 2],
    message: str,
    objective_value: float,
    dual_value: float,
    feasibility_error: float,
    outer: OuterSettings,
    gap_scale: float = 1.0,
    feasibility_scale: float = 1.0,
) -> tuple[Literal[0, 1, 2], str]:
    """Require a finite bound and a feasible primal point for a success status.

    The gap and the feasibility error are measured against their scales (see
    ``OuterSettings.objective_scale``), both 1 by default.
    """
    gap = objective_value - dual_value
    if (
        math.isfinite(gap)
        and math.isfinite(feasibility_error)
        and gap >= -_weak_duality_slack(objective_value)
    ):
        error = max(gap / gap_scale, feasibility_error / feasibility_scale)
        if status == 0 and error <= outer.tolerance:
            return 0, message
        if error <= outer.tolerance_soft:
            if status == 0:
                return (
                    1,
                    f"Certified gap and primal feasibility reached soft tolerance ({error:.3e}).",
                )
            return 1, message
    diagnostic = (
        f"Optimality was not certified (primal-dual gap {gap:.3e}, "
        f"primal feasibility error {feasibility_error:.3e})."
    )
    return 2, diagnostic if status == 0 else f"{message} {diagnostic}"


def _pd_solveresult(
    *,
    solution: npt.NDArray[np.float64],
    objective_value: float,
    dual_value: float,
    equality_multipliers: npt.NDArray[np.float64],
    inequality_multipliers: npt.NDArray[np.float64],
    suboptimality: float,
    nits: int,
    status: Literal[0, 1, 2],
    message: str,
    surrogate_gaps: list[float],
    step_sizes: list[float],
    primal_residual_norms: list[float],
    dual_residual_norms: list[float],
    direction: npt.NDArray[np.float64] | None = None,
) -> SolveResult:
    """Build a primal-dual ``SolveResult`` from the iteration's outputs and histories.

    Shared by every result-construction site in ``PrimalDualSolver``. The per-iteration
    histories populate ``PrimalDualDiagnostics``.

    Parameters
    ----------
     solution : npt.NDArray[np.float64]
        The returned primal iterate, of length M.
     objective_value : float
        f0 at ``solution``.
     dual_value : float
        Lagrange dual function value (a lower bound on the optimal value).
     equality_multipliers : npt.NDArray[np.float64]
        Equality multipliers ν, of length p (empty without equality constraints).
     inequality_multipliers : npt.NDArray[np.float64]
        Inequality duals λ, of length m.
     suboptimality : float
        Surrogate duality gap at ``solution``.
     nits : int
        Number of iterations run.
     status : Literal[0, 1, 2]
        Integer status code, mapped by ``_legacy_solve_status``: 0 to ``OPTIMAL``, 1 to
        ``ACCEPTABLE``, 2 to ``MAX_ITERATIONS``.
     message : str
        Human-readable termination message.
     surrogate_gaps : list[float]
        Surrogate gap η at each iteration.
     step_sizes : list[float]
        Accepted step length at each iteration.
     primal_residual_norms : list[float]
        ‖A x - b‖ at each iteration (zeros without equality constraints).
     dual_residual_norms : list[float]
        ‖r_dual‖ at each iteration.
     direction : npt.NDArray[np.float64] | None
        Verified recession direction for an unbounded problem, if present.

    Returns
    -------
     result : SolveResult
        The result, with ``solver="primal_dual"``.

    """
    certificate = None
    result_status = _legacy_solve_status(status)
    if not np.isfinite(dual_value):
        # Without a finite dual value nothing bounds the gap to the optimum; the
        # surrogate gap measures centering, not suboptimality (issue #55).
        suboptimality = float("inf")
    if direction is not None:
        result_status = SolveStatus.UNBOUNDED
        certificate = InfeasibilityCertificate(
            kind="unbounded", primal_witness=direction
        )
    return SolveResult(
        solution=solution,
        status=result_status,
        certificate=certificate,
        message=message,
        solver="primal_dual",
        n_iterations=nits,
        objective=ObjectiveOutcome(
            value=objective_value,
            suboptimality=suboptimality,
            dual_value=dual_value,
        ),
        duals=_duals_from(equality_multipliers, inequality_multipliers),
        diagnostics=PrimalDualDiagnostics(
            surrogate_gaps=tuple(surrogate_gaps),
            step_sizes=tuple(step_sizes),
            primal_residual_norms=tuple(primal_residual_norms),
            dual_residual_norms=tuple(dual_residual_norms),
        ),
    )


class _PrimalDualKernel:
    """Stateless primitives shared by both ``PrimalDualSolver`` paths.

    Collects the stacked constraint values and Jacobian products that the Mehrotra
    (no-equality) and damped-Newton (equality) paths both use, as static methods over a
    ``Problem`` plus iterate and multiplier inputs. Private to the primal-dual solver.

    """

    @staticmethod
    def concat_constraints(
        problem: Problem,
        x: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Stack the constraint values f(x) of every inequality layer.

        Parameters
        ----------
         problem : Problem
            The problem whose inequality layers are evaluated.
         x : npt.NDArray[np.float64]
            Point at which the constraints are evaluated, of length M.

        Returns
        -------
         f : npt.NDArray[np.float64]
            The constraint values, of length m, in layer order.

        """
        return np.concatenate([layer.constraints(x) for layer in problem.ineq])

    @staticmethod
    def gradient_residual(
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Compute the constraint force G^T λ, summed across layers.

        Parameters
        ----------
         problem : Problem
            The problem whose inequality layers supply the Jacobian G.
         x : npt.NDArray[np.float64]
            Point at which G is evaluated, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m, in layer order.

        Returns
        -------
         GTlmbda : npt.NDArray[np.float64]
            The product G^T λ, of length M.

        """
        result = np.zeros(problem.dimension)
        offset = 0
        for layer in problem.ineq:
            n_c = layer.num_constraints(problem.dimension)
            result = result + layer.grad_constraints_transpose_multiply(
                x, lmbda[offset : offset + n_c]
            )
            offset += n_c
        return result

    @staticmethod
    def g_times(
        problem: Problem,
        x: npt.NDArray[np.float64],
        v: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Multiply a vector by the stacked constraint Jacobian G.

        Parameters
        ----------
         problem : Problem
            The problem whose inequality layers supply G.
         x : npt.NDArray[np.float64]
            Point at which G is evaluated, of length M.
         v : npt.NDArray[np.float64]
            Vector of length M to multiply.

        Returns
        -------
         Gv : npt.NDArray[np.float64]
            The product G v, of length m, in layer order.

        """
        return np.concatenate(
            [layer.grad_constraints_multiply(x, v) for layer in problem.ineq]
        )

    @staticmethod
    def g_transpose_times(
        problem: Problem,
        x: npt.NDArray[np.float64],
        u: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Multiply a vector by the transposed stacked constraint Jacobian.

        Computes ∑_k G_k^T u_k, where G_k is layer k's Jacobian and u_k its slice of u.

        Parameters
        ----------
         problem : Problem
            The problem whose inequality layers supply G.
         x : npt.NDArray[np.float64]
            Point at which G is evaluated, of length M.
         u : npt.NDArray[np.float64]
            Vector of length m to multiply, in layer order.

        Returns
        -------
         GTu : npt.NDArray[np.float64]
            The product G^T u, of length M.

        """
        result = np.zeros(problem.dimension)
        offset = 0
        for layer in problem.ineq:
            n_c = layer.num_constraints(problem.dimension)
            result = result + layer.grad_constraints_transpose_multiply(
                x, u[offset : offset + n_c]
            )
            offset += n_c
        return result

    @staticmethod
    def validate_pd_iterate(
        lmbda: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
    ) -> None:
        """Check that the iterate is valid before the modified Hessian is assembled.

        The modified Hessian weights the constraints by λ / (-f); a non-finite or
        wrong-sign weight silently propagates non-finite entries into the Newton step,
        surfacing far from the cause. A valid iterate has f < 0 (strict primal
        feasibility) and λ ≥ 0 (dual feasibility) entrywise, both finite. The
        step-length rules maintain both, so a violation means an invalid iterate slipped
        through.

        Parameters
        ----------
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         f : npt.NDArray[np.float64]
            Constraint values, of length m.

        Raises
        ------
         NewtonStepError
            When some f_i is not finite or not strictly negative, or some λ_i is not
            finite or negative.

        """
        if not (np.all(np.isfinite(f)) and np.all(f < 0)):
            raise NewtonStepError(
                "PD slacks f are not strictly negative or not finite; the "
                "iterate is not strictly feasible. BTLS should have raised "
                "before the primal-dual Hessian was assembled."
            )
        if not (np.all(np.isfinite(lmbda)) and np.all(lmbda >= 0)):
            raise NewtonStepError(
                "PD multipliers lmbda are negative or not finite; the dual "
                "iterate has left the non-negative orthant."
            )


class PrimalDualSolver(Solver):
    """Primal-dual interior-point method for inequality-constrained problems.

    Solves
       minimize    f0(w)
       subject to  f_i(w) ≤ 0,   i = 1, ..., m,
                   A w = b       (optional),
    It updates the primal iterate and the explicit duals λ (and ν, with equality
    constraints) jointly by Newton steps on the perturbed KKT residual, following the
    primal-dual interior-point method (Boyd and Vandenberghe, 2004, section 11.7).

    ``solve`` dispatches on ``problem.eq``. Without equality constraints it runs a
    Mehrotra predictor-corrector iteration (``_run``). With A w = b it runs an
    infeasible-start iteration (``_run_equality``) that accepts an ``x0`` off the
    equality manifold and drives r_pri = A x - b to zero together with the dual and
    centering residuals. Either way the iterate must be strictly inequality-feasible,
    f_i(x0) < 0; the feasibility cascade builds such a start when ``x0`` is omitted or
    infeasible.

    Compared with ``BarrierSolver`` (the barrier method on the same ``Problem``), the
    iteration count tends to vary less with problem conditioning, which suits workflows
    that value predictable behavior. The per-iteration cost is comparable: the modified
    Hessian has the same structure as the barrier Hessian, so the same structured
    ``Objective`` and ``ConstraintLayer`` assembly and solvers apply.

    Parameters
    ----------
     settings : OptimizationSettings | None
        Algorithm settings; ``None`` uses the defaults. The solver reads the outer
        tolerance, soft tolerance and barrier multiplier μ, the inner iteration cap and
        stall settings, the Armijo parameters, ``pd_fraction_to_boundary_min`` (τ_min),
        the ``primal_dual.damping`` schedule, and the trace.

    References
    ----------
    Boyd, Stephen and Vandenberghe, Lieven, Convex Optimization, Cambridge University
    Press, 2004.

    """

    def solve(
        self,
        problem: Problem,
        x0: npt.NDArray[np.float64] | None = None,
        on_infeasible: OnInfeasible = "raise",
    ) -> SolveResult:
        """Solve a problem by the primal-dual method, dispatching on equality.

        A feasibility problem (no objective) goes straight to the feasibility cascade
        (``Solver._solve_feasibility``), which runs through this solver; a result from
        the already-feasible short-circuit is relabeled as a primal-dual result.
        Otherwise the cascade first finds a strictly inequality-feasible start, ignoring
        the objective, and the start goes to ``_run`` (no equality constraints) or
        ``_run_equality``. Equality feasibility is not required of ``x0``, since the
        equality path drives A x - b to zero; this solver therefore keeps the default
        ``_validate_x0``.

        Parameters
        ----------
         problem : Problem
            The problem to solve; must have at least one inequality layer.
         x0 : npt.NDArray[np.float64] | None
            Initial guess, of length M. ``None`` or an inequality-infeasible point
            triggers Phase I.
         on_infeasible : OnInfeasible
            Accepted for ``Solver`` interface uniformity; only ``"raise"`` is supported.

        Returns
        -------
         result : SolveResult
            The solution, multipliers and primal-dual diagnostics.

        Raises
        ------
         NotImplementedError
            When ``on_infeasible`` is ``"continue"``.
         ValueError
            When ``problem.ineq`` is empty; use ``NewtonSolver`` for unconstrained or
            equality-only problems.
         ProblemCertifiablyInfeasibleError
            Propagated from ``Solver._solve_feasibility`` when no strictly feasible
            start exists, and from ``_run`` when the final dual value is positive.
         NewtonStepError
            Propagated from the step computation when no usable step can be found or an
            iterate becomes invalid.

        """
        if on_infeasible == "continue":
            raise NotImplementedError(
                "PrimalDualSolver does not support on_infeasible='continue'; use "
                "BarrierSolver (the IPM engine) for the continue policy."
            )
        if not problem.ineq:
            raise ValueError(
                "PrimalDualSolver requires at least one inequality constraint "
                "layer; use NewtonSolver for unconstrained or equality-only "
                "problems."
            )

        # A feasibility problem (no objective) is solved directly via the
        # feasibility cascade, which runs through this primal-dual technique.
        # This is shared by both the no-equality and equality paths.
        if problem.obj is None:
            result = self._solve_feasibility(problem, x0)
            # A PD feasibility solve carries PD diagnostics; an already-feasible
            # short-circuit returns a bare feasibility result, which is lifted into
            # a PD-flavored result here.
            if isinstance(result.diagnostics, PrimalDualDiagnostics):
                return result
            lifted = self._feasible_result(problem, np.asarray(result.solution))
            return replace(
                lifted,
                solver="primal_dual",
                diagnostics=PrimalDualDiagnostics(),
                phase1=result.phase1,  # keep the earlier layers' cascade
            )

        # Start infeasible when the layers allow it (#101): no Phase I, or one over the
        # layers that cannot take the slack form. A start that does not converge
        # falls back to the Phase I path below, which also certifies infeasibility.
        settings = (
            self.settings if self.settings is not None else OptimizationSettings()
        )
        x_start = (
            self._infeasible_start_point(problem, x0)
            if settings.primal_dual.infeasible_start
            else None
        )
        if x_start is not None:
            try:
                return self._solve_infeasible_start(problem, x_start)
            except (
                _InfeasibleStartError,
                NewtonStepError,
                OptimizationError,
                BacktrackingLineSearchError,
                np.linalg.LinAlgError,
                ArithmeticError,
                ValueError,
            ):
                # A numerical breakdown, as well as a stall, is left to the Phase I
                # path; an infeasibility certificate (from a Phase I over the hard
                # layers) is not caught.
                pass

        feasibility = self._solve_feasibility(replace(problem, obj=None), x0)
        x = np.asarray(feasibility.solution)
        # Dispatch on equality presence: the no-equality Mehrotra step, or its
        # infeasible-start form that also drives A x - b to zero.
        result = (
            self._run(problem, x)
            if problem.eq is None
            else self._run_equality(problem, x)
        )
        return replace(result, phase1=self._phase1_part(feasibility))

    @staticmethod
    def _infeasible_start_point(
        problem: Problem, x0: npt.NDArray[np.float64] | None
    ) -> npt.NDArray[np.float64] | None:
        """Return the start of an infeasible-start solve (#101), or ``None``.

        The start is ``x0``, or the origin without one. It is used when the objective
        has no feasibility threshold (Phase I problems keep their strictly feasible
        path), some layer takes the slack form, the start is not already strictly
        feasible (that start needs no Phase I anyway, and keeps its established
        path), every layer that cannot take the slack form is strictly satisfied
        there, and every constraint value there is finite.

        A violated layer without the slack form sends the problem to the Phase I
        cascade instead of a Phase I over such layers alone: on its own, such a
        layer's Phase I lacks the curvature the other layers' Hessians supply, and
        its Newton system can be singular (a custom affine layer reporting only
        G^T D G over a few of the variables, say). The cascade keeps the earlier
        layers in the background.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x0 : npt.NDArray[np.float64] | None
            The caller's starting point.

        Returns
        -------
         x_start : npt.NDArray[np.float64] | None
            The start, of length M, or ``None`` for the Phase I path.

        """
        if none_throws(problem.obj).feasibility_threshold is not None:
            return None
        if not any(layer.supports_slack_form for layer in problem.ineq):
            return None
        x = (
            np.zeros(problem.dimension)
            if x0 is None
            else np.array(x0, dtype=np.float64)
        )
        if problem.is_feasible(x):
            return None
        if not all(
            layer.is_satisfied(x)
            for layer in problem.ineq
            if not layer.supports_slack_form
        ):
            return None
        if not np.all(np.isfinite(_PrimalDualKernel.concat_constraints(problem, x))):
            return None
        return x

    def _solve_infeasible_start(
        self, problem: Problem, x: npt.NDArray[np.float64]
    ) -> SolveResult:
        """Solve from a start that violates slack-form rows, without Phase I.

        Every layer that cannot take the slack form is strictly satisfied at the
        start (``_infeasible_start_point``); the others start where they are, a
        violated row with a slack of its own (``_slack_start``).

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            The start (``_infeasible_start_point``), of length M.

        Returns
        -------
         result : SolveResult
            The solution, with no ``phase1`` part.

        Raises
        ------
         _InfeasibleStartError
            When the loop does not converge, or gives up on a stalled primal residual
            (``_InfeasibilityWatch``).

        """
        if problem.eq is None:
            return self._run(problem, x, infeasible_start=True)
        return self._run_equality(problem, x, infeasible_start=True)

    def _run(
        self,
        problem: Problem,
        x0: npt.NDArray[np.float64],
        infeasible_start: bool = False,
    ) -> SolveResult:
        """Run the Mehrotra predictor-corrector iteration (no equality constraints).

        Starts from zero damping and λ on the central path's direction at the
        objective's scale when λ = 1 is the wrong scale (``_central_path_duals``;
        λ = 1 in Phase I). Each iteration
        evaluates the surrogate gap
        and the dual residual,
           η = -f^T λ,   r_dual = ∇f0(x) + G^T λ,
        sets t = μ m / η, and takes one safeguarded, damped Mehrotra
        predictor-corrector step (``_mpc_solve_step``, the case p = 0 of
        ``_safeguarded_mehrotra_step``).

        Parameters
        ----------
         problem : Problem
            The problem, with an objective and no equality constraints.
         x0 : npt.NDArray[np.float64]
            Strictly feasible starting point, of length M.

        Returns
        -------
         result : SolveResult
            The solution, multipliers, dual value and per-iteration diagnostics.

        Raises
        ------
         ProblemCertifiablyInfeasibleError
            When the dual value at the final iterate is positive, certifying
            infeasibility; the exception carries a result with status ``INFEASIBLE``.
         NewtonStepError
            Propagated from ``_mpc_solve_step`` and ``_clamp_dual_after_update``, unless
            the best iterate seen is already within the soft tolerance (see Notes).

        Notes
        -----
        The loop stops at the first of:
        - the objective falling below its feasibility threshold, if it has one
          (status 2; the duals are unrefined, so the dual value and suboptimality are
          reported as zero);
        - η ≤ 0 (status 0);
        - η < tol and ‖r_dual‖ < tol (status 0);
        - a stall detected by ``_StallWatch`` on max(η, ‖r_dual‖), which returns the
          best iterate seen (status 1);
        - a Newton system that breaks down (``NewtonStepError``) once the best
          iterate seen is within the soft tolerance, which returns that iterate
          (status 1). Near a degenerate optimum, where λ_i / s_i diverges on several
          constraints at once, the low-rank update's capacitance matrix can lose
          definiteness in floating point after the iterates are already good; before
          that point the error propagates;
        - the iteration cap (status 1).
        After the loop, the dual value is evaluated with the barrier method's
        warm-started mini-Newton (``_BarrierAdapter.evaluate_dual``), a lower bound on
        inf_x L(x, λ). A plug-in value of L at the current x would only be an upper
        bound, so an infeasibility test built on it could wrongly certify a feasible
        problem infeasible.

        References
        ----------
        Boyd, Stephen and Vandenberghe, Lieven, Convex Optimization, Cambridge
        University Press, 2004.

        """
        settings = (
            self.settings if self.settings is not None else OptimizationSettings()
        )
        m = problem.num_inequality_constraints()
        mu = settings.outer.barrier_multiplier
        outer_tol = settings.outer.tolerance
        max_iter = settings.inner.max_iterations
        alpha = settings.armijo.alpha
        beta = settings.armijo.beta
        min_step = settings.armijo.min_step
        tau_min = settings.pd_fraction_to_boundary_min
        lm = settings.primal_dual.damping

        x = x0.copy()
        # Slack-form rows (#80, #101), their starting slacks, the duals (at the
        # objective's scale; λ = 1 in Phase I, whose objective is the unit-scaled
        # slack, see ``_run_equality``) and the pull-back anchor.
        rows, carried, lmbda, anchor = self._slack_start(problem, x, infeasible_start)
        watch = _InfeasibilityWatch()
        # Levenberg damping, carried across iterations; 0 = exact Newton step.
        damping = 0.0

        surrogate_gaps: list[float] = []
        step_sizes: list[float] = []
        dual_residual_norms: list[float] = []
        primal_residual_norms: list[float] = []
        status: Literal[0, 1, 2] = 0
        message = "Primal-dual method converged."
        stall = _StallWatch(
            patience=settings.inner.stall_patience,
            rel_improvement=settings.inner.stall_rel_improvement,
            soft_tolerance=settings.outer.tolerance_soft,
        )

        trace = settings.trace
        label = settings.observability.label
        solver_name = label if label is not None else self.__class__.__name__
        overall_start_time = time.time()
        trace.on_pd_start(
            solver_name, num_vars=problem.dimension, num_ineq=m, tol=outer_tol
        )

        # Feasibility-objective early-stop threshold: when minimizing a threshold-
        # carrying objective, the solve answers a feasibility question and halts
        # once the value crosses the threshold. ``None`` for an ordinary objective.
        feasibility_threshold = none_throws(problem.obj).feasibility_threshold

        adapter = _BarrierAdapter(problem, settings)
        # An infeasible start (#101) leaves the recession test to the Phase I path it
        # falls back to: the test needs a feasible iterate.
        check_ray = feasibility_threshold is None and not infeasible_start
        # Consecutive steps that grew the iterate geometrically; the ray is checked
        # only past ``_RAY_PATIENCE`` of them, as the barrier does (issue #46).
        ray_steps = 0
        direction = None
        nit = 0
        for nit in range(max_iter):
            iter_start = time.time()
            if (
                feasibility_threshold is not None
                and none_throws(problem.obj).feasibility_residual(x)
                < feasibility_threshold
            ):
                status = 2
                message = (
                    "Feasibility objective crossed its threshold; "
                    "the problem is feasible"
                )
                # Mirror the barrier loop's early-stop trace event so tracing
                # consumers can distinguish a feasibility stop from an ordinary
                # status=2 exit across all three solver paths.
                trace.on_early_stop(nit + 1)
                break
            f_true = _PrimalDualKernel.concat_constraints(problem, x)
            # On slack-form rows the step code sees f = -z, the carried slacks, and
            # their residual f(x) + z is the primal residual; elsewhere f is f(x).
            soft = _SoftStep.at(rows, f_true, carried) if rows.active else None
            f = f_true if soft is None else -soft.z
            if soft is not None:
                anchor.offer(x, f_true)
            r_dual = self._compute_r_dual(problem, x, lmbda)

            eta = float(-np.dot(f, lmbda))
            # A soft row's residual r_p is in constraint units: λ^T |r_p| is its share
            # of the gap the dual value certifies, -λ^T f(x) = λ^T z - λ^T r_p, and
            # the final pull-back to strict feasibility costs up to anchor.cost.
            gap = (
                eta
                if soft is None
                else eta
                + float(np.dot(lmbda, np.abs(soft.r_p)))
                + anchor.cost(x, f_true)
            )
            dual_norm = float(np.linalg.norm(r_dual))
            pri_norm = 0.0 if soft is None else float(np.linalg.norm(soft.r_p))
            if soft is not None and infeasible_start:
                watch.observe(pri_norm, anchor)
            residual_norm = float(
                np.sqrt(dual_norm * dual_norm + eta * eta + pri_norm * pri_norm)
            )
            surrogate_gaps.append(eta)
            dual_residual_norms.append(dual_norm)
            primal_residual_norms.append(pri_norm)
            gap_scale, dual_scale, _ = _pd_scales(settings.outer, problem, x)
            pri_scale = 1.0 if soft is None else _soft_scale(settings.outer, soft)

            if eta <= 0.0:
                status = (
                    0
                    if dual_norm < outer_tol * dual_scale
                    and pri_norm < outer_tol * pri_scale
                    else 1
                )
                message = (
                    f"Iteration stopped at non-positive surrogate gap ({eta:.3e})."
                )
                break

            if (
                gap < outer_tol * gap_scale
                and dual_norm < outer_tol * dual_scale
                and pri_norm < outer_tol * pri_scale
            ):
                status = 0
                message = (
                    f"converged: surrogate gap {eta:.3e} and ||r_dual|| "
                    f"{dual_norm:.2e} both < tol {outer_tol:.1e}"
                )
                break

            # Both quantities above have to clear ``outer_tol`` together, and
            # they can stop being able to -- see ``_StallWatch``. Judge progress
            # on the worse of the two, and hand back the best iterate rather
            # than the last, which is not the same thing once dual feasibility
            # starts drifting back up.
            if stall.observe(
                max(gap / gap_scale, dual_norm / dual_scale, pri_norm / pri_scale),
                nit,
                x,
                lmbda,
            ):
                status = 1
                message = (
                    f"stalled: no relative improvement in max(gap, ||r_dual||) "
                    f"over {settings.inner.stall_patience} iterations; "
                    f"returning best iterate from iteration {stall.best_nit} "
                    f"(max(gap, ||r_dual||)={stall.best_metric:.3e})"
                )
                # The returned iterate is ``best_nit``'s, while ``nits`` and the
                # history lists run to here -- so ``suboptimality`` will not
                # match ``surrogate_gaps[-1]``. That is deliberate, and matches
                # what BarrierSolver's stall return already does. ``nits``
                # answers "how much work did this cost", which is the detection
                # point; the histories are the evidence *of* the stall, and
                # truncating them at the best iterate would throw away the
                # drifting tail that shows why the solver gave up. The message
                # names ``best_nit`` so the two can be lined up.
                x = none_throws(stall.best_x)
                lmbda = none_throws(stall.best_lmbda)
                trace.on_early_stop(nit + 1)
                break

            t = mu * m / eta
            r_cent = -lmbda * f - 1.0 / t
            # True KKT residual r_t = [r_dual; r_cent] (no equality block here);
            # the surrogate-gap-based ``residual_norm`` above is a separate proxy
            # reported to the trace.
            cent_norm = float(np.linalg.norm(r_cent))
            rt_norm = float(np.sqrt(dual_norm * dual_norm + cent_norm * cent_norm))

            dir_start = time.time()
            try:
                info = self._mpc_solve_step(
                    problem,
                    x,
                    lmbda,
                    f,
                    r_dual,
                    r_cent,
                    eta=eta,
                    t=t,
                    alpha=alpha,
                    beta=beta,
                    min_step=min_step,
                    tau_min=tau_min,
                    damping=damping,
                    lm=lm,
                    soft=soft,
                )
            except NewtonStepError as e:
                # A breakdown is also a sign of a ray (issue #46): an unbounded
                # problem's Newton system can fail before the iterate has grown.
                if check_ray:
                    direction = _verify_recession_direction(
                        adapter, x, None, float(np.max(f_true, initial=0.0)), outer_tol
                    )
                    if direction is not None:
                        status = 2
                        message = (
                            "Verified a feasible recession direction with negative "
                            "slope."
                        )
                        break
                # Near a degenerate optimum the Newton system can break down
                # after the iterates are already good enough. Hand back the best
                # one, as a stall would, rather than discard it.
                if not stall.within_soft_tolerance:
                    raise
                status = 1
                message = (
                    f"the Newton system broke down ({e}); returning best iterate "
                    f"from iteration {stall.best_nit} "
                    f"(max(gap, ||r_dual||)={stall.best_metric:.3e})"
                )
                x = none_throws(stall.best_x)
                lmbda = none_throws(stall.best_lmbda)
                trace.on_early_stop(nit + 1)
                break
            dir_ms = 1000.0 * (time.time() - dir_start)
            damping = info.next_damping
            if info.attempts > 0:
                trace.on_pd_damping_engaged(nit, info.damping_used, info.attempts)
            ray_steps = _ray_steps(ray_steps, x, info.step * info.delta_x)
            if check_ray and ray_steps >= _RAY_PATIENCE:
                direction = _verify_recession_direction(
                    adapter,
                    x,
                    info.ray_candidate,
                    float(np.max(f_true, initial=0.0)),
                    outer_tol,
                )
                if direction is not None:
                    status = 2
                    message = (
                        "Verified a feasible recession direction with negative slope."
                    )
                    break
            step_sizes.append(info.step)
            if soft is not None:
                carried = soft.z + info.step * none_throws(info.delta_s)
            x = x + info.step * info.delta_x
            lmbda = _clamp_dual_after_update(lmbda + info.step * info.delta_lmbda)
            # Post-step KKT residual (at the same ``t``) for the line-search view.
            # Costs one extra residual evaluation, so gate it behind opt-in
            # detail logging -- mirrors BarrierSolver's ``want_btls_details``.
            rt_new = (
                self._residual_norm(problem, x, lmbda, t)
                if trace.want_pd_step_details()
                else None
            )
            trace.on_pd_iteration(
                nit=nit,
                eta=eta,
                dual_norm=dual_norm,
                pri_norm=pri_norm,
                residual_norm=residual_norm,
                t=t,
                step=info.step,
                elapsed_ms=1000.0 * (time.time() - iter_start),
                sigma=info.sigma,
                rho=info.rho,
                damping=info.damping_used,
                cent_norm=cent_norm,
                rt_norm=rt_norm,
                dir_ms=dir_ms,
                rt_new=rt_new,
            )
        else:
            status = 1
            message = f"iteration cap ({max_iter}) reached without convergence"

        # Feasibility early-stop short-circuit: the loop broke the instant the
        # objective crossed its threshold, before ``lmbda`` was refined past its
        # ``np.ones(m)`` seed. The dual-side fields (``dual_value``,
        # ``suboptimality``, residual norms) would only echo that arbitrary
        # multiplier, so report the meaningful primal certificate (``solution`` /
        # ``objective_value`` / ``status``) and zero the dual fields rather than
        # evaluate them on an unrefined multiplier.
        if status == 2 and direction is None:
            objective_value = none_throws(problem.obj).evaluate(x)
            trace.on_pd_done(
                solver=solver_name,
                nits=nit + 1,
                status=status,
                elapsed_ms=1000.0 * (time.time() - overall_start_time),
                reason=message,
            )
            # The objective crossed its feasibility threshold: report the point as
            # FEASIBLE, not by the integer code 2, which maps to MAX_ITERATIONS
            # (issue #52).
            return replace(
                _pd_solveresult(
                    solution=x,
                    objective_value=float(objective_value),
                    dual_value=0.0,
                    equality_multipliers=np.zeros(0),
                    inequality_multipliers=lmbda,
                    suboptimality=0.0,
                    nits=nit + 1,
                    status=status,
                    message=message,
                    surrogate_gaps=surrogate_gaps,
                    step_sizes=step_sizes,
                    primal_residual_norms=primal_residual_norms,
                    dual_residual_norms=dual_residual_norms,
                ),
                status=SolveStatus.FEASIBLE,
            )

        # A slack-form row can end a rounding-scale step outside its constraint;
        # move x toward the strictly feasible start until every row holds.
        if rows.active and direction is None:
            x = self._finish_slack(problem, x, anchor, status, infeasible_start)
        # Surrogate-gap proxy at the solution (r_dual and r_primal not re-evaluated).
        f_final = _PrimalDualKernel.concat_constraints(problem, x)
        eta_final = float(-np.dot(f_final, lmbda))

        objective_value = none_throws(problem.obj).evaluate(x)
        # Lagrangian dual via the barrier method's mini-Newton evaluator -- a
        # guaranteed lower bound on inf_x L (B&V Eq 9.42). Reuses the exact
        # structured ``_BarrierAdapter.evaluate_dual`` the BarrierSolver uses,
        # rather than the analytic per-component decomposition. The analytic
        # path's plug-in fallback (``L`` at the current ``x``) is only an UPPER
        # bound on inf_x L, so a ``dual_value > 0`` infeasibility test built on
        # it could falsely certify a feasible problem infeasible. ``nu`` is
        # empty (no equality constraints in this solver).
        dual_value = (
            adapter.evaluate_dual(lmbda, np.zeros(0), x)
            if direction is None
            else float("-inf")
        )
        # A positive dual value certifies infeasibility only for a Phase I problem,
        # whose objective is the slack (marked by a feasibility threshold); for any
        # other problem it is just a positive lower bound on the optimal value. It
        # must clear the rounding margin of ``_certifies_infeasibility`` (issue #70).
        if feasibility_threshold is not None and _certifies_infeasibility(
            dual_value, objective_value
        ):
            trace.on_pd_done(
                solver=solver_name,
                nits=nit + 1,
                status=2,
                elapsed_ms=1000.0 * (time.time() - overall_start_time),
                reason="certifiably infeasible (dual value > 0)",
            )
            raise ProblemCertifiablyInfeasibleError(
                message=(
                    f"Problem certifiably infeasible: dual value was {dual_value} > 0.0"
                ),
                result=replace(
                    _pd_solveresult(
                        solution=x,
                        objective_value=objective_value,
                        dual_value=dual_value,
                        equality_multipliers=np.zeros(0),
                        inequality_multipliers=lmbda,
                        suboptimality=eta_final,
                        nits=nit + 1,
                        status=2,
                        message="Infeasibility certified.",
                        surrogate_gaps=[],
                        step_sizes=[],
                        primal_residual_norms=[],
                        dual_residual_norms=[],
                    ),
                    status=SolveStatus.INFEASIBLE,
                ),
            )

        if direction is None:
            gap_scale, _, _ = _pd_scales(settings.outer, problem, x)
            status, message = _certify_pd_status(
                status,
                message,
                objective_value,
                dual_value,
                float(np.max(f_final, initial=0.0)),
                settings.outer,
                gap_scale=gap_scale,
            )

        trace.on_pd_done(
            solver=solver_name,
            nits=nit + 1,
            status=status,
            elapsed_ms=1000.0 * (time.time() - overall_start_time),
            reason=message,
            duality_gap=float(objective_value - dual_value),
        )
        return _pd_solveresult(
            solution=x,
            objective_value=float(objective_value),
            dual_value=float(dual_value),
            equality_multipliers=np.zeros(0),
            inequality_multipliers=lmbda,
            suboptimality=eta_final if direction is None else float("inf"),
            direction=direction,
            nits=nit + 1,
            status=status,
            message=message,
            surrogate_gaps=surrogate_gaps,
            step_sizes=step_sizes,
            primal_residual_norms=primal_residual_norms,
            dual_residual_norms=dual_residual_norms,
        )

    def _slack_start(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        infeasible_start: bool,
    ) -> tuple[
        _SlackRows,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        _FeasibleAnchor,
    ]:
        """Set up the slack-form rows, their slacks, the duals and the anchor.

        From a strictly feasible start every slack is -f(x). From an infeasible one
        (#101) every soft row's slack is
           z_i = max(-f_i(x), 0) + δ_L,   δ_L = max(1, 1.5 max_{j in L} f_j(x)),
        Mehrotra's shift of the starting point, taken per layer L, so f(x) + z is the
        residual the iteration drives to zero; the duals then start from those slacks
        in place of -f. Starting a violated row's slack at 1 doubled the iteration
        count, and one shift across layers carried 1e6-scale rows onto unit bounds and
        quadrupled it.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            The start, of length M: strictly feasible, or, with ``infeasible_start``,
            strictly feasible on the rows that are not soft.
         infeasible_start : bool
            Whether ``x`` may violate the soft rows.

        Returns
        -------
         rows : _SlackRows
            The soft rows.
         carried : npt.NDArray[np.float64]
            Starting row slacks, of length m, positive.
         lmbda : npt.NDArray[np.float64]
            Starting duals, of length m, positive.
         anchor : _FeasibleAnchor
            The pull-back anchor, valid when ``x`` is strictly feasible.

        """
        rows = _SlackRows(problem, x if infeasible_start else None)
        f = _PrimalDualKernel.concat_constraints(problem, x)
        carried = -f
        if infeasible_start:
            # Mehrotra's shift, layer by layer: every soft slack moves up by 1.5 times
            # its layer's worst violation (at least 1), so the start is positive and
            # roughly centered, with violated rows on their layer's scale.
            delta = np.zeros(f.size)
            for sl in rows.slices:
                if sl is not None:
                    delta[sl] = max(1.0, 1.5 * float(np.max(f[sl], initial=0.0)))
            carried = np.where(rows.mask, np.maximum(-f, 0.0) + delta, carried)
        if none_throws(problem.obj).feasibility_threshold is not None:
            lmbda = np.ones(f.size)
        else:
            lmbda = self._central_path_duals(
                problem, x, carried if infeasible_start else None
            )
        return rows, carried, lmbda, _FeasibleAnchor(problem, x)

    def _finish_slack(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        anchor: _FeasibleAnchor,
        status: int,
        infeasible_start: bool,
    ) -> npt.NDArray[np.float64]:
        """Pull the final iterate back to strict feasibility, or give up the start.

        From an infeasible start (#101) a loop that did not converge raises
        ``_InfeasibleStartError``, so ``solve`` falls back to Phase I, which also
        certifies infeasibility. When no iterate was strictly feasible, a feasibility
        solve from the final iterate, a short Phase I next to the feasible set,
        supplies the anchor.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            The final iterate, of length M.
         anchor : _FeasibleAnchor
            The latest strictly feasible iterate, if any.
         status : int
            The loop's status code; 0 when it converged.
         infeasible_start : bool
            Whether the loop started infeasible.

        Returns
        -------
         x : npt.NDArray[np.float64]
            A strictly feasible point next to ``x``.

        Raises
        ------
         _InfeasibleStartError
            From an infeasible start, when the loop did not converge or no strictly
            feasible anchor could be found.

        """
        if infeasible_start:
            if status != 0:
                raise _InfeasibleStartError("the infeasible start did not converge")
            if not anchor.valid and not problem.is_feasible(x):
                try:
                    feasible = self._solve_feasibility(replace(problem, obj=None), x)
                except (
                    OptimizationError,
                    NewtonStepError,
                    ProblemInfeasibleError,
                    BacktrackingLineSearchError,
                ) as e:
                    raise _InfeasibleStartError(str(e)) from e
                anchor.offer(
                    np.asarray(feasible.solution),
                    _PrimalDualKernel.concat_constraints(
                        problem, np.asarray(feasible.solution)
                    ),
                )
                if not anchor.valid:
                    raise _InfeasibleStartError("no strictly feasible anchor")
        return anchor.pull_back(x)

    def _compute_r_dual(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Compute the dual residual r_dual = ∇f0(x) + G^T λ.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.

        Returns
        -------
         r_dual : npt.NDArray[np.float64]
            The dual residual, of length M.

        """
        return none_throws(problem.obj).gradient(
            x
        ) + _PrimalDualKernel.gradient_residual(problem, x, lmbda)

    def _compute_pd_step(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        r_dual: npt.NDArray[np.float64],
        r_cent: npt.NDArray[np.float64],
        damping: float = 0.0,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Solve the modified KKT system for the primal and dual steps (Δx, Δλ).

        After eliminating Δλ, the system is
           (H_pd + damping I) Δx = -r_dual - G^T (r_cent / f),
           H_pd = ∇^2 f0 + ∑ λ_i ∇^2 f_i - G^T diag(λ / f) G,
        which has the same shape as the barrier method's Newton system. The modified
        Hessian is assembled by ``Problem.build_hessian_system`` and solved through the
        resulting structured system. Δλ is then recovered from the same Δx, so the pair
        solves the damped system consistently.

        The iteration itself uses ``_mpc_solve_step``; this single-solve form is the
        plain primal-dual Newton step.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         r_dual : npt.NDArray[np.float64]
            Dual residual, of length M.
         r_cent : npt.NDArray[np.float64]
            Centering residual -λ ∘ f - 1 / t, of length m.
         damping : float
            Levenberg term added to the modified Hessian as ``damping`` I; 0 gives the
            exact Newton step, and a positive value bounds ‖Δx‖ when H_pd is nearly
            singular.

        Returns
        -------
         delta_x : npt.NDArray[np.float64]
            Primal step, of length M.
         delta_lmbda : npt.NDArray[np.float64]
            Dual step, of length m.

        Raises
        ------
         NewtonStepError
            Propagated from ``_PrimalDualKernel.validate_pd_iterate``.

        """
        wrapped = self._build_pd_solve(problem, x, lmbda, f, damping)
        return self._direction_from_rcent(problem, x, lmbda, f, r_dual, r_cent, wrapped)

    @staticmethod
    def _pd_hessian(
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        soft: _SoftStep | None = None,
    ) -> MatrixSystem:
        """Assemble the undamped modified Hessian H_pd at an iterate.

        Assembles
           H_pd = ∇^2 f0 + ∑ λ_i ∇^2 f_i - G^T diag(λ / f) G
        with ``Problem.build_hessian_system`` at the dual weights (objective scale 1):
        each layer's ``hessian_contribution`` supplies λ_i C_i, which is exactly
        λ_i ∇^2 f_i + (λ_i / -f_i) ∇f_i ∇f_i^T. A damped retry at the same iterate adds
        its damping to this system rather than assembling it again.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m; with ``soft``, -z.
         soft : _SoftStep | None
            The slack-form rows, whose weights are λ_i / s_i (see ``_SlackRows``);
            ``None`` when every row is on the strictly feasible path.

        Returns
        -------
         hessian : MatrixSystem
            The structured H_pd, of order M.

        Raises
        ------
         NewtonStepError
            Propagated from ``_PrimalDualKernel.validate_pd_iterate``.

        """
        _PrimalDualKernel.validate_pd_iterate(lmbda, f)
        return problem.build_hessian_system(
            x,
            none_throws(problem.obj).at(x),
            1.0,
            lmbda,
            slacks=None if soft is None else soft.rows.per_layer(soft.z),
        )

    @staticmethod
    def _build_pd_solve(
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        damping: float,
        hessian: MatrixSystem | None = None,
    ) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
        """Factor the (optionally damped) modified Hessian into a solve closure.

        Assembles
           H_pd + damping I = ∇^2 f0 + ∑ λ_i ∇^2 f_i - G^T diag(λ / f) G + damping I
        with ``Problem.build_hessian_system`` at the dual weights. The closure is reused
        for the predictor and corrector solves of one Mehrotra iteration (one
        factorization, two solves).

        Each solve takes one step of iterative refinement, Δx += H^{-1} (b - H Δx),
        reusing the factorization at the cost of one multiply and one more solve. Late
        in a solve the duals span many orders of magnitude, and when ∇^2 f0 is singular
        (a QP whose Q leaves some variables uncurved) the only curvature along its
        nullspace comes from the smallest of them, so H is nearly singular there. An
        unrefined step then carries enough error that the dual residual, which an
        exact step can only shrink, grows from one iteration to the next and the
        solve stalls short of its tolerance.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         damping : float
            Levenberg damping added to the diagonal; 0 for none.
         hessian : MatrixSystem | None
            The undamped H_pd at this iterate from ``_pd_hessian``, when the caller
            already has it (a damped retry); ``None`` assembles it.

        Returns
        -------
         solve : Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
            Maps a right-hand side of length M to the Δx solving the damped system.

        Raises
        ------
         NewtonStepError
            Propagated from ``_PrimalDualKernel.validate_pd_iterate``.

        """
        system = (
            hessian
            if hessian is not None
            else PrimalDualSolver._pd_hessian(problem, x, lmbda, f)
        )
        # Levenberg-Marquardt: add ``damping * I`` to the modified Hessian.
        if damping > 0.0:
            system = system.plus(DiagonalSystem(np.full(x.shape[0], damping)))

        def refined_solve(rhs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            step = system.solve(rhs)
            return step + system.solve(rhs - system.multiply(step))

        return refined_solve

    @staticmethod
    def _direction_from_rcent(
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        r_dual: npt.NDArray[np.float64],
        r_cent: npt.NDArray[np.float64],
        wrapped: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Recover the steps (Δx, Δλ) for a given centering residual.

        The bottom KKT row,
           -diag(λ) G Δx - diag(f) Δλ = -r_cent,
        gives
           Δλ = (r_cent - λ ∘ (G Δx)) / f.
        Substituting into the top row,
           H Δx + G^T Δλ = -r_dual,   H = ∇^2 f0 + ∑ λ_i ∇^2 f_i,
        gives the reduced system that ``wrapped`` solves:
           (H - G^T diag(λ / f) G) Δx = -r_dual - G^T (r_cent / f).
        Since f < 0, the weights -λ / f are nonnegative, so the Jacobian term is
        positive semidefinite.

        Parameters
        ----------
         problem : Problem
            The problem whose layers supply G.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         r_dual : npt.NDArray[np.float64]
            Dual residual, of length M.
         r_cent : npt.NDArray[np.float64]
            Centering residual, of length m: the standard -λ ∘ f - 1 / t, or the
            Mehrotra predictor or corrector variant.
         wrapped : Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
            Solve closure for the reduced system, from ``_build_pd_solve``.

        Returns
        -------
         delta_x : npt.NDArray[np.float64]
            Primal step, of length M.
         delta_lmbda : npt.NDArray[np.float64]
            Dual step, of length m.

        """
        rhs = -r_dual - _PrimalDualKernel.g_transpose_times(problem, x, r_cent / f)
        delta_x = wrapped(rhs)
        g_delta_x = _PrimalDualKernel.g_times(problem, x, delta_x)
        delta_lmbda = (r_cent - lmbda * g_delta_x) / f
        return delta_x, delta_lmbda

    def _residual_norm(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        t: float,
    ) -> float:
        """Compute the KKT residual norm ‖(r_dual, r_cent)‖ at a fixed t.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         t : float
            Barrier parameter defining r_cent = -λ ∘ f - 1 / t.

        Returns
        -------
         r_norm : float
            The Euclidean norm of the stacked residual.

        """
        f = _PrimalDualKernel.concat_constraints(problem, x)
        r_dual = self._compute_r_dual(problem, x, lmbda)
        r_cent = -lmbda * f - 1.0 / t
        return float(np.sqrt(np.dot(r_dual, r_dual) + np.dot(r_cent, r_cent)))

    @staticmethod
    def _relax_damping(
        damping: float, rho: float, x_scale: float, lm: LevenbergSettings
    ) -> float:
        """Shrink the Levenberg damping after an accepted step, snapping to zero.

        A ratio above ``lm.rho_good`` (the damped step behaved like the full Newton
        step) shrinks the damping by ``lm.shrink_good``; a ratio above ``lm.rho_ok``
        shrinks it by ``lm.shrink_ok``; a poorer ratio holds it. Damping below
        ``lm.drop_to_zero`` × ``x_scale`` becomes exactly zero, restoring the undamped
        step.

        Parameters
        ----------
         damping : float
            Damping of the accepted step.
         rho : float
            Predicted-versus-actual residual-reduction ratio of the step.
         x_scale : float
            Scale max(1, ‖x‖) for the snap-to-zero threshold.
         lm : LevenbergSettings
            The damping schedule.

        Returns
        -------
         damping : float
            Damping for the next iteration; 0 when the input was not positive or fell
            below the threshold.

        """
        if damping <= 0.0:
            return 0.0
        if rho > lm.rho_good:
            damping *= lm.shrink_good
        elif rho > lm.rho_ok:
            damping *= lm.shrink_ok
        if damping < lm.drop_to_zero * x_scale:
            return 0.0
        return damping

    @staticmethod
    def _feasible_step(
        problem: Problem,
        x: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        dx: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        dlam: npt.NDArray[np.float64],
        gamma: float,
        beta: float,
        min_step: float,
        soft: _SoftStep | None = None,
    ) -> float | None:
        """Choose a fraction-to-boundary step that keeps every constraint negative.

        Starts from
           γ min(α_s, α_λ),
        where α_s is the fraction-to-boundary step on the slacks s = -f along their
        direction -G dx, α_λ the one on λ along ``dlam``, and γ is the Mehrotra boundary
        factor max(τ_min, 1 - η / m), which relaxes toward a full step as η / m → 0
        (Mehrotra, 1992; Wright, 1997). The step is then shrunk by ``beta`` until every
        constraint is strictly negative at the trial point, which the slack cap alone
        does not guarantee for curved constraints.

        The returned step may be smaller than ``min_step``: ``min_step`` bounds the
        depth of the shrink search, not the returned value. When the boundary cap itself
        is tiny (near a singular start, where a huge direction puts the boundary close),
        that tiny step is returned if feasible; a small feasible step lets the iteration
        continue without forcing damping.

        Parameters
        ----------
         problem : Problem
            The problem whose layers supply f and G.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         dx : npt.NDArray[np.float64]
            Primal direction, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         dlam : npt.NDArray[np.float64]
            Dual direction, of length m.
         gamma : float
            Mehrotra boundary factor γ.
         beta : float
            Shrink factor of the search.
         min_step : float
            Step below which the search stops shrinking.
         soft : _SoftStep | None
            The slack-form rows, with ``f`` = -z. Their slacks move along
            Δz = -G dx - r_p, the step is also capped at γ times the soft layers'
            domain step, and a trial point is taken when every slack is positive and
            only the other rows have f < 0 (``_SoftStep.admissible``).

        Returns
        -------
         step : float | None
            The largest step found with f(x + step dx) < 0: the γ-capped step when
            feasible, otherwise a ``beta``-shrunk one. ``None`` when even the final step
            is infeasible, which tells the caller to grow the damping.

        References
        ----------
        Mehrotra, Sanjay, On the Implementation of a Primal-Dual Interior Point Method,
        SIAM Journal on Optimization 2, 1992.

        Wright, Stephen J., Primal-Dual Interior-Point Methods, SIAM, 1997.

        """
        g_dx = _PrimalDualKernel.g_times(problem, x, dx)
        ds = -g_dx if soft is None else soft.delta_z(g_dx)  # change in slacks s = -f
        if soft is not None:
            gamma = min(gamma, _SOFT_BOUNDARY_FACTOR_MAX)
        step = gamma * min(
            fraction_to_boundary(-f, ds),
            fraction_to_boundary(lmbda, dlam),
        )
        if soft is not None:
            step = min(step, gamma * soft.rows.domain_step(x, dx))

        def admissible(alpha: float) -> bool:
            if soft is None:
                return bool(
                    np.all(
                        _PrimalDualKernel.concat_constraints(problem, x + alpha * dx)
                        < 0
                    )
                )
            return soft.admissible(*soft.trial(problem, x, dx, ds, alpha))

        while step > min_step:
            if admissible(step):
                return step
            step *= beta
        # Final check at the floored step (loop-exhausted) or the sub-min_step
        # gamma cap (loop skipped): accept it if feasible, else give up (None).
        if admissible(step):
            return step
        return None

    @staticmethod
    def _grow_damping(
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        r_dual: npt.NDArray[np.float64],
        r_cent: npt.NDArray[np.float64],
        damping: float,
        x_scale: float,
        lm: LevenbergSettings,
    ) -> float:
        """Grow the Levenberg damping after a step was rejected.

        Multiplies positive damping by ``lm.grow``. From zero, initializes it to
           ‖rhs‖ / x_scale,   rhs = -r_dual - G^T (r_cent / f),
        the scale of the reduced right-hand side relative to the iterate.

        Parameters
        ----------
         problem : Problem
            The problem whose layers supply G.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m; unused by the computation.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         r_dual : npt.NDArray[np.float64]
            Dual residual, of length M.
         r_cent : npt.NDArray[np.float64]
            Standard centering residual -λ ∘ f - 1 / t, of length m.
         damping : float
            Damping of the rejected attempt.
         x_scale : float
            Scale max(1, ‖x‖).
         lm : LevenbergSettings
            The damping schedule.

        Returns
        -------
         damping : float
            The grown damping.

        """
        if damping > 0.0:
            return damping * lm.grow
        rhs = -r_dual - _PrimalDualKernel.g_transpose_times(problem, x, r_cent / f)
        return float(np.linalg.norm(rhs)) / x_scale

    def _mpc_solve_step(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        r_dual: npt.NDArray[np.float64],
        r_cent: npt.NDArray[np.float64],
        *,
        eta: float,
        t: float,
        alpha: float,
        beta: float,
        min_step: float,
        tau_min: float,
        damping: float,
        lm: LevenbergSettings,
        soft: _SoftStep | None = None,
    ) -> _PdStepInfo:
        """Take one safeguarded Mehrotra step on a problem without equalities.

        The case p = 0 of ``_safeguarded_mehrotra_step``, with the reduced solve of
        ``_build_pd_solve``. A singular modified Hessian grows the damping from zero to
        ``_SINGULAR_DAMPING`` times the usual initial damping: the common cause is a
        lineality space (issue #71), free variables the constraints do not pin down,
        where the system is consistent and a tiny damping recovers the minimum-norm
        Newton step.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective and no equality constraints.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         r_dual : npt.NDArray[np.float64]
            Dual residual, of length M.
         r_cent : npt.NDArray[np.float64]
            Standard centering residual -λ ∘ f - 1 / t, of length m.
         eta : float
            Surrogate duality gap.
         t : float
            Barrier parameter of the centering fallback and the ratio test.
         alpha : float
            Sufficient-decrease coefficient of the centering fallback's line search.
         beta : float
            Shrink factor of the step searches.
         min_step : float
            Depth bound of the step searches.
         tau_min : float
            Floor τ_min of the Mehrotra boundary factor.
         damping : float
            Damping carried from the previous iteration.
         lm : LevenbergSettings
            The damping schedule.
         soft : _SoftStep | None
            The slack-form rows (``_SlackRows``); ``f`` is then -z. ``None`` when every
            row is on the strictly feasible path.

        Returns
        -------
         info : _PdStepInfo
            The accepted direction and step, with its trace diagnostics.

        Raises
        ------
         NewtonStepError
            Propagated from ``_safeguarded_mehrotra_step``.

        """
        empty = np.zeros(0)
        # The undamped H_pd, assembled on the first attempt; a damped retry adds its
        # damping to it instead of assembling it again.
        undamped: list[MatrixSystem] = []

        def build(
            current: float,
        ) -> Callable[
            [npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
            tuple[
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
            ],
        ]:
            if not undamped:
                undamped.append(self._pd_hessian(problem, x, lmbda, f, soft))
            reduced = self._build_pd_solve(
                problem, x, lmbda, f, current, hessian=undamped[0]
            )

            def solve(
                e_dual: npt.NDArray[np.float64],
                e_cent: npt.NDArray[np.float64],
                e_pri: npt.NDArray[np.float64],
            ) -> tuple[
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
            ]:
                if soft is not None:
                    e_cent = soft.solve_rhs(lmbda, e_cent)
                delta_x, delta_lmbda = self._direction_from_rcent(
                    problem, x, lmbda, f, -e_dual, -e_cent, reduced
                )
                return delta_x, delta_lmbda, empty

            return solve

        return self._safeguarded_mehrotra_step(
            problem,
            x,
            lmbda,
            empty,
            f,
            r_dual,
            r_cent,
            empty,
            np.zeros((0, x.shape[0])),
            empty,
            build,
            eta=eta,
            t=t,
            alpha=alpha,
            beta=beta,
            min_step=min_step,
            tau_min=tau_min,
            damping=damping,
            lm=lm,
            singular_scale=_SINGULAR_DAMPING,
            soft=soft,
        )

    def _safeguarded_mehrotra_step(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        nu: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        r_dual: npt.NDArray[np.float64],
        r_cent: npt.NDArray[np.float64],
        r_pri: npt.NDArray[np.float64],
        a_eq: npt.NDArray[np.float64],
        b_eq: npt.NDArray[np.float64],
        build: Callable[
            [float],
            Callable[
                [
                    npt.NDArray[np.float64],
                    npt.NDArray[np.float64],
                    npt.NDArray[np.float64],
                ],
                tuple[
                    npt.NDArray[np.float64],
                    npt.NDArray[np.float64],
                    npt.NDArray[np.float64],
                ],
            ],
        ],
        *,
        eta: float,
        t: float,
        alpha: float,
        beta: float,
        min_step: float,
        tau_min: float,
        damping: float,
        lm: LevenbergSettings,
        singular_scale: float,
        soft: _SoftStep | None = None,
    ) -> _PdStepInfo:
        """Take one Mehrotra predictor-corrector step, safeguarded and damped.

        Both primal-dual paths use this step; without equality constraints p = 0 and
        the equality blocks are empty. With slacks s = -f and μ = η / m, on one
        factorization from ``build``:
        1. The affine predictor solves with zero complementarity target,
           r_cent = -λ ∘ f, and the full primal residual -r_pri, giving Δs_aff = -G Δx_aff.
        2. The fraction-to-boundary steps α_pri on s and α_dual on λ give
              μ_aff = (s + α_pri Δs_aff)^T (λ + α_dual Δλ_aff) / m,
           and σ = (μ_aff / μ)^3, clipped to [0, 1] (Mehrotra, 1992).
        3. The corrector solves with
              r_cent = -λ ∘ f - σ μ + Δλ_aff ∘ Δs_aff,
           and takes the fraction-to-boundary step of ``_feasible_step``.
        The primal residual A x - b shrinks by exactly 1 - step.

        A Mehrotra step exists to cut complementarity, so a step that would raise the
        surrogate gap η, or the absence of a feasible step, marks a step gone wrong.
        To first order the corrector changes η by
           -(1 - σ) η - ∑ (Δλ_aff ∘ Δs_aff)_i,
        so a rise means the second-order term is large and negative: the affine
        predictor, whose step α_aff = min(α_pri, α_dual) is then short, is unreliable.
        Two fallbacks follow, each tried only when the one before fails the same test:
        - the corrector with its second-order term scaled by α_aff (Salahi, Peng and
          Terlaky, 2007), one more solve on the same factorization;
        - the centering step at t with the residual line search of
          ``_residual_line_search`` (Boyd and Vandenberghe, 2004, section 11.7.3).
        Without them, on RadOptLIB rt-qp-0023 (6,557 variables) η grew from 2e6 to
        4e27 over the first 36 iterations at steps near 1e-4, while ‖r_dual‖ stayed
        near 4e6, and the main solve took 227 iterations; with the centering fallback
        alone it took 43, and with both fallbacks 35. The same instance with its
        equality relaxed to a thin slab, solved on the no-equality path, took 218, 56
        and 43. The centering fallback alone also cost a fifth more iterations on
        bound-constrained QPs, where the scaled corrector resolves every rejected step,
        and raised the failures on 60 of #80's ball-constrained QPs from 17 to 19,
        which the scaled corrector brings to 9. Scaling the corrector in every
        iteration instead does not stop the growth of η (242 iterations on the slab).

        A step must also cut the dual residual: it is rejected, with the same two
        fallbacks, when
           ‖r_dual(x + s Δx, λ + s Δλ, ν + s Δν)‖ > (1 - c s) ‖r_dual‖,
        with c = ``_DUAL_RESIDUAL_DECREASE``, unless the trial residual already meets
        the outer tolerance. For a linear or quadratic objective r_dual is affine
        along the step and shrinks by exactly 1 - s, so the test never fires. A
        nonlinear objective can raise it: on a Huber rake (#142) the Mehrotra and
        scaled steps kept ‖r_dual‖ near 1e-2 for 85 iterations, some raising it
        fivefold, while η fell; the solve took 91 iterations, against 22 with the
        test, and other seeds hit the iteration cap. The test costs one gradient
        evaluation per candidate step.

        When no step is found, or the factorization fails, the damping grows (from zero
        to ‖rhs‖ / x_scale, rhs = -r_dual - G^T (r_cent / f), times ``singular_scale``
        after a failed factorization; otherwise by ``lm.grow``) and the step is
        re-solved, up to ``lm.max_attempts`` times. After a damped step, the gain ratio
           ρ = (‖r_t‖ - ‖r_t(trial)‖) / (‖r_t‖ - ‖r_t(model)‖),
        with r_t = (r_dual, r_cent, r_pri) at the fixed t, sets the next damping
        (``_relax_damping``).

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         nu : npt.NDArray[np.float64]
            Equality multipliers ν, of length p (0 without equalities).
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         r_dual : npt.NDArray[np.float64]
            Dual residual, of length M.
         r_cent : npt.NDArray[np.float64]
            Standard centering residual -λ ∘ f - 1 / t, of length m; the target of the
            centering fallback and the ratio test, and the damping initialization.
         r_pri : npt.NDArray[np.float64]
            Primal residual A x - b, of length p.
         a_eq : npt.NDArray[np.float64]
            Equality matrix A, of shape (p, M).
         b_eq : npt.NDArray[np.float64]
            Equality right-hand side b, of length p.
         build : Callable
            Maps a damping to a solve closure taking (e_dual, e_cent, e_pri) to
            (Δx, Δλ, Δν), the solution of
               H Δx + G^T Δλ + A^T Δν = e_dual,
               -λ ∘ (G Δx) - f ∘ Δλ = e_cent,
               A Δx = e_pri,
            with H damped; it raises ``NewtonStepError`` when the factorization fails.
         eta : float
            Surrogate duality gap.
         t : float
            Barrier parameter of the centering fallback and the ratio test.
         alpha : float
            Sufficient-decrease coefficient of the centering fallback's line search.
         beta : float
            Shrink factor of the step searches.
         min_step : float
            Depth bound of the step searches.
         tau_min : float
            Floor τ_min of the Mehrotra boundary factor.
         damping : float
            Damping carried from the previous iteration.
         lm : LevenbergSettings
            The damping schedule.
         singular_scale : float
            Factor on the initial damping after a failed factorization from zero.
         soft : _SoftStep | None
            The slack-form rows (``_SlackRows``), with ``f`` = -z: their residual r_p
            joins r_pri in the ratio test and the centering fallback, and their
            slacks, not f, bound the step. ``None`` when every row is on the strictly
            feasible path.

        Returns
        -------
         info : _PdStepInfo
            The accepted direction and step, with its trace diagnostics.

        Raises
        ------
         NewtonStepError
            When no step is found after ``lm.max_attempts`` attempts, or the damping
            cannot be engaged; also propagated from
            ``_PrimalDualKernel.validate_pd_iterate``.

        References
        ----------
        Boyd, Stephen and Vandenberghe, Lieven, Convex Optimization, Cambridge
        University Press, 2004.

        Mehrotra, Sanjay, On the Implementation of a Primal-Dual Interior Point Method,
        SIAM Journal on Optimization 2, 1992.

        Salahi, Maziar, Peng, Jiming and Terlaky, Tamás, On Mehrotra-Type
        Predictor-Corrector Algorithms, SIAM Journal on Optimization 18, 2007.

        """
        _PrimalDualKernel.validate_pd_iterate(lmbda, f)
        gamma = mehrotra_boundary_factor(eta, lmbda.size, tau_min)
        x_scale = max(1.0, float(np.linalg.norm(x)))
        r_soft_sq = 0.0 if soft is None else float(np.dot(soft.r_p, soft.r_p))
        r_norm0 = math.sqrt(
            float(
                np.dot(r_dual, r_dual) + np.dot(r_cent, r_cent) + np.dot(r_pri, r_pri)
            )
            + r_soft_sq
        )
        m = max(lmbda.size, 1)
        s = -f
        mu = eta / m
        outer = (
            self.settings if self.settings is not None else OptimizationSettings()
        ).outer
        r_dual_norm = float(np.linalg.norm(r_dual))
        _, dual_scale, _ = _pd_scales(outer, problem, x, a_eq, b_eq)
        dual_floor = outer.tolerance * dual_scale

        def trial_dual_norm(
            step: float,
            delta_x: npt.NDArray[np.float64],
            delta_lmbda: npt.NDArray[np.float64],
            delta_nu: npt.NDArray[np.float64],
        ) -> float:
            x_trial = x + step * delta_x
            r = (
                none_throws(problem.obj).gradient(x_trial)
                + _PrimalDualKernel.gradient_residual(
                    problem, x_trial, lmbda + step * delta_lmbda
                )
                + a_eq.T @ (nu + step * delta_nu)
            )
            return float(np.linalg.norm(r))

        def trial_gap(
            step: float | None,
            delta_x: npt.NDArray[np.float64],
            delta_lmbda: npt.NDArray[np.float64],
        ) -> float:
            if step is None:
                return math.inf
            if soft is not None:
                dz = soft.delta_z(_PrimalDualKernel.g_times(problem, x, delta_x))
                _, z_trial = soft.trial(problem, x, delta_x, dz, step)
                return float(np.dot(z_trial, lmbda + step * delta_lmbda))
            f_trial = _PrimalDualKernel.concat_constraints(problem, x + step * delta_x)
            return float(-np.dot(f_trial, lmbda + step * delta_lmbda))

        def rejected(
            step: float | None,
            delta_x: npt.NDArray[np.float64],
            delta_lmbda: npt.NDArray[np.float64],
            delta_nu: npt.NDArray[np.float64],
        ) -> bool:
            if soft is not None:
                # In slack form the gap may rise while the residual falls (the first
                # step off a feasible start trades f(x) + z for the objective), so
                # only an inadmissible step falls back.
                return step is None
            if not trial_gap(step, delta_x, delta_lmbda) <= eta:
                return True
            assert step is not None  # Satisfy type-checker; trial_gap was inf
            r_trial = trial_dual_norm(step, delta_x, delta_lmbda, delta_nu)
            return r_trial > max(
                (1.0 - _DUAL_RESIDUAL_DECREASE * step) * r_dual_norm, dual_floor
            )

        for attempt in range(lm.max_attempts):
            try:
                solve = build(damping)
                dx_aff, dlam_aff, _ = solve(-r_dual, lmbda * f, -r_pri)
                g_dx_aff = _PrimalDualKernel.g_times(problem, x, dx_aff)
                ds_aff = -g_dx_aff if soft is None else soft.delta_z(g_dx_aff)
                a_pri = fraction_to_boundary(s, ds_aff)
                a_dual = fraction_to_boundary(lmbda, dlam_aff)
                mu_aff = (
                    float(np.dot(s + a_pri * ds_aff, lmbda + a_dual * dlam_aff)) / m
                )
                sigma = min(max((mu_aff / mu) ** 3 if mu > 0.0 else 0.0, 0.0), 1.0)
                cross = dlam_aff * ds_aff
                target = (
                    sigma * mu if soft is None else soft.target(lmbda, sigma * mu, mu)
                )
                r_cent_cor = -lmbda * f - target + cross
                delta_x, delta_lmbda, delta_nu = solve(-r_dual, -r_cent_cor, -r_pri)
            except NewtonStepError:
                damping = (
                    damping * lm.grow
                    if damping > 0.0
                    else singular_scale
                    * self._grow_damping(
                        problem, x, lmbda, f, r_dual, r_cent, 0.0, x_scale, lm
                    )
                )
                if not damping > 0.0:
                    raise
                continue
            # The recession test reads the Mehrotra direction, before any fallback
            # replaces it: on an unbounded problem it is the ray, and the centering
            # direction is not (a fallback there took certification from 6 to 312
            # iterations).
            mehrotra_dx = delta_x
            kind: Literal["mehrotra", "scaled", "centering"] = "mehrotra"
            step = self._feasible_step(
                problem, x, f, delta_x, lmbda, delta_lmbda, gamma, beta, min_step, soft
            )
            a_aff = min(a_pri, a_dual)
            if rejected(step, delta_x, delta_lmbda, delta_nu) and a_aff < 1.0:
                kind = "scaled"
                r_cent_cor = -lmbda * f - target + a_aff * cross
                delta_x, delta_lmbda, delta_nu = solve(-r_dual, -r_cent_cor, -r_pri)
                step = self._feasible_step(
                    problem,
                    x,
                    f,
                    delta_x,
                    lmbda,
                    delta_lmbda,
                    gamma,
                    beta,
                    min_step,
                    soft,
                )
            if rejected(step, delta_x, delta_lmbda, delta_nu):
                kind = "centering"
                # The fixed-t KKT residual is deliberately not the acceptance test
                # above: the corrector targets σ μ rather than 1 / t, so a good
                # Mehrotra step routinely raises it (on RadOptLIB rt-qp-0062 that test
                # rejected most steps and doubled the iteration count).
                delta_x, delta_lmbda, delta_nu = solve(-r_dual, -r_cent, -r_pri)
                r_cent_cor = r_cent
                try:
                    step = self._residual_line_search(
                        problem,
                        x,
                        lmbda,
                        nu,
                        delta_x,
                        delta_lmbda,
                        delta_nu,
                        r_dual,
                        r_cent,
                        r_pri,
                        a_eq,
                        b_eq,
                        eta=eta,
                        t=t,
                        alpha=alpha,
                        beta=beta,
                        min_step=min_step,
                        tau_min=tau_min,
                        soft=soft,
                    )
                except NewtonStepError:
                    step = None
            if step is None:
                damping = self._grow_damping(
                    problem, x, lmbda, f, r_dual, r_cent, damping, x_scale, lm
                )
                continue
            delta_s = (
                None
                if soft is None
                else soft.delta_z(_PrimalDualKernel.g_times(problem, x, delta_x))
            )
            rho: float | None = None
            next_damping = 0.0
            if damping > 0.0:
                r_norm_new = self._residual_norm_equality(
                    problem,
                    x + step * delta_x,
                    lmbda + step * delta_lmbda,
                    nu + step * delta_nu,
                    a_eq,
                    b_eq,
                    t,
                    slacks=(
                        None
                        if soft is None
                        else (soft.rows, soft.z + step * none_throws(delta_s))
                    ),
                )
                # Gain ratio against the *damped* linear model (issue #23): the damped
                # step leaves (1 - s) r_dual - s δ Δx in the dual block, the step's own
                # centering target in the centering block (r_cent - s r_cent_cor; for
                # the centering fallback, (1 - s) r_cent), and (1 - s) r_pri in the
                # primal block.
                r_dual_model = (1.0 - step) * r_dual - (step * damping) * delta_x
                r_cent_model = r_cent - step * r_cent_cor
                r_norm_model = math.sqrt(
                    float(
                        np.dot(r_dual_model, r_dual_model)
                        + np.dot(r_cent_model, r_cent_model)
                    )
                    + (1.0 - step) ** 2 * (float(np.dot(r_pri, r_pri)) + r_soft_sq)
                )
                predicted = r_norm0 - r_norm_model
                rho = (r_norm0 - r_norm_new) / predicted if predicted > 0.0 else 0.0
                next_damping = self._relax_damping(damping, rho, x_scale, lm)
            return _PdStepInfo(
                delta_x=delta_x,
                delta_lmbda=delta_lmbda,
                step=step,
                next_damping=next_damping,
                sigma=sigma,
                rho=rho,
                damping_used=damping,
                attempts=attempt,
                delta_nu=delta_nu,
                mehrotra_delta_x=mehrotra_dx,
                kind=kind,
                delta_s=delta_s,
            )

        raise NewtonStepError(
            f"MPC failed to find a feasible step after {lm.max_attempts} "
            f"attempts (final damping={damping:.3e}); the modified Hessian "
            "could not be regularized into a usable step."
        )

    # ------------------------------------------------------------------
    # Equality path: infeasible-start PD for Problems carrying ``A w = b``.
    #
    # The infeasible-start counterpart of the no-equality MPC path above: it
    # carries the primal residual ``r_pri = A x - b`` and takes a Mehrotra
    # predictor-corrector step, routing the saddle solve through
    # ``problem.eq.saddle_system(system).solve_refined(g_x, g_nu)`` (non-zero
    # lower RHS). ``solve`` dispatches here when ``problem.eq is not None``.
    # The KKT Newton system after Schur elimination of ``Delta lambda`` is
    #
    #     | H_pd  A^T | | Dx  |   | -r_dual - G^T (r_cent / f) |
    #     |  A     0  | | Dnu | = |          -r_pri             |
    #
    # with ``H_pd = H + G^T diag(lambda / -f) G`` (same modified Hessian as the
    # no-equality variant). The equality block has a non-zero RHS when ``x`` is
    # equality-infeasible; the solve is routed through the equality's
    # ``saddle_system`` seam (the saddle's ``b_bottom``). The step itself, with its
    # safeguard and damping, is ``_safeguarded_mehrotra_step``, shared with the
    # no-equality path.
    # ------------------------------------------------------------------

    @staticmethod
    def _central_path_duals(
        problem: Problem,
        x: npt.NDArray[np.float64],
        slack: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Choose starting duals: λ = 1, rescaled when that is the wrong scale.

        The unit start λ = 1 is kept unless its constraint force differs from the
        objective's ‖∇f0‖ by more than a factor ``_DUAL_SCALE_RANGE``. The force is
        max(‖G^T 1‖, ‖G^T z‖) for a fixed random-sign vector z: ‖G^T 1‖ alone
        vanishes wherever constraints oppose each other (a box center, where each
        variable's two bounds cancel), and E ‖G^T z‖^2 = ∑ ‖∇f_i‖^2 cannot. Then λ = 1
        is the wrong scale outright (on an objective scaled by 1e3 the method spent
        most of its iterations escaping it, and at 1e6 it failed), and the start moves
        to the barrier's centering direction λ̂ = -1 / f, with G^T λ̂ = ∇φ, at the scale
        that matches magnitudes,
           λ = (‖∇f0‖ / ‖∇φ‖) λ̂,   so that ‖G^T λ‖ = ‖∇f0‖.
        Its products λ_i (-f_i) are all equal: the start is perfectly centered.

        A row on its boundary, as a warm start from an earlier solve can leave one,
        breaks that start: its 1 / s dominates ‖∇φ‖, so the scale collapses and every
        other λ_i with it. In PyRake's frontier sweeps (#142) a row at -f_i = 4e-17 left
        the others near 1e-15 against a dual residual of 0.1, and solves took hundreds
        of iterations or hit the cap. So the centered start is held to the same range:
        when its median λ_i falls more than ``_DUAL_SCALE_RANGE`` below the uniform
        start that matches magnitudes, λ = (‖∇f0‖ / ‖G^T 1‖) 1, that uniform start is
        used instead. Comparing duals, not slacks, keeps the test free of units: a
        median-relative floor on the slacks also caught rows that were merely in
        smaller units (seven of 19 rows of a test with data scaled by 1e6, at 1e-7 of
        the median slack) and cost those solves up to five iterations.

        Two alternatives were tried and rejected:
        - Rescaling whenever it helps, not only at a wrong scale: matching magnitudes
          where ∇φ points along ∇f0 doubles the dual residual, and on a
          one-dimensional curved test problem (ratio 0.04, inside the range) that
          drove λ to zero before stationarity and stalled the solve.
        - The least-squares scale κ* = -⟨∇f0, ∇φ⟩ / ‖∇φ‖^2, which minimizes the
          starting dual residual: it is the magnitude scale times the cosine between
          -∇f0 and ∇φ, and that cosine can be tiny (1e-5 on RadOptLIB rt-qp-0062),
          where it collapses λ and the complementarity with it and the solve
          stalls, while reducing the residual only by a factor sqrt(1 - cos^2).

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            Strictly inequality-feasible start, of length M, unless ``slack`` is given.
         slack : npt.NDArray[np.float64] | None
            Row slacks z of an infeasible start (#101), positive, of length m; they
            stand in for -f. ``None`` reads -f at ``x``.

        Returns
        -------
         lmbda : npt.NDArray[np.float64]
            Positive starting duals, of length m.

        """
        f = (
            _PrimalDualKernel.concat_constraints(problem, x)
            if slack is None
            else -slack
        )
        ones = np.ones(f.size)
        norm_f0 = float(np.linalg.norm(none_throws(problem.obj).gradient(x)))
        # The force of the unit start, measured so that opposed constraints do not
        # cancel: with lower and upper bounds on a variable, ∇f = -e_i and +e_i, so
        # G^T 1 vanishes at a box center although every bound is as strong as ever.
        # A fixed random-sign probe z has E ‖G^T z‖^2 = ∑ ‖∇f_i‖^2, which no sign
        # pattern cancels; the larger of the two is the force.
        signs = np.random.default_rng(0).choice((-1.0, 1.0), size=f.size)
        norm_ones = max(
            float(
                np.linalg.norm(_PrimalDualKernel.g_transpose_times(problem, x, ones))
            ),
            float(
                np.linalg.norm(_PrimalDualKernel.g_transpose_times(problem, x, signs))
            ),
        )
        well_scaled = (
            norm_f0 / _DUAL_SCALE_RANGE <= norm_ones <= norm_f0 * _DUAL_SCALE_RANGE
        )
        if well_scaled or not (norm_f0 > 0.0 and math.isfinite(norm_f0)):
            return ones
        direction = -1.0 / f
        norm_phi = float(
            np.linalg.norm(_PrimalDualKernel.g_transpose_times(problem, x, direction))
        )
        if not (norm_phi > 0.0 and math.isfinite(norm_phi)):
            return ones
        lmbda: npt.NDArray[np.float64] = (norm_f0 / norm_phi) * direction
        # A row on its boundary dominates ‖∇φ‖ through its 1 / s and collapses every
        # other row's λ (issue #142); the uniform start at the matching scale does not.
        uniform = norm_f0 / norm_ones
        if float(np.median(lmbda)) < uniform / _DUAL_SCALE_RANGE:
            return np.full(f.size, uniform)
        return lmbda

    def _run_equality(
        self,
        problem: Problem,
        x0: npt.NDArray[np.float64],
        infeasible_start: bool = False,
    ) -> SolveResult:
        """Run the infeasible-start primal-dual iteration for a problem with equality.

        Starts from ν = 0, zero damping, and λ = 1, moved to the central path's
        direction at the objective's scale when λ = 1 is the wrong scale
        (``_central_path_duals``; λ = 1 in Phase I), and at each
        iteration evaluates
           r_dual = ∇f0(x) + G^T λ + A^T ν,   r_pri = A x - b,   η = -f^T λ,
        sets t = μ m / η, and takes one safeguarded, damped Mehrotra
        predictor-corrector step (``_solve_damped_step_equality``, through
        ``_safeguarded_mehrotra_step``, the step the no-equality path shares). After
        eliminating Δλ, each of its solves is
            _           _  _    _     _                            _
           |  H_pd  A^T  ||  Δx  |   |  -r_dual - G^T (r_cent / f)  |
           |_  A     0  _||_ Δν _| = |_          -r_pri            _|
        with the same modified Hessian H_pd as the no-equality path; the lower
        right-hand side is nonzero while x is off the equality manifold.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective and equality constraints.
         x0 : npt.NDArray[np.float64]
            Strictly inequality-feasible starting point, of length M; it need not lie on
            the equality manifold.

        Returns
        -------
         result : SolveResult
            The solution, multipliers, dual value and per-iteration diagnostics.

        Raises
        ------
         RuntimeError
            When ``problem.eq`` is ``None`` (``solve`` never dispatches such a problem
            here).
         NewtonStepError
            Propagated from ``_solve_damped_step_equality`` and
            ``_clamp_dual_after_update``, unless the best iterate seen is already within
            the soft tolerance, which is then returned (as in ``_run``).

        Notes
        -----
        The stopping rules mirror ``_run``, with ‖r_pri‖ < tol added to the convergence
        test and to the stall metric. The dual value comes from the equality-aware
        ``_BarrierAdapter.evaluate_dual``, a lower bound on inf_x L(x, λ, ν). Unlike
        ``_run``, this path does not raise on a positive dual value.

        References
        ----------
        Boyd, Stephen and Vandenberghe, Lieven, Convex Optimization, Cambridge
        University Press, 2004.

        """
        settings = (
            self.settings if self.settings is not None else OptimizationSettings()
        )
        m = problem.num_inequality_constraints()
        # solve() dispatches on problem.eq, but `assert` is stripped under
        # `python -O`; keep an explicit runtime guard so a direct call fails
        # loudly instead of an opaque AttributeError on problem.eq.A below.
        if problem.eq is None:
            raise RuntimeError(
                "_run_equality requires problem.eq is not None; this should be "
                "enforced by solve() before _run_equality is called."
            )
        A_eq = problem.eq.A
        b_eq = problem.eq.b
        p = A_eq.shape[0]
        nu = np.zeros(p)
        mu = settings.outer.barrier_multiplier
        outer_tol = settings.outer.tolerance
        max_iter = settings.inner.max_iterations
        alpha = settings.armijo.alpha
        beta = settings.armijo.beta
        min_step = settings.armijo.min_step
        tau_min = settings.pd_fraction_to_boundary_min
        lm = settings.primal_dual.damping

        x = x0.copy()
        # As in ``_run``. The duals start at the objective's scale, except in Phase I:
        # its objective is the slack, unit-scaled by construction, where λ = 1 already
        # matches it and a gradient-balanced t (huge, against a unit ∇f0) would make
        # every weight λ / -f, and so an LP's H_pd, vanish.
        rows, carried, lmbda, anchor = self._slack_start(problem, x, infeasible_start)
        watch = _InfeasibilityWatch()
        # Levenberg damping, carried across iterations; 0 = exact Newton step.
        damping = 0.0

        surrogate_gaps: list[float] = []
        step_sizes: list[float] = []
        dual_residual_norms: list[float] = []
        primal_residual_norms: list[float] = []
        status: Literal[0, 1, 2] = 0
        message = "Equality primal-dual method converged."
        stall = _StallWatch(
            patience=settings.inner.stall_patience,
            rel_improvement=settings.inner.stall_rel_improvement,
            soft_tolerance=settings.outer.tolerance_soft,
        )

        trace = settings.trace
        label = settings.observability.label
        solver_name = label if label is not None else self.__class__.__name__
        overall_start_time = time.time()
        trace.on_pd_start(solver_name)

        # Feasibility-objective early-stop threshold (see PrimalDualSolver._run);
        # ``None`` for an ordinary objective.
        feasibility_threshold = none_throws(problem.obj).feasibility_threshold

        adapter = _BarrierAdapter(problem, settings)
        # An infeasible start (#101) leaves the recession test to the Phase I path it
        # falls back to: the test needs a feasible iterate.
        check_ray = feasibility_threshold is None and not infeasible_start
        # Consecutive steps that grew the iterate geometrically; the ray is checked
        # only past ``_RAY_PATIENCE`` of them, as the barrier does (issue #46).
        ray_steps = 0
        direction = None
        nit = 0
        for nit in range(max_iter):
            iter_start = time.time()
            if (
                feasibility_threshold is not None
                and none_throws(problem.obj).feasibility_residual(x)
                < feasibility_threshold
            ):
                status = 2
                message = (
                    "Feasibility objective crossed its threshold; "
                    "the problem is feasible"
                )
                # Mirror the barrier loop's early-stop trace event (see
                # PrimalDualSolver._run) for cross-path observability parity.
                trace.on_early_stop(nit + 1)
                break
            f_true = _PrimalDualKernel.concat_constraints(problem, x)
            soft = _SoftStep.at(rows, f_true, carried) if rows.active else None
            f = f_true if soft is None else -soft.z
            if soft is not None:
                anchor.offer(x, f_true)
            grad_residual_inequality = _PrimalDualKernel.gradient_residual(
                problem, x, lmbda
            )
            grad_residual_equality = A_eq.T @ nu
            r_dual = (
                none_throws(problem.obj).gradient(x)
                + grad_residual_inequality
                + grad_residual_equality
            )
            r_pri = A_eq @ x - b_eq

            eta = float(-np.dot(f, lmbda))
            # A soft row's residual r_p is in constraint units: λ^T |r_p| is its share
            # of the gap the dual value certifies, -λ^T f(x) = λ^T z - λ^T r_p, and
            # the final pull-back to strict feasibility costs up to anchor.cost.
            gap = (
                eta
                if soft is None
                else eta
                + float(np.dot(lmbda, np.abs(soft.r_p)))
                + anchor.cost(x, f_true)
            )
            dual_norm = float(np.linalg.norm(r_dual))
            # The slack-form rows' residual f(x) + z joins the equality residual.
            pri_norm = float(
                np.linalg.norm(r_pri if soft is None else np.r_[r_pri, soft.r_p])
            )
            if soft is not None and infeasible_start:
                watch.observe(float(np.linalg.norm(soft.r_p)), anchor)
            residual_norm = float(
                np.sqrt(dual_norm * dual_norm + eta * eta + pri_norm * pri_norm)
            )
            surrogate_gaps.append(eta)
            dual_residual_norms.append(dual_norm)
            primal_residual_norms.append(pri_norm)
            gap_scale, dual_scale, pri_scale = _pd_scales(
                settings.outer, problem, x, A_eq, b_eq
            )

            if eta <= 0.0:
                status = (
                    0
                    if dual_norm < outer_tol * dual_scale
                    and pri_norm < outer_tol * pri_scale
                    else 1
                )
                message = (
                    f"Iteration stopped at non-positive surrogate gap ({eta:.3e})."
                )
                break

            if (
                gap < outer_tol * gap_scale
                and dual_norm < outer_tol * dual_scale
                and pri_norm < outer_tol * pri_scale
            ):
                status = 0
                break

            # Same stall guard as the inequality-only path (see ``_StallWatch``),
            # over the three quantities this loop must drive down together.
            if stall.observe(
                max(gap / gap_scale, dual_norm / dual_scale, pri_norm / pri_scale),
                nit,
                x,
                lmbda,
                nu,
            ):
                status = 1
                message = (
                    f"stalled: no relative improvement in "
                    f"max(gap, ||r_dual||, ||r_pri||) over "
                    f"{settings.inner.stall_patience} iterations; returning "
                    f"best iterate from iteration {stall.best_nit} "
                    f"(max(gap, ||r_dual||, ||r_pri||)={stall.best_metric:.3e})"
                )
                x = none_throws(stall.best_x)
                lmbda = none_throws(stall.best_lmbda)
                nu = none_throws(stall.best_nu)
                trace.on_early_stop(nit + 1)
                break

            t = mu * m / eta
            r_cent = -lmbda * f - 1.0 / t

            try:
                info = self._solve_damped_step_equality(
                    problem,
                    x,
                    lmbda,
                    nu,
                    f,
                    r_dual,
                    r_cent,
                    r_pri,
                    A_eq,
                    b_eq,
                    eta=eta,
                    t=t,
                    alpha=alpha,
                    beta=beta,
                    min_step=min_step,
                    tau_min=tau_min,
                    damping=damping,
                    lm=lm,
                    soft=soft,
                )
            except NewtonStepError as e:
                # Same ray check and fallback as the inequality-only path (``_run``).
                if check_ray:
                    direction = _verify_recession_direction(
                        adapter,
                        x,
                        None,
                        max(float(np.max(f_true, initial=0.0)), pri_norm),
                        outer_tol,
                    )
                    if direction is not None:
                        status = 2
                        message = (
                            "Verified a feasible recession direction with negative "
                            "slope."
                        )
                        break
                if not stall.within_soft_tolerance:
                    raise
                status = 1
                message = (
                    f"the Newton system broke down ({e}); returning best iterate "
                    f"from iteration {stall.best_nit} "
                    f"(max(gap, ||r_dual||, ||r_pri||)={stall.best_metric:.3e})"
                )
                x = none_throws(stall.best_x)
                lmbda = none_throws(stall.best_lmbda)
                nu = none_throws(stall.best_nu)
                trace.on_early_stop(nit + 1)
                break
            ray_steps = _ray_steps(ray_steps, x, info.step * info.delta_x)
            if check_ray and ray_steps >= _RAY_PATIENCE:
                direction = _verify_recession_direction(
                    adapter,
                    x,
                    info.ray_candidate,
                    max(float(np.max(f_true, initial=0.0)), pri_norm),
                    outer_tol,
                )
                if direction is not None:
                    status = 2
                    message = (
                        "Verified a feasible recession direction with negative slope."
                    )
                    break
            damping = info.next_damping
            step = info.step
            step_sizes.append(step)
            if soft is not None:
                carried = soft.z + step * none_throws(info.delta_s)
            x = x + step * info.delta_x
            lmbda = _clamp_dual_after_update(lmbda + step * info.delta_lmbda)
            nu = nu + step * info.delta_nu
            trace.on_pd_iteration(
                nit=nit,
                eta=eta,
                dual_norm=dual_norm,
                pri_norm=pri_norm,
                residual_norm=residual_norm,
                t=t,
                step=step,
                elapsed_ms=1000.0 * (time.time() - iter_start),
            )
        else:
            status = 1
            message = (
                f"Equality primal-dual reached iteration cap ({max_iter}) without "
                "convergence."
            )

        # Feasibility early-stop short-circuit (see PrimalDualSolver._run): the
        # loop broke before ``lmbda``/``nu`` were refined past their seeds, so the
        # dual-side fields would only echo arbitrary multipliers. Report the primal
        # certificate and zero the dual fields rather than evaluate them.
        if status == 2 and direction is None:
            objective_value = none_throws(problem.obj).evaluate(x)
            trace.on_pd_done(
                solver=solver_name,
                nits=nit + 1,
                status=status,
                elapsed_ms=1000.0 * (time.time() - overall_start_time),
            )
            # The objective crossed its feasibility threshold: report the point as
            # FEASIBLE, not by the integer code 2, which maps to MAX_ITERATIONS
            # (issue #52).
            return replace(
                _pd_solveresult(
                    solution=x,
                    objective_value=float(objective_value),
                    dual_value=0.0,
                    equality_multipliers=nu,
                    inequality_multipliers=lmbda,
                    suboptimality=0.0,
                    nits=nit + 1,
                    status=status,
                    message=message,
                    surrogate_gaps=surrogate_gaps,
                    step_sizes=step_sizes,
                    primal_residual_norms=primal_residual_norms,
                    dual_residual_norms=dual_residual_norms,
                ),
                status=SolveStatus.FEASIBLE,
            )

        # Pull a slack-form row's rounding-scale violation back inside (see ``_run``).
        if rows.active and direction is None:
            x = self._finish_slack(problem, x, anchor, status, infeasible_start)
        # Surrogate-gap proxy at the solution (r_dual and r_primal not re-evaluated).
        f_final = _PrimalDualKernel.concat_constraints(problem, x)
        eta_final = float(-np.dot(f_final, lmbda))

        objective_value = none_throws(problem.obj).evaluate(x)
        # Lagrangian dual via the equality barrier's mini-Newton evaluator -- a
        # guaranteed lower bound on inf_x L(x, lambda, nu) (B&V Eq 9.42), with
        # the ``A^T nu`` / ``-nu^T b`` equality terms threaded through. Reuses
        # the equality-aware ``_BarrierAdapter.evaluate_dual`` (it branches on
        # ``problem.eq``) instead of the analytic per-component decomposition,
        # whose plug-in fallback (``L`` at the current ``x``) is only an UPPER
        # bound on inf_x L.
        dual_value = (
            adapter.evaluate_dual(lmbda, nu, x) if direction is None else float("-inf")
        )

        if direction is None:
            gap_scale, _, pri_scale = _pd_scales(settings.outer, problem, x, A_eq, b_eq)
            status, message = _certify_pd_status(
                status,
                message,
                objective_value,
                dual_value,
                max(
                    float(np.max(f_final, initial=0.0)),
                    float(np.linalg.norm(A_eq @ x - b_eq)),
                ),
                settings.outer,
                gap_scale=gap_scale,
                feasibility_scale=pri_scale,
            )

        trace.on_pd_done(
            solver=solver_name,
            nits=nit + 1,
            status=status,
            elapsed_ms=1000.0 * (time.time() - overall_start_time),
        )
        return _pd_solveresult(
            solution=x,
            objective_value=float(objective_value),
            dual_value=float(dual_value),
            equality_multipliers=nu,
            inequality_multipliers=lmbda,
            suboptimality=eta_final if direction is None else float("inf"),
            direction=direction,
            nits=nit + 1,
            status=status,
            message=message,
            surrogate_gaps=surrogate_gaps,
            step_sizes=step_sizes,
            primal_residual_norms=primal_residual_norms,
            dual_residual_norms=dual_residual_norms,
        )

    @staticmethod
    def _build_pd_solve_equality(
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        damping: float,
        hessian: MatrixSystem | None = None,
    ) -> Callable[
        [npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
        tuple[
            npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
        ],
    ]:
        """Factor the equality-path KKT system into a refined solve closure.

        The closure solves the full (unreduced) primal-dual system
           H Δx + G^T Δλ + A^T Δν = e_dual,
           -λ ∘ (G Δx) - f ∘ Δλ = e_cent,
           A Δx = e_pri,
        with H = ∇^2 f0 + ∑ λ_i ∇^2 f_i (+ damping I), by eliminating
           Δλ = -(e_cent + λ ∘ (G Δx)) / f
        into the saddle system
            _           _  _    _     _                        _
           |  H_pd  A^T  ||  Δx  |   |  e_dual + G^T (e_cent / f)  |
           |_  A     0  _||_ Δν _| = |_          e_pri            _|,
        H_pd = H + G^T diag(λ / -f) G, solved through the equality layer's
        ``saddle_system`` (refined, since it grows ill-conditioned near the optimum,
        issue #22).

        Each solve then takes one step of iterative refinement on the full system, kept
        only when it reduces the full residual (it can fail to on a badly scaled
        system, where the unrefined step is the better one). The
        elimination divides by f, which is tiny on near-active rows late in a solve, so
        a reduced-system error that is negligible in Δx is amplified in Δλ and from
        there into the dual residual G^T Δλ. Refining the reduced system alone does not
        see that error; refining the full system does. Without it, a Mehrotra step,
        which has no merit line search to reject a bad direction, can push the dual
        residual up by orders of magnitude in one step near the optimum. The predictor
        and corrector share the factorization.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective and equality constraints.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         damping : float
            Levenberg damping added to H; 0 for none.
         hessian : MatrixSystem | None
            The undamped H_pd at this iterate from ``_pd_hessian``, when the caller
            already has it (a damped retry); ``None`` assembles it.

        Returns
        -------
         solve : Callable
            Maps (e_dual, e_cent, e_pri) to (Δx, Δλ, Δν).

        Raises
        ------
         NewtonStepError
            Propagated from ``_PrimalDualKernel.validate_pd_iterate``.

        """
        eq = none_throws(problem.eq)
        system = (
            hessian
            if hessian is not None
            else PrimalDualSolver._pd_hessian(problem, x, lmbda, f)
        )
        if damping > 0.0:
            system = system.plus(DiagonalSystem(np.full(x.shape[0], damping)))
        saddle = eq.saddle_system(system)
        A = eq.A

        def reduced(
            e_dual: npt.NDArray[np.float64],
            e_cent: npt.NDArray[np.float64],
            e_pri: npt.NDArray[np.float64],
        ) -> tuple[
            npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
        ]:
            g_x = e_dual + _PrimalDualKernel.g_transpose_times(problem, x, e_cent / f)
            delta_x, delta_nu = saddle.solve_refined(g_x, e_pri)
            g_dx = _PrimalDualKernel.g_times(problem, x, delta_x)
            delta_lmbda = -(e_cent + lmbda * g_dx) / f
            return delta_x, delta_lmbda, delta_nu

        def residual(
            e_dual: npt.NDArray[np.float64],
            e_cent: npt.NDArray[np.float64],
            e_pri: npt.NDArray[np.float64],
            delta_x: npt.NDArray[np.float64],
            delta_lmbda: npt.NDArray[np.float64],
            delta_nu: npt.NDArray[np.float64],
        ) -> tuple[
            npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
        ]:
            g_dx = _PrimalDualKernel.g_times(problem, x, delta_x)
            # ``system`` is the reduced H_pd, so H Δx = H_pd Δx + G^T (λ ∘ G Δx / f).
            h_dx = system.multiply(delta_x) + _PrimalDualKernel.g_transpose_times(
                problem, x, lmbda * g_dx / f
            )
            res_dual = e_dual - (
                h_dx
                + _PrimalDualKernel.g_transpose_times(problem, x, delta_lmbda)
                + A.T @ delta_nu
            )
            res_cent = e_cent - (-lmbda * g_dx - f * delta_lmbda)
            res_pri = e_pri - A @ delta_x
            return res_dual, res_cent, res_pri

        def size(parts: tuple[npt.NDArray[np.float64], ...]) -> float:
            # A plain float sum: overflow should read as inf, not raise.
            total = sum(float(np.dot(v, v)) for v in parts)
            return math.sqrt(total) if math.isfinite(total) else math.inf

        def solve(
            e_dual: npt.NDArray[np.float64],
            e_cent: npt.NDArray[np.float64],
            e_pri: npt.NDArray[np.float64],
        ) -> tuple[
            npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
        ]:
            step = reduced(e_dual, e_cent, e_pri)
            with np.errstate(all="ignore"):
                res = residual(e_dual, e_cent, e_pri, *step)
                res_size = size(res)
                if not math.isfinite(res_size) or res_size == 0.0:
                    return step
                try:
                    correction = reduced(*res)
                except (NewtonStepError, ValueError, np.linalg.LinAlgError):
                    return step
                refined = (
                    step[0] + correction[0],
                    step[1] + correction[1],
                    step[2] + correction[2],
                )
                # Keep the refinement only when it actually improves the full
                # residual; on a badly scaled system the correction can be worse
                # (or non-finite), and the unrefined step is then the better one.
                if size(residual(e_dual, e_cent, e_pri, *refined)) < res_size:
                    return refined
            return step

        return solve

    def _compute_pd_step_equality(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        r_dual: npt.NDArray[np.float64],
        r_cent: npt.NDArray[np.float64],
        r_pri: npt.NDArray[np.float64],
        damping: float = 0.0,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Solve the equality-augmented modified KKT system for (Δx, Δλ, Δν).

        Solves
           (H_pd + damping I) Δx + A^T Δν = -r_dual - G^T (r_cent / f),
           A Δx = -r_pri
        and recovers
           Δλ = (r_cent - λ ∘ (G Δx)) / f,
        through ``_build_pd_solve_equality`` (one factorization, refined on the full
        system).

        Parameters
        ----------
         problem : Problem
            The problem, with an objective and equality constraints.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         r_dual : npt.NDArray[np.float64]
            Dual residual, including A^T ν, of length M.
         r_cent : npt.NDArray[np.float64]
            Centering residual, of length m.
         r_pri : npt.NDArray[np.float64]
            Primal residual A x - b, of length p.
         damping : float
            Levenberg term added to the modified Hessian as ``damping`` I; 0 gives the
            exact Newton step.

        Returns
        -------
         delta_x : npt.NDArray[np.float64]
            Primal step, of length M.
         delta_lmbda : npt.NDArray[np.float64]
            Inequality-dual step, of length m.
         delta_nu : npt.NDArray[np.float64]
            Equality-multiplier step, of length p.

        Raises
        ------
         NewtonStepError
            Propagated from ``_build_pd_solve_equality``.

        """
        solve = self._build_pd_solve_equality(problem, x, lmbda, f, damping)
        return solve(-r_dual, -r_cent, -r_pri)

    def _residual_line_search(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        nu: npt.NDArray[np.float64],
        delta_x: npt.NDArray[np.float64],
        delta_lmbda: npt.NDArray[np.float64],
        delta_nu: npt.NDArray[np.float64],
        r_dual: npt.NDArray[np.float64],
        r_cent: npt.NDArray[np.float64],
        r_pri: npt.NDArray[np.float64],
        A_eq: npt.NDArray[np.float64],
        b_eq: npt.NDArray[np.float64],
        eta: float,
        t: float,
        alpha: float,
        beta: float,
        min_step: float,
        tau_min: float,
        soft: _SoftStep | None = None,
    ) -> float:
        """Choose a step by the residual line search, r_pri included when p > 0.

        The centering fallback of ``_safeguarded_mehrotra_step``, on both paths;
        without equality constraints p = 0, and ν, Δν, r_pri, A and b are empty.

        Three stages:
        1. Cap the step at the Mehrotra fraction-to-boundary bound on dual positivity,
              s = max(τ_min, 1 - η / m) s_max,
           where s_max is the largest step keeping λ + s Δλ > 0 (``mehrotra_step_cap``).
        2. Shrink by ``beta`` until x + s Δx is strictly feasible. If the step reaches
           ``min_step`` first, return it when feasible (skipping stage 3) and raise
           otherwise.
        3. Shrink by ``beta`` until the KKT residual satisfies
              ‖r(x + s Δx, λ + s Δλ, ν + s Δν)‖ ≤ (1 - α s) ‖r(x, λ, ν)‖,
           with r = (r_dual, r_cent, r_pri) at the fixed t. ``ResidualNormMerit``
           supplies the test; this loop returns the ``min_step``-floored step silently
           rather than raising as ``LineSearch`` would.
        Stage 3 is the search of (Boyd and Vandenberghe, 2004, section 11.7.3).

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         nu : npt.NDArray[np.float64]
            Equality multipliers ν, of length p.
         delta_x : npt.NDArray[np.float64]
            Primal step, of length M.
         delta_lmbda : npt.NDArray[np.float64]
            Inequality-dual step, of length m.
         delta_nu : npt.NDArray[np.float64]
            Equality-multiplier step, of length p.
         r_dual : npt.NDArray[np.float64]
            Dual residual at the iterate, of length M.
         r_cent : npt.NDArray[np.float64]
            Centering residual at the iterate, of length m.
         r_pri : npt.NDArray[np.float64]
            Primal residual at the iterate, of length p.
         A_eq : npt.NDArray[np.float64]
            Equality matrix A, of shape (p, M).
         b_eq : npt.NDArray[np.float64]
            Equality right-hand side b, of length p.
         eta : float
            Surrogate duality gap.
         t : float
            Barrier parameter defining the trial centering residual.
         alpha : float
            Sufficient-decrease coefficient α.
         beta : float
            Shrink factor.
         min_step : float
            Step below which the search stops shrinking.
         tau_min : float
            Floor τ_min of the Mehrotra boundary factor.
         soft : _SoftStep | None
            The slack-form rows. Stage 1 also caps the step at the same fraction of the
            boundary on their slacks and of the soft layers' domain step, stage 2 tests
            ``_SoftStep.admissible`` in place of f < 0, and stage 3 counts their
            residual f + z alongside r_pri, with r_cent = λ ∘ z - 1 / t.

        Returns
        -------
         step : float
            The accepted step; possibly at or below ``min_step`` when stage 3 found no
            sufficient decrease.

        Raises
        ------
         NewtonStepError
            When stage 2 reaches ``min_step`` without a strictly feasible trial point.

        References
        ----------
        Boyd, Stephen and Vandenberghe, Lieven, Convex Optimization, Cambridge
        University Press, 2004.

        """
        # Stage 1: Mehrotra fraction-to-boundary cap on dual positivity.
        s = mehrotra_step_cap(lmbda, delta_lmbda, eta, tau_min)
        dz: npt.NDArray[np.float64] | None = None
        if soft is not None:
            dz = soft.delta_z(_PrimalDualKernel.g_times(problem, x, delta_x))
            gamma = min(
                mehrotra_boundary_factor(eta, lmbda.size, tau_min),
                _SOFT_BOUNDARY_FACTOR_MAX,
            )
            s = min(
                gamma * fraction_to_boundary(lmbda, delta_lmbda),
                gamma * fraction_to_boundary(soft.z, dz),
                gamma * soft.rows.domain_step(x, delta_x),
            )

        def admissible(s_trial: float) -> bool:
            if soft is None:
                return bool(
                    np.all(
                        _PrimalDualKernel.concat_constraints(
                            problem, x + s_trial * delta_x
                        )
                        < 0
                    )
                )
            return soft.admissible(
                *soft.trial(problem, x, delta_x, none_throws(dz), s_trial)
            )

        # Stage 2: primal-feasibility shrink on inequality.
        while s > min_step:
            if admissible(s):
                break
            s *= beta
        if s <= min_step:
            # Mirror of the no-equality feasible-step check: verify the trial
            # iterate is actually feasible before returning, so the silent-NaN
            # propagation through ``pd_weights = lmbda / (-f)`` is caught at
            # the cause site rather than far downstream.
            if not admissible(s):
                raise NewtonStepError(
                    f"BTLS could not maintain primal feasibility at "
                    f"s={s:.3e} (min_step={min_step:.3e}); the trial iterate "
                    "has non-negative slack on at least one inequality. The "
                    "Newton direction may be poorly conditioned, or the "
                    "dual-positivity cap drove the step below min_step."
                )
            return s

        # Stage 3: residual-Armijo shrink (incorporating r_pri).
        # ``ResidualNormMerit`` provides the acceptance threshold and trial-
        # residual evaluation; PD owns the contraction loop because its
        # silent-return-at-``min_step`` semantics differ from
        # ``LineSearch.find_step``'s ``SevereCurvatureError``.
        r_norm = float(
            np.sqrt(
                np.dot(r_dual, r_dual)
                + np.dot(r_cent, r_cent)
                + np.dot(r_pri, r_pri)
                + (0.0 if soft is None else np.dot(soft.r_p, soft.r_p))
            )
        )

        def compute_trial_residual_norm(s_trial: float) -> float:
            """Compute the KKT residual norm at a trial step.

            Parameters
            ----------
             s_trial : float
                Trial step length along (Δx, Δλ, Δν).

            Returns
            -------
             r_norm : float
                The residual norm ‖(r_dual, r_cent, r_pri)‖ at the trial point, at the
                fixed barrier parameter; inf when the trial point is not strictly
                feasible.

            """
            x_trial = x + s_trial * delta_x
            lmbda_trial = lmbda + s_trial * delta_lmbda
            nu_trial = nu + s_trial * delta_nu
            r_soft_sq = 0.0
            if soft is None:
                f_trial = _PrimalDualKernel.concat_constraints(problem, x_trial)
                # Stage 2 found a strictly feasible step, and by convexity so is every
                # shorter one -- but not in floating point, at an iterate within
                # rounding of a bound (x_j ~ 1e-16 against x_j >= 0). Reject such a
                # trial here.
                if not np.all(f_trial < 0):
                    return math.inf
                r_cent_trial = -lmbda_trial * f_trial - 1.0 / t
            else:
                f_trial, z_trial = soft.trial(
                    problem, x, delta_x, none_throws(dz), s_trial
                )
                if not soft.admissible(f_trial, z_trial):
                    return math.inf
                r_cent_trial = lmbda_trial * z_trial - 1.0 / t
                r_soft_sq = soft.residual_sq(f_trial, z_trial)
            r_dual_trial = (
                none_throws(problem.obj).gradient(x_trial)
                + _PrimalDualKernel.gradient_residual(problem, x_trial, lmbda_trial)
                + A_eq.T @ nu_trial
            )
            r_pri_trial = A_eq @ x_trial - b_eq
            return float(
                np.sqrt(
                    np.dot(r_dual_trial, r_dual_trial)
                    + np.dot(r_cent_trial, r_cent_trial)
                    + np.dot(r_pri_trial, r_pri_trial)
                    + r_soft_sq
                )
            )

        merit = ResidualNormMerit(
            compute_trial_residual_norm=compute_trial_residual_norm,
            r_norm0=r_norm,
            alpha=alpha,
        )
        while s > min_step:
            if merit.evaluate(x, s) <= merit.accept_threshold(s):
                return s
            s *= beta
        if not admissible(s):
            raise NewtonStepError(
                f"BTLS could not maintain primal feasibility at s={s:.3e}; the "
                "residual search shrank the step onto a bound within rounding."
            )
        return s

    def _residual_norm_equality(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        nu: npt.NDArray[np.float64],
        a_eq: npt.NDArray[np.float64],
        b_eq: npt.NDArray[np.float64],
        t: float,
        slacks: tuple[_SlackRows, npt.NDArray[np.float64]] | None = None,
    ) -> float:
        """Compute the KKT residual norm ‖(r_dual, r_cent, r_pri)‖ at a fixed t.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         nu : npt.NDArray[np.float64]
            Equality multipliers ν, of length p.
         a_eq : npt.NDArray[np.float64]
            Equality matrix A, of shape (p, M).
         b_eq : npt.NDArray[np.float64]
            Equality right-hand side b, of length p.
         t : float
            Barrier parameter defining r_cent = -λ ∘ f - 1 / t.
         slacks : tuple[_SlackRows, npt.NDArray[np.float64]] | None
            The slack-form rows and the row slacks at x, read on those rows. With
            them, r_cent = λ ∘ z - 1 / t (z = -f on the other rows) and the soft rows'
            residual f + z joins r_pri.

        Returns
        -------
         r_norm : float
            The Euclidean norm of the stacked residual.

        """
        f = _PrimalDualKernel.concat_constraints(problem, x)
        r_dual = (
            none_throws(problem.obj).gradient(x)
            + _PrimalDualKernel.gradient_residual(problem, x, lmbda)
            + a_eq.T @ nu
        )
        r_soft_sq = 0.0
        if slacks is None:
            r_cent = -lmbda * f - 1.0 / t
        else:
            rows, z_carried = slacks
            z = np.where(rows.mask, z_carried, -f)
            r_cent = lmbda * z - 1.0 / t
            r_soft = (f + z)[rows.mask]
            r_soft_sq = float(np.dot(r_soft, r_soft))
        r_pri = a_eq @ x - b_eq
        return float(
            np.sqrt(
                np.dot(r_dual, r_dual)
                + np.dot(r_cent, r_cent)
                + np.dot(r_pri, r_pri)
                + r_soft_sq
            )
        )

    def _solve_damped_step_equality(
        self,
        problem: Problem,
        x: npt.NDArray[np.float64],
        lmbda: npt.NDArray[np.float64],
        nu: npt.NDArray[np.float64],
        f: npt.NDArray[np.float64],
        r_dual: npt.NDArray[np.float64],
        r_cent: npt.NDArray[np.float64],
        r_pri: npt.NDArray[np.float64],
        a_eq: npt.NDArray[np.float64],
        b_eq: npt.NDArray[np.float64],
        *,
        eta: float,
        t: float,
        alpha: float,
        beta: float,
        min_step: float,
        tau_min: float,
        damping: float,
        lm: LevenbergSettings,
        soft: _SoftStep | None = None,
    ) -> _PdStepInfo:
        """Take one safeguarded Mehrotra step on a problem with equality constraints.

        The infeasible-start case of ``_safeguarded_mehrotra_step``, with the full-system
        refined saddle solve of ``_build_pd_solve_equality``. A singular H (an LP far
        from the central path, where every weight λ / -f is small) grows the damping
        from zero to the usual initial damping.

        Parameters
        ----------
         problem : Problem
            The problem, with an objective and equality constraints.
         x : npt.NDArray[np.float64]
            Primal iterate, of length M.
         lmbda : npt.NDArray[np.float64]
            Inequality duals λ, of length m.
         nu : npt.NDArray[np.float64]
            Equality multipliers ν, of length p.
         f : npt.NDArray[np.float64]
            Constraint values at ``x``, of length m.
         r_dual : npt.NDArray[np.float64]
            Dual residual, of length M.
         r_cent : npt.NDArray[np.float64]
            Standard centering residual -λ ∘ f - 1 / t, of length m.
         r_pri : npt.NDArray[np.float64]
            Primal residual A x - b, of length p.
         a_eq : npt.NDArray[np.float64]
            Equality matrix A, of shape (p, M).
         b_eq : npt.NDArray[np.float64]
            Equality right-hand side b, of length p.
         eta : float
            Surrogate duality gap.
         t : float
            Barrier parameter of the centering fallback and the ratio test.
         alpha : float
            Sufficient-decrease coefficient of the centering fallback's line search.
         beta : float
            Shrink factor of the step searches.
         min_step : float
            Depth bound of the step searches.
         tau_min : float
            Floor τ_min of the Mehrotra boundary factor.
         damping : float
            Damping carried from the previous iteration.
         lm : LevenbergSettings
            The damping schedule.
         soft : _SoftStep | None
            The slack-form rows (``_SlackRows``); ``f`` is then -z. ``None`` when every
            row is on the strictly feasible path.

        Returns
        -------
         info : _PdStepInfo
            The accepted direction (with Δν) and step, with its trace diagnostics.

        Raises
        ------
         NewtonStepError
            Propagated from ``_safeguarded_mehrotra_step``.

        """
        # As in ``_mpc_solve_step``: assemble H_pd once, damp it per attempt.
        undamped: list[MatrixSystem] = []

        def build(
            current: float,
        ) -> Callable[
            [npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
            tuple[
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
            ],
        ]:
            if not undamped:
                undamped.append(self._pd_hessian(problem, x, lmbda, f, soft))
            solve = self._build_pd_solve_equality(
                problem, x, lmbda, f, current, hessian=undamped[0]
            )
            if soft is None:
                return solve

            def soft_solve(
                e_dual: npt.NDArray[np.float64],
                e_cent: npt.NDArray[np.float64],
                e_pri: npt.NDArray[np.float64],
            ) -> tuple[
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
            ]:
                return solve(e_dual, soft.solve_rhs(lmbda, e_cent), e_pri)

            return soft_solve

        return self._safeguarded_mehrotra_step(
            problem,
            x,
            lmbda,
            nu,
            f,
            r_dual,
            r_cent,
            r_pri,
            a_eq,
            b_eq,
            build,
            eta=eta,
            t=t,
            alpha=alpha,
            beta=beta,
            min_step=min_step,
            tau_min=tau_min,
            damping=damping,
            lm=lm,
            singular_scale=1.0,
            soft=soft,
        )
