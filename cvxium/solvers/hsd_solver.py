"""Homogeneous self-dual interior-point solver for Cvxium's linear conic programs.

Defines ``HsdSolver``, which solves the linear conic program
   minimize c^T x   subject to   A x = b,   x ∈ K,
over a product of symmetric cones K = K_1 × ... × K_q (see ``cone``), and the private
``_HsdEmbedding``, which holds the embedded iterate and computes the residuals, Newton
steps, step lengths, and infeasibility certificates that the solver's loop needs.

Following (Andersen, Roos, and Terlaky, 2003), the solver embeds the program in a
homogeneous model, adding a scalar τ that homogenizes the equations and a scalar κ
complementary to it. The starting point x = s = e_K, y = 0, τ = κ = 1 is built from the
cones' interior points, so no Phase I solve and no strictly feasible x0 are needed. When
the iterates converge with τ > 0, x / τ solves the program; when τ collapses while κ
stays positive, the iterate yields a certificate of primal infeasibility (b^T y > 0) or
of dual infeasibility, that is, unboundedness (c^T x < 0).

Each iteration takes one damped Newton step toward the central path, with a fixed
centering parameter and the Nesterov-Todd scaling W of each cone block. The step reduces
to a (p + 1) × (p + 1) linear system, where p is the number of equality constraints;
each cone assembles its share of the coefficients from its structured W^2 through
``Cone.accumulate_normal_equations``, so W^2 is never formed densely. The embedding also
provides the pieces of a Mehrotra predictor-corrector (``compute_centering_rhs`` with
affine deltas, and ``predicted_mu``), which the solver loop does not call.

The problem's objective must be a ``LinearObjective``, and its equality constraints
supply (A, b). The cones, not inequality-constraint layers, define K: the problem's
inequality layers are not read. ``second_order_cone_programs`` maps second-order cone
programs into this form and subclasses ``_HsdEmbedding`` with a structured kernel.

References
----------
Andersen, Erling D., Roos, Cornelis and Terlaky, Tamás, On Implementing a Primal-Dual
Interior-Point Method for Conic Quadratic Optimization, Mathematical Programming 95,
2003.

"""

from __future__ import annotations

import time
import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import scipy.linalg
import scipy.sparse

from ..exceptions import ConeBoundaryError
from ..problems.cone import Nonneg
from ..problems.objective import LinearObjective, QuadraticObjective
from ..problems.result import (
    HsdDiagnostics,
    InfeasibilityCertificate,
    ObjectiveOutcome,
    SolveResult,
    SolveStatus,
)
from ..solvers.optimization import (
    _duals_from,
    _gap_scale,
    _legacy_solve_status,
)
from ..solvers.settings import (
    OptimizationSettings,
    OuterSettings,
)
from ..solvers.solver import Solver
from .hsd_standard_form import quadratic_matrix

STALL_ITERATIONS: int = 5
"""Iterations without a new best max(gap, pres, dres) after which the loop stops and
returns its best iterate, once that iterate meets ``outer.tolerance_soft``."""

if TYPE_CHECKING:
    from ..diagnostics.trace import Trace
    from ..problems.cone import Cone
    from ..problems.problem import (
        OnInfeasible,
        Problem,
    )
    from .admm_warm_start import AdmmSettings, AdmmWarmStart


class HsdSolver(Solver):
    """Homogeneous self-dual interior-point solver for linear conic programs.

    Solves
       minimize c^T x   subject to   A x = b,   x ∈ K,
    where the ``Problem`` supplies c (through its ``LinearObjective``) and (A, b)
    (through its equality constraints, if any), and the solver's cones define K. Without
    cones it solves a problem stated with layers instead,
       minimize f0(w)   subject to   affine inequality layers,   A w = b,
    with f0 linear, quadratic ((1/2) w^T P w + c^T w) or absent: the problem is written in
    standard form over the nonnegative orthant (``hsd_standard_form``: bounds shift the
    variables, other rows gain slacks), solved, and the solution, the layers'
    multipliers and any certificate are mapped back. Builds
    the homogeneous embedding (``_HsdEmbedding``), runs a path-following loop on it, and
    returns either the recovered solution or an infeasibility or unboundedness
    certificate. Throughout, n = ``problem.dimension`` and p is the number of equality
    constraints.

    Unlike ``BarrierSolver`` and ``PrimalDualSolver``, ``HsdSolver`` needs no strictly
    feasible starting point: the embedding starts from the cones' canonical interior
    points, so ``solve`` ignores ``x0``.

    Parameters
    ----------
     cones : list[Cone] | None
        The cone blocks of K, in the order their coordinates appear in x. Their
        dimensions must sum to n, or ``solve`` raises ``ValueError``. ``None`` (the
        default) solves the problem as stated with layers, as above. An
        ``OptimizationSettings`` here is taken as ``settings``, so that
        ``HsdSolver(settings)`` reads like the other solvers' constructors.
     settings : OptimizationSettings | None
        Solver settings; ``None`` uses the defaults. The solver reads
        ``outer.tolerance``, ``outer.tolerance_soft``, ``trace`` and
        ``observability.label``. The iteration cap (100) and the centering parameter
        (0.1) are fixed in ``solve``.
     embedding_class : type[_HsdEmbedding] | None
        The embedding class to instantiate. ``None`` chooses per problem: the sparse
        nonnegative-orthant embedding (``sparse_hsd._SparseNonnegHsdEmbedding``) when
        every cone is ``Nonneg``, whether the equality matrix is dense or scipy sparse,
        and the dense ``_HsdEmbedding`` otherwise. A subclass can override ``residuals`` and
        ``kkt_solve`` with a structure-exploiting kernel, as
        ``second_order_cone_programs`` does.
     warm_start : Literal["admm"] | None
        Experimental. ``"admm"`` starts the sparse nonnegative-orthant embedding from
        a path-following ADMM point (``admm_warm_start``, after Aslani et al., 2026)
        instead of the canonical one: x = w, y, s, τ = 1, κ = μ with w ∘ s = μ e.
        Other embeddings ignore it. ``None`` (the default) keeps the canonical start.
        On RadOptLIB rt-qp-0062 it saved at most 5 of 23 iterations and was slower
        end to end in every setting tried, since an ADMM iteration there costs about
        a thirtieth of an interior-point one.
     admm_settings : AdmmSettings | None
        The ADMM knobs (``admm_warm_start.AdmmSettings``); ``None`` uses the
        defaults. Read only with ``warm_start="admm"``.

    """

    def __init__(
        self,
        cones: list[Cone] | OptimizationSettings | None = None,
        settings: OptimizationSettings | None = None,
        embedding_class: type[_HsdEmbedding] | None = None,
        warm_start: Literal["admm"] | None = None,
        admm_settings: AdmmSettings | None = None,
    ) -> None:
        # ``HsdSolver(settings)`` reads like the other solvers' constructors.
        if isinstance(cones, OptimizationSettings):
            if settings is not None:
                raise TypeError("settings given twice.")
            cones, settings = None, cones
        super().__init__(settings=settings)
        self._cones: list[Cone] | None = None if cones is None else list(cones)
        self._embedding_class: type[_HsdEmbedding] | None = embedding_class
        if warm_start not in (None, "admm"):
            raise ValueError(f"Unknown warm_start {warm_start!r}; use None or 'admm'.")
        self._warm_start: Literal["admm"] | None = warm_start
        self._admm_settings: AdmmSettings | None = admm_settings
        self.last_warm_start: AdmmWarmStart | None = None
        """The ADMM warm start of the latest solve, or ``None`` without one."""

    def _choose_embedding_class(
        self,
        problem: Problem,
        cones: list[Cone] | None = None,
    ) -> type[_HsdEmbedding]:
        """Return the embedding class for a problem.

        An explicit ``embedding_class`` wins. Otherwise a problem whose cones are all
        ``Nonneg`` gets the sparse embedding, which never densifies A and factors its
        normal equations in the cheaper of the row and column spaces (issue #90), even
        when A is given dense: it merges the halves of split free variables, folds
        slacks into a diagonal and keeps tight rows explicit, so it never forms
        M = A W^2 A^T whole. The dense embedding forms that sum, and on nearly opposed
        rows its rounding, of order ε ‖A‖^2 ‖W^2‖, swamps M's small eigenvalues: no
        factorization or refinement of the formed M recovers them (issue #113).
        Everything else gets the dense ``_HsdEmbedding``.

        Parameters
        ----------
         problem : Problem
            The program to solve.

        Returns
        -------
         embedding_class : type[_HsdEmbedding]
            The class to instantiate.

        """
        if self._embedding_class is not None:
            return self._embedding_class
        cones = self._cones if cones is None else cones
        assert cones is not None
        all_nonneg = all(isinstance(cone, Nonneg) for cone in cones)
        if all_nonneg:
            # Imported lazily: ``sparse_hsd`` subclasses ``_HsdEmbedding``.
            from .sparse_hsd import _SparseNonnegHsdEmbedding

            return _SparseNonnegHsdEmbedding
        return _HsdEmbedding

    def solve(
        self,
        problem: Problem,
        x0: npt.NDArray[np.float64] | None = None,
        on_infeasible: OnInfeasible = "raise",
    ) -> SolveResult:
        """Solve a program through the homogeneous self-dual embedding.

        With cones, the problem is the conic program itself. Without them it is a
        problem stated with layers, written in standard form first and mapped back
        after (``hsd_standard_form._StandardForm``); the result then reads as a solve
        of that problem, with the layers' multipliers.

        Builds the embedding, starts it at its canonical interior point, and iterates
        until the stopping test passes, a verified certificate appears, a Newton step
        fails, the iterates stall, or 100 iterations elapse. Convergence requires
        three measures of the recovered point (x, y, s) / τ to fall below
        ``outer.tolerance`` (``_recovered_metrics``):
        - the relative primal residual ‖r_p‖ / (τ (1 + ‖b‖)),
        - the relative dual residual ‖r_d‖ / (τ (1 + ‖c‖)),
        - the total complementarity gap (x^T s + τ κ) / τ^2, against the scale
          ``outer.objective_scale`` selects, as ``PrimalDualSolver`` tests its total
          surrogate gap; by default (``None``) 1 + max(|p|, |d|) for the recovered
          primal and dual objectives p and d, rather than ``PrimalDualSolver``'s
          absolute gap,
        with τ capped at 1 in the divisions. The loop keeps the iterate with the
        smallest of max(gap, pres, dres). When it stops without converging, by a
        stall (``STALL_ITERATIONS`` iterations without a new best), a failed step or
        the iteration cap, and that best iterate meets ``outer.tolerance_soft`` and
        is better than the final one, the best iterate is returned instead.

        Dividing by τ recovers the solution and the equality and inequality multipliers,
           x / τ,   y / τ,   s / τ,
        where s is the dual slack. When the loop reaches neither tolerance, the
        embedding is checked for an infeasibility or unboundedness certificate.

        Parameters
        ----------
         problem : Problem
            The program to solve. With cones, its objective must be a
            ``LinearObjective`` or ``QuadraticObjective`` (the latter only when every
            cone is ``Nonneg``), its equality constraints, if any, give (A, b), and its
            inequality layers are not read. Without cones, its objective is linear,
            quadratic or absent, and its inequality layers must be affine
            (``BoundsConstraintLayer``, ``LinearInequalityConstraintLayer`` and its
            subclasses, ``ImbalanceConstraintLayer``).
         x0 : npt.NDArray[np.float64] | None
            Accepted for uniformity with the ``Solver`` interface and ignored.
         on_infeasible : OnInfeasible
            Accepted for uniformity with the ``Solver`` interface. ``"continue"`` is not
            supported. The default ``"raise"`` has no effect: an infeasible program
            yields a result carrying a certificate, not an exception.

        Returns
        -------
         result : SolveResult
            The recovered solution, with ``solver`` set to ``"hsd"`` and
            ``HsdDiagnostics`` holding the τ, κ and μ histories. The status is
            ``INFEASIBLE`` or ``UNBOUNDED`` when a certificate was found, and otherwise
            ``OPTIMAL`` (``outer.tolerance`` reached), ``ACCEPTABLE`` (only
            ``outer.tolerance_soft`` reached), or ``MAX_ITERATIONS`` (neither reached,
            including a stop after a failed Newton step).

        Raises
        ------
         NotImplementedError
            When ``on_infeasible`` is ``"continue"``.
         ValueError
            Propagated from ``_HsdEmbedding`` when the cone dimensions do not sum to
            ``problem.dimension`` or the objective is not one the embedding accepts,
            from ``_StandardForm.build`` when a layered problem has a layer it cannot
            express or maximizes a curved quadratic, and from the cone and matrix
            operations on a shape mismatch.

        Notes
        -----
        A Newton step fails when the iterate reaches a cone boundary, where the
        Nesterov-Todd scaling is undefined (``ConeBoundaryError``), or when the reduced
        system is singular (``np.linalg.LinAlgError``). The loop catches both and stops
        with ``ACCEPTABLE`` when the iterate before the step met
        ``outer.tolerance_soft``, and with ``MAX_ITERATIONS`` otherwise.

        """
        if on_infeasible == "continue":
            raise NotImplementedError(
                "HsdSolver does not support on_infeasible='continue'; use "
                "BarrierSolver (the IPM engine) for the continue policy."
            )
        del x0  # HSD constructs its own start; see class docstring.
        if self._cones is None:
            return self._solve_layered(problem)
        return self._solve_conic(problem, self._cones)

    def _solve_layered(self, problem: Problem) -> SolveResult:
        """Solve a problem stated with layers through its standard form.

        Parameters
        ----------
         problem : Problem
            The problem, with affine inequality layers and a linear, quadratic or
            absent objective.

        Returns
        -------
         result : SolveResult
            The result in the problem's terms (``_StandardForm.restore``).

        Raises
        ------
         ValueError
            Propagated from ``_StandardForm.build`` when the problem has a layer or
            objective the standard form cannot express.

        """
        # Imported here: ``problem`` imports the solvers' package lazily, and the
        # standard form imports ``presolve``.
        from ..problems.linear_constraints import EqualityConstraintLayer
        from ..problems.problem import Problem
        from .hsd_standard_form import _StandardForm

        form = _StandardForm.build(problem)
        n = int(form.A.shape[1])
        standard = Problem.minimize(LinearObjective(c=form.c))
        if form.A.shape[0]:
            standard = standard.subject_to(eq=EqualityConstraintLayer(form.A, form.b))
        return form.restore(self._solve_conic(standard, [Nonneg(n)], form.P))

    def _solve_conic(
        self,
        problem: Problem,
        cones: list[Cone],
        quadratic: scipy.sparse.csr_matrix | None = None,
    ) -> SolveResult:
        """Solve a conic program in the embedding's form.

        Parameters
        ----------
         problem : Problem
            The program: its objective's c and its equality constraints.
         cones : list[Cone]
            The cone blocks of K.
         quadratic : scipy.sparse.csr_matrix | None
            A quadratic term P to add to a ``LinearObjective``, or ``None``.

        Returns
        -------
         result : SolveResult
            The recovered solution or certificate (see ``solve``).

        """
        embedding_class = self._choose_embedding_class(problem, cones)
        embedding = (
            embedding_class(problem=problem, cones=cones)
            if quadratic is None
            else embedding_class(problem=problem, cones=cones, quadratic=quadratic)
        )
        embedding.initial_iterate()
        self.last_warm_start = None
        if self._warm_start == "admm":
            self._admm_warm_start(embedding)

        # OptimizationSettings has no outer-iteration cap; use a generous
        # hardcoded ceiling. The Mehrotra predictor-corrector typically needs
        # 10-20 iterations.
        max_iters = 100
        settings = (
            self.settings if self.settings is not None else OptimizationSettings()
        )

        trace = settings.trace
        label = settings.observability.label
        solver_name = label if label is not None else self.__class__.__name__
        overall_start_time = time.time()
        trace.on_hsd_start(solver_name)

        (
            mu,
            status,
            message,
            tau_history,
            kappa_history,
            gap_history,
        ) = self._run_iteration_loop(
            embedding=embedding,
            max_iters=max_iters,
            outer_tol=settings.outer.tolerance,
            soft_tol=settings.outer.tolerance_soft,
            trace=trace,
            outer=settings.outer,
        )
        trace.on_hsd_done(
            solver=solver_name,
            nits=len(tau_history) - 1,
            status=status,
            elapsed_ms=1000.0 * (time.time() - overall_start_time),
        )
        return self._build_result(
            embedding=embedding,
            mu=mu,
            status=status,
            message=message,
            tau_history=tau_history,
            kappa_history=kappa_history,
            gap_history=gap_history,
            soft_tol=settings.outer.tolerance_soft,
        )

    def _admm_warm_start(self, embedding: _HsdEmbedding) -> None:
        """Move the embedding's iterate to a path-following ADMM warm start.

        Runs ``admm_warm_start.path_following_admm`` on the embedding's standard
        form and starts the embedding at x = w, y, s, τ = 1, κ = μ, where w ∘ s = μ e.
        Only the sparse nonnegative-orthant embedding supports it; other embeddings
        keep the canonical start.

        Parameters
        ----------
         embedding : _HsdEmbedding
            The embedding, at its canonical start; moved in place.

        """
        # Imported lazily: ``sparse_hsd`` subclasses ``_HsdEmbedding``.
        from .admm_warm_start import path_following_admm
        from .sparse_hsd import _SparseNonnegHsdEmbedding

        if not isinstance(embedding, _SparseNonnegHsdEmbedding):
            return
        warm = path_following_admm(embedding, self._admm_settings)
        if not (np.all(np.isfinite(warm.x)) and np.all(np.isfinite(warm.y))):
            return
        embedding.restore((warm.x, warm.y, 1.0, warm.s, warm.mu))
        self.last_warm_start = warm

    def _run_iteration_loop(
        self,
        embedding: _HsdEmbedding,
        max_iters: int,
        outer_tol: float,
        soft_tol: float,
        trace: Trace,
        outer: OuterSettings | None = None,
    ) -> tuple[
        float,
        Literal[0, 1, 2],
        str,
        list[float],
        list[float],
        list[float],
    ]:
        """Run the path-following loop until it converges, fails, or hits the cap.

        At each iteration, computes the relative gap and the relative primal and dual
        residuals of the recovered point (``_recovered_metrics``) and stops with status
        0 when all three are below ``outer_tol``. Otherwise, when κ dominates τ and the
        iterate carries a certificate that satisfies its equations to ``outer_tol``
        (``detect_infeasibility``), it stops with status 2, leaving the certificate for
        ``_build_result`` to report. Otherwise, when ``STALL_ITERATIONS`` iterations
        have passed without a new best max(gap, pres, dres) and the best meets
        ``soft_tol``, it stops. Otherwise it takes one Newton step
        (``_take_newton_step``). A ``ConeBoundaryError``
        or ``np.linalg.LinAlgError`` from the step ends the loop with status 1 when the
        pre-step iterate met ``soft_tol``, and with status 2 otherwise; the iterate is
        left at its pre-step value. ``_promote_terminal_status`` then settles the final
        status. Last, a run that did not converge falls back to its best iterate when
        that iterate meets ``soft_tol`` and beats the final one: status 0 when it
        meets ``outer_tol``, else 1. A best iterate that misses ``soft_tol`` is not
        restored, so the final iterate stays available for the certificate check.

        Parameters
        ----------
         embedding : _HsdEmbedding
            The embedding, already at its initial iterate; advanced in place.
         max_iters : int
            Maximum number of Newton steps.
         outer_tol : float
            Hard tolerance on μ and the relative residuals.
         soft_tol : float
            Soft tolerance on the same measures.
         trace : Trace
            Receives one event per completed iteration.
         outer : OuterSettings | None
            Forwarded to ``_recovered_metrics`` for the gap's scale.

        Returns
        -------
         mu : float
            Complementarity gap at the iterate the final status describes.
         status : Literal[0, 1, 2]
            0 when ``outer_tol`` was reached, 1 when only ``soft_tol`` was reached, and
            2 otherwise.
         message : str
            Human-readable description of how the loop ended.
         tau_history : list[float]
            τ at the initial iterate and after each completed step.
         kappa_history : list[float]
            κ at the same iterates.
         gap_history : list[float]
            μ at the same iterates.

        Raises
        ------
         ValueError
            Propagated from the cone methods on a shape mismatch; deliberately not
            caught.

        """
        # Reference scales for relative residual checks.
        b_scale = 1.0 + float(np.linalg.norm(embedding._b))
        c_scale = 1.0 + float(np.linalg.norm(embedding._c))

        tau_history: list[float] = [embedding._tau or 0.0]
        kappa_history: list[float] = [embedding._kappa or 0.0]
        gap_history: list[float] = [embedding.complementarity_gap()]

        status: Literal[0, 1, 2] = (
            2  # ``ran out of iterations`` until proven otherwise.
        )
        message: str = (
            f"HSD long-step driver hit max_iters={max_iters} without converging."
        )
        mu = gap_history[0]
        rel_pres = float("inf")
        rel_dres = float("inf")
        converged_soft = False
        # ``True`` only when the loop body exhausted ``max_iters`` cleanly
        # (no ``converged_hard`` break, no ``LinAlgError``). Gates the
        # post-loop recompute on the advanced iterate.
        exhausted_iters = True
        best_merit = float("inf")
        best_metrics = (float("inf"), float("inf"), float("inf"))
        best_snapshot: tuple[Any, ...] | None = None
        best_nit = 0
        since_best = 0
        # Whether the loop stopped on a verified infeasibility certificate.
        certified = False

        for nit in range(max_iters):
            iter_start = time.time()
            r_p, r_d, r_g, _r_xs, _r_tk = embedding.residuals()
            mu, rel_pres, rel_dres = self._recovered_metrics(
                embedding, r_p, r_d, b_scale, c_scale, outer
            )
            # Track the best iterate by its worst measure. Near the floor of the
            # normal equations' accuracy the residuals can grow again while the gap
            # keeps falling (RadOptLIB rt-qp-0062 as a QP, past iteration 22), so the
            # loop keeps the best iterate to fall back on.
            merit = max(mu, rel_pres, rel_dres)
            if merit < best_merit:
                best_merit = merit
                best_metrics = (mu, rel_pres, rel_dres)
                best_snapshot = embedding.snapshot()
                best_nit = nit
                since_best = 0
            else:
                since_best += 1

            converged_hard = (
                mu < outer_tol and rel_pres < outer_tol and rel_dres < outer_tol
            )
            converged_soft = (
                mu < soft_tol and rel_pres < soft_tol and rel_dres < soft_tol
            )
            if converged_hard:
                status = 0
                message = (
                    f"HSD converged to outer.tolerance={outer_tol:.1e} "
                    f"(mu={mu:.2e}, pres={rel_pres:.2e}, dres={rel_dres:.2e})."
                )
                exhausted_iters = False
                break
            # τ collapsing against κ is the embedding's sign of infeasibility or
            # unboundedness; stop as soon as the iterate carries a certificate that
            # satisfies its own equations to ``outer_tol`` (issue #91).
            primal_cert, dual_cert, cert_message = embedding.detect_infeasibility(
                verify_tol=outer_tol
            )
            if primal_cert is not None or dual_cert is not None:
                status = 2
                message = cert_message
                converged_soft = False
                exhausted_iters = False
                certified = True
                break
            # Stalled: no new best for ``STALL_ITERATIONS`` iterations, and the best
            # already meets the soft tolerance. Requiring the latter keeps the loop
            # going on an infeasible problem, whose recovered measures grow as τ
            # collapses on the way to a certificate.
            if since_best >= STALL_ITERATIONS and best_merit < soft_tol:
                status = 2
                message = (
                    "HSD stalled: no improvement in max(gap, pres, dres) over "
                    f"{STALL_ITERATIONS} iterations."
                )
                exhausted_iters = False
                break
            try:
                self._take_newton_step(
                    embedding=embedding,
                    r_p=r_p,
                    r_d=r_d,
                    r_g=r_g,
                )
            except (ConeBoundaryError, np.linalg.LinAlgError) as exc:
                # Two boundary-degeneracy modes terminate cleanly here:
                # (a) NT scaling raises ``ConeBoundaryError`` -- requires
                #     strictly-interior x and s; on tight boundary-optimum
                #     problems the iterate creeps onto the cone boundary
                #     and NT becomes undefined. (We deliberately do NOT
                #     catch bare ``ValueError`` so shape-mismatch / API
                #     misuse still propagates as a programming error.)
                # (b) ``np.linalg.solve`` raises ``LinAlgError`` -- the
                #     reduced K matrix becomes structurally singular when
                #     ``outer.tolerance`` is set sub-progress-noise.
                # In both cases, terminate with whatever soft-tolerance
                # progress we made; a future Mehrotra adaptation (with
                # boundary-aware sigma) would push further. The
                # ``converged_soft`` check uses the loop-top values of
                # ``mu`` / ``rel_pres`` / ``rel_dres``, which already
                # reflect the pre-step iterate; skip the post-loop
                # recompute (a re-call would just re-raise).
                exhausted_iters = False
                if converged_soft:
                    status = 1
                    message = (
                        f"HSD reached outer.tolerance_soft={soft_tol:.1e} "
                        f"before the inner Newton step failed at the "
                        f"iterate boundary (mu={mu:.2e}, "
                        f"pres={rel_pres:.2e}, dres={rel_dres:.2e}). "
                        f"Underlying error: {exc}"
                    )
                else:
                    status = 2
                    message = (
                        "HSD long-step driver hit a cone-boundary inner "
                        f"failure before reaching outer.tolerance_soft="
                        f"{soft_tol:.1e} (mu={mu:.2e}). Underlying error: {exc}"
                    )
                break
            tau_history.append(embedding._tau or 0.0)
            kappa_history.append(embedding._kappa or 0.0)
            gap_history.append(embedding.complementarity_gap())
            trace.on_hsd_iteration(
                nit=nit,
                mu=mu,
                rel_pres=rel_pres,
                rel_dres=rel_dres,
                tau=embedding._tau or 0.0,
                kappa=embedding._kappa or 0.0,
                elapsed_ms=1000.0 * (time.time() - iter_start),
            )

        status, message, mu, rel_pres, rel_dres, converged_soft = (
            self._promote_terminal_status(
                embedding=embedding,
                status=status,
                message=message,
                mu=mu,
                rel_pres=rel_pres,
                rel_dres=rel_dres,
                converged_soft=converged_soft,
                exhausted_iters=exhausted_iters,
                outer_tol=outer_tol,
                soft_tol=soft_tol,
                b_scale=b_scale,
                c_scale=c_scale,
                outer=outer,
            )
        )
        # Fall back to the best iterate when the run did not converge and the best
        # meets the soft tolerance but the final iterate is worse. A best iterate
        # that misses the soft tolerance is not restored, so the final iterate stays
        # available for ``_build_result``'s certificate check. Nor is one restored
        # over a verified certificate: an earlier iterate that met the soft
        # tolerance on a nearly feasible problem would hide the proof that it is not
        # (issue #55).
        if (
            status != 0
            and not certified
            and best_snapshot is not None
            and best_merit < soft_tol
            and best_merit < max(mu, rel_pres, rel_dres)
        ):
            embedding.restore(best_snapshot)
            mu, rel_pres, rel_dres = best_metrics
            status = 0 if best_merit < outer_tol else 1
            message = (
                f"{message} Returning the best iterate, from iteration {best_nit} "
                f"(mu={mu:.2e}, pres={rel_pres:.2e}, dres={rel_dres:.2e})."
            )
        return mu, status, message, tau_history, kappa_history, gap_history

    @staticmethod
    def _recovered_metrics(
        embedding: _HsdEmbedding,
        r_p: npt.NDArray[np.float64],
        r_d: npt.NDArray[np.float64],
        b_scale: float,
        c_scale: float,
        outer: OuterSettings | None = None,
    ) -> tuple[float, float, float]:
        """Return the convergence measures of the recovered point (x, y, s) / τ.

        The embedded residuals r_p = b τ - A x and r_d = A^T y + s - c τ, and the gap
        μ, shrink with the iterate, so on an infeasible program whose τ collapses (κ
        staying positive) they reach any tolerance while the recovered point x / τ
        misses A x = b by ‖r_p‖ / τ (issue #91). Dividing by τ measures the point the
        result reports:
           (x^T s + τ κ) / (τ_c^2 S),
           ‖r_p‖ / (τ_c (1 + ‖b‖)),   ‖r_d‖ / (τ_c (1 + ‖c‖)),
        with τ_c = min(τ, 1). The cap keeps the residual tests no looser than the
        embedded ones when τ grows past 1. The gap is the embedding's total
        complementarity, so that ``outer.tolerance`` bounds the same quantity as in
        ``PrimalDualSolver`` (before issue #66 it was the average over the n + 1
        coordinates, n + 1 times looser). Its scale S is ``_gap_scale``'s for an
        explicit ``outer.objective_scale``, evaluated at the recovered point with
        the recovered primal objective p = (c^T x + x^T P x / (2 τ)) / τ; by default
        it is 1 + max(|p|, |d|), with d = (b^T y - x^T P x / (2 τ)) / τ the
        recovered dual objective, relative like the residuals: an absolute test
        stalls on a program whose optimal value is large.

        Parameters
        ----------
         embedding : _HsdEmbedding
            The embedding at the iterate to measure.
         r_p : npt.NDArray[np.float64]
            Embedded primal residual at that iterate.
         r_d : npt.NDArray[np.float64]
            Embedded dual residual at that iterate.
         b_scale : float
            Primal residual scale 1 + ‖b‖.
         c_scale : float
            Dual residual scale 1 + ‖c‖.
         outer : OuterSettings | None
            The settings whose ``objective_scale`` sets the gap's scale; ``None``
            for the default scale.

        Returns
        -------
         mu : float
            Relative total complementarity gap of the recovered point.
         rel_pres : float
            Relative primal residual of the recovered point.
         rel_dres : float
            Relative dual residual of the recovered point.

        """
        tau_c = min(embedding._tau or 0.0, 1.0)
        if tau_c <= 0.0:
            return float("inf"), float("inf"), float("inf")
        tau = embedding._tau or 0.0
        assert embedding._x is not None and embedding._y is not None
        half_quad = 0.5 * embedding.quadratic_form() / tau
        primal = (float(embedding._c @ embedding._x) + half_quad) / tau
        dual = (float(embedding._b @ embedding._y) - half_quad) / tau
        if outer is None or outer.objective_scale is None:
            objective_scale = 1.0 + max(abs(primal), abs(dual))
        else:
            x_rec = embedding._x / tau
            gradient = embedding._c.copy()
            if embedding._P is not None:
                gradient = gradient + np.asarray(embedding._P @ x_rec).ravel()
            objective_scale = _gap_scale(outer, primal, gradient, x_rec)
        # The total complementarity x^T s + τ κ of the embedding, not its average
        # over the n + 1 coordinates: PrimalDualSolver tests its total surrogate gap,
        # and before issue #66 an HSD tolerance allowed n + 1 times the gap a
        # PrimalDualSolver tolerance did (4e4 times on rt-qp-0062).
        total_gap = embedding.complementarity_gap() * (embedding._problem.dimension + 1)
        mu = total_gap / (tau_c**2 * objective_scale)
        rel_pres = float(np.linalg.norm(r_p)) / (tau_c * b_scale)
        rel_dres = float(np.linalg.norm(r_d)) / (tau_c * c_scale)
        return mu, rel_pres, rel_dres

    @staticmethod
    def _take_newton_step(
        embedding: _HsdEmbedding,
        r_p: npt.NDArray[np.float64],
        r_d: npt.NDArray[np.float64],
        r_g: float,
    ) -> None:
        """Take one Mehrotra predictor-corrector step.

        With μ the embedded complementarity gap (``complementarity_gap``):
        1. Predictor: solve the Newton system with σ = 0 (pure affine scaling) and the
           current residuals, and find the undamped step length α_aff to the cone
           boundary and the gap μ_aff it would reach (``predicted_mu``).
        2. Centering: σ = (μ_aff / μ)^3, clipped to [0, 1]. A predictor that can
           travel far gets little centering, one blocked by the boundary much more.
        3. Corrector: solve again at the same iterate, so with the same
           factorization (the embeddings cache it per iterate), with target σ μ, the
           second-order term of the affine step (``compute_centering_rhs`` with the
           affine deltas), and the linear residuals scaled by 1 - σ, so the
           infeasibility shrinks at the rate the gap does.
        The iterate then advances by 0.99 of the corrector's step to the boundary.

        The residuals pass through with their signs because a full step zeroes them:
        for example r_p = b τ - A x, and the step solves A Δx - b Δτ = r_p.

        Before issue #94 the loop took one step toward a fixed σ = 0.1 instead, and
        on top of that doubled the complementarity right-hand side (see
        ``compute_centering_rhs``).

        Parameters
        ----------
         embedding : _HsdEmbedding
            The embedding, advanced in place.
         r_p : npt.NDArray[np.float64]
            Primal residual, of length p.
         r_d : npt.NDArray[np.float64]
            Dual residual, of length n.
         r_g : float
            Gap residual.

        Raises
        ------
         ConeBoundaryError
            Propagated from the Nesterov-Todd scaling when x or s is not strictly inside
            its cone.
         np.linalg.LinAlgError
            Propagated from ``kkt_solve`` when the reduced system is singular.

        """
        mu = embedding.complementarity_gap()
        rhs_xs_aff, rhs_tk_aff = embedding.compute_centering_rhs(sigma=0.0, mu=mu)
        dx_aff, _, dtau_aff, ds_aff, dkappa_aff = embedding.kkt_solve(
            rhs_p=r_p, rhs_d=r_d, rhs_g=r_g, rhs_xs=rhs_xs_aff, rhs_tk=rhs_tk_aff
        )
        alpha_aff = embedding.compute_step_length(
            dx_aff, ds_aff, dtau_aff, dkappa_aff, damping=1.0
        )
        mu_aff = embedding.predicted_mu(alpha_aff, dx_aff, ds_aff, dtau_aff, dkappa_aff)
        sigma = min(1.0, max(0.0, mu_aff / mu)) ** 3 if mu > 0.0 else 0.0

        rhs_xs, rhs_tk = embedding.compute_centering_rhs(
            sigma=sigma,
            mu=mu,
            delta_x_aff=dx_aff,
            delta_s_aff=ds_aff,
            delta_tau_aff=dtau_aff,
            delta_kappa_aff=dkappa_aff,
        )
        scale = 1.0 - sigma
        delta_x, delta_y, delta_tau, delta_s, delta_kappa = embedding.kkt_solve(
            rhs_p=scale * r_p,
            rhs_d=scale * r_d,
            rhs_g=scale * r_g,
            rhs_xs=rhs_xs,
            rhs_tk=rhs_tk,
        )
        alpha = embedding.compute_step_length(delta_x, delta_s, delta_tau, delta_kappa)
        embedding.advance_iterate(
            alpha, delta_x, delta_y, delta_tau, delta_s, delta_kappa
        )

    @staticmethod
    def _promote_terminal_status(
        embedding: _HsdEmbedding,
        status: Literal[0, 1, 2],
        message: str,
        mu: float,
        rel_pres: float,
        rel_dres: float,
        converged_soft: bool,
        exhausted_iters: bool,
        outer_tol: float,
        soft_tol: float,
        b_scale: float,
        c_scale: float,
        outer: OuterSettings | None = None,
    ) -> tuple[Literal[0, 1, 2], str, float, float, float, bool]:
        """Recompute the final metrics after a full run and settle the status.

        When the loop used every iteration (``exhausted_iters``), the μ and residuals it
        holds describe the iterate before the last step. This recomputes them on the
        final iterate, so that the reported metrics match the returned solution, and
        promotes the status to 0 when that last step met ``outer_tol``. A loop that
        stopped early already holds consistent metrics and skips the recompute. In
        either case, a status of 2 becomes 1 when the soft test passed.

        Parameters
        ----------
         embedding : _HsdEmbedding
            The embedding at its final iterate.
         status : Literal[0, 1, 2]
            Status reported by the loop.
         message : str
            Message reported by the loop.
         mu : float
            Complementarity gap the loop last computed.
         rel_pres : float
            Relative primal residual the loop last computed.
         rel_dres : float
            Relative dual residual the loop last computed.
         converged_soft : bool
            Whether the loop's last soft test passed.
         exhausted_iters : bool
            True when the loop ran all ``max_iters`` steps without stopping early.
         outer_tol : float
            Hard tolerance.
         soft_tol : float
            Soft tolerance.
         b_scale : float
            Primal residual scale 1 + ‖b‖.
         c_scale : float
            Dual residual scale 1 + ‖c‖.
         outer : OuterSettings | None
            Forwarded to ``_recovered_metrics`` for the gap's scale.

        Returns
        -------
         status : Literal[0, 1, 2]
            The settled status.
         message : str
            The message matching the settled status.
         mu : float
            Complementarity gap at the final iterate.
         rel_pres : float
            Relative primal residual at the final iterate.
         rel_dres : float
            Relative dual residual at the final iterate.
         converged_soft : bool
            Whether the final iterate meets ``soft_tol``.

        """
        if exhausted_iters:
            r_p_final, r_d_final, _, _, _ = embedding.residuals()
            mu, rel_pres, rel_dres = HsdSolver._recovered_metrics(
                embedding, r_p_final, r_d_final, b_scale, c_scale, outer
            )
            converged_hard = (
                mu < outer_tol and rel_pres < outer_tol and rel_dres < outer_tol
            )
            converged_soft = (
                mu < soft_tol and rel_pres < soft_tol and rel_dres < soft_tol
            )
            # Promote to status=0 if the final ``advance_iterate`` crossed
            # the hard tolerance: the loop body checks ``converged_hard``
            # BEFORE the step, so the very last step's success only
            # surfaces here.
            if converged_hard:
                status = 0
                message = (
                    f"HSD converged to outer.tolerance={outer_tol:.1e} on "
                    f"the final iterate (mu={mu:.2e}, pres={rel_pres:.2e}, "
                    f"dres={rel_dres:.2e})."
                )

        if status == 2 and converged_soft:
            status = 1
            message = (
                f"HSD reached outer.tolerance_soft={soft_tol:.1e} "
                f"(mu={mu:.2e}, pres={rel_pres:.2e}, dres={rel_dres:.2e}) "
                f"but did not reach outer.tolerance={outer_tol:.1e}."
            )
        return status, message, mu, rel_pres, rel_dres, converged_soft

    @staticmethod
    def _build_result(
        embedding: _HsdEmbedding,
        mu: float,
        status: Literal[0, 1, 2],
        message: str,
        tau_history: list[float],
        kappa_history: list[float],
        gap_history: list[float],
        soft_tol: float | None = None,
    ) -> SolveResult:
        """Recover the original-problem solution and package it as a ``SolveResult``.

        When the loop ended with status 2, first asks ``detect_infeasibility`` for a
        certificate, verified against its own equations to ``soft_tol``. A converged
        run is not tested: its recovered point (x, y, s) / τ meets the tolerance, which
        the convergence test now measures, so the program has a solution, even when
        κ / (τ + κ) crosses the threshold transiently with τ and κ shrinking together. A primal-infeasibility
        certificate y becomes the ``dual_witness`` of an ``InfeasibilityCertificate`` of
        kind ``"infeasible"``, and a dual-infeasibility certificate x the
        ``primal_witness`` of one of kind ``"unbounded"``. The certificate's message
        replaces the loop's only when a certificate was found.

        The solution, equality multipliers and inequality multipliers are x / τ, y / τ
        and s / τ when τ > 0, and the unscaled embedded vectors otherwise, so the result
        always has the right shapes. The objective value is c^T x / τ, the dual value is
        b^T y / τ, and the suboptimality is the embedded gap μ.

        Parameters
        ----------
         embedding : _HsdEmbedding
            The embedding at its final iterate.
         mu : float
            Complementarity gap at the final iterate.
         status : Literal[0, 1, 2]
            Settled loop status: 0 hard tolerance, 1 soft tolerance, 2 neither.
         message : str
            Settled loop message.
         tau_history : list[float]
            τ at each iterate; its length minus one is the iteration count.
         kappa_history : list[float]
            κ at each iterate.
         gap_history : list[float]
            μ at each iterate.
         soft_tol : float | None
            Tolerance to which a certificate must satisfy its equations; ``None``
            accepts it on the sign tests alone. ``solve`` passes
            ``outer.tolerance_soft``.

        Returns
        -------
         result : SolveResult
            The packaged result. Its status is ``INFEASIBLE`` or ``UNBOUNDED`` when a
            certificate was found, and otherwise ``status`` mapped to ``OPTIMAL``,
            ``ACCEPTABLE`` or ``MAX_ITERATIONS``.

        """
        # Infeasibility / unboundedness check. Only meaningful
        # when the loop did *not* already report optimality; on a
        # converged-feasible run kappa/(tau+kappa) may still cross the
        # threshold transiently (joint-collapse pattern) without
        # indicating infeasibility.
        primal_infeas_cert: npt.NDArray[np.float64] | None = None
        dual_infeas_cert: npt.NDArray[np.float64] | None = None
        if status not in (0, 1):
            primal_infeas_cert, dual_infeas_cert, cert_message = (
                embedding.detect_infeasibility(verify_tol=soft_tol)
            )
            # Only replace the loop's original message when a certificate
            # was actually populated. Otherwise (marginal-infeasibility
            # branch returns a diagnostic-only message with no cert) we'd
            # clobber the loop's "max iterations reached" status=2 text.
            if cert_message and (
                primal_infeas_cert is not None or dual_infeas_cert is not None
            ):
                message = cert_message

        tau_final = embedding._tau or 0.0
        x_emb = embedding._x
        y_emb = embedding._y
        s_emb = embedding._s
        assert x_emb is not None and y_emb is not None and s_emb is not None
        c_vec = embedding._c
        b_vec = embedding._b

        # Recover original-problem solution. When infeasibility was detected
        # the recovery is meaningless but we still populate ``solution`` (with
        # the un-rescaled embedded x) so callers that ignore status get a
        # sensible array shape.
        if tau_final > 0.0:
            solution = x_emb / tau_final
            equality_mults = y_emb / tau_final
            inequality_mults = s_emb / tau_final
        else:
            solution = x_emb.copy()
            equality_mults = y_emb.copy()
            inequality_mults = s_emb.copy()
        # With a quadratic term the dual is the Wolfe dual b^T y - (1/2) x^T P x.
        half_quad = (
            0.0
            if embedding._P is None
            else 0.5 * float(solution @ (embedding._P @ solution))
        )
        objective_value = float(c_vec @ solution) + half_quad
        # ``b^T y`` is the LP-style dual objective. On a converged run the
        # convergence test measured the recovered point, so y / tau is
        # reliable; on any other run it is informational.
        dual_value = float(b_vec @ equality_mults) - half_quad
        suboptimality = mu  # Embedded gap; the quantity the loop checked.

        nits = len(tau_history) - 1
        # Lift the HSD infeasibility certificates onto the unified `certificate`
        # field: a primal certificate proves infeasibility; a dual certificate
        # proves unboundedness.
        certificate: InfeasibilityCertificate | None = None
        if primal_infeas_cert is not None:
            certificate = InfeasibilityCertificate(
                kind="infeasible",
                dual_witness=primal_infeas_cert,
            )
        elif dual_infeas_cert is not None:
            certificate = InfeasibilityCertificate(
                kind="unbounded",
                primal_witness=dual_infeas_cert,
            )
        if certificate is not None:
            result_status = (
                SolveStatus.INFEASIBLE
                if certificate.kind == "infeasible"
                else SolveStatus.UNBOUNDED
            )
        else:
            result_status = _legacy_solve_status(status)
        return SolveResult(
            solution=solution,
            status=result_status,
            message=message,
            solver="hsd",
            n_iterations=nits,
            objective=ObjectiveOutcome(
                value=objective_value,
                suboptimality=suboptimality,
                dual_value=dual_value,
            ),
            duals=_duals_from(equality_mults, inequality_mults),
            diagnostics=HsdDiagnostics(
                duality_gaps=tuple(gap_history),
                tau_history=tuple(tau_history),
                kappa_history=tuple(kappa_history),
            ),
            certificate=certificate,
        )


class _HsdEmbedding:
    """Homogeneous self-dual embedding of a linear conic program.

    Holds the embedded iterate (x, y, τ, s, κ) for the program
       minimize c^T x   subject to   A x = b,   x ∈ K,
    and computes what the ``HsdSolver`` loop needs at each iterate: residuals, the
    complementarity gap, the centering right-hand sides, the Newton step, the step
    length, and infeasibility certificates.

    Following (Andersen, Roos, and Terlaky, 2003), the embedding seeks (x, y, τ, s, κ)
    with
       A x - b τ = 0,
       -A^T y + c τ - s = 0,
       b^T y - c^T x - κ = 0,
       x ∈ K,   s ∈ K,   τ ≥ 0,   κ ≥ 0,
    where s lies in K because each symmetric cone is self-dual. The system is
    homogeneous, and the interior-point method seeks a solution with τ κ = 0. When τ is
    positive there,
       x / τ   and   (y / τ, s / τ)
    are primal and dual optimal; when τ is zero and κ positive, y or x is a certificate
    of infeasibility or unboundedness.

    The starting point (``initial_iterate``) is strictly inside the cones but does not
    in general satisfy the linear equations; a Newton step of length α scales their
    residuals by 1 - α.

    Private to the package; ``second_order_cone_programs`` subclasses it with a
    structured kernel.

    Parameters
    ----------
     problem : Problem
        The program. Its objective must be a ``LinearObjective``, whose gradient is c,
        or the constructor raises ``ValueError``. Its equality constraints, if any, give
        (A, b), with p rows; without them p = 0. Its inequality layers are not read.
     cones : list[Cone]
        The cone blocks of K, in the order their coordinates appear in x and s. Their
        dimensions must sum to n = ``problem.dimension``, or the constructor raises
        ``ValueError``.

    References
    ----------
    Andersen, Erling D., Roos, Cornelis and Terlaky, Tamás, On Implementing a
    Primal-Dual Interior-Point Method for Conic Quadratic Optimization, Mathematical
    Programming 95, 2003.

    """

    _supports_quadratic: bool = False
    """Whether ``kkt_solve`` handles a quadratic objective's P."""

    def __init__(
        self,
        problem: Problem,
        cones: list[Cone],
        quadratic: scipy.sparse.csr_matrix | None = None,
    ) -> None:
        self._problem: Problem = problem
        self._cones: list[Cone] = cones
        # Validate cone dimensions sum to the problem dimension.
        cone_dim_sum = sum(c.dimension() for c in cones)
        if cone_dim_sum != problem.dimension:
            raise ValueError(
                f"Sum of cone dimensions ({cone_dim_sum}) must equal "
                f"problem.dimension ({problem.dimension})."
            )
        # Cache slice indices for per-cone block access.
        self._cone_slices: list[slice] = []
        offset = 0
        for cone in cones:
            d = cone.dimension()
            self._cone_slices.append(slice(offset, offset + d))
            offset += d
        # Cache the linear objective coefficient ``c``. HSD's canonical
        # form is ``min c^T x``; for non-linear ``Objective`` subclasses
        # this would need reformulation, deferred until a use case
        # arises. Using ``gradient(zeros)`` works for ``LinearObjective``
        # (returns ``c``) and would silently misuse ``QuadraticObjective``
        # at ``w = 0`` -- explicit subclass check pins the contract.
        # A QuadraticObjective (1/2) x^T P x + c^T x enters the embedding through P
        # (``_P``); only the sparse nonnegative-orthant embedding solves with it.
        self._P: scipy.sparse.csr_matrix | None = None
        if quadratic is not None and quadratic.nnz:
            if not isinstance(problem.obj, LinearObjective):
                raise ValueError(
                    "A quadratic term is added to a LinearObjective's c; got "
                    f"{type(problem.obj).__name__}."
                )
            if not self._supports_quadratic:
                raise ValueError(
                    f"{type(self).__name__} does not support a quadratic objective."
                )
            self._P = scipy.sparse.csr_matrix(quadratic, dtype=np.float64)
        elif isinstance(problem.obj, QuadraticObjective):
            self._P = quadratic_matrix(problem.obj.hessian_contribution(np.zeros(0)))
            if self._P.nnz == 0:
                self._P = None
            if not self._supports_quadratic:
                raise ValueError(
                    f"{type(self).__name__} requires a LinearObjective; a "
                    "QuadraticObjective needs every cone to be Nonneg, where "
                    "HsdSolver uses the sparse nonnegative-orthant embedding."
                )
        elif not isinstance(problem.obj, LinearObjective):
            raise ValueError(
                "HSD requires a LinearObjective or a QuadraticObjective; got "
                f"{type(problem.obj).__name__}."
            )
        self._c: npt.NDArray[np.float64] = np.asarray(
            problem.obj.gradient(np.zeros(problem.dimension)),
            dtype=np.float64,
        )
        # Cache equality system (A, b) or empty placeholders.
        if problem.eq is not None:
            self._A: Any = self._store_equality_matrix(problem.eq.A)
            self._b: npt.NDArray[np.float64] = np.asarray(
                problem.eq.b, dtype=np.float64
            )
        else:
            self._A = np.zeros((0, problem.dimension), dtype=np.float64)
            self._b = np.zeros(0, dtype=np.float64)
        self._num_eq: int = self._A.shape[0]
        # Embedded state populated by ``initial_iterate``.
        self._x: npt.NDArray[np.float64] | None = None
        self._y: npt.NDArray[np.float64] | None = None
        self._tau: float | None = None
        self._s: npt.NDArray[np.float64] | None = None
        self._kappa: float | None = None
        # Incremented whenever the iterate moves; keys per-iterate caches such as
        # the factored reduced system, which the Mehrotra predictor and corrector
        # share.
        self._version: int = 0
        self._kkt_cache: tuple[Any, ...] | None = None

    def _store_equality_matrix(self, A: Any) -> Any:
        """Return the equality matrix in the form this embedding computes with.

        The dense embedding forms its normal equations from dense column blocks, so it
        densifies a sparse A (``np.asarray`` alone would wrap a scipy sparse matrix in
        a 0-d object array). A subclass that keeps A sparse overrides this.

        Parameters
        ----------
         A : Any
            The equality matrix from the problem, dense or scipy sparse, of shape
            (p, n).

        Returns
        -------
         A : Any
            A dense float64 array of shape (p, n).

        """
        if scipy.sparse.issparse(A):
            return np.asarray(A.toarray(), dtype=np.float64)
        return np.asarray(A, dtype=np.float64)

    def initial_iterate(self) -> None:
        """Set the iterate to the canonical strictly interior starting point.

        Sets
           x = s = e_K,   y = 0,   τ = κ = 1,
        where e_K concatenates the cones' interior points and y has length p. Starting s
        at e_K is valid because each symmetric cone is self-dual, so e_K is interior to
        the dual cone too.

        """
        x = np.concatenate([cone.interior_point() for cone in self._cones]).astype(
            np.float64, copy=False
        )
        self._x = x
        self._s = x.copy()
        self._y = np.zeros(self._num_eq, dtype=np.float64)
        self._tau = 1.0
        self._kappa = 1.0
        self._version += 1

    def residuals(
        self,
    ) -> tuple[
        npt.NDArray[np.float64],  # r_p (primal residual)
        npt.NDArray[np.float64],  # r_d (dual residual)
        float,  # r_g (gap residual)
        npt.NDArray[np.float64],  # r_xs (cone complementarity residual)
        float,  # r_tk (\tau \kappa residual)
    ]:
        """Compute the residuals of the embedded system at the current iterate.

        Uses the signs
           r_p  = b τ - A x,
           r_d  = A^T y + s - c τ,
           r_g  = c^T x - b^T y + κ,
           r_xs = x ∘ s   (per cone block),
           r_tk = τ κ.
        The first three vanish when the linear equations hold, and the last two at a
        complementary solution.

        Returns
        -------
         r_p : npt.NDArray[np.float64]
            Primal residual, of length p.
         r_d : npt.NDArray[np.float64]
            Dual residual, of length n.
         r_g : float
            Gap residual.
         r_xs : npt.NDArray[np.float64]
            Per-block Jordan products x ∘ s, of length n.
         r_tk : float
            Homogenizing complementarity τ κ.

        Raises
        ------
         RuntimeError
            When ``initial_iterate`` has not been called.

        """
        if self._x is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        # mypy narrowing: re-bind to local names that are non-Optional.
        x = self._x
        s = self._s
        y = self._y
        tau = self._tau
        kappa = self._kappa
        assert s is not None and y is not None and tau is not None and kappa is not None
        r_p = -self._A @ x + self._b * tau
        r_d = self._A.T @ y + s - self._c * tau
        r_g = -float(self._b @ y) + float(self._c @ x) + kappa
        if self._P is not None:
            Px = np.asarray(self._P @ x).ravel()
            r_d = r_d - Px
            r_g += float(x @ Px) / tau
        # Per-cone Jordan products, stacked back into the embedding-space layout.
        r_xs = np.empty_like(x)
        for cone, sl in zip(self._cones, self._cone_slices, strict=False):
            r_xs[sl] = cone.jordan_product(x[sl], s[sl])
        r_tk = tau * kappa
        return r_p, r_d, r_g, r_xs, r_tk

    def kkt_solve(
        self,
        rhs_p: npt.NDArray[np.float64],
        rhs_d: npt.NDArray[np.float64],
        rhs_g: float,
        rhs_xs: npt.NDArray[np.float64],
        rhs_tk: float,
    ) -> tuple[
        npt.NDArray[np.float64],  # \Delta x
        npt.NDArray[np.float64],  # \Delta y
        float,  # \Delta \tau
        npt.NDArray[np.float64],  # \Delta s
        float,  # \Delta \kappa
    ]:
        """Solve the embedded Newton system by reduction to normal equations.

        Solves
           (I)    A Δx - b Δτ           = rhs_p,
           (II)   -A^T Δy - Δs + c Δτ   = rhs_d,
           (III)  b^T Δy - c^T Δx - Δκ  = rhs_g,
           (IV)   W^{-2} Δx + Δs        = rhs_xs,
           (V)    κ Δτ + τ Δκ           = rhs_tk,
        where W is the block-diagonal Nesterov-Todd scaling at the current (x, s), with
        W^2 s = x. Equation (IV) is the scaled linearized complementarity condition, and
        ``compute_centering_rhs`` builds its right-hand side. The step is returned, not
        applied.

        Parameters
        ----------
         rhs_p : npt.NDArray[np.float64]
            Right-hand side of (I), of length p.
         rhs_d : npt.NDArray[np.float64]
            Right-hand side of (II), of length n.
         rhs_g : float
            Right-hand side of (III).
         rhs_xs : npt.NDArray[np.float64]
            Right-hand side of (IV), of length n.
         rhs_tk : float
            Right-hand side of (V).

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
            Propagated from ``Cone.prepare_w_squared`` when x or s is not strictly
            inside its cone.
         np.linalg.LinAlgError
            When M is singular or the bordered system's pivot vanishes.

        Notes
        -----
        Equations (II), (V) and (IV) give
           Δs = -A^T Δy + c Δτ - rhs_d,
           Δκ = (rhs_tk - κ Δτ) / τ,
           Δx = W^2 (A^T Δy - c Δτ + rhs_d + rhs_xs).
        Substituting into (I) and (III) leaves the (p + 1) × (p + 1) system
           [ M     -u ] [ Δy ]   [ rhs_p - A W^2 (rhs_d + rhs_xs)               ]
           [ v^T    ω ] [ Δτ ] = [ rhs_g + c^T W^2 (rhs_d + rhs_xs) + rhs_tk / τ ]
        with
           M = A W^2 A^T,       u = A W^2 c + b,
           v = b - A W^2 c,     ω = c^T W^2 c + κ / τ
        The homogenizing row and column make the system nonsymmetric, and it is not
        factored as a whole: ``_factor_reduced`` factors M alone and forms
        z_2 = M^{-1} u and x_2 = W^2 (A^T z_2 - c) once per iterate. Each solve then
        forms, with r = rhs_d + rhs_xs,
           z_1 = M^{-1} (rhs_p - A W^2 r),   x_1 = W^2 (A^T z_1 + r),
           Δτ = (rhs_g + rhs_tk / τ + c^T x_1 - b^T z_1) / pivot,
           Δy = z_1 + Δτ z_2,   Δx = x_1 + Δτ x_2.
        The numerator equals the eliminated rhs_tau - v^T z_1, and the pivot equals
        ω + v^T z_2, but both are formed from vectors before any inner product: in
        the textbook form ω and v^T z_2 grow like W^2 near the boundary and cancel,
        and the LU of the bordered matrix turned singular before convergence
        (issue #104). Each cone contributes its blocks of M and A W^2 c through
        ``Cone.accumulate_normal_equations``, and products W^2 v go through
        ``Cone.apply_w_squared``, so W^2 is never formed densely. Assembling M costs
        O(p^2 n), the dense solve O(p^3), and the remaining products O(p n).

        """
        if self._x is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        x = self._x
        s = self._s
        tau = self._tau
        kappa = self._kappa
        assert s is not None and tau is not None and kappa is not None

        p = self._num_eq
        A = self._A
        c = self._c

        # The NT factors and the factored reduced system depend only on the
        # iterate, so they are computed once per iterate and reused by every
        # solve at it: the Mehrotra predictor and corrector share them.
        cache = self._kkt_cache
        if cache is None or cache[0] != self._version:
            nt_factors = [
                cone.prepare_w_squared(x[sl], s[sl])
                for cone, sl in zip(self._cones, self._cone_slices, strict=False)
            ]
            cache = (self._version, nt_factors, *self._factor_reduced(nt_factors))
            self._kkt_cache = cache
        _, nt_factors, lu, z2, x2, pivot = cache

        # Eliminate the border by hand (see Notes): z_1 = M^{-1} (rhs_p - A W^2 r),
        # x_1 = W^2 (A^T z_1 + r), then Δτ from these vectors and the pivot.
        p_term = rhs_d + rhs_xs  # (n,)
        if p > 0:
            Wp = self._apply_w_squared(nt_factors, p_term)
            z1 = np.asarray(
                scipy.linalg.lu_solve(lu, rhs_p - A @ Wp, check_finite=False),
                dtype=np.float64,
            )
        else:
            z1 = np.zeros(0, dtype=np.float64)
        x1 = self._apply_w_squared(nt_factors, A.T @ z1 + p_term)
        delta_tau = (rhs_g + rhs_tk / tau + float(c @ x1) - float(self._b @ z1)) / pivot
        delta_y = z1 + delta_tau * z2
        delta_x = x1 + delta_tau * x2
        delta_s = -A.T @ delta_y + c * delta_tau - rhs_d
        delta_kappa = (rhs_tk - kappa * delta_tau) / tau

        return delta_x, delta_y, delta_tau, delta_s, delta_kappa

    def _apply_w_squared(
        self, nt_factors: list[Any], v: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Multiply a vector by the block-diagonal W^2 at the iterate.

        Parameters
        ----------
         nt_factors : list[Any]
            Each cone's ``prepare_w_squared`` factors at the iterate.
         v : npt.NDArray[np.float64]
            Vector of length n to multiply.

        Returns
        -------
         W2v : npt.NDArray[np.float64]
            The product W^2 v, of length n.

        """
        out = np.empty_like(v)
        for cone, sl, nt in zip(
            self._cones, self._cone_slices, nt_factors, strict=False
        ):
            out[sl] = cone.apply_w_squared(nt, v[sl])
        return out

    def _factor_reduced(self, nt_factors: list[Any]) -> tuple[
        Any,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float,
    ]:
        """Factor M and eliminate the border of ``kkt_solve``'s reduced system.

        LU-factors M = A W^2 A^T, assembled from the cones'
        ``accumulate_normal_equations`` (with a rounding-level shift δ I when the
        plain LU is exactly singular), and solves it once with the border column
        u = A W^2 c + b:
           z_2 = M^{-1} u,   x_2 = W^2 (A^T z_2 - c),
        so that a step is Δy = z_1 + Δτ z_2 and Δx = x_1 + Δτ x_2. The Schur pivot of
        the bordered system is ω + v^T z_2, with ω = c^T W^2 c + κ / τ and
        v = b - A W^2 c. Near the boundary both terms grow like W^2 and cancel, so it
        is computed instead from the identity
           b^T z_2 = x_2^T W^{-2} x_2 + c^T x_2 + (b - A x_2)^T z_2
        (A x_2 = b up to the accuracy of z_2) as
           κ / τ + x_2^T W^{-2} x_2 + (b - A x_2)^T z_2,
        where x_2^T W^{-2} x_2 = x_2^T (A^T z_2 - c) is a W^2-norm and the last term
        is a small residual that keeps the pivot consistent with the computed z_2.
        This is the LP case of the sparse embedding's pivot.

        Parameters
        ----------
         nt_factors : list[Any]
            Each cone's ``prepare_w_squared`` factors at the iterate.

        Returns
        -------
         lu : Any
            The LU factorization of M (``scipy.linalg.lu_factor``), or None when
            p = 0.
         z2 : npt.NDArray[np.float64]
            M^{-1} u, of length p.
         x2 : npt.NDArray[np.float64]
            W^2 (A^T z_2 - c), of length n.
         pivot : float
            The Schur pivot of the bordered system.

        Raises
        ------
         np.linalg.LinAlgError
            When M is not finite or exactly singular, or the pivot is not finite or
            zero.

        """
        tau = self._tau
        kappa = self._kappa
        assert tau is not None and kappa is not None
        p = self._num_eq
        A = self._A
        b = self._b
        c = self._c
        lu: Any = None
        z2 = np.zeros(0, dtype=np.float64)
        if p > 0:
            M = np.zeros((p, p), dtype=np.float64)
            AW2c = np.zeros(p, dtype=np.float64)
            for cone, sl, nt in zip(
                self._cones, self._cone_slices, nt_factors, strict=False
            ):
                M_b, AW2c_b, _ = cone.accumulate_normal_equations(nt, A[:, sl], c[sl])
                M += M_b
                AW2c += AW2c_b
            if not (np.all(np.isfinite(M)) and np.all(np.isfinite(AW2c))):
                raise np.linalg.LinAlgError("HSD normal equations are not finite.")
            with warnings.catch_warnings():
                # Exact singularity is handled below; SciPy's warning would only
                # duplicate it.
                warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
                lu = scipy.linalg.lu_factor(M, check_finite=False)
                if np.any(np.diag(lu[0]) == 0.0):
                    # Near a solution of a problem without a strict interior (opposed
                    # rows forcing slacks to zero), M's smallest true eigenvalue
                    # falls below its rounding error, about n ε ‖M‖, and the LU can
                    # hit an exact zero. The direction it loses moves Δx only through
                    # vanishing W^2 weights, so M + δ I with δ at that rounding level
                    # gives a usable step; the pivot's residual term keeps Δτ
                    # consistent with the perturbed z_2.
                    delta = A.shape[1] * np.finfo(np.float64).eps
                    delta *= float(np.max(np.abs(np.diag(M))))
                    lu = scipy.linalg.lu_factor(
                        M + delta * np.eye(p), check_finite=False
                    )
            if np.any(np.diag(lu[0]) == 0.0):
                raise np.linalg.LinAlgError("HSD normal equations are singular.")
            z2 = np.asarray(
                scipy.linalg.lu_solve(lu, AW2c + b, check_finite=False),
                dtype=np.float64,
            )
        ATz2_c = A.T @ z2 - c
        x2 = self._apply_w_squared(nt_factors, ATz2_c)
        pivot = kappa / tau + float(x2 @ ATz2_c)
        if p > 0:
            pivot += float((b - A @ x2) @ z2)
        if not np.isfinite(pivot) or pivot == 0.0:
            raise np.linalg.LinAlgError(
                f"HSD bordered system is singular (pivot {pivot!r})."
            )
        return lu, z2, x2, pivot

    def quadratic_form(self) -> float:
        """Return x^T P x at the embedded iterate, 0 without a quadratic objective.

        Returns
        -------
         xPx : float
            The quadratic form.

        """
        if self._P is None or self._x is None:
            return 0.0
        return float(self._x @ (self._P @ self._x))

    def complementarity_gap(self) -> float:
        """Compute the normalized complementarity gap μ at the current iterate.

        Computes
           μ = (∑_b x_b^T s_b + τ κ) / (n + 1),
        where the sum runs over the cone blocks; the extra 1 in the denominator counts
        the homogenizing pair. μ goes to zero as the iterate approaches a complementary
        solution.

        Returns
        -------
         mu : float
            The normalized gap.

        Raises
        ------
         RuntimeError
            When ``initial_iterate`` has not been called.

        """
        if self._x is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        x = self._x
        s = self._s
        tau = self._tau
        kappa = self._kappa
        assert s is not None and tau is not None and kappa is not None

        cone_sum = 0.0
        for sl in self._cone_slices:
            cone_sum += float(np.dot(x[sl], s[sl]))
        return (cone_sum + tau * kappa) / (self._problem.dimension + 1)

    def compute_centering_rhs(
        self,
        sigma: float,
        mu: float,
        delta_x_aff: npt.NDArray[np.float64] | None = None,
        delta_s_aff: npt.NDArray[np.float64] | None = None,
        delta_tau_aff: float | None = None,
        delta_kappa_aff: float | None = None,
    ) -> tuple[npt.NDArray[np.float64], float]:
        """Build the centering right-hand sides for the complementarity equations.

        Returns rhs_xs for equation (IV) of ``kkt_solve`` and rhs_tk for equation (V).
        For each cone block, with the Nesterov-Todd scaling W at (x_b, s_b) and the
        scaled point
           v = (W^{-1} x_b + W s_b) / 2,
        which equals W s_b = W^{-1} x_b since W^2 s_b = x_b, it forms the target
           t = σ μ e - v ∘ v
        and returns
           rhs_xs = W^{-1} L(v)^{-1} t,
        where e is the block's ``interior_point`` and L(v) its arrow operator, inverted
        by ``solve_jordan_arrow``. For the homogenizing pair it returns
           rhs_tk = σ μ - τ κ.

        Without affine deltas (and σ = 0) these are the right-hand sides of the
        Mehrotra predictor. With all four affine deltas they are the corrector's: t
        gains the second-order term of the scaled complementarity along the affine
        step,
           -(W^{-1} Δx_aff) ∘ (W Δs_aff),
        and rhs_tk gains -Δτ_aff Δκ_aff. The four must be given together, since a
        partial set would silently drop terms.

        Parameters
        ----------
         sigma : float
            Centering parameter σ.
         mu : float
            Complementarity gap at the current iterate.
         delta_x_aff : npt.NDArray[np.float64] | None
            Affine step Δx_aff, of length n, or ``None`` for pure centering.
         delta_s_aff : npt.NDArray[np.float64] | None
            Affine step Δs_aff, of length n, or ``None``.
         delta_tau_aff : float | None
            Affine step Δτ_aff, or ``None``.
         delta_kappa_aff : float | None
            Affine step Δκ_aff, or ``None``.

        Returns
        -------
         rhs_xs : npt.NDArray[np.float64]
            Right-hand side of equation (IV), of length n.
         rhs_tk : float
            Right-hand side of equation (V).

        Raises
        ------
         RuntimeError
            When ``initial_iterate`` has not been called.
         ValueError
            When some, but not all, of the affine deltas are given.
         ConeBoundaryError
            Propagated from ``Cone.nt_scaling`` when x or s is not strictly inside its
            cone.

        Notes
        -----
        This is Newton's linearization of the scaled complementarity
        (W^{-1} x) ∘ (W s) = σ μ e: since W^{-1} x = W s = v,
           v ∘ (W^{-1} Δx + W Δs) = σ μ e - v ∘ v,
        and multiplying L(v)^{-1} through by W^{-1} gives equation (IV). On an
        orthant block it reads s ∘ Δx + x ∘ Δs = σ μ e - x ∘ s, like equation (V)
        for τ κ. Releases before issue #94 doubled this right-hand side, which aimed
        each product x_i s_i at 2 σ μ - x_i s_i rather than σ μ, and took about a
        quarter more iterations.

        """
        if self._x is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        x = self._x
        s = self._s
        tau = self._tau
        kappa = self._kappa
        assert s is not None and tau is not None and kappa is not None

        # All four affine deltas must be passed together (Mehrotra corrector)
        # or all left as ``None`` (predictor / pure centering). Mixing produces
        # a silently inconsistent corrector RHS: omitting any one defaults its
        # contribution to ``0``, which is mathematically wrong, not a no-op.
        aff_args = (delta_x_aff, delta_s_aff, delta_tau_aff, delta_kappa_aff)
        provided = [arg is not None for arg in aff_args]
        if any(provided) and not all(provided):
            missing = [
                name
                for name, ok in zip(
                    (
                        "delta_x_aff",
                        "delta_s_aff",
                        "delta_tau_aff",
                        "delta_kappa_aff",
                    ),
                    provided,
                    strict=False,
                )
                if not ok
            ]
            raise ValueError(
                "Mehrotra corrector requires all four affine deltas; "
                f"missing: {missing}."
            )
        use_mehrotra = all(provided)

        rhs_xs = np.empty(self._problem.dimension, dtype=np.float64)
        for cone, sl in zip(self._cones, self._cone_slices, strict=False):
            x_b = x[sl]
            s_b = s[sl]
            scaling = cone.nt_scaling(x_b, s_b)
            v_b = 0.5 * (scaling.apply_W_inv(x_b) + scaling.apply_W(s_b))
            v_jordan_v = cone.jordan_product(v_b, v_b)
            e_b = cone.interior_point()
            target = sigma * mu * e_b - v_jordan_v
            if use_mehrotra:
                assert delta_x_aff is not None and delta_s_aff is not None
                # The second-order term of (W^{-1} x) ∘ (W s) along the affine
                # step: (W^{-1} Δx_aff) ∘ (W Δs_aff), Δx_aff ∘ Δs_aff on an orthant.
                target = target - cone.jordan_product(
                    scaling.apply_W_inv(delta_x_aff[sl]),
                    scaling.apply_W(delta_s_aff[sl]),
                )
            inner = cone.solve_jordan_arrow(v_b, target)
            rhs_xs[sl] = scaling.apply_W_inv(inner)
        rhs_tk = sigma * mu - tau * kappa
        if use_mehrotra:
            assert delta_tau_aff is not None and delta_kappa_aff is not None
            rhs_tk = rhs_tk - delta_tau_aff * delta_kappa_aff
        return rhs_xs, rhs_tk

    def predicted_mu(
        self,
        alpha: float,
        delta_x: npt.NDArray[np.float64],
        delta_s: npt.NDArray[np.float64],
        delta_tau: float,
        delta_kappa: float,
    ) -> float:
        """Compute the complementarity gap a step would produce, without taking it.

        Evaluates the formula of ``complementarity_gap`` at
           (x + α Δx, s + α Δs, τ + α Δτ, κ + α Δκ).
        It supports Mehrotra's adaptive centering rule σ = (μ_aff / μ)^3, with μ_aff the
        gap after the affine step (``HsdSolver._take_newton_step``).

        Parameters
        ----------
         alpha : float
            Step length α.
         delta_x : npt.NDArray[np.float64]
            Step Δx, of length n.
         delta_s : npt.NDArray[np.float64]
            Step Δs, of length n.
         delta_tau : float
            Step Δτ.
         delta_kappa : float
            Step Δκ.

        Returns
        -------
         mu_new : float
            The normalized gap at the stepped iterate.

        Raises
        ------
         RuntimeError
            When ``initial_iterate`` has not been called.

        """
        if self._x is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        x = self._x
        s = self._s
        tau = self._tau
        kappa = self._kappa
        assert s is not None and tau is not None and kappa is not None

        cone_sum = 0.0
        for sl in self._cone_slices:
            x_new = x[sl] + alpha * delta_x[sl]
            s_new = s[sl] + alpha * delta_s[sl]
            cone_sum += float(np.dot(x_new, s_new))
        tau_new = tau + alpha * delta_tau
        kappa_new = kappa + alpha * delta_kappa
        return (cone_sum + tau_new * kappa_new) / (self._problem.dimension + 1)

    def compute_step_length(
        self,
        delta_x: npt.NDArray[np.float64],
        delta_s: npt.NDArray[np.float64],
        delta_tau: float,
        delta_kappa: float,
        damping: float = 0.99,
    ) -> float:
        """Find a step length that keeps the iterate strictly inside the cones.

        Takes the largest α ≤ 1 that keeps every x and s block in its closed cone
        (``Cone.step_to_boundary``) and keeps τ + α Δτ ≥ 0 and κ + α Δκ ≥ 0, then scales
        it by ``damping`` so that the next iterate stays strictly interior. The
        Mehrotra predictor asks for the undamped length (``damping=1``) to predict
        the gap.

        Parameters
        ----------
         delta_x : npt.NDArray[np.float64]
            Step Δx, of length n.
         delta_s : npt.NDArray[np.float64]
            Step Δs, of length n.
         delta_tau : float
            Step Δτ.
         delta_kappa : float
            Step Δκ.
         damping : float
            Fraction of the boundary step to take.

        Returns
        -------
         alpha : float
            The damped step length, in [0, damping].

        Raises
        ------
         RuntimeError
            When ``initial_iterate`` has not been called.
         ValueError
            Propagated from ``Cone.step_to_boundary`` on a shape mismatch.

        """
        if self._x is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        x = self._x
        s = self._s
        tau = self._tau
        kappa = self._kappa
        assert s is not None and tau is not None and kappa is not None

        alpha = 1.0
        for cone, sl in zip(self._cones, self._cone_slices, strict=False):
            alpha = min(alpha, cone.step_to_boundary(x[sl], delta_x[sl]))
            alpha = min(alpha, cone.step_to_boundary(s[sl], delta_s[sl]))
        if delta_tau < 0.0:
            alpha = min(alpha, -tau / delta_tau)
        if delta_kappa < 0.0:
            alpha = min(alpha, -kappa / delta_kappa)
        return damping * alpha

    def detect_infeasibility(
        self,
        ratio_threshold: float = 0.9,
        cert_eps: float = 1e-8,
        verify_tol: float | None = None,
    ) -> tuple[
        npt.NDArray[np.float64] | None,
        npt.NDArray[np.float64] | None,
        str,
    ]:
        """Look for an infeasibility or unboundedness certificate in the iterate.

        At a solution of the embedding τ κ = 0. When τ > 0 the program has a solution;
        when τ collapses while κ stays positive, the iterate is a certificate. The test
        uses the ratio κ / (τ + κ), near 0 at an optimum and near 1 at a certificate.
        When the ratio exceeds ``ratio_threshold``:
        - b^T y > ``cert_eps`` makes y a certificate of primal infeasibility. As
          τ → 0 the dual equation gives A^T y + s = 0 with s ∈ K, so any feasible x
          would give b^T y = x^T A^T y = -x^T s ≤ 0.
        - Otherwise, c^T x < -``cert_eps`` makes x a certificate of dual
          infeasibility (the program is unbounded if feasible). As τ → 0, A x = 0
          with x ∈ K, so x is a recession direction along which the objective
          decreases.
        The equations hold only asymptotically. With ``verify_tol`` they are also
        checked, scaled by the certificate's own margin:
           ‖A^T y + s‖ ≤ verify_tol b^T y      (primal infeasibility),
           ‖A x‖ ≤ verify_tol (-c^T x)          (dual infeasibility),
        so a candidate that passes the sign test while the equations are far from
        holding (τ and κ shrinking together on a feasible program) is not reported.
        Without it only the ratio and the sign tests are checked.

        Parameters
        ----------
         ratio_threshold : float
            Threshold on κ / (τ + κ) above which τ is treated as collapsed.
         cert_eps : float
            Margin for the sign tests on b^T y and c^T x.
         verify_tol : float | None
            Tolerance for the equation checks above; ``None`` skips them.

        Returns
        -------
         primal_cert : npt.NDArray[np.float64] | None
            A copy of y, of length p, when it certifies primal infeasibility; otherwise
            ``None``.
         dual_cert : npt.NDArray[np.float64] | None
            A copy of x, of length n, when it certifies dual infeasibility; otherwise
            ``None``. At most one of the two certificates is returned.
         message : str
            Description of the finding: empty when the ratio is at most
            ``ratio_threshold``, and a diagnostic without a certificate when the ratio
            is high but neither sign test passes.

        Raises
        ------
         RuntimeError
            When ``initial_iterate`` has not been called.

        """
        if self._x is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        x = self._x
        y = self._y
        s = self._s
        tau = self._tau
        kappa = self._kappa
        assert y is not None and s is not None and tau is not None and kappa is not None

        ratio = kappa / (tau + kappa + 1e-300)
        if ratio <= ratio_threshold:
            return None, None, ""

        b_dot_y = float(self._b @ y)
        c_dot_x = float(self._c @ x)
        primal_ok = b_dot_y > cert_eps and (
            verify_tol is None
            or float(np.linalg.norm(self._A.T @ y + s)) <= verify_tol * b_dot_y
        )
        dual_ok = c_dot_x < -cert_eps and (
            verify_tol is None
            or float(np.linalg.norm(self._A @ x)) <= verify_tol * (-c_dot_x)
        )
        if dual_ok and self._P is not None:
            # A recession direction of a QP must also leave the quadratic flat.
            Px_norm = float(np.linalg.norm(self._P @ x))
            dual_ok = Px_norm <= (verify_tol or cert_eps) * (-c_dot_x)
        if primal_ok:
            return (
                y.copy(),
                None,
                f"HSD detected primal infeasibility (kappa/(tau+kappa)"
                f"={ratio:.3f} > {ratio_threshold}, b^T y={b_dot_y:.3e} > 0). "
                "y stored in primal_infeasibility_certificate.",
            )
        if dual_ok:
            return (
                None,
                x.copy(),
                f"HSD detected dual infeasibility / primal unboundedness "
                f"(kappa/(tau+kappa)={ratio:.3f} > {ratio_threshold}, "
                f"c^T x={c_dot_x:.3e} < 0). x stored in "
                "dual_infeasibility_certificate.",
            )
        return (
            None,
            None,
            f"HSD found tau-collapse direction "
            f"(kappa/(tau+kappa)={ratio:.3f}) but neither y nor x is a certificate "
            f"(b^T y={b_dot_y:.3e}, c^T x={c_dot_x:.3e}"
            + ("" if verify_tol is None else f", equations checked to {verify_tol:.1e}")
            + "). Problem likely marginally infeasible; no certificate populated.",
        )

    def snapshot(self) -> tuple[Any, ...]:
        """Return a copy of the embedded iterate, for ``restore``.

        Returns
        -------
         state : tuple[Any, ...]
            Copies of (x, y, τ, s, κ).

        Raises
        ------
         RuntimeError
            When ``initial_iterate`` has not been called.

        """
        if self._x is None or self._y is None or self._s is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        return (self._x.copy(), self._y.copy(), self._tau, self._s.copy(), self._kappa)

    def restore(self, state: tuple[Any, ...]) -> None:
        """Set the embedded iterate to one returned by ``snapshot``.

        Parameters
        ----------
         state : tuple[Any, ...]
            A state from ``snapshot``.

        """
        x, y, tau, s, kappa = state
        self._x, self._y, self._tau = x.copy(), y.copy(), tau
        self._s, self._kappa = s.copy(), kappa
        self._version += 1

    def advance_iterate(
        self,
        alpha: float,
        delta_x: npt.NDArray[np.float64],
        delta_y: npt.NDArray[np.float64],
        delta_tau: float,
        delta_s: npt.NDArray[np.float64],
        delta_kappa: float,
    ) -> None:
        """Advance the embedded iterate in place by α times a step.

        Parameters
        ----------
         alpha : float
            Step length α.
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

        """
        if self._x is None:
            raise RuntimeError(
                "Embedded state not initialized; call initial_iterate() first."
            )
        assert (
            self._s is not None
            and self._y is not None
            and self._tau is not None
            and self._kappa is not None
        )
        self._x += alpha * delta_x
        self._y += alpha * delta_y
        self._tau += alpha * delta_tau
        self._s += alpha * delta_s
        self._kappa += alpha * delta_kappa
        self._version += 1
