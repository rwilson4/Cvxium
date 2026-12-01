"""Standard form of a layered problem for ``HsdSolver``, and the map back.

``HsdSolver`` solves
   minimize (1/2) u^T P u + c^T u   subject to   A u = b,   u ≥ 0,
over the nonnegative orthant. ``_StandardForm`` writes a ``Problem`` built from layers,
   minimize f0(w)   subject to   G w ≤ h (its affine layers),   A_eq w = b_eq,
with f0 linear, quadratic or absent, in that form, and maps the solution, the
multipliers and any certificate back to w and to the problem's layers:
- The first ``BoundsConstraintLayer`` shifts the variables rather than adding rows:
  w_j = l_j + u_j with a finite lower bound, w_j = ub_j - u_j with only an upper bound,
  and w_j = u_j^+ - u_j^- when free. An upper bound beside a lower one becomes a row
  u_j + t_j = ub_j - l_j with its own slack. Shifting keeps P's support (the variables a
  quadratic objective couples) as small as the problem's: splitting every variable
  would double it, and the sparse embedding factors that support densely.
- Every other affine layer (``LinearInequalityConstraintLayer``,
  ``ImbalanceConstraintLayer``, further bounds layers) contributes rows
  G w + s = h with one slack each, in the layer's constraint order
  (``presolve._affine_form``).
- The equality constraint contributes rows A_eq w = b_eq without slacks.
With w = w0 + E u, the objective becomes
   (1/2) u^T (E^T P E) u + (E^T (c + P w0))^T u + c^T w0 + (1/2) w0^T P w0.
Each slack's dual slack is its row's multiplier λ_i = -y_i, a shifted column's dual
slack is its bound's multiplier, and ν = -y on the equality rows, which gives the
stationarity ∇f0 + G^T λ + A_eq^T ν = 0 the other solvers report.

"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import scipy.sparse

from ..problems.linear_constraints import BoundsConstraintLayer
from ..problems.objective import (
    LinearObjective,
    NegatedObjective,
    QuadraticObjective,
)
from ..problems.presolve import _affine_form
from ..problems.result import (
    Duals,
    InfeasibilityCertificate,
    ObjectiveOutcome,
    SolveStatus,
)

if TYPE_CHECKING:
    from ..linalg.systems import MatrixSystem
    from ..problems.problem import Problem
    from ..problems.result import SolveResult


_QUADRATIC_BLOCK: int = 1024
"""Columns per block when a quadratic objective's matrix is read by products."""


def quadratic_matrix(system: MatrixSystem) -> scipy.sparse.csr_matrix:
    """Return a quadratic objective's matrix P as a sparse matrix.

    Reads the structure of ``DenseSystem``, ``DiagonalSystem``, ``ZeroSystem`` and
    ``BlockDiagonalSystem`` directly, and otherwise multiplies the system against
    blocks of the identity, keeping only the nonzeros of each block, so that a
    structured P of order M never costs an M × M dense array.

    Parameters
    ----------
     system : MatrixSystem
        The objective's Hessian.

    Returns
    -------
     P : scipy.sparse.csr_matrix
        P, with explicit zeros removed.

    """
    # Imported here: ``hsd_solver`` imports this module.
    from ..linalg.systems import (
        BlockDiagonalSystem,
        DenseSystem,
        DiagonalSystem,
        ZeroSystem,
    )

    n = system.dimension
    if isinstance(system, ZeroSystem):
        return scipy.sparse.csr_matrix((n, n), dtype=np.float64)
    if isinstance(system, DiagonalSystem):
        P = scipy.sparse.diags(system.eta).tocsr()
    elif isinstance(system, DenseSystem):
        P = scipy.sparse.csr_matrix(system._matrix)
    elif isinstance(system, BlockDiagonalSystem):
        P = scipy.sparse.block_diag(
            [quadratic_matrix(block) for block in system._blocks], format="csr"
        )
    else:
        blocks = []
        for start in range(0, n, _QUADRATIC_BLOCK):
            stop = min(n, start + _QUADRATIC_BLOCK)
            identity = np.zeros((n, stop - start))
            identity[np.arange(start, stop), np.arange(stop - start)] = 1.0
            blocks.append(scipy.sparse.csc_matrix(system.multiply(identity)))
        P = scipy.sparse.csr_matrix(scipy.sparse.hstack(blocks))
    P.eliminate_zeros()
    return P


@dataclass(frozen=True, eq=False)
class _LayerRows:
    """Where one inequality layer's constraints went in the standard form.

    Fields
    ------
     size : int
        The layer's number of constraints.
     kind : npt.NDArray[np.int8]
        Per constraint: 0 for a row with a slack, 1 for a bound read off a shifted
        column's dual slack.
     index : npt.NDArray[np.intp]
        Per constraint: its standard-form row (kind 0) or column (kind 1).

    """

    size: int
    kind: npt.NDArray[np.int8]
    index: npt.NDArray[np.intp]


@dataclass(frozen=True, eq=False)
class _StandardForm:
    """A layered problem written in standard form, with the map back.

    Built by ``build``. Fields
    ------
     c : npt.NDArray[np.float64]
        Standard-form linear term, of length n.
     P : scipy.sparse.csr_matrix | None
        Standard-form quadratic term E^T P E, or ``None`` for a linear objective.
     A : scipy.sparse.csr_matrix
        Standard-form equality matrix, of shape (m, n).
     b : npt.NDArray[np.float64]
        Its right-hand side.
     E : scipy.sparse.csr_matrix
        The map u ↦ w - w0, of shape (M, n); zero on the slack columns.
     w0 : npt.NDArray[np.float64]
        The shift.
     constant : float
        The objective's constant term at the shift.
     layers : list[_LayerRows]
        For each inequality layer of the problem, where its constraints went.
     eq_rows : npt.NDArray[np.intp]
        The standard-form rows of the problem's equality constraints.
     feasibility : bool
        Whether the problem has no objective.

    """

    c: npt.NDArray[np.float64]
    P: scipy.sparse.csr_matrix | None
    A: scipy.sparse.csr_matrix
    b: npt.NDArray[np.float64]
    E: scipy.sparse.csr_matrix
    w0: npt.NDArray[np.float64]
    constant: float
    layers: list[_LayerRows]
    eq_rows: npt.NDArray[np.intp]
    feasibility: bool = False

    @staticmethod
    def build(problem: Problem) -> _StandardForm:
        """Write a layered problem in standard form.

        Parameters
        ----------
         problem : Problem
            The problem: a ``LinearObjective``, ``QuadraticObjective`` or none;
            affine inequality layers; and optionally equality constraints.

        Returns
        -------
         form : _StandardForm
            The standard form and its map back.

        Raises
        ------
         ValueError
            When the objective or an inequality layer is not one the standard form
            can express.

        """
        M = problem.dimension
        obj = problem.obj
        # A maximization carries -g (``NegatedObjective``): negate g's data.
        sign = 1.0
        while isinstance(obj, NegatedObjective):
            obj = obj._objective
            sign = -sign
        P_w: scipy.sparse.csr_matrix | None = None
        if obj is None:
            c_w = np.zeros(M)
        elif isinstance(obj, QuadraticObjective):
            c_w = sign * np.asarray(obj.c, dtype=np.float64)
            P_w = sign * quadratic_matrix(obj.hessian_contribution(np.zeros(M)))
            if P_w.nnz == 0:
                P_w = None
            elif sign < 0.0:
                raise ValueError(
                    "Maximizing a quadratic objective with a nonzero positive "
                    "semidefinite Hessian is not a convex problem."
                )
        elif isinstance(obj, LinearObjective):
            c_w = sign * np.asarray(obj.gradient(np.zeros(M)), dtype=np.float64)
        else:
            raise ValueError(
                "HsdSolver without cones accepts a LinearObjective, a "
                f"QuadraticObjective or no objective; got {type(obj).__name__}."
            )
        forms = []
        for layer in problem.ineq:
            form = _affine_form(layer, M)
            if form is None:
                raise ValueError(
                    "HsdSolver without cones accepts only affine inequality layers "
                    "(BoundsConstraintLayer, LinearInequalityConstraintLayer, "
                    f"ImbalanceConstraintLayer); got {type(layer).__name__}. Use "
                    "BarrierSolver or PrimalDualSolver for it."
                )
            forms.append(form)
        bounds_index = next(
            (
                k
                for k, layer in enumerate(problem.ineq)
                if isinstance(layer, BoundsConstraintLayer)
            ),
            None,
        )
        lower = np.full(M, -np.inf)
        upper = np.full(M, np.inf)
        if bounds_index is not None:
            bounds = problem.ineq[bounds_index]
            assert isinstance(bounds, BoundsConstraintLayer)
            lo, hi = bounds._bounded(M)
            if lo.size:
                lower[lo] = bounds._lb_array(M)[lo]
            if hi.size:
                upper[hi] = bounds._ub_array(M)[hi]
        has_lower = np.isfinite(lower)
        has_upper = np.isfinite(upper)
        free = ~has_lower & ~has_upper
        # Columns of u: one per bounded variable, two per free one.
        cols_per_var = np.where(free, 2, 1)
        first_col = np.concatenate([[0], np.cumsum(cols_per_var)[:-1]]).astype(np.intp)
        n_u = int(cols_per_var.sum())
        rows_E = np.concatenate([np.arange(M), np.flatnonzero(free)])
        cols_E = np.concatenate([first_col, first_col[free] + 1])
        coef = np.where(has_lower, 1.0, np.where(has_upper, -1.0, 1.0))
        vals_E = np.concatenate([coef, -np.ones(int(free.sum()))])
        w0 = np.where(has_lower, lower, np.where(has_upper, upper, 0.0))
        # Upper bounds beside a lower one become rows with a slack.
        boxed = np.flatnonzero(has_lower & has_upper)
        general = [(k, form) for k, form in enumerate(forms) if k != bounds_index]
        m_g = sum(int(form[0].shape[0]) for _, form in general)
        n_box = int(boxed.size)
        p_eq = 0 if problem.eq is None else int(problem.eq.A.shape[0])
        n = n_u + m_g + n_box
        E_u = scipy.sparse.csr_matrix(
            (vals_E, (rows_E, cols_E)), shape=(M, n_u), dtype=np.float64
        )
        E = scipy.sparse.hstack(
            [E_u, scipy.sparse.csr_matrix((M, m_g + n_box))], format="csr"
        )
        row_blocks = []
        rhs_blocks = []
        layers: list[_LayerRows | None] = [None] * len(forms)
        row = 0
        slack = n_u
        for k, (G, h) in general:
            m_k = int(G.shape[0])
            G_u = scipy.sparse.csr_matrix(G @ E_u)
            slack_block = scipy.sparse.csr_matrix(
                (np.ones(m_k), (np.arange(m_k), slack - n_u + np.arange(m_k))),
                shape=(m_k, m_g + n_box),
            )
            row_blocks.append(scipy.sparse.hstack([G_u, slack_block], format="csr"))
            rhs_blocks.append(h - G @ w0)
            layers[k] = _LayerRows(
                size=m_k,
                kind=np.zeros(m_k, dtype=np.int8),
                index=row + np.arange(m_k, dtype=np.intp),
            )
            row += m_k
            slack += m_k
        if n_box:
            box_rows = row + np.arange(n_box, dtype=np.intp)
            box_u = scipy.sparse.csr_matrix(
                (np.ones(n_box), (np.arange(n_box), first_col[boxed])),
                shape=(n_box, n_u),
            )
            box_slack = scipy.sparse.csr_matrix(
                (np.ones(n_box), (np.arange(n_box), m_g + np.arange(n_box))),
                shape=(n_box, m_g + n_box),
            )
            row_blocks.append(scipy.sparse.hstack([box_u, box_slack], format="csr"))
            rhs_blocks.append(upper[boxed] - lower[boxed])
            row += n_box
        if bounds_index is not None:
            # The bounds layer's constraints, in its order: lower bounds, then upper.
            lo = np.flatnonzero(has_lower)
            hi = np.flatnonzero(has_upper)
            box_row_of = np.full(M, -1, dtype=np.intp)
            if n_box:
                box_row_of[boxed] = box_rows
            kind_hi = np.where(has_lower[hi], 0, 1).astype(np.int8)
            index_hi = np.where(has_lower[hi], box_row_of[hi], first_col[hi])
            layers[bounds_index] = _LayerRows(
                size=int(lo.size + hi.size),
                kind=np.concatenate([np.ones(lo.size, dtype=np.int8), kind_hi]),
                index=np.concatenate([first_col[lo], index_hi]).astype(np.intp),
            )
        eq_rows = np.arange(row, row + p_eq, dtype=np.intp)
        if problem.eq is not None:
            A_eq = scipy.sparse.csr_matrix(problem.eq.A, dtype=np.float64)
            row_blocks.append(
                scipy.sparse.hstack(
                    [
                        scipy.sparse.csr_matrix(A_eq @ E_u),
                        scipy.sparse.csr_matrix((p_eq, m_g + n_box)),
                    ],
                    format="csr",
                )
            )
            rhs_blocks.append(np.asarray(problem.eq.b, dtype=np.float64) - A_eq @ w0)
        A = (
            scipy.sparse.vstack(row_blocks, format="csr")
            if row_blocks
            else scipy.sparse.csr_matrix((0, n))
        )
        b = np.concatenate(rhs_blocks) if rhs_blocks else np.zeros(0)
        grad0 = c_w if P_w is None else c_w + np.asarray(P_w @ w0).ravel()
        c = np.concatenate([np.asarray(E_u.T @ grad0).ravel(), np.zeros(m_g + n_box)])
        constant = float(c_w @ w0)
        P: scipy.sparse.csr_matrix | None = None
        if P_w is not None:
            constant += 0.5 * float(w0 @ (P_w @ w0))
            P = scipy.sparse.csr_matrix(E.T @ P_w @ E)
            P.eliminate_zeros()
        assert all(layer is not None for layer in layers)
        return _StandardForm(
            c=c,
            P=P,
            A=A,
            b=b,
            E=E,
            w0=w0,
            constant=constant,
            layers=[layer for layer in layers if layer is not None],
            eq_rows=eq_rows,
            feasibility=problem.obj is None,
        )

    def multipliers(
        self, y: npt.NDArray[np.float64], s: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Map standard-form multipliers to the layers' λ and the equality's ν.

        Parameters
        ----------
         y : npt.NDArray[np.float64]
            Standard-form equality multipliers, of length m.
         s : npt.NDArray[np.float64]
            Standard-form dual slacks, of length n.

        Returns
        -------
         lmbda : npt.NDArray[np.float64]
            The inequality multipliers, concatenated over the layers in their order.
         nu : npt.NDArray[np.float64]
            The equality multipliers.

        """
        parts = []
        for rows in self.layers:
            part = np.empty(rows.size)
            on_row = rows.kind == 0
            part[on_row] = -y[rows.index[on_row]]
            part[~on_row] = s[rows.index[~on_row]]
            parts.append(part)
        lmbda = np.concatenate(parts) if parts else np.zeros(0)
        return lmbda, -y[self.eq_rows]

    def restore(self, result: SolveResult) -> SolveResult:
        """Map a standard-form ``HsdSolver`` result back to the layered problem.

        The solution becomes w = w0 + E u; the multipliers become the layers' λ and
        the equality's ν (``multipliers``); the objective and dual values gain the
        constant term. An infeasibility certificate's ``dual_witness`` becomes the
        Farkas λ in the layers' order (the result's duals carry its λ and ν), and an
        unboundedness certificate's ``primal_witness`` the direction E u in w.

        Parameters
        ----------
         result : SolveResult
            The standard-form result.

        Returns
        -------
         result : SolveResult
            The result in the layered problem's terms; for a problem without an
            objective, a converged solve reports ``FEASIBLE`` and no objective, as
            the other solvers do.

        """
        u = np.asarray(result.solution, dtype=np.float64)
        y = (
            np.asarray(result.duals.equality_multipliers, dtype=np.float64)
            if result.duals is not None
            and result.duals.equality_multipliers is not None
            else np.zeros(self.A.shape[0])
        )
        s = (
            np.asarray(result.duals.inequality_multipliers, dtype=np.float64)
            if result.duals is not None
            and result.duals.inequality_multipliers is not None
            else np.zeros(self.A.shape[1])
        )
        lmbda, nu = self.multipliers(y, s)
        w = self.w0 + np.asarray(self.E @ u).ravel()
        objective = result.objective
        if objective is not None:
            objective = ObjectiveOutcome(
                value=objective.value + self.constant,
                suboptimality=objective.suboptimality,
                dual_value=(
                    None
                    if objective.dual_value is None
                    else objective.dual_value + self.constant
                ),
            )
        certificate = result.certificate
        if certificate is not None:
            if (
                certificate.kind == "infeasible"
                and certificate.dual_witness is not None
            ):
                cert_lmbda, cert_nu = self.multipliers(
                    np.asarray(certificate.dual_witness, dtype=np.float64),
                    -np.asarray(self.A.T @ certificate.dual_witness).ravel(),
                )
                # A Farkas multiplier must be nonnegative; the iterate's are to the
                # solve's tolerance, so the rounding-level negatives are clipped.
                cert_lmbda = np.maximum(cert_lmbda, 0.0)
                certificate = InfeasibilityCertificate(
                    kind="infeasible", dual_witness=cert_lmbda
                )
                lmbda, nu = cert_lmbda, cert_nu
            elif (
                certificate.kind == "unbounded"
                and certificate.primal_witness is not None
            ):
                certificate = InfeasibilityCertificate(
                    kind="unbounded",
                    primal_witness=np.asarray(
                        self.E @ certificate.primal_witness
                    ).ravel(),
                )
        duals = Duals(
            equality_multipliers=nu if nu.size else None,
            inequality_multipliers=lmbda if lmbda.size else None,
        )
        status = result.status
        if self.feasibility and status in (SolveStatus.OPTIMAL, SolveStatus.ACCEPTABLE):
            # As the other solvers report a feasibility solve (issue #54).
            status, objective = SolveStatus.FEASIBLE, None
        return replace(
            result,
            status=status,
            solution=w,
            objective=objective,
            duals=None if not (nu.size or lmbda.size) else duals,
            certificate=certificate,
        )
