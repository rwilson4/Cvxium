# Detecting Unbounded Problems

A minimization problem is *unbounded below* if, for every finite
objective level, some feasible point has a lower objective value.
For example, a model that rewards buying more of an asset may be
unbounded if the model omits a budget or capacity limit. When Cvxium
verifies a descending ray, it returns a result with status
`SolveStatus.UNBOUNDED` and a certificate that we can inspect.

## Solve a quadratic problem and inspect its ray

*Example 1.* Let $x=(x_1,x_2)$ and minimize
$-x_1 + x_2^2/2$ over $x_1,x_2\ge 0$ with $|x_2|\le 2$.
Increasing $x_1$ reduces the objective and leaves the quadratic term
and the norm constraint unchanged. We expect a certificate along
$d=(1,0)$.

```python
import numpy as np

from cvxium import (
    BarrierSolver,
    BoundsConstraintLayer,
    DiagonalSystem,
    NormConstraintLayer,
    PrimalDualSolver,
    Problem,
    QuadraticObjective,
    SolveStatus,
)

Q = DiagonalSystem(np.array([0.0, 1.0]))
c = np.array([-1.0, 0.0])
B = np.array([[0.0, 1.0]])
problem = Problem(
    obj=QuadraticObjective(c=c, hessian_contribution=Q),
    ineq=[
        BoundsConstraintLayer(lb=0.0, dimension=2),
        NormConstraintLayer(B=B, c=np.zeros(1), phi=2.0),
    ],
)

for solver in (BarrierSolver(), PrimalDualSolver()):
    result = solver.solve(problem, np.ones(2))
    assert result.status is SolveStatus.UNBOUNDED
    assert not result.succeeded

    certificate = result.certificate
    assert certificate is not None and certificate.kind == "unbounded"
    d = certificate.primal_witness
    assert d is not None
    np.testing.assert_array_equal(Q.multiply(d), np.zeros(2))
    np.testing.assert_array_equal(B @ d, np.zeros(1))
    assert np.all(d >= 0.0)
    assert np.dot(c, d) < 0.0
    assert problem.is_feasible(result.solution)
```

For these two solvers, `result.solution` is the iterate where Cvxium
found the ray. Its objective value describes that point, while the
infimum over the whole feasible set is $-\infty$. The useful output
for diagnosing the model is `certificate.primal_witness`. Its
coordinates show which variables can move together indefinitely.
Check `result.status` before using `result.solution` as an optimizer.
A dual value of `-inf` by itself means the reported dual bound provides
no finite lower bound.

## How Cvxium finds and verifies a ray

A *recession direction* $d$ preserves feasibility along $x+td$ for
every $t\ge 0$ from a feasible point $x$. To certify unboundedness,
Cvxium also needs the objective to tend to $-\infty$ along that ray.
It checks the model's structure over the entire ray. A negative
directional derivative at the current iterate could turn positive
farther along the direction.

| Model component | Ray check |
| --- | --- |
| Affine equality $Ax=b$ | $Ad=0$ |
| Affine inequality $Gx\le h$ | $Gd\le 0$. For example, $d_i\ge 0$ at a lower-bounded coordinate and $d_i=0$ at a coordinate with both bounds. |
| Norm bound $\lVert Bx-a\rVert_2\le r$ | $Bd=0$. The residual stays fixed. A squared-norm bound on all coordinates permits only $d=0$. |
| Linear objective $c^Tx$ | $c^Td<0$ proves descent to $-\infty$. |
| Convex quadratic objective $x^TQx/2+c^Tx$ | $Qd=0$ and $c^Td<0$. Any positive curvature along the ray eventually dominates the linear decrease. |

Lifted objectives and constraints apply their checks to the
coordinates they use. The solvers perform the checks in floating
point, where a computed direction never makes $Qd$ or $Bd$ exactly
zero. For the linear, quadratic and QCQ programs of the next section,
every candidate goes through the same verification as a ray found
through the dual (`verify_ray`). It sets rounding noise to zero and
makes nearly tight rows exact by a correction of at most $10^{-6}$ of
the direction. It then requires each row and the curvature
($Gd$, $Ad$, $Qd$, $Bd$) to vanish, or keep its sign, to $10^{-9}$ of
the magnitudes it cancels. Curvature above that level along the ray
rejects it. Curvature below it is indistinguishable from rounding. Along such a
direction from $x$, the objective keeps falling up to a step of
$-\nabla f(x)^Td/(d^TQd)$, which is enormous at that level.

Both solvers check for a ray only once there is evidence of one, so a
bounded solve pays nothing for the check. `BarrierSolver` waits for a
run of centering steps that grow the iterate geometrically.
`PrimalDualSolver` waits for three feasible steps in a row that each
grow $\lVert x\rVert$ by half or more beyond $\max(\lVert x\rVert, 1)$,
or for a breakdown of its Newton system. It then checks the Newton
direction. For supported low-rank quadratic objectives, both can also
search for a ray with an auxiliary linear program. The search combines the objective's nullspace equations
with affine constraints, bounds, and supported norm equations. A
candidate from that search goes through verification against the
original model before Cvxium returns `UNBOUNDED`.

## Conic problems

`HsdSolver` with cones works with a linear objective $c^Tx$, affine
equalities $Ax=b$, and membership in a product of cones $K$. (Without
cones it solves an LP or QP stated with affine layers through such a
form, over the nonnegative orthant, and reports the direction in the
problem's own variables; check it against the layers as $Gd \le 0$,
$Ad=0$, and an improving objective.) It looks for
certificates through a homogeneous self-dual embedding. An improving
direction satisfies $d\in K$, $Ad=0$, and $c^Td<0$. From any feasible
point, this direction preserves feasibility and drives the objective
to $-\infty$.

The conic solver reports this direction under
`SolveStatus.UNBOUNDED` in `certificate.primal_witness`. The status
uses the embedding's termination and objective sign tests. The solver
does not independently recheck the ray equations. To confirm primal unboundedness, check
$d\in K$, $Ad=0$, and $c^Td<0$ against the original conic model and
establish that the model has a feasible point. The conic result's
`solution` on this status comes from the embedding and need not
provide that point.

## Linear, quadratic and QCQ programs: certify through the dual

A feasible linear program is unbounded below exactly when its dual is
infeasible, and the Farkas certificate of that infeasibility *is* a
descending ray. `find_unbounded_ray` uses this. It builds the dual's
feasibility system with `Problem.make_dual_feasibility`: one variable
per general inequality row and per equality, and one constraint per
coordinate that lacks a lower or an upper bound (a boxed coordinate
adds nothing). It then hands that system to an ordinary Cvxium solver.
An infeasibility certificate maps, row for row, onto a direction $d$,
which is checked against the original rows before anything is
claimed. A solution of the system instead bounds the optimal value
below.

*Example 3.* Minimize $-10^{-7}x_1 + x_2$ over $x_1\ge 0$,
$0\le x_2\le 1$, written as general rows. The descent along
$d=(1,0)$ is far below a solver's tolerance, so the problem sits
$10^{-7}$ from being bounded.

```python
from cvxium import LinearInequalityConstraintLayer, LinearObjective, find_unbounded_ray

weak = Problem.minimize(LinearObjective(np.array([-1e-7, 1.0]))).subject_to(
    ineq=[
        LinearInequalityConstraintLayer(
            np.array([[-1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]),
            cu=np.array([0.0, 0.0, 1.0]),
        )
    ]
)
diagnosis = find_unbounded_ray(weak)
assert diagnosis.outcome == "unbounded"
np.testing.assert_allclose(diagnosis.ray, [1e7, 0.0])  # scaled so c'd = -1
```

The ray is scaled so that $c^T d=-1$, which turns a tiny slope into a
large but exactly checkable direction. The outcome is one of:

- `"unbounded"`: `ray` is verified and `point` is feasible.
- `"bounded"`: the dual system has a solution, and `lower_bound` is a
  valid (not necessarily tight) bound on the optimal value.
- `"infeasible"`: the ray verifies but the problem has no feasible
  point, so it is infeasible rather than unbounded.
- `"inconclusive"`: neither could be established, for instance when
  the dual solve ends marginally.

The default solver is `PrimalDualSolver`. Its Phase I certifies the
example's dual infeasible, whereas `HsdSolver` accepts the dual system
as feasible to its tolerance and so reports `"inconclusive"`.

`Problem.solve` runs this check itself whenever a linear program's
solve leaves boundedness in doubt: the solver stopped short or broke
down, reported no certified dual bound, or returned multipliers that
leave some cost of the wrong sign with nothing to offset it. The
check always uses `PrimalDualSolver` (with the calling solver's
settings). On its own, `HsdSolver` accepts this example as optimal;
through `Problem.solve` it comes back unbounded:

```python
from cvxium import HsdSolver

result = weak.solve(solver=HsdSolver())
assert result.status is SolveStatus.UNBOUNDED
np.testing.assert_allclose(result.certificate.primal_witness, [1e7, 0.0])
```

Pass `certify_unbounded=False` to keep the solver's own outcome. The
mapping relies on the Farkas multipliers that a certified
infeasibility verdict carries in `certificate.dual_witness`, in the
order of the problem's layers.

### Convex quadratic objectives

A convex quadratic $\tfrac12 x^TQx + c^Tx$ over a nonempty polyhedron
is unbounded below exactly when some recession ray $d$ also has
$Qd=0$ and $c^Td<0$; otherwise the minimum is attained. The dual
system gains free variables for the equations $Qd=0$, and the same
check applies. The structure of $Q$ decides how many: a coordinate
whose only curvature is its own diagonal entry needs none (like a
boxed coordinate, a ray cannot move along it), a low-rank update
$\kappa\kappa^T$ needs one per column of $\kappa$, and a dense or
banded block one per coordinate it touches. A low-rank update with a
negative weight is refused rather than approximated, since a
too-large range of $Q$ could make the dual look feasible.

*Example 4.* Minimize $-10^{-7}x_1 + 0.3x_2 + \tfrac12(x_2+x_3)^2$
over $x_1\ge 0$, $0\le x_3\le 1$. The curvature misses $x_1$, so the
problem is unbounded along $(1,0,0)$.

```python
from cvxium import BoundsConstraintLayer, QuadraticObjective, ZeroSystem

qp = Problem.minimize(
    QuadraticObjective(
        np.array([-1e-7, 0.3, 0.0]),
        ZeroSystem(3).low_rank_update(np.array([0.0, 1.0, 1.0])),
    )
).subject_to(
    ineq=[BoundsConstraintLayer(lb=[0.0, -np.inf, 0.0], ub=[np.inf, np.inf, 1.0])]
)
diagnosis = find_unbounded_ray(qp)
assert diagnosis.outcome == "unbounded"
np.testing.assert_allclose(diagnosis.ray, [1e7, 0.0, 0.0])
assert qp.solve(solver=HsdSolver()).status is SolveStatus.UNBOUNDED
```

### Convex quadratic constraints

A convex quadratic constraint $\tfrac12 x^TQ_ix + q_i^Tx + s_i\le 0$
(`NormConstraintLayer`, `SquaredNormConstraintLayer`, or an
`ObjectiveConstraintLayer` around a linear or quadratic objective) has
recession directions $\{d : Q_id = 0,\ q_i^Td\le 0\}$, so the ray
check extends directly. The constraint contributes the row $q_i$, with a
multiplier $\lambda_i\ge 0$, and its nullspace equations, and the dual
system remains a linear program. It is, however, only the *closure* of
the Lagrangian dual: the dual may use $Q_i$'s curvature only where
$\lambda_i>0$, and that curvature then costs
$-\tfrac12\eta_i^TW_i\eta_i/\lambda_i$ in the bound. Hence:

- A certificate of the system's infeasibility is still a verified ray.
- A solution with $\lambda_i>0$ wherever it uses $Q_i$ still bounds the
  optimal value.
- A solution that needs $\lambda_i=0$ bounds nothing, and the outcome is
  `"inconclusive"`. Minimizing $x$ over $x^2\le y$ is the example: it
  has no descending ray, yet it falls without bound along $(-t,t^2)$.

That last case needs $q_i\notin\operatorname{range}(Q_i)$, a paraboloid
such as an epigraph constraint. When every constraint's linear term lies
in the range of its Hessian, as for norm balls and cylinders, the check
is complete: the problem is either unbounded along a verified ray or
bounded with a certified bound.

*Example 5.* Minimize $-10^{-7}x_1 + x_2$ over $x_1\ge 0$ and
$|x_2-1|\le 1$, a cylinder along $x_1$.

```python
from cvxium import NormConstraintLayer

cylinder = Problem.minimize(LinearObjective(np.array([-1e-7, 1.0]))).subject_to(
    ineq=[
        NormConstraintLayer(np.array([[0.0, 1.0]]), np.array([1.0]), 1.0),
        BoundsConstraintLayer(lb=[0.0, -np.inf]),
    ]
)
diagnosis = find_unbounded_ray(cylinder, x0=np.array([1.0, 1.0]))
assert diagnosis.outcome == "unbounded"
np.testing.assert_allclose(diagnosis.ray, [1e7, 0.0])
```

### A bound that does not depend on the tolerance

For the same programs, `Problem.solve` also reports
`result.objective.safe_bound`. The solver's `dual_value` is computed
from multipliers that satisfy stationarity only to the solve's
tolerance, so it can land slightly on the wrong side of the optimum.
The safe bound repairs those multipliers $y$ into an exactly
dual-feasible point and evaluates the dual there, so weak duality
makes it a bound. The repair makes the reduced costs $r=c+D^Ty$ vanish
on unbounded coordinates and take the right sign on one-sided ones,
using:

- a minimum-norm least-squares step; or,
- when the solution is dual degenerate and many reduced costs sit at
  noise level on both sides of zero, the least 1-norm correction (a
  small linear program solved by HiGHS), polished by the same step.

This is the approach of Neumaier and Shcherbina. A repair that fails
gives $-\infty$, which is the right answer for an unbounded problem.
`safe_bound_residual` reports what is left on the coordinates without
bounds, at rounding level whenever the bound is finite.

*Example 6.* Example 3 again, with the dual check turned off.
`HsdSolver` calls it optimal, with a finite `dual_value`, but no
repair can make its multipliers dual feasible:

```python
result = weak.solve(solver=HsdSolver(), certify_unbounded=False)
assert result.status is SolveStatus.OPTIMAL
assert np.isfinite(result.dual_value)
assert result.objective.safe_bound == -np.inf
```

## When a solve ends without a descending ray

- **Flat directions.** If a barrier centering step follows a ray
  along which the objective is constant, the centering problem can
  lack a minimizer even when the original objective is bounded below.
  `BarrierSolver` can diagnose this with a
  `RecessionDirectionError`, usually chained under
  `InteriorPointMethodError`. For example, minimizing $x_1$ over
  $x_1,x_2\ge 0$ has optimal value zero even though $x_2$ can grow
  without bound.
- **Sublinear descent.** Minimizing $-\sqrt{x}$ over $x\ge 0$ has
  infimum $-\infty$, but the limiting slope along $d=1$ is zero.
  Cvxium's descending-ray check does not certify this behavior.
- **Curved escape.** Minimizing $-x$ subject to $y\ge x^2$ has
  infimum $-\infty$ along $(x,y)=(t,t^2)$. Every feasible straight
  recession ray keeps $x$ fixed, so the search has no descending
  ray to find.

A failed line search, a singular Newton system, or a run that reaches
its iteration limit leaves boundedness unresolved by itself. For a
linear program, `Problem.solve` then settles the question through the
dual when it can. If
Cvxium returns a witness for a model we expected to be bounded, we
can inspect which variables move along it and check whether the
application calls for a missing constraint or cost.
