"""Pure-Python Box-Projected Huber Levenberg-Marquardt MAP solver.

Optimization engine for thermal zone 2R2C trajectory calibration
(`zone_calibration.py`). Contains zero Home Assistant, NumPy, or SciPy
dependencies.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence


@dataclasses.dataclass(frozen=True, slots=True)
class SolverResult:
    """Result of `solve_box_huber_lm` with Fisher uncertainty & correlations.

    Attributes:
        theta: Final parameter vector clamped within `[lower, upper]`.
        success: True when the solver converged within tolerances.
        n_iter: Number of Levenberg-Marquardt outer iterations executed.
        n_fev: Total number of `residual_fn` evaluations.
        cost: Final Huber + Gaussian prior MAP objective value.
        posterior_std: Posterior 1-sigma parameter standard deviations.
        posterior_cov: Posterior parameter covariance matrix (`p x p`).
        fisher_diag: Data-only Fisher information diagonal (`J^T W J / sigma^2`).
        correlation_matrix: Posterior parameter correlation matrix (`p x p`).
        collinearity_pairs: Pairs `(j, k, rho)` where `|rho| > 0.90`.
        message: Human-readable solver termination summary.
    """

    theta: tuple[float, ...]
    success: bool
    n_iter: int
    n_fev: int
    cost: float
    posterior_std: tuple[float, ...]
    posterior_cov: tuple[tuple[float, ...], ...]
    fisher_diag: tuple[float, ...]
    correlation_matrix: tuple[tuple[float, ...], ...]
    collinearity_pairs: tuple[tuple[int, int, float], ...]
    message: str


def _solve_linear_system(
    mat: Sequence[Sequence[float]],
    rhs: Sequence[float],
) -> list[float]:
    """Solves `mat * x = rhs` via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    if n == 0:
        return []
    aug = [[float(mat[i][j]) for j in range(n)] + [float(rhs[i])] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        if not math.isfinite(aug[col][col]) or abs(aug[col][col]) < 1e-15:
            aug[col][col] = 1e-12

        piv = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / piv
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]

    sol = [0.0] * n
    for row in range(n - 1, -1, -1):
        acc = aug[row][n]
        for col in range(row + 1, n):
            acc -= aug[row][col] * sol[col]
        piv = aug[row][row]
        sol[row] = acc / piv if abs(piv) > 1e-18 else 0.0
    return sol


def _invert_spd_matrix(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """Inverts a small (`p <= 6`) symmetric positive-definite matrix."""
    n = len(mat)
    cols: list[list[float]] = []
    for j in range(n):
        e_j = [1.0 if i == j else 0.0 for i in range(n)]
        cols.append(_solve_linear_system(mat, e_j))
    return [[0.5 * (cols[j][i] + cols[i][j]) for j in range(n)] for i in range(n)]


def _solve_box_kkt_step(
    h_damped: Sequence[Sequence[float]],
    grad: Sequence[float],
    theta: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> list[float]:
    """Computes KKT active-set box-projected step `delta` for `lb <= th+d <= ub`."""
    p = len(theta)
    fixed: dict[int, float] = {}
    for j in range(p):
        if (theta[j] <= lower[j] + 1e-11 and grad[j] > 0.0) or (
            theta[j] >= upper[j] - 1e-11 and grad[j] < 0.0
        ):
            fixed[j] = 0.0

    delta = [0.0] * p
    for _ in range(p + 1):
        free = [j for j in range(p) if j not in fixed]
        if not free:
            break
        m = len(free)
        sub_h = [[h_damped[free[a]][free[b]] for b in range(m)] for a in range(m)]
        sub_rhs = [
            -grad[free[a]] - sum(h_damped[free[a]][c] * dc for c, dc in fixed.items())
            for a in range(m)
        ]
        sub_sol = _solve_linear_system(sub_h, sub_rhs)

        worst_j: int | None = None
        worst_alpha = 1.0
        clamped_val = 0.0
        for a, j in enumerate(free):
            dj = sub_sol[a]
            cand = theta[j] + dj
            if cand < lower[j] - 1e-12 and dj < 0.0:
                alpha = max(0.0, (lower[j] - theta[j]) / dj)
                if alpha < worst_alpha:
                    worst_alpha = alpha
                    worst_j = j
                    clamped_val = lower[j] - theta[j]
            elif cand > upper[j] + 1e-12 and dj > 0.0:
                alpha = max(0.0, (upper[j] - theta[j]) / dj)
                if alpha < worst_alpha:
                    worst_alpha = alpha
                    worst_j = j
                    clamped_val = upper[j] - theta[j]

        if worst_j is None:
            for a, j in enumerate(free):
                delta[j] = sub_sol[a]
            break

        fixed[worst_j] = clamped_val
        for a, j in enumerate(free):
            delta[j] = min(upper[j], max(lower[j], theta[j] + sub_sol[a])) - theta[j]

    for c, dc in fixed.items():
        delta[c] = dc

    return [
        min(upper[j], max(lower[j], theta[j] + delta[j])) - theta[j] for j in range(p)
    ]


def _huber_map_cost(
    theta: Sequence[float],
    residuals: Sequence[float],
    prior_mean: Sequence[float],
    prior_prec_diag: Sequence[float],
    huber_delta: float,
) -> float:
    """Evaluates Huber data loss plus diagonal Gaussian MAP prior penalty."""
    total = 0.0
    for rv in residuals:
        abs_rv = abs(rv)
        if abs_rv <= huber_delta:
            total += 0.5 * rv * rv
        else:
            total += huber_delta * (abs_rv - 0.5 * huber_delta)
    for j, th_j in enumerate(theta):
        diff = th_j - float(prior_mean[j])
        total += 0.5 * float(prior_prec_diag[j]) * diff * diff
    return total


def _compute_finite_diff_jacobian(
    residual_fn: Callable[[Sequence[float]], Sequence[float]],
    theta: Sequence[float],
    r: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    spans: Sequence[float],
) -> tuple[list[list[float]], int]:
    """Computes forward finite-difference Jacobian columns with backward fallback."""
    p = len(theta)
    m = len(r)
    jac_cols: list[list[float]] = []
    fev_delta = 0
    for j in range(p):
        hj = max(1e-6, 1e-4 * spans[j])
        ub_j = float(upper[j])
        lb_j = float(lower[j])
        tj = theta[j] + hj if theta[j] + hj <= ub_j else max(lb_j, theta[j] - hj)
        denom = tj - theta[j]
        if abs(denom) <= 1e-12:
            jac_cols.append([0.0] * m)
            continue
        th_p = list(theta)
        th_p[j] = tj
        rp = residual_fn(th_p)
        fev_delta += 1
        inv_denom = 1.0 / denom
        jac_cols.append([(float(rp[i]) - r[i]) * inv_denom for i in range(m)])
    return jac_cols, fev_delta


def _assemble_normal_equations(
    jac_cols: Sequence[Sequence[float]],
    r: Sequence[float],
    weights: Sequence[float],
    theta: Sequence[float],
    prior_mean: Sequence[float],
    prior_prec_diag: Sequence[float],
) -> tuple[list[list[float]], list[float]]:
    """Assembles normal matrix `J^T W J` and MAP gradient."""
    p = len(theta)
    m = len(r)
    jt_w_j = [[0.0] * p for _ in range(p)]
    grad = [0.0] * p
    for j in range(p):
        cj = jac_cols[j]
        g_data = 0.0
        for i in range(m):
            g_data += weights[i] * cj[i] * r[i]
        grad[j] = g_data + float(prior_prec_diag[j]) * (theta[j] - float(prior_mean[j]))
        for k in range(j, p):
            ck = jac_cols[k]
            s_jk = 0.0
            for i in range(m):
                s_jk += weights[i] * cj[i] * ck[i]
            jt_w_j[j][k] = s_jk
            jt_w_j[k][j] = s_jk
    return jt_w_j, grad


def _projected_kkt_grad_norm(
    theta: Sequence[float],
    grad: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    spans: Sequence[float],
) -> float:
    """Computes infinity norm of box-projected KKT gradient scaled by spans."""
    proj_grad = 0.0
    for j, th_j in enumerate(theta):
        if th_j <= float(lower[j]) + 1e-11 and grad[j] >= 0.0:
            continue
        if th_j >= float(upper[j]) - 1e-11 and grad[j] <= 0.0:
            continue
        proj_grad = max(proj_grad, abs(grad[j]) * spans[j])
    return proj_grad


def _compute_posterior_diagnostics(
    jt_w_j: Sequence[Sequence[float]],
    r: Sequence[float],
    prior_prec_diag: Sequence[float],
) -> tuple[
    list[float],
    list[list[float]],
    list[float],
    list[list[float]],
    list[tuple[int, int, float]],
]:
    """Computes posterior std, covariance, Fisher diag, correlation & collinearity."""
    p = len(prior_prec_diag)
    m = len(r)
    if m > p:
        abs_r = sorted(abs(rv) for rv in r)
        mid = m // 2
        med_abs = abs_r[mid] if (m % 2 == 1) else 0.5 * (abs_r[mid - 1] + abs_r[mid])
        sigma_mad = min(4.0, max(0.5, 1.4826 * med_abs))
    else:
        sigma_mad = 1.0
    inv_var = 1.0 / (sigma_mad * sigma_mad)

    fisher_diag = [jt_w_j[j][j] * inv_var for j in range(p)]
    post_prec = [
        [
            jt_w_j[j][k] * inv_var
            + (max(1e-12, float(prior_prec_diag[j])) if j == k else 0.0)
            for k in range(p)
        ]
        for j in range(p)
    ]
    post_cov = _invert_spd_matrix(post_prec)
    post_std = [math.sqrt(max(1e-16, post_cov[j][j])) for j in range(p)]

    corr_mat = [[0.0] * p for _ in range(p)]
    collinear: list[tuple[int, int, float]] = []
    for j in range(p):
        corr_mat[j][j] = 1.0
        for k in range(j + 1, p):
            rho = min(1.0, max(-1.0, post_cov[j][k] / (post_std[j] * post_std[k])))
            corr_mat[j][k] = rho
            corr_mat[k][j] = rho
            if abs(rho) > 0.90:
                collinear.append((j, k, rho))

    return post_std, post_cov, fisher_diag, corr_mat, collinear


def solve_box_huber_lm(
    residual_fn: Callable[[Sequence[float]], Sequence[float]],
    theta0: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    prior_mean: Sequence[float],
    prior_prec_diag: Sequence[float],
    huber_delta: float = 2.5,
    max_iter: int = 18,
    tol: float = 1e-4,
) -> SolverResult:
    """Solves Box-Projected Huber Levenberg-Marquardt MAP optimization.

    Args:
        residual_fn: Callable mapping parameter vector `theta` to standardized
            residual sequence `r(theta)`.
        theta0: Initial parameter vector (`len == p`).
        lower: Lower physical box bounds (`len == p`).
        upper: Upper physical box bounds (`len == p`).
        prior_mean: Gaussian prior mean vector (`len == p`).
        prior_prec_diag: Diagonal prior precisions `1 / sigma_prior^2` (`len == p`).
        huber_delta: Huber loss transition threshold in standardized units.
        max_iter: Maximum Levenberg-Marquardt outer iterations.
        tol: Relative box-span step convergence tolerance.

    Returns:
        `SolverResult` containing the MAP estimate, Fisher diagonal, posterior
        standard deviations, correlation matrix, and collinearity diagnostics.
    """
    p = len(theta0)
    theta = [
        min(float(upper[j]), max(float(lower[j]), float(theta0[j]))) for j in range(p)
    ]
    spans = [max(1e-6, float(upper[j]) - float(lower[j])) for j in range(p)]

    r = [float(v) for v in residual_fn(theta)]
    n_fev = 1
    cost = _huber_map_cost(theta, r, prior_mean, prior_prec_diag, huber_delta)

    lam = 1e-2
    converged = False
    msg = "Maximum iterations reached"
    n_iter = 0
    jt_w_j = [[0.0] * p for _ in range(p)]
    jt_w_j_current = False

    for it in range(1, max_iter + 1):
        n_iter = it
        weights = [
            1.0 if abs(rv) <= huber_delta else (huber_delta / abs(rv)) for rv in r
        ]

        jac_cols, fev_delta = _compute_finite_diff_jacobian(
            residual_fn, theta, r, lower, upper, spans
        )
        n_fev += fev_delta
        jt_w_j, grad = _assemble_normal_equations(
            jac_cols, r, weights, theta, prior_mean, prior_prec_diag
        )
        jt_w_j_current = True

        if _projected_kkt_grad_norm(theta, grad, lower, upper, spans) < 1e-6:
            converged = True
            msg = "Converged (KKT projected gradient norm)"
            break

        scale_diag = [
            max(
                jt_w_j[j][j] + float(prior_prec_diag[j]),
                1.0 / (spans[j] * spans[j]),
            )
            for j in range(p)
        ]

        accepted_step = False
        max_rel_step = 0.0
        for _ in range(7):
            h_damped = [
                [
                    jt_w_j[j][k]
                    + (
                        float(prior_prec_diag[j]) + lam * scale_diag[j]
                        if j == k
                        else 0.0
                    )
                    for k in range(p)
                ]
                for j in range(p)
            ]
            delta = _solve_box_kkt_step(h_damped, grad, theta, lower, upper)
            max_rel_step = max(
                (abs(delta[j]) / spans[j] for j in range(p)), default=0.0
            )
            if max_rel_step < 1e-12:
                accepted_step = True
                converged = True
                msg = "Converged (step tolerance)"
                break

            th_trial = [
                min(float(upper[j]), max(float(lower[j]), theta[j] + delta[j]))
                for j in range(p)
            ]
            r_trial = [float(v) for v in residual_fn(th_trial)]
            n_fev += 1
            c_trial = _huber_map_cost(
                th_trial, r_trial, prior_mean, prior_prec_diag, huber_delta
            )

            if c_trial <= cost - 1e-12 or (
                max_rel_step < tol and c_trial <= cost + 1e-9
            ):
                rel_cost_drop = (cost - c_trial) / max(1.0, cost)
                theta = th_trial
                r = r_trial
                cost = c_trial
                jt_w_j_current = False
                lam = max(1e-7, lam * 0.3)
                accepted_step = True
                if max_rel_step < tol or (
                    0.0 <= rel_cost_drop < 1e-6 and max_rel_step < 5.0 * tol
                ):
                    converged = True
                    msg = "Converged (step & cost tolerance)"
                break
            lam = min(1e8, lam * 4.0)

        if converged:
            break
        if not accepted_step:
            if max_rel_step < tol:
                converged = True
                msg = "Converged at trust-region boundary"
            else:
                msg = "Stalled on damping increase"
            break

    if not jt_w_j_current:
        weights = [
            1.0 if abs(rv) <= huber_delta else (huber_delta / abs(rv)) for rv in r
        ]
        jac_cols, fev_delta = _compute_finite_diff_jacobian(
            residual_fn, theta, r, lower, upper, spans
        )
        n_fev += fev_delta
        jt_w_j, _ = _assemble_normal_equations(
            jac_cols, r, weights, theta, prior_mean, prior_prec_diag
        )

    post_std, post_cov, fisher_diag, corr_mat, collinear = (
        _compute_posterior_diagnostics(
            jt_w_j,
            r,
            prior_prec_diag,
        )
    )

    return SolverResult(
        theta=tuple(theta),
        success=converged,
        n_iter=n_iter,
        n_fev=n_fev,
        cost=cost,
        posterior_std=tuple(post_std),
        posterior_cov=tuple(tuple(row) for row in post_cov),
        fisher_diag=tuple(fisher_diag),
        correlation_matrix=tuple(tuple(row) for row in corr_mat),
        collinearity_pairs=tuple(collinear),
        message=msg,
    )
