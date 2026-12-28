"""Cross-implementation compatibility tests for `domain.twin.huber_lm` vs SciPy.

Verifies `huber_lm.solve_box_huber_lm` against `scipy.optimize.least_squares`
(pure linear / Huber box-constrained least squares) and `scipy.optimize.minimize`
with `L-BFGS-B` and exact analytical gradients (hybrid Huber data loss + strictly
quadratic Gaussian MAP prior), plus analytical Fisher/covariance diagnostics.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import optimize as scipy_optimize  # type: ignore[import-untyped]

from custom_components.betonbatterij.domain.twin import huber_lm

type SolverImpl = Literal["ours", "scipy"]
type LossKind = Literal["linear", "huber"]


@dataclasses.dataclass(frozen=True, slots=True)
class SolveOutcome:
    """Shared solver output DTO across `huber_lm` and `scipy` test adapters."""

    theta: tuple[float, ...]
    cost: float
    success: bool
    n_iter: int
    posterior_std: tuple[float, ...]
    posterior_cov: tuple[tuple[float, ...], ...]
    fisher_diag: tuple[float, ...]


def _to_outcome(res: huber_lm.SolverResult) -> SolveOutcome:
    """Converts a `huber_lm.SolverResult` into the shared `SolveOutcome` DTO."""
    return SolveOutcome(
        theta=tuple(float(v) for v in res.theta),
        cost=float(res.cost),
        success=bool(res.success),
        n_iter=int(res.n_iter),
        posterior_std=tuple(float(v) for v in res.posterior_std),
        posterior_cov=tuple(tuple(float(v) for v in row) for row in res.posterior_cov),
        fisher_diag=tuple(float(v) for v in res.fisher_diag),
    )


def _compute_scipy_posterior_diagnostics(
    jac: NDArray[np.float64],
    r: NDArray[np.float64],
    prior_prec_diag: Sequence[float],
    huber_delta: float,
) -> tuple[
    tuple[float, ...],
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
]:
    """Computes analytical MAD-scaled Fisher and posterior covariance via NumPy."""
    m = len(r)
    p = len(prior_prec_diag)
    abs_r = np.abs(r)
    weights = np.where(
        abs_r <= huber_delta,
        1.0,
        huber_delta / np.maximum(abs_r, 1e-30),
    )
    jt_w_j: NDArray[np.float64] = jac.T @ (weights[:, None] * jac)

    if m > p:
        med_abs = float(np.median(abs_r))
        sigma_mad = min(4.0, max(0.5, 1.4826 * med_abs))
    else:
        sigma_mad = 1.0
    inv_var = 1.0 / (sigma_mad * sigma_mad)

    fisher_arr: NDArray[np.float64] = np.diag(jt_w_j) * inv_var
    prior_arr = np.maximum(1e-12, np.asarray(prior_prec_diag, dtype=np.float64))
    post_prec: NDArray[np.float64] = jt_w_j * inv_var + np.diag(prior_arr)
    post_cov_arr: NDArray[np.float64] = np.linalg.inv(post_prec)
    post_cov_arr = 0.5 * (post_cov_arr + post_cov_arr.T)
    post_std_arr: NDArray[np.float64] = np.sqrt(
        np.maximum(1e-16, np.diag(post_cov_arr))
    )

    return (
        tuple(float(v) for v in post_std_arr),
        tuple(tuple(float(v) for v in row) for row in post_cov_arr),
        tuple(float(v) for v in fisher_arr),
    )


def _solve_lsq(
    impl: SolverImpl,
    residual_fn: Callable[[Sequence[float]], Sequence[float]],
    theta0: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    loss: LossKind,
    huber_delta: float = 2.5,
    jac_fn: Callable[[Sequence[float]], NDArray[np.float64]] | None = None,
) -> SolveOutcome:
    """Solves pure box-constrained linear/Huber least squares via `ours` or `scipy`."""
    p = len(theta0)
    if impl == "ours":
        sol = huber_lm.solve_box_huber_lm(
            residual_fn=residual_fn,
            theta0=theta0,
            lower=lower,
            upper=upper,
            prior_mean=[0.0] * p,
            prior_prec_diag=[0.0] * p,
            huber_delta=math.inf if loss == "linear" else huber_delta,
            tol=1e-6,
            max_iter=50,
        )
        return _to_outcome(sol)

    def _scipy_res(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(residual_fn([float(v) for v in x]), dtype=np.float64)

    lsq = scipy_optimize.least_squares(
        fun=_scipy_res,
        x0=np.asarray(theta0, dtype=np.float64),
        bounds=(
            np.asarray(lower, dtype=np.float64),
            np.asarray(upper, dtype=np.float64),
        ),
        method="trf",
        loss=loss,
        f_scale=huber_delta,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    x_opt = np.asarray(lsq.x, dtype=np.float64)
    r_opt = np.asarray(lsq.fun, dtype=np.float64)
    eff_delta = math.inf if loss == "linear" else huber_delta
    # Only compute analytical Fisher/covariance when an unmodified `jac_fn` is
    # supplied (SciPy's `lsq.jac` is Triggs-modified under Huber loss).
    if jac_fn is not None:
        jac_opt = jac_fn([float(v) for v in x_opt])
        post_std, post_cov, fisher_diag = _compute_scipy_posterior_diagnostics(
            jac_opt, r_opt, [0.0] * p, eff_delta
        )
    else:
        post_std, post_cov, fisher_diag = (), (), ()
    return SolveOutcome(
        theta=tuple(float(v) for v in x_opt),
        cost=float(lsq.cost),
        success=bool(lsq.success),
        n_iter=int(lsq.nfev),
        posterior_std=post_std,
        posterior_cov=post_cov,
        fisher_diag=fisher_diag,
    )


def _solve_hybrid_map(
    impl: SolverImpl,
    residual_fn: Callable[[Sequence[float]], Sequence[float]],
    jac_fn: Callable[[Sequence[float]], NDArray[np.float64]],
    theta0: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    prior_mean: Sequence[float],
    prior_prec_diag: Sequence[float],
    *,
    huber_delta: float = 2.5,
) -> SolveOutcome:
    """Solves hybrid MAP (Huber data + quadratic Gaussian prior) via `ours`/`scipy`."""
    if impl == "ours":
        sol = huber_lm.solve_box_huber_lm(
            residual_fn=residual_fn,
            theta0=theta0,
            lower=lower,
            upper=upper,
            prior_mean=prior_mean,
            prior_prec_diag=prior_prec_diag,
            huber_delta=huber_delta,
            tol=1e-6,
            max_iter=50,
        )
        return _to_outcome(sol)

    mu = np.asarray(prior_mean, dtype=np.float64)
    tau = np.asarray(prior_prec_diag, dtype=np.float64)

    def _obj(x: NDArray[np.float64]) -> float:
        r = np.asarray(residual_fn([float(v) for v in x]), dtype=np.float64)
        abs_r = np.abs(r)
        data_loss = float(
            np.sum(
                np.where(
                    abs_r <= huber_delta,
                    0.5 * r * r,
                    huber_delta * (abs_r - 0.5 * huber_delta),
                )
            )
        )
        diff = x - mu
        prior_loss = float(0.5 * np.sum(tau * diff * diff))
        return data_loss + prior_loss

    def _grad(x: NDArray[np.float64]) -> NDArray[np.float64]:
        x_list = [float(v) for v in x]
        r = np.asarray(residual_fn(x_list), dtype=np.float64)
        jac = jac_fn(x_list)
        abs_r = np.abs(r)
        weights = np.where(
            abs_r <= huber_delta,
            1.0,
            huber_delta / np.maximum(abs_r, 1e-30),
        )
        grad_arr: NDArray[np.float64] = jac.T @ (weights * r) + tau * (x - mu)
        return grad_arr

    bounds = [(float(lb), float(ub)) for lb, ub in zip(lower, upper, strict=True)]
    res = scipy_optimize.minimize(
        fun=_obj,
        x0=np.asarray(theta0, dtype=np.float64),
        method="L-BFGS-B",
        jac=_grad,
        bounds=bounds,
        options={"ftol": 1e-15, "gtol": 1e-12},
    )
    x_opt = np.asarray(res.x, dtype=np.float64)
    x_list = [float(v) for v in x_opt]
    r_opt = np.asarray(residual_fn(x_list), dtype=np.float64)
    jac_opt = jac_fn(x_list)
    post_std, post_cov, fisher_diag = _compute_scipy_posterior_diagnostics(
        jac_opt, r_opt, prior_prec_diag, huber_delta
    )
    return SolveOutcome(
        theta=tuple(x_list),
        cost=float(res.fun),
        success=bool(res.success),
        n_iter=int(res.nit),
        posterior_std=post_std,
        posterior_cov=post_cov,
        fisher_diag=fisher_diag,
    )


def _exponential_curve_residuals(
    theta: Sequence[float],
    x_grid: Sequence[float],
    y_noisy: Sequence[float],
) -> list[float]:
    """Computes standardized nonlinear exponential curve residuals."""
    return [
        ((theta[0] / 1000.0) * (1.0 - math.exp(-x / theta[1])) - ym) / 0.05
        for x, ym in zip(x_grid, y_noisy, strict=True)
    ]


def _exponential_curve_jacobian(
    theta: Sequence[float],
    x_grid: Sequence[float],
) -> NDArray[np.float64]:
    """Computes exact analytical Jacobian for `_exponential_curve_residuals`."""
    m = len(x_grid)
    jac = np.zeros((m, 2), dtype=np.float64)
    inv_sig = 1.0 / 0.05
    a_val = theta[0]
    tau_val = theta[1]
    inv_tau2 = 1.0 / (tau_val * tau_val)
    for i, x in enumerate(x_grid):
        exp_term = math.exp(-x / tau_val)
        jac[i, 0] = ((1.0 - exp_term) / 1000.0) * inv_sig
        jac[i, 1] = -(a_val / 1000.0) * (x * inv_tau2) * exp_term * inv_sig
    return jac


def _build_noisy_exponential_data(
    *,
    with_outliers: bool,
) -> tuple[list[float], list[float], list[float]]:
    """Builds deterministic nonlinear exponential curve data with noise & outliers."""
    true_theta = [4800.0, 2.15]
    x_grid = [i * 0.25 for i in range(1, 35)]
    y_data = [
        (true_theta[0] / 1000.0) * (1.0 - math.exp(-x / true_theta[1]))
        + 0.02 * math.sin(1.7 * i)
        for i, x in enumerate(x_grid)
    ]
    if with_outliers:
        # Three gross >=30-sigma outliers (sigma = 0.05 -> 30 sigma = 1.5).
        y_data[6] -= 18.0
        y_data[14] += 25.0
        y_data[27] += 22.0
    return true_theta, x_grid, y_data


class TestHuberLeastSquaresCompatibility:
    """Verifies pure linear and Huber least-squares parity against SciPy `trf`."""

    @pytest.mark.parametrize(
        ("loss", "outlier_mode"),
        [
            ("linear", "none"),
            ("huber", "gross"),
            ("huber", "moderate"),
        ],
    )
    def test_nonlinear_exponential_parity_ours_vs_scipy(
        self,
        loss: LossKind,
        outlier_mode: Literal["none", "gross", "moderate"],
    ) -> None:
        """`huber_lm` matches SciPy on linear, gross, and moderate Huber fits."""
        true_theta, x_grid, y_data = _build_noisy_exponential_data(
            with_outliers=(outlier_mode == "gross")
        )
        if outlier_mode == "moderate":
            # 4 moderate outliers (~3.2..4.6 sigma -> substantial IRLS weight w_i).
            y_data[4] += 0.18
            y_data[10] -= 0.21
            y_data[18] += 0.23
            y_data[26] -= 0.17

        def _res_fn(th: Sequence[float]) -> list[float]:
            return _exponential_curve_residuals(th, x_grid, y_data)

        def _jac_fn(th: Sequence[float]) -> NDArray[np.float64]:
            return _exponential_curve_jacobian(th, x_grid)

        ours = _solve_lsq(
            "ours",
            _res_fn,
            theta0=[5600.0, 2.80],
            lower=[3500.0, 1.50],
            upper=[8000.0, 4.00],
            loss=loss,
            huber_delta=2.5,
        )
        ref = _solve_lsq(
            "scipy",
            _res_fn,
            theta0=[5600.0, 2.80],
            lower=[3500.0, 1.50],
            upper=[8000.0, 4.00],
            loss=loss,
            huber_delta=2.5,
            jac_fn=_jac_fn,
        )
        assert ours.success is True
        assert ref.success is True
        assert ours.n_iter <= 14
        if outlier_mode == "moderate":
            assert len([r for r in _res_fn(ours.theta) if 2.5 < abs(r) < 8.0]) >= 3
        np.testing.assert_allclose(ours.theta, ref.theta, rtol=1e-5, atol=1e-5)
        assert ours.cost == pytest.approx(ref.cost, rel=1e-9)
        np.testing.assert_allclose(
            ours.fisher_diag, ref.fisher_diag, rtol=1e-3, atol=1e-9
        )
        np.testing.assert_allclose(
            ours.posterior_cov, ref.posterior_cov, rtol=1e-3, atol=1e-9
        )
        assert all(s > 0.0 for s in ours.posterior_std)
        assert all(s > 0.0 for s in ref.posterior_std)
        assert abs(ours.theta[0] - true_theta[0]) / true_theta[0] < 0.02
        assert abs(ours.theta[1] - true_theta[1]) / true_theta[1] < 0.02

    @pytest.mark.parametrize(
        ("lower", "upper", "target", "loss", "active_idx", "expected_bound"),
        [
            ([0.0, 0.5], [5.0, 6.0], [-1.25, 2.40], "linear", 0, 0.0),
            ([0.0, 0.5], [5.0, 6.0], [-4.50, 2.40], "huber", 0, 0.0),
            ([3500.0, 1.80], [8000.0, 3.60], [2500.0, 2.30], "linear", 0, 3500.0),
            ([3500.0, 1.80], [8000.0, 3.60], [2500.0, 2.30], "huber", 0, 3500.0),
            ([1.0, 0.2], [4.0, 3.0], [2.2, 4.5], "linear", 1, 3.0),
        ],
    )
    def test_active_box_bound_parity_ours_vs_scipy(
        self,
        lower: list[float],
        upper: list[float],
        target: list[float],
        loss: LossKind,
        active_idx: int,
        expected_bound: float,
    ) -> None:
        """Coupled active lower (0.0/3500.0) and upper box bounds match SciPy."""
        scales = [
            max(1.0, 0.01 * (ub - lb)) for lb, ub in zip(lower, upper, strict=True)
        ]

        def _coupled_res(th: Sequence[float]) -> list[float]:
            d0 = (th[0] - target[0]) / scales[0]
            d1 = (th[1] - target[1]) / scales[1]
            return [d0, d1, 0.35 * d0 + 0.25 * d1, -0.20 * d0 + 0.40 * d1]

        theta0 = [0.5 * (lb + ub) for lb, ub in zip(lower, upper, strict=True)]
        ours = _solve_lsq(
            "ours",
            _coupled_res,
            theta0=theta0,
            lower=lower,
            upper=upper,
            loss=loss,
            huber_delta=2.5,
        )
        ref = _solve_lsq(
            "scipy",
            _coupled_res,
            theta0=theta0,
            lower=lower,
            upper=upper,
            loss=loss,
            huber_delta=2.5,
        )
        assert ours.success is True
        assert ref.success is True
        assert math.isclose(ours.theta[active_idx], expected_bound, abs_tol=1e-5)
        for outcome in (ours, ref):
            for val, lb, ub in zip(outcome.theta, lower, upper, strict=True):
                assert lb - 1e-12 <= val <= ub + 1e-12
        if loss == "huber":
            assert max(abs(r) for r in _coupled_res(ours.theta)) > 2.5
        np.testing.assert_allclose(ours.theta, ref.theta, rtol=1e-5, atol=1e-5)
        assert ours.cost == pytest.approx(ref.cost, rel=1e-9)


class TestHybridMapCompatibility:
    """Verifies Huber data + strictly quadratic Gaussian MAP prior vs L-BFGS-B."""

    def test_exponential_map_weak_prior_30sigma_outlier_parity(self) -> None:
        """Weak prior + +30 sigma outlier recovers true curve & matches SciPy."""
        true_theta = [4800.0, 2.15]
        x_grid = [i * 0.25 for i in range(1, 35)]
        y_noisy = [
            (true_theta[0] / 1000.0) * (1.0 - math.exp(-x / true_theta[1]))
            for x in x_grid
        ]
        y_noisy[10] += 25.0

        def _res_fn(th: Sequence[float]) -> list[float]:
            return _exponential_curve_residuals(th, x_grid, y_noisy)

        def _jac_fn(th: Sequence[float]) -> NDArray[np.float64]:
            return _exponential_curve_jacobian(th, x_grid)

        prior_mean = [5500.0, 2.60]
        prior_prec = [1.0 / (1100.0**2), 1.0 / (0.60**2)]
        ours = _solve_hybrid_map(
            "ours",
            _res_fn,
            _jac_fn,
            theta0=[5600.0, 2.80],
            lower=[3500.0, 1.50],
            upper=[8000.0, 4.00],
            prior_mean=prior_mean,
            prior_prec_diag=prior_prec,
            huber_delta=2.5,
        )
        ref = _solve_hybrid_map(
            "scipy",
            _res_fn,
            _jac_fn,
            theta0=[5600.0, 2.80],
            lower=[3500.0, 1.50],
            upper=[8000.0, 4.00],
            prior_mean=prior_mean,
            prior_prec_diag=prior_prec,
            huber_delta=2.5,
        )
        assert ours.success is True
        assert ref.success is True
        assert ours.n_iter <= 14
        assert abs(ours.theta[0] - true_theta[0]) / true_theta[0] < 0.02
        assert abs(ours.theta[1] - true_theta[1]) / true_theta[1] < 0.02
        assert all(s > 0.0 for s in ours.posterior_std)
        np.testing.assert_allclose(ours.theta, ref.theta, rtol=1e-5, atol=1e-5)
        assert ours.cost == pytest.approx(ref.cost, rel=1e-9)

    def test_hybrid_map_prior_stays_quadratic_past_huber_delta(self) -> None:
        """Proves Gaussian prior remains quadratic when `|sqrt(tau)*(th-mu)| > delta`.

        Exercises simultaneous Huber data clipping (gross outliers) and a strong
        displaced Gaussian prior whose standardized pull exceeds `huber_delta`.
        Verifies parameter, cost, Fisher diagonal, and posterior covariance parity
        against SciPy L-BFGS-B with exact analytical gradients.
        """
        _, x_grid, y_data = _build_noisy_exponential_data(with_outliers=True)
        huber_delta = 2.0
        # Strong displaced prior so |sqrt(tau_j) * (theta_j - mu_j)| > huber_delta
        # at the MAP optimum on both coordinates.
        prior_mean = [6400.0, 3.20]
        prior_prec_diag = [1.0 / (220.0**2), 1.0 / (0.18**2)]
        lower = [3500.0, 1.50]
        upper = [8000.0, 4.00]
        theta0 = [5600.0, 2.80]

        def _res_fn(th: Sequence[float]) -> list[float]:
            return _exponential_curve_residuals(th, x_grid, y_data)

        def _jac_fn(th: Sequence[float]) -> NDArray[np.float64]:
            return _exponential_curve_jacobian(th, x_grid)

        ours = _solve_hybrid_map(
            "ours",
            _res_fn,
            _jac_fn,
            theta0=theta0,
            lower=lower,
            upper=upper,
            prior_mean=prior_mean,
            prior_prec_diag=prior_prec_diag,
            huber_delta=huber_delta,
        )
        ref = _solve_hybrid_map(
            "scipy",
            _res_fn,
            _jac_fn,
            theta0=theta0,
            lower=lower,
            upper=upper,
            prior_mean=prior_mean,
            prior_prec_diag=prior_prec_diag,
            huber_delta=huber_delta,
        )

        assert ours.success is True
        assert ref.success is True
        assert ours.n_iter <= 14

        # Verify we actually exercised the |sqrt(tau_j) * (theta_j - mu_j)| > delta
        # regime on both parameters (where a mistakenly Huberized prior would fail).
        for j in range(2):
            std_prior_pull = abs(
                math.sqrt(prior_prec_diag[j]) * (ref.theta[j] - prior_mean[j])
            )
            assert std_prior_pull > huber_delta

        np.testing.assert_allclose(ours.theta, ref.theta, rtol=1e-5, atol=1e-5)
        assert ours.cost == pytest.approx(ref.cost, rel=1e-9)
        np.testing.assert_allclose(
            ours.fisher_diag, ref.fisher_diag, rtol=1e-3, atol=1e-9
        )
        np.testing.assert_allclose(
            ours.posterior_cov, ref.posterior_cov, rtol=1e-3, atol=1e-9
        )
        np.testing.assert_allclose(
            ours.posterior_std, ref.posterior_std, rtol=1e-3, atol=1e-9
        )

    def test_hybrid_map_active_box_bound_parity(self) -> None:
        """Hybrid MAP with active box bound at `3500.0` matches SciPy L-BFGS-B."""

        def _lin_res(th: Sequence[float]) -> list[float]:
            return [
                (th[0] - 2500.0) / 10.0,
                (th[1] - 2.30) / 0.02,
            ]

        def _lin_jac(_th: Sequence[float]) -> NDArray[np.float64]:
            return np.array([[0.1, 0.0], [0.0, 50.0]], dtype=np.float64)

        ours = _solve_hybrid_map(
            "ours",
            _lin_res,
            _lin_jac,
            theta0=[5000.0, 3.00],
            lower=[3500.0, 1.80],
            upper=[8000.0, 3.60],
            prior_mean=[5500.0, 2.60],
            prior_prec_diag=[1e-8, 1e-4],
            huber_delta=2.5,
        )
        ref = _solve_hybrid_map(
            "scipy",
            _lin_res,
            _lin_jac,
            theta0=[5000.0, 3.00],
            lower=[3500.0, 1.80],
            upper=[8000.0, 3.60],
            prior_mean=[5500.0, 2.60],
            prior_prec_diag=[1e-8, 1e-4],
            huber_delta=2.5,
        )
        assert ours.success is True
        assert ref.success is True
        assert math.isclose(ours.theta[0], 3500.0, abs_tol=1e-5)
        np.testing.assert_allclose(ours.theta, ref.theta, rtol=1e-5, atol=1e-5)
        assert ours.cost == pytest.approx(ref.cost, rel=1e-9)
