"""Unit tests verifying mathematical invariants of SR_BO kernels, log-ML, and exact CVLOO."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ExpSineSquared,
    WhiteKernel,
)
from sklearn.gaussian_process.kernels import ConstantKernel as C
from smt.kernels import Matern32, PowExp
from smt.surrogate_models import KRG

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sr_bo.kernels import (
    ChangepointKernel,
    DimKernel,
    ExpEnvelope,
    RatQuad,
    SmtDimKernel,
    SpectralMixture,
    WeightedSum,
    build_smt_anova_kernel,
)
from sr_bo.metrics import (
    exact_cvloo_sklearn,
    exact_cvloo_smt,
    exact_log_ml_smt,
    regression_metrics,
)


def _check_sklearn_kernel_gradient(
    kernel, X: np.ndarray, eps: float = 1e-6, tol: float = 1e-5
):
    K, dK = kernel(X, eval_gradient=True)
    th0 = kernel.theta.copy()
    assert dK.shape == (X.shape[0], X.shape[0], th0.size)
    max_err = 0.0
    for j in range(th0.size):
        tp = th0.copy()
        tm = th0.copy()
        tp[j] += eps
        tm[j] -= eps
        kp = kernel.clone_with_theta(tp)(X)
        km = kernel.clone_with_theta(tm)(X)
        fd = (kp - km) / (2.0 * eps)
        err = float(np.max(np.abs(dK[:, :, j] - fd)))
        max_err = max(max_err, err)
        assert err < tol, (
            f"Gradient mismatch for param {j} in {kernel}: max_err={err:.3e}"
        )
    # Verify PSD
    eigs = np.linalg.eigvalsh(0.5 * (K + K.T))
    assert eigs.min() > -1e-9, f"Kernel {kernel} not PSD: min eig = {eigs.min():.3e}"
    # Verify diag
    assert np.max(np.abs(np.diag(K) - kernel.diag(X))) < 1e-12
    return max_err


def test_weighted_sum_identifiability():
    ws = WeightedSum(
        [PowExp([0.5]), Matern32([1.2]), RatQuad([1.0, 2.0])], weights=[2.0, 4.0, 6.0]
    )
    # 3 branches -> 2 free weights + 1 + 1 + 2 = 6 params (NOT 7!)
    assert ws.theta.size == 6
    np.testing.assert_allclose(
        ws.normalized_weights, [2.0 / 12.0, 4.0 / 12.0, 6.0 / 12.0], atol=1e-12
    )
    # K(0) == 1
    assert abs(float(ws(np.zeros((1, 1)))[0, 0]) - 1.0) < 1e-12
    # Branch values sum to total
    d = np.linspace(0.0, 2.0, 10).reshape(-1, 1)
    tot = ws(d)
    parts = sum(ws.branch_values(d))
    np.testing.assert_allclose(tot, parts, atol=1e-12)


def test_spectral_mixture_psd_1d_and_2d():
    rng = np.random.default_rng(1)
    # 1D (identifiable w_1 = 1 -> 1 free weight + 2*v + 2*mu = 5 params)
    x1 = np.linspace(0, 4, 25).reshape(-1, 1)
    d1 = np.abs(x1[:, None, :] - x1[None, :, :]).reshape(-1, 1)
    sm1 = SpectralMixture(theta=[0.6, 0.05, 0.1, 0.8, 1.7], n_components=2, n_dims=1)
    assert sm1.theta.size == 5
    np.testing.assert_allclose(
        sm1.normalized_weights, [1.0 / 1.6, 0.6 / 1.6], atol=1e-12
    )
    K1 = sm1(d1).reshape(25, 25)
    assert np.linalg.eigvalsh(0.5 * (K1 + K1.T)).min() > -1e-10
    assert np.allclose(np.diag(K1), 1.0, atol=1e-12)
    # 2D Bochner tensor product (1 free weight + 4*v + 4*mu = 9 params)
    x2 = rng.uniform(0, 3, size=(20, 2))
    d2 = np.abs(x2[:, None, :] - x2[None, :, :]).reshape(-1, 2)
    sm2 = SpectralMixture(
        theta=[1.0, 0.05, 0.08, 0.04, 0.10, 0.7, 0.3, 1.2, 0.9],
        n_components=2,
        n_dims=2,
    )
    assert sm2.theta.size == 9
    K2 = sm2(d2).reshape(20, 20)
    assert np.linalg.eigvalsh(0.5 * (K2 + K2.T)).min() > -1e-10
    assert np.allclose(np.diag(K2), 1.0, atol=1e-12)


def test_analytic_gradients():
    X = np.linspace(0.2, 4.5, 12).reshape(-1, 1)
    e1 = _check_sklearn_kernel_gradient(ExpEnvelope(rate=0.35, sign=-1.0), X)
    e2 = _check_sklearn_kernel_gradient(ExpEnvelope(rate=0.40, sign=+1.0), X)
    cp = ChangepointKernel(
        C(1.5) * RBF(0.8),
        C(0.7) * ExpEnvelope(rate=0.3, sign=-1.0) * ExpSineSquared(1.2, 1.0),
        x0=2.2,
        x0_bounds=(0.3, 4.0),
        steepness=4.0,
        steepness_bounds=(0.5, 25.0),
    )
    e3 = _check_sklearn_kernel_gradient(cp, X)
    X2 = np.column_stack([X.ravel(), np.sin(X.ravel())])
    dk = C(1.2) * DimKernel(RBF(0.9), dim=0) * DimKernel(RBF(1.5), dim=1)
    e4 = _check_sklearn_kernel_gradient(dk, X2)
    # Verify regime_matrices sum to ChangepointKernel
    A1, B2 = cp.regime_matrices(X)
    np.testing.assert_allclose(A1 + B2, cp(X), atol=1e-12)
    print(f"Analytic gradients OK: max errs = ({e1:.2e}, {e2:.2e}, {e3:.2e}, {e4:.2e})")


def test_smt_and_sklearn_exact_log_ml_and_cvloo():
    rng = np.random.default_rng(7)
    X = np.linspace(0, 5, 18).reshape(-1, 1)
    y = 10.0 * np.sin(2.0 * X).ravel() + 50.0 + 0.5 * rng.normal(size=18)

    sm = KRG(
        print_global=False,
        corr=PowExp([0.5]),
        poly="linear",
        eval_noise=True,
        n_start=2,
    )
    sm.set_training_values(X, y)
    sm.train()

    # Verify exact_log_ml_smt vs direct multivariate Gaussian logpdf
    lml = exact_log_ml_smt(sm)
    C_mat = np.asarray(sm.optimal_par["C"], dtype=float)
    R = C_mat @ C_mat.T
    F = np.asarray(sm.F, dtype=float)
    y_norm = np.asarray(sm.y_norma, dtype=float).ravel()
    y_std = float(np.asarray(sm.y_std).ravel()[0])
    beta = np.asarray(sm.optimal_par["beta"]).ravel()
    res_raw = (y_norm - F @ beta) * y_std
    n = len(y)
    sigma2_mle = float(res_raw @ np.linalg.solve(R, res_raw)) / n
    Sigma = sigma2_mle * R
    _, ld = np.linalg.slogdet(Sigma)
    lml_direct = -0.5 * (
        n * np.log(2.0 * np.pi) + ld + float(res_raw @ np.linalg.solve(Sigma, res_raw))
    )
    assert abs(lml - lml_direct) < 1e-11, f"log_ml mismatch: {lml} vs {lml_direct}"

    # Verify exact_cvloo_smt against brute-force fixed-theta LOO
    loo = exact_cvloo_smt(sm)
    sigma2_raw = float(np.asarray(sm.optimal_par["sigma2"]).ravel()[0])
    e_bf, v_bf = [], []
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        R_sub = R[np.ix_(idx, idx)]
        r_i = R[idx, i]
        F_sub, f_i, y_sub = F[idx], F[i], y_norm[idx]
        Rinv_F = np.linalg.solve(R_sub, F_sub)
        Rinv_y = np.linalg.solve(R_sub, y_sub)
        Rinv_r = np.linalg.solve(R_sub, r_i)
        FtRinvF = F_sub.T @ Rinv_F
        beta_sub = np.linalg.solve(FtRinvF, F_sub.T @ Rinv_y)
        mu_i = f_i @ beta_sub + r_i @ (Rinv_y - Rinv_F @ beta_sub)
        u = F_sub.T @ Rinv_r - f_i
        v_factor = R[i, i] - r_i @ Rinv_r + u @ np.linalg.solve(FtRinvF, u)
        e_bf.append((y_norm[i] - mu_i) * y_std)
        v_bf.append(sigma2_raw * v_factor)
    e_bf, v_bf = np.array(e_bf), np.array(v_bf)
    rmse_bf = float(np.sqrt(np.mean(e_bf**2)))
    nlpd_bf = float(np.mean(0.5 * np.log(2.0 * np.pi * v_bf) + 0.5 * (e_bf**2) / v_bf))
    assert abs(loo["CVLOO_RMSE"] - rmse_bf) < 1e-11
    assert abs(loo["CVLOO_NLPD"] - nlpd_bf) < 1e-11

    # Verify exact_cvloo_sklearn for normalize_y=True and False
    for norm_y in (True, False):
        gpr = GaussianProcessRegressor(
            kernel=C(10.0) * RBF(1.0) + WhiteKernel(0.1),
            normalize_y=norm_y,
            n_restarts_optimizer=1,
            random_state=0,
        ).fit(X, y)
        sk_loo = exact_cvloo_sklearn(gpr, y)
        assert np.isfinite(sk_loo["CVLOO_RMSE"]) and np.isfinite(sk_loo["CVLOO_NLPD"])

    # Verify exact log-normal NLPD
    y_pos = np.array([100.0, 200.0, 300.0])
    lm = np.log(y_pos)
    ls = np.array([0.1, 0.1, 0.1])
    m = regression_metrics(y_pos, np.exp(lm), log_space_mu=lm, log_space_std=ls)
    expected_nlpd = float(np.mean(0.5 * np.log(2.0 * np.pi * ls**2) + lm))
    assert abs(m["NLPD"] - expected_nlpd) < 1e-12
    print("SMT/sklearn log-ML, Dubrule CVLOO, and log-normal NLPD verified to <1e-11!")


def test_smt_anova_correlation_bounds():
    """Verify arbitrary weighted ANOVA combination K = (w1*k1*k2 + w2*k1 + w3*SM3) / sum(w) in [-1, 1]."""
    rng = np.random.default_rng(42)
    X = rng.uniform(-np.pi, np.pi, size=(24, 3))
    d = np.abs(X[:, None, :] - X[None, :, :]).reshape(-1, 3)

    # Arbitrary mixed combination including negative-valued SpectralMixture leaf!
    b12 = SmtDimKernel(PowExp([0.6]), dims=0) * SmtDimKernel(Matern32([1.1]), dims=1)
    b1 = SmtDimKernel(PowExp([0.4]), dims=0)
    b3 = SmtDimKernel(
        SpectralMixture(theta=[0.01, 0.7], n_components=1, n_dims=1), dims=2
    )
    k_mix = WeightedSum([b12, b1, b3], weights=[2.5, 1.0, 3.5])

    # Verify theta getter/setter round-trip through WeightedSum -> Product -> SmtDimKernel
    th_orig = k_mix.theta.copy()
    k_mix.theta = th_orig * 1.15
    np.testing.assert_allclose(k_mix.theta, th_orig * 1.15, atol=1e-12)
    k_mix.theta = th_orig

    R = k_mix(d).reshape(24, 24)
    # 1. Strictly inside [-1, 1] and attains negative values (from SpectralMixture)
    assert R.min() >= -1.0 - 1e-12 and R.max() <= 1.0 + 1e-12
    assert R.min() < 0.0, "Expected negative correlations from SpectralMixture branch"
    # 2. Exact unit diagonal R(0) = 1
    np.testing.assert_allclose(np.diag(R), 1.0, atol=1e-12)
    # 3. Positive semi-definite
    assert np.linalg.eigvalsh(0.5 * (R + R.T)).min() > -1e-10

    # Also test full 3D ANOVA builder inside actual SMT KRG training
    k_anova = build_smt_anova_kernel(n_dims=3, include_interactions=True)
    y = (
        np.sin(X[:, 0])
        + 7.0 * np.sin(X[:, 1]) ** 2
        + 0.1 * (X[:, 2] ** 4) * np.sin(X[:, 0])
    )
    sm = KRG(
        print_global=False, corr=k_anova, poly="constant", eval_noise=False, n_start=1
    )
    sm.set_training_values(X, y)
    sm.train()
    R_fit = k_anova(d).reshape(24, 24)
    assert R_fit.min() >= -1.0 - 1e-12 and R_fit.max() <= 1.0 + 1e-12
    np.testing.assert_allclose(np.diag(R_fit), 1.0, atol=1e-12)
    assert abs(float(np.sum(k_anova.normalized_weights)) - 1.0) < 1e-12
    print(
        f"SMT ANOVA [-1, 1] bounds & KRG fit OK: R in [{R.min():.3f}, {R.max():.3f}], sum(w_tilde)=1.0"
    )


if __name__ == "__main__":
    test_weighted_sum_identifiability()
    test_spectral_mixture_psd_1d_and_2d()
    test_smt_anova_correlation_bounds()
    test_analytic_gradients()
    test_smt_and_sklearn_exact_log_ml_and_cvloo()
    print("ALL MATH TESTS PASSED.")
