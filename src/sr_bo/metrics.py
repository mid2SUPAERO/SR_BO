"""Forecasting, uncertainty calibration, exact log-ML, and exact analytical GP CVLOO metrics."""

from __future__ import annotations

import numpy as np


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lo95: np.ndarray | None = None,
    hi95: np.ndarray | None = None,
    std: np.ndarray | None = None,
    log_space_mu: np.ndarray | None = None,
    log_space_std: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute RMSE, MAE, R2, plus optional 95% coverage, width, Interval Score, and exact NLPD.

    When `log_space_mu` and `log_space_std` are supplied (log-transformed positive target),
    computes the exact log-normal Negative Log Predictive Density on the original scale:
        NLPD_lognorm(y) = 0.5 * ln(2*pi*s^2) + ln(y) + (ln(y) - mu)^2 / (2*s^2).
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 0 else float("nan")

    out: dict[str, float] = {"RMSE": rmse, "MAE": mae, "R2": r2}
    if lo95 is not None and hi95 is not None:
        lo = np.asarray(lo95, dtype=float).ravel()
        hi = np.asarray(hi95, dtype=float).ravel()
        out["cov95"] = float(np.mean((yt >= lo) & (yt <= hi)))
        out["width95"] = float(np.mean(hi - lo))
        # Strictly proper Interval Score (Gneiting & Raftery 2007) at alpha = 0.05
        out["IS95"] = float(
            np.mean(
                (hi - lo)
                + 40.0 * np.maximum(lo - yt, 0.0)
                + 40.0 * np.maximum(yt - hi, 0.0)
            )
        )
    else:
        out["cov95"] = float("nan")
        out["width95"] = float("nan")
        out["IS95"] = float("nan")

    if log_space_mu is not None and log_space_std is not None:
        lm = np.asarray(log_space_mu, dtype=float).ravel()
        ls = np.maximum(np.asarray(log_space_std, dtype=float).ravel(), 1e-12)
        ly = np.log(np.maximum(yt, 1e-12))
        out["NLPD"] = float(
            np.mean(
                0.5 * np.log(2.0 * np.pi * ls**2) + ly + 0.5 * ((ly - lm) / ls) ** 2
            )
        )
    elif std is not None:
        s = np.maximum(np.asarray(std, dtype=float).ravel(), 1e-12)
        out["NLPD"] = float(
            np.mean(0.5 * np.log(2.0 * np.pi * s**2) + 0.5 * (err / s) ** 2)
        )
    elif lo95 is not None and hi95 is not None:
        s_approx = np.maximum(
            (np.asarray(hi95).ravel() - np.asarray(lo95).ravel()) / (2.0 * 1.96), 1e-12
        )
        out["NLPD"] = float(
            np.mean(
                0.5 * np.log(2.0 * np.pi * s_approx**2) + 0.5 * (err / s_approx) ** 2
            )
        )
    else:
        out["NLPD"] = float("nan")

    return out


def exact_log_ml_smt(
    sm, log_transform: bool = False, y_log: np.ndarray | None = None
) -> float:
    """Exact Gaussian profile log marginal likelihood on raw y units from a fitted SMT KRG.

    SMT stores the Cholesky factor C (R = C C^T) and dual weights gamma = C^{-T} rho on
    standardized targets y_norma. Hence rho = C^T gamma, the raw-scale MLE variance is
        sigma2_mle = (y_std^2 / n) * ||rho||_2^2,
    and the exact profile log marginal likelihood is:
        ln p(y | X, theta_hat, beta_hat, sigma2_mle)
            = -0.5 * (n * ln(2*pi) + n * ln(sigma2_mle) + 2 * sum(ln diag(C)) + n).
    If log_transform=True (z = ln y), adds the Jacobian term -sum(z_i).
    """
    C = np.asarray(sm.optimal_par["C"], dtype=float)
    gamma = np.asarray(sm.optimal_par["gamma"], dtype=float).ravel()
    y_std = max(float(np.asarray(sm.y_std).ravel()[0]), 1e-12)
    n = C.shape[0]
    rho = C.T @ gamma
    sigma2_mle = max((y_std**2) * float(np.sum(rho**2)) / max(n, 1), 1e-30)
    logdet_R = 2.0 * float(np.sum(np.log(np.maximum(np.diag(C), 1e-30))))
    log_ml = -0.5 * (n * np.log(2.0 * np.pi) + n * np.log(sigma2_mle) + logdet_R + n)
    if log_transform and y_log is not None:
        log_ml -= float(np.sum(y_log))
    return float(log_ml)


def exact_cvloo_smt(sm, y_target: np.ndarray | None = None) -> dict[str, float]:
    """Exact analytical Leave-One-Out CV for a fitted SMT KRG model (Dubrule 1983).

    SMT stores the Cholesky factor C (R = C C^T), orthonormal factor Q of C^{-1} F = Q G,
    dual weights gamma = P_OK y_norm, and raw-scale sigma2_raw = sigma2_norm * y_std^2, where:
        P_OK = R^{-1} - R^{-1} F (F^T R^{-1} F)^{-1} F^T R^{-1} = C^{-T} (I - Q Q^T) C^{-1}.
    Hence exact LOO residuals and variances in raw target units require zero refits:
        e_i^LOO = y_std * gamma_i / (P_OK)_{ii},   var_i^LOO = sigma2_raw / (P_OK)_{ii}.
    """
    try:
        C = np.asarray(sm.optimal_par["C"], dtype=float)
        Q = np.asarray(sm.optimal_par["Q"], dtype=float)
        gamma = np.asarray(sm.optimal_par["gamma"], dtype=float).ravel()
        y_std = float(np.asarray(sm.y_std).ravel()[0])
        sigma2_raw = float(np.asarray(sm.optimal_par["sigma2"]).ravel()[0])

        n = C.shape[0]
        if Q.ndim == 1:
            Q = Q.reshape(-1, 1)
        C_inv = np.linalg.solve(C, np.eye(n))
        R_inv_diag = np.sum(C_inv**2, axis=0)
        Qt_Cinv = Q.T @ C_inv
        proj_diag = np.sum(Qt_Cinv**2, axis=0)
        diag_P = np.maximum(R_inv_diag - proj_diag, 1e-12)

        e_loo = (gamma / diag_P) * y_std
        # NOTE: sm.optimal_par["sigma2"] is already multiplied by y_std^2 in SMT 2.x!
        var_loo = np.maximum(sigma2_raw / diag_P, 1e-12)
        std_loo = np.sqrt(var_loo)

        cvloo_rmse = float(np.sqrt(np.mean(e_loo**2)))
        cvloo_mae = float(np.mean(np.abs(e_loo)))
        cvloo_nlpd = float(
            np.mean(
                0.5 * np.log(2.0 * np.pi * std_loo**2) + 0.5 * (e_loo / std_loo) ** 2
            )
        )
        return {
            "CVLOO_RMSE": cvloo_rmse,
            "CVLOO_MAE": cvloo_mae,
            "CVLOO_NLPD": cvloo_nlpd,
        }
    except Exception:
        return {
            "CVLOO_RMSE": float("inf"),
            "CVLOO_MAE": float("inf"),
            "CVLOO_NLPD": float("inf"),
        }


def exact_cvloo_sklearn(gpr, y_train: np.ndarray) -> dict[str, float]:
    """Exact analytical LOO-CV for a fitted scikit-learn GaussianProcessRegressor (RW Eq. 5.12)."""
    try:
        L = np.asarray(gpr.L_, dtype=float)
        alpha = np.asarray(gpr.alpha_, dtype=float).ravel()
        n = L.shape[0]
        L_inv = np.linalg.solve(L, np.eye(n))
        K_inv_diag = np.maximum(np.sum(L_inv**2, axis=0), 1e-12)
        raw_std = getattr(gpr, "_y_train_std", None)
        if raw_std is None:
            y_std = 1.0
        else:
            y_std = float(np.asarray(raw_std, dtype=float).ravel()[0])
        e_loo = (alpha / K_inv_diag) * y_std
        std_loo = np.sqrt(1.0 / K_inv_diag) * y_std
        return {
            "CVLOO_RMSE": float(np.sqrt(np.mean(e_loo**2))),
            "CVLOO_MAE": float(np.mean(np.abs(e_loo))),
            "CVLOO_NLPD": float(
                np.mean(
                    0.5 * np.log(2.0 * np.pi * std_loo**2)
                    + 0.5 * (e_loo / std_loo) ** 2
                )
            ),
        }
    except Exception:
        return {
            "CVLOO_RMSE": float("inf"),
            "CVLOO_MAE": float("inf"),
            "CVLOO_NLPD": float("inf"),
        }
