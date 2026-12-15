"""Rasmussen-style Additive Posterior Component Decomposition & 2D HALE Spatio-Temporal ANOVA.

Generates two high-value physics/interpretability experiments:
  1. Exact posterior component decomposition (`fig_decomposition.png`):
       - Left: Mauna Loa CO2 (zero polynomial trend; kernel learns trend + seasonal + medium-scale).
       - Right: Real HALE Full Gust (`CP(SE -> EXPD*PER)` separating forced gust vs. damped ringdown).
  2. 2D Spatio-Temporal HALE Wing Surrogate (`hale_2d_anova_summary.csv` & `fig_hale_2d_anova.png`):
       Predicting vertical wing displacement y(t, z) jointly across time t and spanwise coordinate
       z in {inboard=0.25, midspan=0.50, wingtip=1.00}, comparing Isotropic 2D SE vs. Separable ANOVA
       vs. Physics-Informed 2D Changepoint ANOVA.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ExpSineSquared,
    WhiteKernel,
)
from sklearn.gaussian_process.kernels import ConstantKernel as C

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sr_bo.datasets import DATA_DIR, load_dataset
from sr_bo.kernel_sr import (
    decompose_additive_components,
    fit_weighted_tree_gp,
    make_changepoint_tree,
    make_leaf,
)
from sr_bo.kernels import (
    ChangepointKernel,
    DimKernel,
    ExpEnvelope,
    spectral_period_hints,
)
from sr_bo.metrics import exact_cvloo_sklearn, regression_metrics

RESULTS_DIR = REPO_ROOT / "experiments" / "results"


def run_rasmussen_decomposition() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Mauna Loa CO2 with zero-polynomial trend (Rasmussen & Williams §5.4.3 / onepointfive style)
    co2 = load_dataset("mauna_loa")
    w_year = 2.0 * np.pi / 1.0
    tree_co2 = (
        (make_leaf("SE"),),
        (make_leaf("PER", omega=w_year), make_leaf("SE")),
        (make_leaf("RQ"),),
    )
    fit_co2 = fit_weighted_tree_gp(
        tree=tree_co2,
        X_train=co2.X_train,
        y_train=co2.y_train,
        backend="sklearn",
        trend="constant",
        omegas=[w_year],
        n_start=5,
        seed=42,
    )
    mu_c, std_c, lo_c, hi_c = fit_co2.predict(co2.X_test)
    met_c = regression_metrics(co2.y_test, mu_c, lo_c, hi_c, std=std_c)
    Xg_co2 = np.linspace(co2.X_train.min(), co2.X_test.max(), 400).reshape(-1, 1)
    dec_co2 = decompose_additive_components(fit_co2, co2.X_train, Xg_co2)
    print(
        f"[Mauna Loa zero-trend sklearn] RMSE={met_c['RMSE']:.3f} | cov95={met_c['cov95']:.2f} | "
        f"IS95={met_c['IS95']:.2f} | recon_err={dec_co2['max_recon_err']:.2e}"
    )

    # 2. HALE Full Gust with ChangepointKernel (forced gust SE -> damped ringdown EXPD*PER)
    hale = load_dataset("hale_gust")
    oms_h = spectral_period_hints(hale.X_train, hale.y_train, k=2)
    w_h = oms_h[0] if oms_h else 6.0
    tree_hale = make_changepoint_tree(
        (make_leaf("SE"),),
        (make_leaf("EXPD", rate=0.8), make_leaf("PER", omega=w_h)),
    )
    fit_hale = fit_weighted_tree_gp(
        tree=tree_hale,
        X_train=hale.X_train,
        y_train=hale.y_train,
        backend="sklearn",
        trend="constant",
        omegas=oms_h,
        n_start=6,
        seed=0,
    )
    mu_h, std_h, lo_h, hi_h = fit_hale.predict(hale.X_test)
    met_h = regression_metrics(hale.y_test, mu_h, lo_h, hi_h, std=std_h)
    Xg_hale = np.linspace(hale.X_train.min(), hale.X_test.max(), 350).reshape(-1, 1)
    dec_hale = decompose_additive_components(fit_hale, hale.X_train, Xg_hale)
    x0_cp = fit_hale.extra.get("changepoint_x0", float("nan"))
    print(
        f"[HALE Full Gust Changepoint]   RMSE={met_h['RMSE']:.4f} | cov95={met_h['cov95']:.2f} | "
        f"IS95={met_h['IS95']:.3f} | x0={x0_cp:.2f} | recon_err={dec_hale['max_recon_err']:.2e}"
    )

    # Plot 3x2 decomposition figure
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 8.2))

    # Left column: Mauna Loa CO2
    # Panel (0,0): Full forecast
    ax = axes[0, 0]
    ax.plot(
        co2.X_train.ravel(),
        co2.y_train,
        "k.",
        ms=2.5,
        alpha=0.6,
        label="Train (1958–1993)",
    )
    ax.plot(co2.X_test.ravel(), co2.y_test, "k--", lw=1.2, label="Test (1993–2002)")
    ax.plot(
        dec_co2["X_grid"],
        dec_co2["mu_total"],
        "#1b9e77",
        lw=1.6,
        label=f"Total GP (RMSE={met_c['RMSE']:.2f})",
    )
    ax.fill_between(
        dec_co2["X_grid"],
        dec_co2["mu_total"] - 1.96 * dec_co2["std_total"],
        dec_co2["mu_total"] + 1.96 * dec_co2["std_total"],
        color="#1b9e77",
        alpha=0.18,
    )
    ax.axvline(float(co2.X_train.max()), color="0.45", ls=":", lw=1.1)
    ax.set_title("Mauna Loa CO2 (Zero-Trend Additive Decomposition)", fontsize=10.5)
    ax.set_ylabel("CO2 (ppm)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Identify components (Mean offset + SE trend + PER*SE seasonal + RQ medium-scale)
    mean_off = next(
        (c["mean"] for c in dec_co2["components"] if "Mean" in c["name"]), 0.0
    )
    comp_trend = next(
        c
        for c in dec_co2["components"]
        if "Branch" in c["name"] and "SE" in c["name"] and "PER" not in c["name"]
    )
    comp_seas = next(c for c in dec_co2["components"] if "PER" in c["name"])
    comp_rq = next(c for c in dec_co2["components"] if "RQ" in c["name"])

    ax = axes[1, 0]
    ax.plot(
        dec_co2["X_grid"],
        comp_trend["mean"] + mean_off,
        "#2166ac",
        lw=1.8,
        label="Secular trend (SE + offset)",
    )
    ax.fill_between(
        dec_co2["X_grid"],
        comp_trend["mean"] + mean_off - 1.96 * comp_trend["std"],
        comp_trend["mean"] + mean_off + 1.96 * comp_trend["std"],
        color="#2166ac",
        alpha=0.18,
    )
    ax.axvline(float(co2.X_train.max()), color="0.45", ls=":", lw=1.1)
    ax.set_ylabel("Trend (ppm)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.25)

    ax = axes[2, 0]
    ax.plot(
        dec_co2["X_grid"],
        comp_seas["mean"],
        "#e7298a",
        lw=1.4,
        label="Annual cycle (PER*SE)",
    )
    ax.plot(
        dec_co2["X_grid"],
        comp_rq["mean"],
        "#d95f02",
        lw=1.3,
        label="Medium-term anomalies (RQ)",
    )
    ax.axvline(float(co2.X_train.max()), color="0.45", ls=":", lw=1.1)
    ax.set_ylabel("Oscillation / anomaly (ppm)")
    ax.set_xlabel("Year")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Right column: HALE Full Gust Changepoint Decomposition
    ax = axes[0, 1]
    ax.plot(hale.X_train.ravel(), hale.y_train, "k.", ms=3.5, alpha=0.7, label="Train")
    ax.plot(
        hale.X_test.ravel(), hale.y_test, "k--", lw=1.3, label="Test (ground truth)"
    )
    ax.plot(
        dec_hale["X_grid"],
        dec_hale["mu_total"],
        "#e7298a",
        lw=1.7,
        label=f"CP GP (RMSE={met_h['RMSE']:.3f})",
    )
    ax.fill_between(
        dec_hale["X_grid"],
        dec_hale["mu_total"] - 1.96 * dec_hale["std_total"],
        dec_hale["mu_total"] + 1.96 * dec_hale["std_total"],
        color="#e7298a",
        alpha=0.16,
    )
    ax.axvline(
        float(hale.X_train.max()),
        color="0.45",
        ls=":",
        lw=1.1,
        label="Train/test split",
    )
    ax.axvline(
        x0_cp,
        color="#2166ac",
        ls="-.",
        lw=1.3,
        label=f"Learned changepoint x0={x0_cp:.2f}",
    )
    ax.set_title("HALE Full Gust (Learned Changepoint Decomposition)", fontsize=10.5)
    ax.set_ylabel("Wingtip disp.")
    ax.legend(fontsize=7.2, loc="upper right")
    ax.grid(True, alpha=0.25)

    pre_c, post_c = dec_hale["components"][0], dec_hale["components"][1]
    ax = axes[1, 1]
    ax.plot(dec_hale["X_grid"], pre_c["mean"], "#2166ac", lw=1.7, label=pre_c["name"])
    ax.fill_between(
        dec_hale["X_grid"],
        pre_c["mean"] - 1.96 * pre_c["std"],
        pre_c["mean"] + 1.96 * pre_c["std"],
        color="#2166ac",
        alpha=0.18,
    )
    ax.axvline(x0_cp, color="#2166ac", ls="-.", lw=1.2)
    ax.set_ylabel("Forced gust mode")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, alpha=0.25)

    ax = axes[2, 1]
    ax.plot(dec_hale["X_grid"], post_c["mean"], "#1b9e77", lw=1.7, label=post_c["name"])
    ax.fill_between(
        dec_hale["X_grid"],
        post_c["mean"] - 1.96 * post_c["std"],
        post_c["mean"] + 1.96 * post_c["std"],
        color="#1b9e77",
        alpha=0.18,
    )
    ax.axvline(x0_cp, color="#2166ac", ls="-.", lw=1.2)
    ax.axvline(float(hale.X_train.max()), color="0.45", ls=":", lw=1.1)
    ax.set_ylabel("Damped ringdown mode")
    ax.set_xlabel("Normalized gust time (step / 100)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_decomposition.png", dpi=180)
    plt.close(fig)


def run_hale_2d_anova() -> None:
    """2D Spatio-Temporal HALE Wing Surrogate y(t, span_z) across inboard, midspan & wingtip."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "hale_gust_response.csv")
    ep0 = df[df["episode"] == 0].reset_index(drop=True)
    t_all = (ep0["step"].to_numpy(dtype=float) - float(ep0["step"].iloc[0])) / 100.0
    stations = [
        ("inboard", 0.25, "disp_node1_inboard"),
        ("midspan", 0.50, "disp_node4_midspan"),
        ("wingtip", 1.00, "disp_node8_wingtip"),
    ]
    n_split = int(len(t_all) * 0.65)
    tr_idx = np.arange(0, n_split, 6)
    te_idx = np.arange(n_split, len(t_all), 3)

    X_tr_list, y_tr_list, X_te_list, y_te_list = [], [], [], []
    for _, z_pos, col in stations:
        y_col = ep0[col].to_numpy(dtype=float)
        X_tr_list.append(np.column_stack([t_all[tr_idx], np.full(len(tr_idx), z_pos)]))
        y_tr_list.append(y_col[tr_idx])
        X_te_list.append(np.column_stack([t_all[te_idx], np.full(len(te_idx), z_pos)]))
        y_te_list.append(y_col[te_idx])

    X_tr = np.vstack(X_tr_list)
    y_tr = np.concatenate(y_tr_list)
    X_te = np.vstack(X_te_list)
    y_te = np.concatenate(y_te_list)

    # Dominant wingtip ringdown frequency
    oms = spectral_period_hints(
        t_all[tr_idx], ep0["disp_node8_wingtip"].to_numpy(dtype=float)[tr_idx], k=2
    )
    per = 2.0 * np.pi / oms[0] if oms else 1.7
    t_span = float(X_tr[:, 0].max() - X_tr[:, 0].min())

    k_iso = C(1.0) * RBF(
        length_scale=1.0, length_scale_bounds=(1e-2, 1e2)
    ) + WhiteKernel(1e-3, (1e-7, 1e1))
    k_anova_se = C(1.0) * DimKernel(RBF(1.0, (1e-2, 1e2)), dim=0) * DimKernel(
        RBF(0.5, (1e-2, 1e2)), dim=1
    ) + WhiteKernel(1e-3, (1e-7, 1e1))
    k_cp_anova = ChangepointKernel(
        k1=C(1.0) * DimKernel(RBF(1.0, (1e-2, 1e2)), dim=0),
        k2=C(1.0)
        * DimKernel(ExpEnvelope(0.7, (1e-3, 2.5), sign=-1.0), dim=0)
        * DimKernel(
            ExpSineSquared(1.0, per, (1e-2, 1e2), (0.3 * per, 3.0 * per)), dim=0
        ),
        x0=0.6 * t_span,
        x0_bounds=(0.2 * t_span, 0.9 * t_span),
        steepness=8.0 / t_span,
        steepness_bounds=(1.0 / t_span, 60.0 / t_span),
    ) * DimKernel(RBF(0.5, (1e-2, 1e2)), dim=1) + WhiteKernel(1e-3, (1e-7, 1e1))

    specs = [
        ("2D Isotropic SE(t, z)", k_iso, True),
        ("2D Separable SE(t)*SE(z)", k_anova_se, True),
        ("2D Changepoint ANOVA CP(SE->EXPD*PER)(t)*SE(z)", k_cp_anova, False),
    ]

    rows = []
    preds_map = {}
    print(
        f"\n=== 2D Spatio-Temporal HALE ANOVA (n_train={len(y_tr)}, n_test={len(y_te)}) ==="
    )
    for name, kern, norm_y in specs:
        gpr = GaussianProcessRegressor(
            kernel=kern, n_restarts_optimizer=4, normalize_y=norm_y, random_state=42
        ).fit(X_tr, y_tr)
        mu, std = gpr.predict(X_te, return_std=True)
        lo, hi = mu - 1.96 * std, mu + 1.96 * std
        met = regression_metrics(y_te, mu, lo, hi, std=std)
        lml = float(gpr.log_marginal_likelihood_value_)
        if norm_y:
            lml -= len(y_tr) * np.log(max(float(np.std(y_tr)), 1e-12))
        n_p = len(gpr.kernel_.theta) + (1 if norm_y else 0)
        bic = -2.0 * lml + n_p * np.log(len(y_tr))
        loo = exact_cvloo_sklearn(gpr, y_tr)
        preds_map[name] = gpr
        rows.append(
            {
                "model": name,
                "BIC": round(bic, 2),
                "CVLOO_RMSE": round(loo["CVLOO_RMSE"], 5),
                "test_RMSE": round(met["RMSE"], 4),
                "test_MAE": round(met["MAE"], 4),
                "cov95": round(met["cov95"], 4),
                "IS95": round(met["IS95"], 4),
            }
        )
        print(
            f"  {name:48s} | RMSE={met['RMSE']:.4f} | IS95={met['IS95']:.3f} | "
            f"cov95={met['cov95']:.2f} | BIC={bic:7.1f} | CVLOO={loo['CVLOO_RMSE']:.5f}"
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "hale_2d_anova_summary.csv", index=False)

    # Plot 3 spanwise stations predicted jointly by 2D models
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9), sharex=True)
    t_grid = np.linspace(t_all.min(), t_all.max(), 260)
    col_map = {
        "2D Isotropic SE(t, z)": "#d95f02",
        "2D Separable SE(t)*SE(z)": "#7570b3",
        "2D Changepoint ANOVA CP(SE->EXPD*PER)(t)*SE(z)": "#1b9e77",
    }
    for ax, (sname, z_pos, col_name) in zip(axes, stations):
        y_col = ep0[col_name].to_numpy(dtype=float)
        ax.plot(t_all[tr_idx], y_col[tr_idx], "k.", ms=3.5, alpha=0.75, label="Train")
        ax.plot(t_all[te_idx], y_col[te_idx], "k--", lw=1.3, label="Test")
        Xg = np.column_stack([t_grid, np.full(len(t_grid), z_pos)])
        for mname, gpr in preds_map.items():
            mu, std = gpr.predict(Xg, return_std=True)
            short = (
                "Iso SE"
                if "Isotropic" in mname
                else ("Sep SE*SE" if "Separable" in mname else "CP-ANOVA")
            )
            ax.plot(
                t_grid,
                mu,
                color=col_map[mname],
                lw=1.8 if short == "CP-ANOVA" else 1.3,
                label=short,
            )
            if short == "CP-ANOVA":
                ax.fill_between(
                    t_grid,
                    mu - 1.96 * std,
                    mu + 1.96 * std,
                    color=col_map[mname],
                    alpha=0.16,
                )
        ax.axvline(float(t_all[tr_idx[-1]]), color="0.45", ls=":", lw=1.1)
        ax.set_title(f"{sname.capitalize()} (z = {z_pos:.2f})", fontsize=10)
        ax.set_xlabel("Normalized time (step / 100)")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Vertical wing displacement")
    axes[2].legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    fig.suptitle(
        "Joint 2D Spatio-Temporal HALE Wing Surrogate y(t, z): Isotropic vs. Separable vs. Changepoint ANOVA",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_hale_2d_anova.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_rasmussen_decomposition()
    run_hale_2d_anova()
