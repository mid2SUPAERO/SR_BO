"""Native SMT Weighted Functional ANOVA Benchmark on the 3D Ishigami Function.

Demonstrates Paul Saves' normalized weighted-kernel formulation:
    R_ANOVA(d) = (sum_j omega_j * prod_{p in S_j} k_{j,p}(d_p)) / (sum_j omega_j)  in [-1, 1],
    with R_ANOVA(0) = 1 and identifiable omega_1 = 1,
directly inside native SMT KRG on the 3D Ishigami benchmark:
    f(x1, x2, x3) = sin(x1) + 7 sin^2(x2) + 0.1 x3^4 sin(x1),  x in [-pi, pi]^3.

Compares:
  1. Standard SMT Product SE: k1(d1)*k2(d2)*k3(d3)
  2. Additive-only SMT ANOVA: (w1 k1 + w2 k2 + w3 k3) / sum(w)
  3. Full 2nd-order Weighted SMT ANOVA (6 terms: x1, x2, x3, x1*x2, x1*x3, x2*x3)
  4. Weight-pruned Sparse SMT ANOVA (keeping branches with learned w_tilde >= 0.05)

Saves `smt_anova_ishigami_summary.csv` and `fig_smt_anova_ishigami.png`.
"""

from __future__ import annotations

import contextlib
import io
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from smt.surrogate_models import KRG

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sr_bo.kernels import SmtDimKernel, SquarExp, WeightedSum, build_smt_anova_kernel
from sr_bo.metrics import exact_cvloo_smt, exact_log_ml_smt, regression_metrics

RESULTS_DIR = REPO_ROOT / "experiments" / "results"


def ishigami(X: np.ndarray, a: float = 7.0, b: float = 0.1) -> np.ndarray:
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    return np.sin(x1) + a * (np.sin(x2) ** 2) + b * (x3**4) * np.sin(x1)


def _lhs(n: int, d: int, lo: float, hi: float, rng: np.random.Generator) -> np.ndarray:
    X = np.zeros((n, d), dtype=float)
    for j in range(d):
        perm = rng.permutation(n)
        u = (perm + rng.random(n)) / n
        X[:, j] = lo + (hi - lo) * u
    return X


def _fit_smt(corr, X_tr: np.ndarray, y_tr: np.ndarray, n_start: int = 3) -> KRG:
    sm = KRG(
        print_global=False,
        corr=corr,
        poly="constant",
        hyper_opt="Cobyla",
        n_start=n_start,
        theta_bounds=[1e-4, 20.0],
        eval_noise=False,
        nugget=1e-8,
    )
    sm.set_training_values(X_tr, y_tr)
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        sm.train()
    return sm


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    n_train, n_test = 80, 1000
    seeds = (0, 1, 2)
    branch_names_full = ["x1", "x2", "x3", "x1*x2", "x1*x3", "x2*x3"]
    # True analytical Sobol variance shares of Ishigami (a=7, b=0.1)
    true_sobol = {
        "x1": 0.3139,
        "x2": 0.4424,
        "x3": 0.0000,
        "x1*x2": 0.0000,
        "x1*x3": 0.2437,
        "x2*x3": 0.0000,
    }

    t0 = time.time()
    rows = []
    learned_w_full = []

    for sd in seeds:
        rng = np.random.default_rng(sd)
        X_tr = _lhs(n_train, 3, -np.pi, np.pi, rng)
        y_tr = ishigami(X_tr)
        X_te = rng.uniform(-np.pi, np.pi, size=(n_test, 3))
        y_te = ishigami(X_te)

        # 1. Standard SMT product squared-exponential kernel
        k_prod = (
            SmtDimKernel(SquarExp([0.5]), 0)
            * SmtDimKernel(SquarExp([0.5]), 1)
            * SmtDimKernel(SquarExp([0.5]), 2)
        )
        # 2. Additive-only SMT ANOVA (3 main effects)
        k_add = build_smt_anova_kernel(3, include_interactions=False)
        # 3. Full 2nd-order Weighted SMT ANOVA (6 terms: main + pairwise interactions)
        k_full = build_smt_anova_kernel(3, include_interactions=True)

        models_spec = [
            ("Product SE (k1*k2*k3)", k_prod, 3),
            ("Additive ANOVA (3 terms)", k_add, int(k_add.theta.size)),
            ("Weighted 2nd-Order ANOVA (6 terms)", k_full, int(k_full.theta.size)),
        ]

        fitted_full = None
        for mname, kern, n_th in models_spec:
            sm = _fit_smt(kern, X_tr, y_tr, n_start=3)
            mu = sm.predict_values(X_te).ravel()
            std = np.sqrt(np.maximum(sm.predict_variances(X_te).ravel(), 1e-12))
            met = regression_metrics(
                y_te, mu, mu - 1.96 * std, mu + 1.96 * std, std=std
            )
            lml = exact_log_ml_smt(sm)
            bic = -2.0 * lml + (n_th + 2) * np.log(n_train)
            loo = exact_cvloo_smt(sm)

            # Verify correlation bounds [-1, 1] on training lags
            d_tr = np.abs(sm.D)
            r_vals = kern(d_tr)
            assert (
                float(r_vals.min()) >= -1.0 - 1e-10
                and float(r_vals.max()) <= 1.0 + 1e-10
            )

            w_str = (
                [round(float(w), 4) for w in kern.normalized_weights]
                if isinstance(kern, WeightedSum)
                else [1.0]
            )
            if mname.startswith("Weighted 2nd-Order"):
                learned_w_full.append(kern.normalized_weights.copy())
                fitted_full = kern

            rows.append(
                {
                    "seed": sd,
                    "model": mname,
                    "n_params": n_th + 2,
                    "BIC": round(bic, 2),
                    "CVLOO_RMSE": round(loo["CVLOO_RMSE"], 4),
                    "test_RMSE": round(met["RMSE"], 4),
                    "test_R2": round(met["R2"], 4),
                    "cov95": round(met["cov95"], 4),
                    "IS95": round(met["IS95"], 4),
                    "weights": w_str,
                }
            )

        # 4. Sparse weight-pruned ANOVA (keep branches with learned w_tilde >= 0.05)
        w_vec = fitted_full.normalized_weights
        kept_idx = [i for i, wv in enumerate(w_vec) if wv >= 0.05]
        if not kept_idx:
            kept_idx = [int(np.argmax(w_vec))]
        kept_names = [branch_names_full[i] for i in kept_idx]

        # Rebuild fresh branches for the kept terms
        def _build_branch(name: str):
            if name == "x1":
                return SmtDimKernel(SquarExp([0.5]), 0)
            if name == "x2":
                return SmtDimKernel(SquarExp([0.5]), 1)
            if name == "x3":
                return SmtDimKernel(SquarExp([0.5]), 2)
            if name == "x1*x2":
                return SmtDimKernel(SquarExp([0.5]), 0) * SmtDimKernel(
                    SquarExp([0.5]), 1
                )
            if name == "x1*x3":
                return SmtDimKernel(SquarExp([0.5]), 0) * SmtDimKernel(
                    SquarExp([0.5]), 2
                )
            return SmtDimKernel(SquarExp([0.5]), 1) * SmtDimKernel(SquarExp([0.5]), 2)

        k_sparse = WeightedSum([_build_branch(nm) for nm in kept_names])
        sm_sp = _fit_smt(k_sparse, X_tr, y_tr, n_start=3)
        mu_s = sm_sp.predict_values(X_te).ravel()
        std_s = np.sqrt(np.maximum(sm_sp.predict_variances(X_te).ravel(), 1e-12))
        met_s = regression_metrics(
            y_te, mu_s, mu_s - 1.96 * std_s, mu_s + 1.96 * std_s, std=std_s
        )
        lml_s = exact_log_ml_smt(sm_sp)
        n_p_s = int(k_sparse.theta.size) + 2
        bic_s = -2.0 * lml_s + n_p_s * np.log(n_train)
        loo_s = exact_cvloo_smt(sm_sp)
        rows.append(
            {
                "seed": sd,
                "model": "Pruned Sparse ANOVA (w_tilde >= 0.05)",
                "n_params": n_p_s,
                "BIC": round(bic_s, 2),
                "CVLOO_RMSE": round(loo_s["CVLOO_RMSE"], 4),
                "test_RMSE": round(met_s["RMSE"], 4),
                "test_R2": round(met_s["R2"], 4),
                "cov95": round(met_s["cov95"], 4),
                "IS95": round(met_s["IS95"], 4),
                "weights": {
                    nm: round(float(wv), 4)
                    for nm, wv in zip(kept_names, k_sparse.normalized_weights)
                },
            }
        )

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(RESULTS_DIR / "smt_anova_ishigami_raw.csv", index=False)

    agg = (
        raw_df.groupby("model", sort=False)
        .agg(
            BIC_med=("BIC", "median"),
            CVLOO_med=("CVLOO_RMSE", "median"),
            RMSE_med=("test_RMSE", "median"),
            RMSE_iqr=(
                "test_RMSE",
                lambda v: float(np.percentile(v, 75) - np.percentile(v, 25)),
            ),
            R2_med=("test_R2", "median"),
            cov95_med=("cov95", "median"),
            IS95_med=("IS95", "median"),
        )
        .reset_index()
    )
    agg.to_csv(RESULTS_DIR / "smt_anova_ishigami_summary.csv", index=False)

    w_arr = np.vstack(learned_w_full)
    w_mean = np.mean(w_arr, axis=0)
    w_std = np.std(w_arr, axis=0)
    print(
        f"\nNative SMT 3D Ishigami ANOVA benchmark finished in {time.time() - t0:.1f}s"
    )
    print(agg.to_string(index=False))
    print(
        "\nLearned normalized ANOVA weights omega_tilde (mean +/- std across 3 seeds) vs True Sobol:"
    )
    for nm, wm, ws in zip(branch_names_full, w_mean, w_std):
        print(
            f"  {nm:6s}: learned w_tilde = {wm:.3f} +/- {ws:.3f}  |  true Sobol S = {true_sobol[nm]:.4f}"
        )

    # Plot 2-panel figure: Left = Learned normalized ANOVA weights vs True Sobol; Right = RMSE & IS95 comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))
    x_pos = np.arange(len(branch_names_full))
    bw = 0.36
    ax1.bar(
        x_pos - bw / 2,
        [true_sobol[nm] for nm in branch_names_full],
        bw,
        color="#2166ac",
        alpha=0.85,
        label="True Sobol variance share",
    )
    ax1.bar(
        x_pos + bw / 2,
        w_mean,
        bw,
        yerr=w_std,
        capsize=3,
        color="#1b9e77",
        alpha=0.85,
        label="Learned SMT $\\tilde{\\omega}_j$ (mean $\\pm$ std)",
    )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(branch_names_full)
    ax1.set_ylabel("Normalized weight / variance share")
    ax1.set_title(
        "Learned Normalized ANOVA Weights $\\tilde{\\omega}_j$ vs. True Sobol",
        fontsize=10,
    )
    ax1.set_ylim(0.0, 0.92)
    ax1.legend(fontsize=8.2, loc="upper left", framealpha=0.92)
    ax1.grid(True, axis="y", alpha=0.25)

    short_models = [
        "Product SE\n(k1*k2*k3)",
        "Additive\nANOVA (3)",
        "Weighted\nANOVA (6)",
        "Pruned Sparse\nANOVA",
    ]
    m_order = [
        "Product SE (k1*k2*k3)",
        "Additive ANOVA (3 terms)",
        "Weighted 2nd-Order ANOVA (6 terms)",
        "Pruned Sparse ANOVA (w_tilde >= 0.05)",
    ]
    rmses = [float(agg.loc[agg["model"] == m, "RMSE_med"].iloc[0]) for m in m_order]
    cols = ["#d95f02", "#7570b3", "#1b9e77", "#2166ac"]
    bars = ax2.bar(
        np.arange(len(short_models)), rmses, color=cols, alpha=0.88, width=0.55
    )
    for bar, val in zip(bars, rmses):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.06,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_xticks(np.arange(len(short_models)))
    ax2.set_xticklabels(short_models, fontsize=8.5)
    ax2.set_ylabel("Median Test RMSE (n_train=80, n_test=1000)")
    ax2.set_title("Native SMT KRG Accuracy on 3D Ishigami (3 Seeds)", fontsize=10)
    ax2.set_ylim(0, max(rmses) * 1.2)
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Native SMT Renormalized Weighted ANOVA Correlation Kernel ($R_T(d) \\in [-1, 1]$)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_smt_anova_ishigami.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
