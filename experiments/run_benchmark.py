"""Unified reproducible benchmark runner for SR_BO Kernel Cooking (AeroBest 2027).

Evaluates Plain GP, Hand-Cooked Expert GP, SMT Spectral Mixture GP, and elementary-seeded
MAP-Elites Weighted-Tree Kernel Cooking (with Changepoint support on non-stationary aerospace
transients) across canonical time-series and aerospace benchmarks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sr_bo.baselines import fit_hand_cooked_gp, fit_plain_gp, fit_spectral_mixture_gp
from sr_bo.datasets import TimeSeriesCase, load_dataset
from sr_bo.kernel_sr import map_elites_kernel_cooking
from sr_bo.metrics import regression_metrics

RESULTS_DIR = REPO_ROOT / "experiments" / "results"


def _default_config(case_name: str) -> tuple[str, bool]:
    """Return (backend, allow_changepoint) for each benchmark case."""
    if case_name in ("damped_flutter_damped", "damped_flutter_growth"):
        return "sklearn", False
    if case_name.startswith("hale_ringdown"):
        return "sklearn", False
    if case_name.startswith("hale"):
        return "sklearn", True
    return "smt", False


def _eval_model(fitted, case: TimeSeriesCase) -> dict[str, float]:
    mu, std, lo, hi = fitted.predict(case.X_test)
    if case.log_transform:
        lm, ls = fitted.predict_raw_space(case.X_test)
        return regression_metrics(
            case.y_test, mu, lo, hi, log_space_mu=lm, log_space_std=ls
        )
    return regression_metrics(case.y_test, mu, lo, hi, std=std)


def plot_case_comparison(
    case: TimeSeriesCase,
    models: dict,
    out_path: Path,
) -> None:
    """Generate clean side-by-side extrapolation plot with 95% predictive intervals."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.plot(case.X_train.ravel(), case.y_train, "k.", ms=4.5, alpha=0.8, label="Train")
    ax.plot(
        case.X_test.ravel(),
        case.y_test,
        "k--",
        lw=1.3,
        alpha=0.75,
        label="Test (ground truth)",
    )

    palette = {
        "Plain GP": "#d95f02",
        "Hand-Cooked GP": "#1b9e77",
        "SMT Spectral Mixture": "#7570b3",
        "MAP-Elites (best BIC)": "#e7298a",
        "MAP-Elites (best CVLOO)": "#2166ac",
    }

    x_min = float(min(case.X_train.min(), case.X_test.min()))
    x_max = float(max(case.X_train.max(), case.X_test.max()))
    X_grid = np.linspace(x_min, x_max, 320).reshape(-1, 1)

    for label, fitted in models.items():
        if fitted is None:
            continue
        mu, _, lo, hi = fitted.predict(X_grid)
        col = palette.get(label, "#333333")
        lw = 2.0 if "MAP-Elites" in label else 1.4
        ax.plot(
            X_grid.ravel(), mu, color=col, lw=lw, label=f"{label}: {fitted.tree_label}"
        )
        if label in ("MAP-Elites (best BIC)", "Hand-Cooked GP"):
            ax.fill_between(X_grid.ravel(), lo, hi, color=col, alpha=0.14)

    split_x = float(case.X_train.max())
    if split_x < float(case.X_test.max()):
        ax.axvline(split_x, color="0.45", ls=":", lw=1.2)

    ax.set_title(case.title, fontsize=11)
    ax.set_xlabel(case.x_label)
    ax.set_ylabel(case.y_label)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="best", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_single_case(
    case_name: str,
    backend: str | None = None,
    trend: str | None = None,
    allow_changepoint: bool | None = None,
    budget: int = 24,
    max_width: int = 3,
    max_depth: int = 2,
    n_start: int = 3,
    seed: int = 42,
    tag: str | None = None,
    save_dir: Path = RESULTS_DIR,
) -> tuple[list[dict], pd.DataFrame]:
    """Run all baselines + elementary-seeded MAP-Elites Kernel Cooking on one benchmark case."""
    save_dir.mkdir(parents=True, exist_ok=True)
    case = load_dataset(case_name)
    def_be, def_cp = _default_config(case.name)
    be = backend or def_be
    use_cp = def_cp if allow_changepoint is None else allow_changepoint
    tr = trend or case.default_trend
    case_id = tag or case.name

    print(
        f"\n==================== {case.title} [{case_id}] (backend={be}, trend={tr}, cp={use_cp}) ===================="
    )
    print(
        f"  train={len(case.y_train)}, test={len(case.y_test)}, log={case.log_transform}"
    )

    t0 = time.time()
    plain = fit_plain_gp(
        case, backend=be, trend="constant" if be == "smt" else None, n_start=n_start
    )
    hand = fit_hand_cooked_gp(case, backend=be, trend=tr, n_start=max(3, n_start))

    sm_gp = None
    if be == "smt":
        try:
            sm_gp = fit_spectral_mixture_gp(
                case, n_components=2, trend=tr, n_start=n_start
            )
        except Exception as exc:
            print(f"  [warn] SpectralMixture baseline skipped: {exc}")

    me = map_elites_kernel_cooking(
        case=case,
        backend=be,
        trend=tr,
        max_width=max_width,
        max_depth=max_depth,
        budget=budget,
        n_start=n_start,
        seed=seed,
        seed_mode="elementary",
        allow_changepoint=use_cp,
        verbose=True,
    )
    elapsed = time.time() - t0

    models = {
        "Plain GP": plain,
        "Hand-Cooked GP": hand,
    }
    if sm_gp is not None:
        models["SMT Spectral Mixture"] = sm_gp
    models["MAP-Elites (best BIC)"] = me.best_bic
    if me.best_cvloo.tree_label != me.best_bic.tree_label:
        models["MAP-Elites (best CVLOO)"] = me.best_cvloo

    rows: list[dict] = []
    for m_name, fitted in models.items():
        met = _eval_model(fitted, case)
        row = {
            "case": case_id,
            "backend": be,
            "trend": fitted.trend,
            "method": m_name,
            "kernel_tree": fitted.tree_label,
            "n_leaves": fitted.n_leaves,
            "n_params": fitted.n_params,
            "smoothness": fitted.smoothness,
            "weights": fitted.weights,
            "BIC": round(fitted.bic, 3),
            "CVLOO_RMSE": round(fitted.cvloo_rmse, 5),
            "CVLOO_NLPD": round(fitted.cvloo_nlpd, 4),
            "test_RMSE": round(met["RMSE"], 5),
            "test_MAE": round(met["MAE"], 5),
            "cov95": round(met["cov95"], 4),
            "IS95": round(met["IS95"], 4),
            "NLPD": round(met["NLPD"], 4),
            "elapsed_s": round(elapsed, 2),
        }
        rows.append(row)
        print(
            f"  {m_name:24s} | RMSE={met['RMSE']:8.4f} | MAE={met['MAE']:8.4f} | "
            f"cov95={met['cov95']:5.2f} | IS95={met['IS95']:7.3f} | "
            f"BIC={fitted.bic:8.2f} | CVLOO={fitted.cvloo_rmse:7.4f} | {fitted.tree_label}"
        )

    arch_df = me.archive_dataframe()
    arch_df.to_csv(save_dir / f"map_elites_archive_{case_id}.csv", index=False)
    plot_case_comparison(case, models, save_dir / f"forecast_{case_id}.png")
    return rows, arch_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SR_BO AeroBest 2027 benchmark suite."
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[
            "mauna_loa",
            "mauna_loa_const",
            "traffic",
            "sinc",
            "damped_flutter_damped",
            "damped_flutter_growth",
            "hale_ringdown",
            "hale_gust",
        ],
        help="Benchmark cases to run.",
    )
    parser.add_argument(
        "--budget", type=int, default=24, help="MAP-Elites evaluation budget (SMT)."
    )
    parser.add_argument(
        "--sklearn-budget", type=int, default=32, help="MAP-Elites budget (sklearn)."
    )
    parser.add_argument(
        "--n-start", type=int, default=2, help="Multi-start optimizer restarts (SMT)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    all_rows: list[dict] = []
    for cname in args.cases:
        if cname == "mauna_loa_const":
            # Rasmussen & Williams (2006) zero-trend setting: kernel must learn the rising trend itself
            rows, _ = run_single_case(
                case_name="mauna_loa",
                backend="sklearn",
                trend="constant",
                allow_changepoint=False,
                budget=min(args.sklearn_budget, 18),
                n_start=2,
                seed=args.seed,
                tag="mauna_loa_zero_trend",
            )
        else:
            def_be, def_cp = _default_config(cname)
            b = args.sklearn_budget if def_be == "sklearn" else args.budget
            ns = 3 if def_be == "sklearn" else args.n_start
            rows, _ = run_single_case(
                case_name=cname,
                backend=def_be,
                allow_changepoint=def_cp,
                budget=b,
                n_start=ns,
                seed=args.seed,
            )
        all_rows.extend(rows)

    summary = pd.DataFrame(all_rows)
    out_csv = RESULTS_DIR / "benchmark_summary.csv"
    summary.to_csv(out_csv, index=False)
    (RESULTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(all_rows, indent=2), encoding="utf-8"
    )
    print(f"\nSaved verified benchmark summary to {out_csv}")
    print(
        summary[
            [
                "case",
                "backend",
                "method",
                "test_RMSE",
                "IS95",
                "cov95",
                "CVLOO_RMSE",
                "kernel_tree",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
