"""Unified reproducible benchmark runner for SR_BO Kernel Cooking (AeroBest 2027).

Runs Plain GP, Hand-Cooked GP, SMT Spectral Mixture GP, and MAP-Elites Weighted-Tree
Kernel Cooking across selected benchmarks, writing verified CSV/JSON tables and plots
to `experiments/results/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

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
from sr_bo.datasets import TimeSeriesCase, list_datasets, load_dataset
from sr_bo.kernel_sr import map_elites_kernel_cooking
from sr_bo.metrics import regression_metrics

RESULTS_DIR = REPO_ROOT / "experiments" / "results"


def _default_backend(case_name: str) -> str:
    """Use sklearn backend for non-stationary exponential flutter, SMT for stationary/spectral."""
    if case_name.startswith("damped_flutter") or case_name.startswith("hale_ringdown"):
        return "sklearn"
    return "smt"


def plot_case_comparison(
    case: TimeSeriesCase,
    models: dict,
    out_path: Path,
) -> None:
    """Generate clean side-by-side extrapolation plot with 95% predictive intervals."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.plot(case.X_train.ravel(), case.y_train, "k.", ms=4.5, alpha=0.8, label="Train")
    ax.plot(case.X_test.ravel(), case.y_test, "k--", lw=1.3, alpha=0.7, label="Test (ground truth)")

    palette = {
        "Plain GP": "#d95f02",
        "Hand-Cooked GP": "#1b9e77",
        "SMT Spectral Mixture": "#7570b3",
        "MAP-Elites (best BIC)": "#e7298a",
        "MAP-Elites (best CVLOO)": "#2166ac",
    }

    # Dense grid across train + test for smooth curve visualization
    x_min = float(min(case.X_train.min(), case.X_test.min()))
    x_max = float(max(case.X_train.max(), case.X_test.max()))
    X_grid = np.linspace(x_min, x_max, 300).reshape(-1, 1)

    for label, fitted in models.items():
        if fitted is None:
            continue
        mu, _, lo, hi = fitted.predict(X_grid)
        col = palette.get(label, "#333333")
        lw = 2.0 if "MAP-Elites" in label else 1.4
        ax.plot(X_grid.ravel(), mu, color=col, lw=lw, label=f"{label}: {fitted.tree_label}")
        if label in ("MAP-Elites (best BIC)", "Hand-Cooked GP"):
            ax.fill_between(X_grid.ravel(), lo, hi, color=col, alpha=0.14)

    split_x = float(case.X_train.max())
    if split_x < float(case.X_test.max()):
        ax.axvline(split_x, color="0.45", ls=":", lw=1.2)

    ax.set_title(case.title, fontsize=11)
    ax.set_xlabel(case.x_label)
    ax.set_ylabel(case.y_label)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="best", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_single_case(
    case_name: str,
    backend: str | None = None,
    budget: int = 20,
    max_width: int = 3,
    max_depth: int = 2,
    n_start: int = 3,
    seed: int = 42,
    save_dir: Path = RESULTS_DIR,
) -> tuple[list[dict], pd.DataFrame]:
    """Run all baselines + MAP-Elites Kernel Cooking on one benchmark case."""
    save_dir.mkdir(parents=True, exist_ok=True)
    case = load_dataset(case_name)
    be = backend or _default_backend(case.name)
    print(f"\n==================== {case.title} (backend={be}) ====================")
    print(f"  train={len(case.y_train)}, test={len(case.y_test)}, log={case.log_transform}")

    t0 = time.time()
    plain = fit_plain_gp(case, backend=be, n_start=n_start)
    hand = fit_hand_cooked_gp(case, backend=be, n_start=max(3, n_start))

    sm_gp = None
    if be == "smt":
        try:
            sm_gp = fit_spectral_mixture_gp(case, n_components=2, n_start=n_start)
        except Exception as exc:
            print(f"  [warn] SpectralMixture baseline skipped: {exc}")

    me = map_elites_kernel_cooking(
        case=case,
        backend=be,
        max_width=max_width,
        max_depth=max_depth,
        budget=budget,
        n_start=n_start,
        seed=seed,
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
    for label, fitted in models.items():
        mu, std, lo, hi = fitted.predict(case.X_test)
        m = regression_metrics(case.y_test, mu, lo95=lo, hi95=hi, std=std)
        row = {
            "case": case.name,
            "backend": fitted.backend,
            "method": label,
            "kernel_tree": fitted.tree_label,
            "n_leaves": fitted.n_leaves,
            "smoothness": fitted.smoothness,
            "weights": json.dumps(fitted.weights),
            "BIC": round(fitted.bic, 3),
            "CVLOO_RMSE": round(fitted.cvloo_rmse, 5),
            "test_RMSE": round(m["RMSE"], 5),
            "test_MAE": round(m["MAE"], 5),
            "cov95": round(m["cov95"], 4),
            "IS95": round(m["IS95"], 4),
            "NLPD": round(m["NLPD"], 4),
            "elapsed_s": round(elapsed, 2),
        }
        rows.append(row)
        print(
            f"  {label:<24s} | RMSE={m['RMSE']:8.4f} | MAE={m['MAE']:8.4f} "
            f"| cov95={m['cov95']:5.2f} | IS95={m['IS95']:8.3f} | BIC={fitted.bic:8.2f} | {fitted.tree_label}"
        )

    archive_df = me.archive_dataframe()
    archive_df.to_csv(save_dir / f"map_elites_archive_{case.name}.csv", index=False)
    plot_case_comparison(case, models, save_dir / f"forecast_{case.name}.png")
    return rows, archive_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SR_BO Kernel Cooking benchmarks.")
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[
            "mauna_loa",
            "traffic",
            "damped_flutter_damped",
            "damped_flutter_growth",
            "hale_ringdown",
            "hale_gust",
        ],
        help=f"Benchmark cases to run. Registered: {list_datasets()}",
    )
    parser.add_argument("--backend", choices=["smt", "sklearn", "auto"], default="auto")
    parser.add_argument("--budget", type=int, default=18, help="MAP-Elites kernel evaluations per case.")
    parser.add_argument("--max-width", type=int, default=3, help="Max additive weighted branches.")
    parser.add_argument("--max-depth", type=int, default=2, help="Max multiplicative factors per branch.")
    parser.add_argument("--n-start", type=int, default=3, help="Inner MLE restarts per kernel.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    all_rows: list[dict] = []
    for c in args.cases:
        be = None if args.backend == "auto" else args.backend
        rows, _ = run_single_case(
            case_name=c,
            backend=be,
            budget=args.budget,
            max_width=args.max_width,
            max_depth=args.max_depth,
            n_start=args.n_start,
            seed=args.seed,
        )
        all_rows.extend(rows)

    summary_df = pd.DataFrame(all_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(RESULTS_DIR / "benchmark_summary.csv", index=False)
    (RESULTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(all_rows, indent=2), encoding="utf-8"
    )
    print(f"\nSaved summary -> {RESULTS_DIR / 'benchmark_summary.csv'}")


if __name__ == "__main__":
    main()
