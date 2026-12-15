"""Multi-seed fair comparison of MAP-Elites vs CKS-Greedy vs Random Search at equal budget.

Answers key evolutionary-computation validation requirements:
  - Strictly elementary depth-1 initialization (`seed_mode="elementary"`, ZERO composite seeds).
  - Equal evaluation budget B = 28 across MAP-Elites, CKS-Greedy (Duvenaud 2013), and Random Search.
  - 5 independent seeds per benchmark reporting median + IQR of BIC, Test RMSE, and Archive Coverage.
  - Generates convergence curves (`fig_search_convergence.png`) and 2D archive heatmap (`fig_map_elites_archive.png`).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sr_bo.datasets import load_dataset
from sr_bo.kernel_sr import (
    SMOOTHNESS_CLASSES,
    cks_greedy_kernel_cooking,
    map_elites_kernel_cooking,
    random_search_kernel_cooking,
)
from sr_bo.metrics import regression_metrics

RESULTS_DIR = REPO_ROOT / "experiments" / "results"


def _eval_rmse(fitted, case) -> tuple[float, float]:
    mu, std, lo, hi = fitted.predict(case.X_test)
    if case.log_transform:
        lm, ls = fitted.predict_raw_space(case.X_test)
        m = regression_metrics(
            case.y_test, mu, lo, hi, log_space_mu=lm, log_space_std=ls
        )
    else:
        m = regression_metrics(case.y_test, mu, lo, hi, std=std)
    return m["RMSE"], m["IS95"]


def run_multiseed_comparison(
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    budget: int = 28,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cases_cfg = [
        ("traffic", "sklearn", False, "Airline Traffic (log-space)"),
        ("damped_flutter_damped", "sklearn", False, "Analytical Damped Flutter"),
        ("damped_flutter_growth", "sklearn", False, "Analytical Growing Flutter"),
        ("hale_gust", "sklearn", True, "HALE Full Gust (with Changepoint)"),
    ]
    methods = [
        ("Random-Search", random_search_kernel_cooking),
        ("CKS-Greedy", cks_greedy_kernel_cooking),
        ("MAP-Elites", map_elites_kernel_cooking),
    ]

    rows: list[dict] = []
    traces: dict[tuple[str, str], list[pd.DataFrame]] = {}
    sample_archives: dict[str, tuple[pd.DataFrame, list]] = {}

    t_global = time.time()
    for cname, be, use_cp, nice_title in cases_cfg:
        case = load_dataset(cname)
        print(
            f"\n=== Multi-seed search comparison: {nice_title} (seeds={len(seeds)}, B={budget}) ==="
        )
        for mname, fn in methods:
            traces[(cname, mname)] = []
            for sd in seeds:
                t0 = time.time()
                res = fn(
                    case=case,
                    backend=be,
                    max_width=3,
                    max_depth=2,
                    budget=budget,
                    n_start=2,
                    seed=sd,
                    allow_changepoint=use_cp,
                    verbose=False,
                )
                dt = time.time() - t0
                rmse, is95 = _eval_rmse(res.best_bic, case)
                rows.append(
                    {
                        "case": cname,
                        "method": mname,
                        "seed": sd,
                        "best_BIC": round(res.best_bic.bic, 3),
                        "best_CVLOO": round(res.best_cvloo.cvloo_rmse, 5),
                        "test_RMSE": round(rmse, 5),
                        "IS95": round(is95, 4),
                        "n_cells": len(res.archive),
                        "n_pareto": len(res.pareto_front),
                        "best_tree": res.best_bic.tree_label,
                        "elapsed_s": round(dt, 2),
                    }
                )
                traces[(cname, mname)].append(res.history_dataframe())
                if mname == "MAP-Elites" and sd == seeds[0]:
                    sample_archives[cname] = (res.archive_dataframe(), res.pareto_front)

            sub = [r for r in rows if r["case"] == cname and r["method"] == mname]
            med_bic = float(np.median([r["best_BIC"] for r in sub]))
            med_rmse = float(np.median([r["test_RMSE"] for r in sub]))
            med_cells = float(np.median([r["n_cells"] for r in sub]))
            print(
                f"  {mname:14s} | med BIC={med_bic:8.2f} | med RMSE={med_rmse:7.4f} | "
                f"med cells={med_cells:4.1f} | ex: {sub[0]['best_tree']}"
            )

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(RESULTS_DIR / "search_comparison_raw.csv", index=False)

    # Aggregated summary table (median [IQR] across 5 seeds)
    agg_rows = []
    for cname, _, _, nice_title in cases_cfg:
        for mname, _ in methods:
            sub = raw_df[(raw_df["case"] == cname) & (raw_df["method"] == mname)]

            def _q(col):
                v = sub[col].to_numpy(dtype=float)
                return float(np.median(v)), float(
                    np.percentile(v, 75) - np.percentile(v, 25)
                )

            mb, ib = _q("best_BIC")
            mr, ir = _q("test_RMSE")
            mc, ic = _q("n_cells")
            mp, _ip = _q("n_pareto")
            agg_rows.append(
                {
                    "case": cname,
                    "title": nice_title,
                    "method": mname,
                    "BIC_med": round(mb, 2),
                    "BIC_iqr": round(ib, 2),
                    "RMSE_med": round(mr, 4),
                    "RMSE_iqr": round(ir, 4),
                    "cells_med": round(mc, 1),
                    "cells_iqr": round(ic, 1),
                    "pareto_med": round(mp, 1),
                    "top_tree": sub.sort_values("best_BIC").iloc[0]["best_tree"],
                }
            )
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(RESULTS_DIR / "search_comparison_summary.csv", index=False)
    print(f"\nMulti-seed comparison finished in {time.time() - t_global:.1f}s")
    print(
        agg_df[
            [
                "case",
                "method",
                "BIC_med",
                "BIC_iqr",
                "RMSE_med",
                "RMSE_iqr",
                "cells_med",
            ]
        ].to_string(index=False)
    )

    # --- Figure 1: Convergence curves (Best BIC + Archive Coverage) across 4 benchmarks ---
    colors = {
        "Random-Search": "#7570b3",
        "CKS-Greedy": "#d95f02",
        "MAP-Elites": "#1b9e77",
    }
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.2), sharex="col")
    eval_grid = np.arange(1, budget + 1)

    for col_idx, (cname, _, _, nice_title) in enumerate(cases_cfg):
        ax_bic = axes[0, col_idx]
        ax_cov = axes[1, col_idx]
        for mname, _ in methods:
            bic_mat, cov_mat = [], []
            for hdf in traces[(cname, mname)]:
                if hdf.empty:
                    continue
                # Pad last value if method finished slightly early
                b_vals = hdf["best_bic"].to_numpy(dtype=float)
                c_vals = hdf["n_cells"].to_numpy(dtype=float)
                if len(b_vals) < budget:
                    b_vals = np.pad(b_vals, (0, budget - len(b_vals)), mode="edge")
                    c_vals = np.pad(c_vals, (0, budget - len(c_vals)), mode="edge")
                bic_mat.append(b_vals[:budget])
                cov_mat.append(c_vals[:budget])
            bic_arr = np.vstack(bic_mat)
            cov_arr = np.vstack(cov_mat)
            col = colors[mname]

            for ax, arr in [(ax_bic, bic_arr), (ax_cov, cov_arr)]:
                med = np.median(arr, axis=0)
                q25 = np.percentile(arr, 25, axis=0)
                q75 = np.percentile(arr, 75, axis=0)
                ax.plot(eval_grid, med, color=col, lw=2.0, label=mname)
                ax.fill_between(eval_grid, q25, q75, color=col, alpha=0.18)

        ax_bic.set_title(nice_title, fontsize=10)
        ax_bic.grid(True, alpha=0.25)
        ax_cov.grid(True, alpha=0.25)
        ax_cov.set_xlabel("Kernel evaluations")
        if col_idx == 0:
            ax_bic.set_ylabel("Best training BIC (lower is better)")
            ax_cov.set_ylabel("Filled QD archive cells")
            ax_bic.legend(fontsize=8, loc="upper right", framealpha=0.9)

    fig.suptitle(
        "Elementary-Seeded Search Comparison (5 Seeds, Median & IQR, Equal Budget B=28)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_search_convergence.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: 2D MAP-Elites Archive Illumination Heatmap (Damped Flutter & HALE Full Gust) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, (cname, title) in zip(
        axes,
        [
            ("damped_flutter_damped", "Damped Flutter Archive (BIC)"),
            ("hale_gust", "HALE Full Gust Archive (BIC)"),
        ],
    ):
        adf, pareto = sample_archives[cname]
        max_leaves = 6
        grid_mat = np.full((len(SMOOTHNESS_CLASSES), max_leaves), np.nan)
        labels_mat = [
            ["" for _ in range(max_leaves)] for _ in range(len(SMOOTHNESS_CLASSES))
        ]
        pareto_trees = {m.tree_label for m in pareto}

        for _, r in adf.iterrows():
            si = SMOOTHNESS_CLASSES.index(r["smoothness"])
            li = int(r["n_leaves"]) - 1
            if 0 <= li < max_leaves:
                grid_mat[si, li] = float(r["BIC"])
                short = (
                    str(r["kernel_tree"])
                    .replace("w1*", "")
                    .replace("w2*", "+")
                    .replace("w3*", "+")
                )
                if len(short) > 18:
                    short = short[:16] + ".."
                star = "*" if r["kernel_tree"] in pareto_trees else ""
                labels_mat[si][li] = f"{r['BIC']:.0f}{star}\n{short}"

        im = ax.imshow(grid_mat, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(max_leaves))
        ax.set_xticklabels([str(i + 1) for i in range(max_leaves)])
        ax.set_yticks(range(len(SMOOTHNESS_CLASSES)))
        ax.set_yticklabels(SMOOTHNESS_CLASSES)
        ax.set_xlabel("Structural complexity (leaf count L)")
        ax.set_ylabel("Regularity niche")
        ax.set_title(title, fontsize=10.5)
        vmin, vmax = np.nanmin(grid_mat), np.nanmax(grid_mat)
        for i in range(len(SMOOTHNESS_CLASSES)):
            for j in range(max_leaves):
                if np.isfinite(grid_mat[i, j]):
                    norm_v = (grid_mat[i, j] - vmin) / max(vmax - vmin, 1e-9)
                    txt_col = "white" if norm_v < 0.45 else "black"
                    ax.text(
                        j,
                        i,
                        labels_mat[i][j],
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color=txt_col,
                    )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="BIC")

    fig.suptitle(
        "Illuminated 2D MAP-Elites Kernel Archives (* denotes BIC-CVLOO Pareto Elite)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_map_elites_archive.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_multiseed_comparison()
