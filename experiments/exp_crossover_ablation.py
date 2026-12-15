"""Targeted ablation: Additive-only vs. Multiplicative Cross-Niche Crossover in MAP-Elites.

Tests our epistasis hypothesis on Damped & Growing Flutter (5 seeds, B=28, elementary seeds):
because EXPD/EXPG and PER sit in distinct MAP-Elites niches with poor standalone BIC,
multiplicative niche recombination (B_a * B_b) bridges the deceptive valley directly.
Also re-renders a crisp, non-overlapping 2D MAP-Elites archive heatmap (`fig_map_elites_archive.png`).
"""

from __future__ import annotations

import re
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
from sr_bo.kernel_sr import SMOOTHNESS_CLASSES, map_elites_kernel_cooking
from sr_bo.metrics import regression_metrics

RESULTS_DIR = REPO_ROOT / "experiments" / "results"


def _compact_label(tree_str: str) -> str:
    s = re.sub(r"\[P=[0-9.]+\]", "", tree_str)
    s = re.sub(r"w\d+\*", "", s)
    s = s.replace(" + ", "+").replace(" -> ", "->")
    if len(s) > 10:
        for sep in ("->", "+"):
            if sep in s:
                parts = s.split(sep, 1)
                p0 = parts[0][:9]
                p1 = parts[1][:9]
                return f"{p0}{sep}\n{p1}"
        return s[:9] + "."
    return s


def render_clean_archive_heatmap() -> None:
    """Re-render crisp 2D MAP-Elites archive heatmaps with high-contrast legible labels."""
    panels = [
        (
            "map_elites_archive_damped_flutter_damped.csv",
            "Damped Flutter Archive (BIC)",
        ),
        ("map_elites_archive_hale_wingtip_ep0.csv", "HALE Full Gust Archive (BIC)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for ax, (fname, title) in zip(axes, panels):
        adf = pd.read_csv(RESULTS_DIR / fname)
        max_leaves = 6
        grid_mat = np.full((len(SMOOTHNESS_CLASSES), max_leaves), np.nan)
        labels_mat = [
            ["" for _ in range(max_leaves)] for _ in range(len(SMOOTHNESS_CLASSES))
        ]

        # Recompute BIC-CVLOO Pareto front on archive rows
        pareto_idx = set()
        for i, ri in adf.iterrows():
            dom = any(
                (rj["BIC"] <= ri["BIC"] and rj["CVLOO_RMSE"] <= ri["CVLOO_RMSE"])
                and (rj["BIC"] < ri["BIC"] or rj["CVLOO_RMSE"] < ri["CVLOO_RMSE"])
                for _, rj in adf.iterrows()
            )
            if not dom:
                pareto_idx.add(i)

        for idx, r in adf.iterrows():
            si = SMOOTHNESS_CLASSES.index(r["smoothness"])
            li = int(r["n_leaves"]) - 1
            if 0 <= li < max_leaves:
                grid_mat[si, li] = float(r["BIC"])
                star = "*" if idx in pareto_idx else ""
                short = _compact_label(str(r["kernel_tree"]))
                labels_mat[si][li] = f"{r['BIC']:.0f}{star}\n{short}"

        # Use robust colormap percentile clipping so one huge-BIC leaf doesn't wash out good niches
        finite_vals = grid_mat[np.isfinite(grid_mat)]
        vmin = float(np.min(finite_vals))
        vmax = float(np.percentile(finite_vals, 85))
        if vmax <= vmin:
            vmax = float(np.max(finite_vals)) + 1.0

        im = ax.imshow(grid_mat, cmap="viridis_r", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(max_leaves))
        ax.set_xticklabels([str(i + 1) for i in range(max_leaves)])
        ax.set_yticks(range(len(SMOOTHNESS_CLASSES)))
        ax.set_yticklabels(SMOOTHNESS_CLASSES)
        ax.set_xlabel("Structural complexity (leaf count L)")
        ax.set_ylabel("Regularity niche")
        ax.set_title(title, fontsize=10.5)

        for i in range(len(SMOOTHNESS_CLASSES)):
            for j in range(max_leaves):
                if np.isfinite(grid_mat[i, j]):
                    # viridis_r: low value (vmin) = bright yellow -> dark text; high value (vmax) = dark purple -> white text
                    norm_v = np.clip(
                        (grid_mat[i, j] - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0
                    )
                    txt_col = "black" if norm_v < 0.55 else "white"
                    ax.text(
                        j,
                        i,
                        labels_mat[i][j],
                        ha="center",
                        va="center",
                        fontsize=5.6,
                        color=txt_col,
                        fontweight="bold" if "*" in labels_mat[i][j] else "normal",
                    )

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="BIC (lower is better)")

    fig.suptitle(
        "Illuminated 2D MAP-Elites Kernel Archives (* denotes BIC-CVLOO Pareto Elite)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_map_elites_archive.png", dpi=180)
    plt.close(fig)
    print("Re-rendered crisp fig_map_elites_archive.png")


def run_crossover_ablation() -> None:
    seeds = (0, 1, 2, 3, 4)
    budget = 28
    rows = []
    t0 = time.time()
    for cname in ("damped_flutter_damped", "damped_flutter_growth"):
        case = load_dataset(cname)
        for mode_label, allow_mul in [
            ("MAP-Elites (add-only)", False),
            ("MAP-Elites (add+mul)", True),
        ]:
            bics, rmses, hits = [], [], 0
            for sd in seeds:
                res = map_elites_kernel_cooking(
                    case=case,
                    backend="sklearn",
                    max_width=3,
                    max_depth=2,
                    budget=budget,
                    n_start=2,
                    seed=sd,
                    seed_mode="elementary",
                    allow_changepoint=False,
                    allow_multiplicative_crossover=allow_mul,
                    verbose=False,
                )
                mu, std, lo, hi = res.best_bic.predict(case.X_test)
                met = regression_metrics(case.y_test, mu, lo, hi, std=std)
                bics.append(res.best_bic.bic)
                rmses.append(met["RMSE"])
                target_tag = (
                    "EXPD*PER" if "damped" in cname.split("_")[-1] else "EXPG*PER"
                )
                if target_tag in res.best_bic.tree_label:
                    hits += 1
            rows.append(
                {
                    "case": cname,
                    "variant": mode_label,
                    "BIC_med": round(float(np.median(bics)), 2),
                    "BIC_iqr": round(
                        float(np.percentile(bics, 75) - np.percentile(bics, 25)), 2
                    ),
                    "RMSE_med": round(float(np.median(rmses)), 4),
                    "RMSE_iqr": round(
                        float(np.percentile(rmses, 75) - np.percentile(rmses, 25)), 4
                    ),
                    "exact_recovery_rate": f"{hits}/{len(seeds)}",
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "crossover_ablation_summary.csv", index=False)
    print(f"\nCrossover ablation finished in {time.time() - t0:.1f}s")
    print(df.to_string(index=False))


if __name__ == "__main__":
    render_clean_archive_heatmap()
    run_crossover_ablation()
