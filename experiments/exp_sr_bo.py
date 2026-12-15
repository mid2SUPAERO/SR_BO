"""Closed-loop Progressive Kernel-Cooking Bayesian Optimization (SR-BO) benchmark.

Compares 3 BO strategies over 5 independent seeds (n_init=7 -> n=27 evaluations):
  1. Plain BO (SE + EI)
  2. Fixed Periodic BO (PER*SE + EI)
  3. Progressive SR-BO (MAP-Elites kernel cooking with progressive complexity schedule
     tied to sample count n, re-cooking every 4 iterations)

Saves `sr_bo_summary.csv` and `fig_sr_bo_regret.png` in `experiments/results/`.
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

from sr_bo.bo import (
    damped_cosine_objective,
    modulated_flutter_objective,
    run_progressive_sr_bo,
)

RESULTS_DIR = REPO_ROOT / "experiments" / "results"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    problems = [
        (
            "modulated_flutter",
            "Modulated Flutter Objective",
            modulated_flutter_objective,
            (0.0, 6.0),
        ),
        (
            "damped_cosine",
            "Multi-Frequency Damped Objective",
            damped_cosine_objective,
            (0.0, 5.0),
        ),
    ]
    strategies = [
        ("plain_bo", "Plain BO (SE + EI)", "#d95f02"),
        ("periodic_bo", "Fixed Periodic BO (PER*SE + EI)", "#7570b3"),
        ("progressive_sr_bo", "Progressive SR-BO (MAP-Elites + EI)", "#1b9e77"),
    ]
    seeds = (0, 1, 2, 3, 4)
    n_init, n_iter = 7, 20

    rows = []
    regret_store: dict[tuple[str, str], np.ndarray] = {}
    leaves_store: dict[str, np.ndarray] = {}

    t0 = time.time()
    for pid, ptitle, func, bounds in problems:
        print(
            f"\n=== Closed-Loop SR-BO: {ptitle} (5 seeds, n={n_init}->{n_init + n_iter}) ==="
        )
        for s_key, s_label, _ in strategies:
            reg_list, lv_list = [], []
            for sd in seeds:
                res = run_progressive_sr_bo(
                    func=func,
                    bounds=bounds,
                    n_init=n_init,
                    n_iter=n_iter,
                    strategy=s_key,
                    recook_every=4,
                    cook_budget=16,
                    seed=sd,
                )
                reg_list.append(res.regret_trace)
                lv_list.append(res.n_leaves_trace)
                rows.append(
                    {
                        "problem": pid,
                        "strategy": s_key,
                        "seed": sd,
                        "init_regret": round(float(res.regret_trace[0]), 5),
                        "mid_regret_10": round(float(res.regret_trace[10]), 5),
                        "final_regret": round(float(res.regret_trace[-1]), 5),
                        "final_kernel": res.kernel_trace[-1],
                        "final_leaves": res.n_leaves_trace[-1],
                    }
                )
            reg_arr = np.vstack(reg_list)
            regret_store[(pid, s_key)] = reg_arr
            if s_key == "progressive_sr_bo":
                leaves_store[pid] = np.vstack(lv_list)
            print(
                f"  {s_label:36s} | med regret@10={np.median(reg_arr[:, 10]):.4f} | "
                f"med final regret={np.median(reg_arr[:, -1]):.4f} "
                f"(IQR={np.percentile(reg_arr[:, -1], 75) - np.percentile(reg_arr[:, -1], 25):.4f})"
            )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sr_bo_raw.csv", index=False)

    agg = (
        df.groupby(["problem", "strategy"])
        .agg(
            regret10_med=("mid_regret_10", "median"),
            final_regret_med=("final_regret", "median"),
            final_regret_iqr=(
                "final_regret",
                lambda v: float(np.percentile(v, 75) - np.percentile(v, 25)),
            ),
            final_leaves_med=("final_leaves", "median"),
        )
        .reset_index()
    )
    agg.to_csv(RESULTS_DIR / "sr_bo_summary.csv", index=False)
    print(f"\nSR-BO finished in {time.time() - t0:.1f}s")
    print(agg.to_string(index=False))

    # Plot 2x2: Top = Simple Regret (log scale), Bottom = Progressive kernel complexity L(T)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.5, 6.2),
        sharex="col",
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )
    n_grid = np.arange(n_init, n_init + n_iter + 1)
    n_step = np.arange(n_init, n_init + n_iter)

    for col_idx, (pid, ptitle, _, _) in enumerate(problems):
        ax_r = axes[0, col_idx]
        ax_l = axes[1, col_idx]
        for s_key, s_label, col in strategies:
            arr = np.maximum(regret_store[(pid, s_key)], 1e-5)
            med = np.median(arr, axis=0)
            q25 = np.percentile(arr, 25, axis=0)
            q75 = np.percentile(arr, 75, axis=0)
            ax_r.plot(n_grid, med, color=col, lw=2.0, label=s_label)
            ax_r.fill_between(n_grid, q25, q75, color=col, alpha=0.18)

        ax_r.set_yscale("log")
        ax_r.set_title(ptitle, fontsize=10.5)
        ax_r.grid(True, which="both", alpha=0.25)
        if col_idx == 0:
            ax_r.set_ylabel("Simple regret $f(x_{best}) - f^*$ (log)")
            ax_r.legend(fontsize=8.2, loc="lower left", framealpha=0.92)

        lv = leaves_store[pid]
        ax_l.step(
            n_step,
            np.mean(lv, axis=0),
            where="post",
            color="#1b9e77",
            lw=2.0,
            label="Mean leaf count L(T)",
        )
        ax_l.fill_between(
            n_step,
            np.min(lv, axis=0),
            np.max(lv, axis=0),
            step="post",
            color="#1b9e77",
            alpha=0.18,
        )
        ax_l.axvline(11, color="0.5", ls=":", lw=1.0)
        ax_l.axvline(17, color="0.5", ls=":", lw=1.0)
        ax_l.set_xlabel("Total objective evaluations n")
        ax_l.set_ylim(0.5, 4.5)
        ax_l.grid(True, alpha=0.25)
        if col_idx == 0:
            ax_l.set_ylabel("Progressive L(T)")

    fig.suptitle(
        "Closed-Loop Progressive Kernel-Cooking Bayesian Optimization (5 Seeds, Median & IQR)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_sr_bo_regret.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
