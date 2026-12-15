"""Closed-loop Progressive Kernel-Cooking Bayesian Optimization (SR-BO).

Demonstrates coupling progressive complexity control (sparse depth-1 kernels on small DoEs,
unlocking composite weighted trees as observations accumulate) with Expected Improvement (EI)
on multimodal oscillatory and aeroelastic-inspired test objectives.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .datasets import TimeSeriesCase
from .kernel_sr import (
    FittedKernelModel,
    KernelTree,
    fit_weighted_tree_gp,
    make_leaf,
    map_elites_kernel_cooking,
    tree_n_leaves,
)


def expected_improvement(
    mu: np.ndarray, std: np.ndarray, y_best: float, xi: float = 0.01
) -> np.ndarray:
    """Closed-form Expected Improvement for minimization."""
    s = np.maximum(std, 1e-12)
    imp = y_best - mu - xi
    z = imp / s
    ei = imp * norm.cdf(z) + s * norm.pdf(z)
    ei[std <= 1e-10] = 0.0
    return ei


def modulated_flutter_objective(x: np.ndarray) -> np.ndarray:
    """1D multimodal oscillatory objective on [0, 6]: damped aeroelastic response + quadratic bowl.

    Global minimum lies near x* ~ 0.50 (deepest negative oscillation peak), with multiple
    competing local basins that trap stationary SE kernels on sparse designs.
    """
    u = np.asarray(x, dtype=float).ravel()
    return -1.4 * np.exp(-0.22 * u) * np.sin(2.0 * np.pi * u) + 0.08 * (u - 2.2) ** 2


def damped_cosine_objective(x: np.ndarray) -> np.ndarray:
    """1D non-stationary multi-frequency objective on [0, 5] with growing then modulated oscillations."""
    u = np.asarray(x, dtype=float).ravel()
    return (
        np.exp(-0.25 * u) * np.cos(2.5 * np.pi * u)
        + 0.35 * np.sin(0.8 * np.pi * u)
        + 0.04 * (u - 1.5) ** 2
    )


@dataclass
class BORunResult:
    """Trajectory of a single Bayesian Optimization run."""

    strategy: str
    seed: int
    X: np.ndarray
    y: np.ndarray
    best_y_trace: np.ndarray
    regret_trace: np.ndarray
    kernel_trace: list[str]
    n_leaves_trace: list[int]


def run_progressive_sr_bo(
    func: Callable[[np.ndarray], np.ndarray],
    bounds: tuple[float, float],
    n_init: int = 7,
    n_iter: int = 20,
    strategy: str = "progressive_sr_bo",
    recook_every: int = 4,
    cook_budget: int = 16,
    seed: int = 0,
) -> BORunResult:
    """Run closed-loop 1D Bayesian Optimization with Expected Improvement.

    Strategies:
      - 'plain_bo': standard stationary SE GP + EI.
      - 'periodic_bo': fixed composite PER*SE GP + EI.
      - 'progressive_sr_bo': progressive complexity MAP-Elites kernel cooking
        (max_depth=1, max_width=1 for n < 11; max_depth=2, max_width=2 for 11 <= n < 17;
        max_depth=2, max_width=3 for n >= 17), re-cooking every `recook_every` iterations.
    """
    rng = np.random.default_rng(seed)
    lo, hi = float(bounds[0]), float(bounds[1])
    grid = np.linspace(lo, hi, 500).reshape(-1, 1)
    f_star = float(np.min(func(grid)))

    # Stratified Latin-hypercube-style initial DoE
    edges = np.linspace(lo, hi, n_init + 1)
    X_init = np.array(
        [rng.uniform(edges[i], edges[i + 1]) for i in range(n_init)]
    ).reshape(-1, 1)
    y_init = func(X_init).ravel()

    X = X_init.copy()
    y = y_init.copy()
    best_y_trace: list[float] = []
    regret_trace: list[float] = []
    kernel_trace: list[str] = []
    n_leaves_trace: list[int] = []

    current_tree: KernelTree = ((make_leaf("SE"),),)
    if strategy == "periodic_bo":
        current_tree = ((make_leaf("PER", omega=2.0 * np.pi), make_leaf("SE")),)

    for it in range(n_iter):
        n_obs = len(y)
        best_y_trace.append(float(np.min(y)))
        regret_trace.append(float(np.min(y) - f_star))

        if strategy == "progressive_sr_bo" and (it == 0 or it % recook_every == 0):
            # Progressive complexity schedule tied to sample size n_obs
            if n_obs < 11:
                mw, md = 1, 1
            elif n_obs < 17:
                mw, md = 2, 2
            else:
                mw, md = 3, 2
            tmp_case = TimeSeriesCase(
                name=f"bo_step_{n_obs}",
                title="BO Step",
                X_train=X,
                y_train=y,
                X_test=grid[:2],
                y_test=func(grid[:2]).ravel(),
                x_label="x",
                y_label="f(x)",
                default_trend="constant",
            )
            res = map_elites_kernel_cooking(
                case=tmp_case,
                backend="sklearn",
                max_width=mw,
                max_depth=md,
                budget=min(cook_budget, 9 if mw == 1 else cook_budget),
                n_start=1,
                seed=seed + it,
                seed_mode="elementary",
                allow_changepoint=False,
                verbose=False,
            )
            fitted: FittedKernelModel = res.best_bic
            current_tree = fitted.tree
        else:
            fitted = fit_weighted_tree_gp(
                tree=current_tree,
                X_train=X,
                y_train=y,
                backend="sklearn",
                trend="constant",
                n_start=2,
                seed=seed + it,
            )

        kernel_trace.append(fitted.tree_label)
        n_leaves_trace.append(tree_n_leaves(current_tree))

        mu, std, _, _ = fitted.predict(grid)
        ei = expected_improvement(mu, std, y_best=float(np.min(y)), xi=0.01)
        # Avoid exact duplicate queries
        dists = np.min(np.abs(grid - X.T), axis=1)
        ei[dists < 1e-3 * (hi - lo)] = -1.0
        next_x = grid[int(np.argmax(ei)) : int(np.argmax(ei)) + 1]
        next_y = func(next_x).ravel()
        X = np.vstack([X, next_x])
        y = np.concatenate([y, next_y])

    best_y_trace.append(float(np.min(y)))
    regret_trace.append(float(np.min(y) - f_star))

    return BORunResult(
        strategy=strategy,
        seed=seed,
        X=X,
        y=y,
        best_y_trace=np.array(best_y_trace),
        regret_trace=np.array(regret_trace),
        kernel_trace=kernel_trace,
        n_leaves_trace=n_leaves_trace,
    )
