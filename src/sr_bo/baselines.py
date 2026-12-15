"""Reference GP baselines (Plain GP, Hand-Cooked Expert GP, Spectral Mixture GP)."""

from __future__ import annotations

import contextlib
import io

import numpy as np
from smt.surrogate_models import KRG

from .datasets import TimeSeriesCase
from .kernel_sr import (
    FittedKernelModel,
    fit_weighted_tree_gp,
    make_changepoint_tree,
    make_leaf,
)
from .kernels import SpectralMixture, spectral_period_hints
from .metrics import exact_cvloo_smt, exact_log_ml_smt


def fit_plain_gp(
    case: TimeSeriesCase,
    backend: str = "smt",
    trend: str | None = None,
    n_start: int = 3,
) -> FittedKernelModel:
    """Default squared-exponential GP baseline with no kernel cooking."""
    tree = ((make_leaf("SE"),),)
    tr = (
        trend
        if trend is not None
        else ("constant" if backend == "smt" else "zero(normalized)")
    )
    return fit_weighted_tree_gp(
        tree=tree,
        X_train=case.X_train,
        y_train=case.y_train,
        backend=backend,
        trend=tr,
        log_transform=case.log_transform,
        n_start=n_start,
    )


def fit_hand_cooked_gp(
    case: TimeSeriesCase,
    backend: str = "smt",
    trend: str | None = None,
    n_start: int = 5,
) -> FittedKernelModel:
    """Expert hand-cooked recipes from Rasmussen & Williams (2006) and Gonel et al. (AeroBest 2025)."""
    w_year = 2.0 * np.pi / 1.0
    if case.name == "mauna_loa":
        # SE (long-term) + PER*SE (locally periodic annual cycle) + RQ (medium-term irregularities)
        tree = (
            (make_leaf("SE"),),
            (make_leaf("PER", omega=w_year), make_leaf("SE")),
            (make_leaf("RQ"),),
        )
        return fit_weighted_tree_gp(
            tree=tree,
            X_train=case.X_train,
            y_train=case.y_train,
            backend=backend,
            trend=trend or case.default_trend,
            log_transform=False,
            omegas=[w_year],
            n_start=n_start,
        )

    if case.name in ("traffic", "airline_traffic"):
        # PER*SE (seasonal growth on log y) + M32 (short-term irregularities)
        tree = (
            (make_leaf("PER", omega=w_year), make_leaf("SE")),
            (make_leaf("M32"),),
        )
        return fit_weighted_tree_gp(
            tree=tree,
            X_train=case.X_train,
            y_train=case.y_train,
            backend=backend,
            trend=trend or "linear",
            log_transform=case.log_transform,
            omegas=[w_year],
            n_start=n_start,
        )

    if case.name == "damped_flutter_damped":
        if backend == "sklearn":
            tree = (
                (make_leaf("EXPD", rate=0.35), make_leaf("PER", omega=2.0 * np.pi)),
            )
        else:
            tree = ((make_leaf("PER", omega=2.0 * np.pi), make_leaf("SE")),)
        return fit_weighted_tree_gp(
            tree=tree,
            X_train=case.X_train,
            y_train=case.y_train,
            backend=backend,
            trend="constant",
            log_transform=False,
            omegas=[2.0 * np.pi],
            n_start=n_start,
        )

    if case.name == "damped_flutter_growth":
        if backend == "sklearn":
            tree = (
                (make_leaf("EXPG", rate=0.40), make_leaf("PER", omega=2.0 * np.pi)),
            )
        else:
            tree = ((make_leaf("PER", omega=2.0 * np.pi), make_leaf("SE")),)
        return fit_weighted_tree_gp(
            tree=tree,
            X_train=case.X_train,
            y_train=case.y_train,
            backend=backend,
            trend="constant",
            log_transform=False,
            omegas=[2.0 * np.pi],
            n_start=n_start,
        )

    if case.name.startswith("hale_ringdown") and backend == "sklearn":
        # Two-mode damped aeroelastic flutter: dominant bending + secondary coupled mode
        oms = spectral_period_hints(case.X_train, case.y_train, k=2)
        w1 = oms[0] if len(oms) >= 1 else 7.0
        w2 = oms[1] if len(oms) >= 2 else 14.0
        tree = (
            (make_leaf("EXPD", rate=1.0), make_leaf("PER", omega=w1)),
            (make_leaf("EXPD", rate=1.5), make_leaf("PER", omega=w2)),
        )
        return fit_weighted_tree_gp(
            tree=tree,
            X_train=case.X_train,
            y_train=case.y_train,
            backend=backend,
            trend="constant",
            log_transform=False,
            omegas=[w1, w2],
            n_start=n_start,
        )

    if case.name.startswith("hale") and backend == "sklearn":
        # Physics-informed Changepoint: smooth forced gust (SE) -> damped aeroelastic ringdown (EXPD*PER)
        oms = spectral_period_hints(case.X_train, case.y_train, k=2)
        w1 = oms[0] if oms else 6.0
        tree = make_changepoint_tree(
            (make_leaf("SE"),),
            (make_leaf("EXPD", rate=0.8), make_leaf("PER", omega=w1)),
        )
        return fit_weighted_tree_gp(
            tree=tree,
            X_train=case.X_train,
            y_train=case.y_train,
            backend="sklearn",
            trend="constant",
            log_transform=False,
            omegas=oms or [w1],
            n_start=n_start,
        )

    if case.name.startswith("hale"):
        # SMT_Kernel_Hale.ipynb stationary recipe: PER*SE + M32
        tree = (
            (make_leaf("PER", omega=2.0 * np.pi), make_leaf("SE")),
            (make_leaf("M32"),),
        )
        return fit_weighted_tree_gp(
            tree=tree,
            X_train=case.X_train,
            y_train=case.y_train,
            backend=backend,
            trend="constant",
            log_transform=False,
            n_start=n_start,
        )

    if case.name == "sinc":
        # Eq. (19) of Gonel, Saves & Morlier (AeroBest 2025): SE * PER
        tree = ((make_leaf("SE"), make_leaf("PER", omega=np.pi)),)
        return fit_weighted_tree_gp(
            tree=tree,
            X_train=case.X_train,
            y_train=case.y_train,
            backend=backend,
            trend="constant",
            log_transform=False,
            omegas=[np.pi],
            n_start=n_start,
        )

    tree = ((make_leaf("SE"),), (make_leaf("PER"), make_leaf("SE")))
    return fit_weighted_tree_gp(
        tree=tree,
        X_train=case.X_train,
        y_train=case.y_train,
        backend=backend,
        trend=trend or case.default_trend,
        log_transform=case.log_transform,
        n_start=n_start,
    )


def fit_spectral_mixture_gp(
    case: TimeSeriesCase,
    n_components: int = 2,
    trend: str | None = None,
    n_start: int = 3,
) -> FittedKernelModel:
    """Fit a standalone SMT Spectral Mixture (Wilson & Adams 2013) GP initialized from FFT."""
    X = case.X_train
    yy = np.log(np.maximum(case.y_train, 1e-12)) if case.log_transform else case.y_train
    n = len(yy)
    k_sm = SpectralMixture.from_periodogram(X, yy, n_components=n_components)
    tr = trend or case.default_trend
    poly_deg = {"constant": 1, "linear": 2, "quadratic": 3}.get(tr, 1)

    sm = KRG(
        print_global=False,
        corr=k_sm,
        poly=tr,
        hyper_opt="Cobyla",
        n_start=n_start,
        theta_bounds=[1e-6, 1e2],
        eval_noise=True,
    )
    sm.set_training_values(X, yy)
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        sm.train()

    log_ml = exact_log_ml_smt(sm, log_transform=case.log_transform, y_log=yy)
    n_params = int(k_sm.theta.size) + poly_deg + 2
    bic = float(-2.0 * log_ml + n_params * np.log(max(n, 2)))
    loo = exact_cvloo_smt(sm)
    w = np.maximum(k_sm.theta[:n_components], 1e-8)
    w_norm = list(np.round(w / np.sum(w), 4))
    return FittedKernelModel(
        tree=((make_leaf(f"SM{n_components}"),),),
        tree_label=f"SpectralMixture(Q={n_components})",
        backend="smt",
        trend=tr,
        log_transform=case.log_transform,
        n_leaves=n_components,
        n_params=n_params,
        smoothness="periodic",
        log_ml=log_ml,
        bic=bic,
        cvloo_rmse=loo["CVLOO_RMSE"],
        cvloo_nlpd=loo["CVLOO_NLPD"],
        weights=w_norm,
        model=sm,
    )
