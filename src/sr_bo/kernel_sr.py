"""Bilevel Kernel Cooking via Weighted Kernel Trees, Changepoints, MAP-Elites, CKS & Random Search.

Implements:
- Depth- and width-bounded weighted kernel trees with algebraic simplification (`simplify_tree`):
      K_tree = sum_{j=1}^M w_j * prod_{l=1}^{D_j} K_{j,l},
  plus optional sigmoidal changepoint trees `CP(B_1 -> B_2)` (Lloyd et al., AAAI 2014).
- Exact Gaussian profile log-ML and exact analytical Dubrule/RW CVLOO (SMT & scikit-learn).
- Additive posterior component decomposition (`decompose_additive_components`, Rasmussen-style).
- Three outer-loop search engines at equal evaluation budget, initialized from elementary
  depth-1 leaves (`seed_mode="elementary"`):
      1. `map_elites_kernel_cooking` (2D Quality-Diversity archive + MOME Pareto front)
      2. `cks_greedy_kernel_cooking` (Duvenaud et al. ICML 2013 stagewise greedy expansion)
      3. `random_search_kernel_cooking` (uniform random bounded weighted trees)
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    DotProduct,
    ExpSineSquared,
    Matern,
    RationalQuadratic,
    WhiteKernel,
)
from sklearn.gaussian_process.kernels import ConstantKernel as C
from smt.surrogate_models import KRG

from .datasets import TimeSeriesCase
from .kernels import (
    ChangepointKernel,
    ExpEnvelope,
    WeightedSum,
    build_smt_leaf,
    smt_product,
    spectral_period_hints,
)
from .metrics import exact_cvloo_sklearn, exact_cvloo_smt, exact_log_ml_smt

warnings.filterwarnings("ignore")

# Canonical hashable tree representation:
#   Leaf   = (name: str, params_tuple: tuple[tuple[str, float], ...])
#   Branch = tuple[Leaf, ...]             # multiplicative product, len <= max_depth
#   Tree   = tuple[Branch, ...]           # weighted additive sum, len <= max_width
#   Changepoint Tree = (Branch_1, Branch_2, (("CP", ()),))
Leaf = tuple[str, tuple[tuple[str, float], ...]]
Branch = tuple[Leaf, ...]
KernelTree = tuple[Branch, ...]

CP_MARKER: Branch = (("CP", ()),)

SMT_LEAF_VOCAB = ("SE", "M32", "M52", "PER", "RQ", "SM")
SKLEARN_LEAF_VOCAB = ("SE", "M32", "PER", "RQ", "LIN", "EXPG", "EXPD")
SMOOTHNESS_CLASSES = ("rough", "smooth", "periodic", "nonstationary")


def make_leaf(name: str, **params: float) -> Leaf:
    items = tuple(sorted((k, round(float(v), 5)) for k, v in params.items()))
    return (name, items)


def make_changepoint_tree(pre_branch: Branch, post_branch: Branch) -> KernelTree:
    """Create a 2-regime sigmoidal changepoint tree CP(pre_branch -> post_branch)."""
    return simplify_tree((pre_branch, post_branch, CP_MARKER))


def is_changepoint_tree(tree: KernelTree) -> bool:
    return len(tree) == 3 and tree[2] == CP_MARKER


def split_tree(tree: KernelTree) -> tuple[tuple[Branch, ...], bool]:
    if is_changepoint_tree(tree):
        return (tree[0], tree[1]), True
    return tree, False


def _simplify_branch(branch: Branch) -> Branch:
    """Algebraically simplify a multiplicative kernel branch to eliminate redundant leaves.

    - Collapses idempotent/redundant pairs: SE*SE -> SE, EXPG*EXPG -> EXPG, EXPD*EXPD -> EXPD,
      M32*M32 -> M32, M52*M52 -> M52, RQ*RQ -> RQ, LIN*LIN -> LIN (keep up to 1 LIN for stability).
    - Removes opposing EXPD*EXPG cancellation (keeps EXPD if paired, or EXPD alone).
    - Deduplicates identical leaves (including identical PER[omega] or SM[omega]).
    """
    unique_idempotent = {"SE", "M32", "M52", "RQ", "EXPD", "EXPG", "LIN"}
    seen_names: set[str] = set()
    seen_exact: set[Leaf] = set()
    cleaned: list[Leaf] = []

    has_expd = any(lf[0] == "EXPD" for lf in branch)
    has_expg = any(lf[0] == "EXPG" for lf in branch)

    for lf in branch:
        name = lf[0]
        if name == "CP":
            continue
        # Opposing envelopes e^{-a(t+t')} * e^{+b(t+t')} collapse to one envelope
        if has_expd and has_expg and name == "EXPG":
            continue
        if name in unique_idempotent:
            if name in seen_names:
                continue
            seen_names.add(name)
            cleaned.append(lf)
        else:
            if lf in seen_exact:
                continue
            seen_exact.add(lf)
            cleaned.append(lf)

    if not cleaned:
        cleaned = [make_leaf("SE")]
    return tuple(sorted(cleaned))


def simplify_tree(tree: KernelTree) -> KernelTree:
    """Canonical algebraic simplification eliminating duplicate factors and duplicate branches."""
    branches, is_cp = split_tree(tree)
    simp_branches = [_simplify_branch(b) for b in branches if b and b != CP_MARKER]
    if not simp_branches:
        return ((make_leaf("SE"),),)
    if is_cp:
        if len(simp_branches) >= 2:
            b1, b2 = simp_branches[0], simp_branches[1]
            # If both regimes are identical, collapse CP(B -> B) back to B
            if b1 == b2:
                return (b1,)
            return (b1, b2, CP_MARKER)
        return (simp_branches[0],)

    # Deduplicate identical additive branches (w1*B + w2*B == (w1+w2)*B) and sort canonically
    unique_branches: list[Branch] = []
    seen_b: set[Branch] = set()
    for b in sorted(simp_branches):
        if b not in seen_b:
            seen_b.add(b)
            unique_branches.append(b)
    return tuple(unique_branches)


def tree_n_leaves(tree: KernelTree) -> int:
    branches, _ = split_tree(tree)
    return sum(len(branch) for branch in branches)


def _format_branch(branch: Branch) -> str:
    factors = []
    for name, params in branch:
        pdict = dict(params)
        if name in ("PER", "SM") and "omega" in pdict:
            period = 2.0 * np.pi / max(pdict["omega"], 1e-9)
            factors.append(f"{name}[P={period:.2f}]")
        else:
            factors.append(name)
    return "*".join(sorted(factors))


def tree_canonical_str(tree: KernelTree) -> str:
    """Canonical human-readable string (invariant to branch/factor permutations)."""
    t = simplify_tree(tree)
    branches, is_cp = split_tree(t)
    if is_cp:
        return f"CP({_format_branch(branches[0])} -> {_format_branch(branches[1])})"
    branch_strs = sorted(_format_branch(b) for b in branches)
    return " + ".join(f"w{i + 1}*{b}" for i, b in enumerate(branch_strs))


def smoothness_class(tree: KernelTree) -> str:
    """Classify kernel tree into 4 physical regularity niches for MAP-Elites."""
    branches, is_cp = split_tree(tree)
    names = {leaf[0] for branch in branches for leaf in branch}
    if is_cp or "EXPG" in names or "EXPD" in names:
        return "nonstationary"
    if "PER" in names or "SM" in names:
        return "periodic"
    if "M32" in names or "RQ" in names:
        return "rough"
    return "smooth"


def _build_sklearn_leaf(leaf: Leaf, omegas: list[float]):
    name, params = leaf
    pdict = dict(params)
    if name == "SE":
        return RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e3))
    if name == "M32":
        return Matern(length_scale=1.0, nu=1.5, length_scale_bounds=(1e-2, 1e3))
    if name == "RQ":
        return RationalQuadratic(
            length_scale=1.0, alpha=1.0, length_scale_bounds=(1e-2, 1e3)
        )
    if name == "LIN":
        return DotProduct(sigma_0=1.0, sigma_0_bounds=(1e-3, 1e3))
    if name == "PER":
        w = pdict.get("omega", omegas[0] if omegas else 2.0 * np.pi)
        per = float(np.clip(2.0 * np.pi / max(w, 1e-6), 0.05, 50.0))
        return ExpSineSquared(
            length_scale=1.0,
            periodicity=per,
            length_scale_bounds=(1e-2, 1e2),
            periodicity_bounds=(max(0.02, 0.25 * per), min(100.0, 4.0 * per)),
        )
    if name == "EXPG":
        rate = pdict.get("rate", 0.35)
        return ExpEnvelope(rate=rate, rate_bounds=(1e-3, 2.5), sign=+1.0)
    if name == "EXPD":
        rate = pdict.get("rate", 0.35)
        return ExpEnvelope(rate=rate, rate_bounds=(1e-3, 2.5), sign=-1.0)
    raise ValueError(f"Unknown sklearn leaf: {name!r}")


def _build_sklearn_branch(branch: Branch, omegas: list[float]):
    prod = _build_sklearn_leaf(branch[0], omegas)
    for leaf in branch[1:]:
        prod = prod * _build_sklearn_leaf(leaf, omegas)
    return C(1.0, (1e-4, 1e4)) * prod


def build_sklearn_kernel(tree: KernelTree, omegas: list[float], x_span: float = 1.0):
    """Build weighted additive or Changepoint sklearn kernel with independent branch scales."""
    t = simplify_tree(tree)
    branches, is_cp = split_tree(t)
    span = max(float(x_span), 1e-3)
    if is_cp:
        k1 = _build_sklearn_branch(branches[0], omegas)
        k2 = _build_sklearn_branch(branches[1], omegas)
        cp = ChangepointKernel(
            k1=k1,
            k2=k2,
            x0=0.55 * span,
            x0_bounds=(0.15 * span, 0.88 * span),
            steepness=8.0 / span,
            steepness_bounds=(1.0 / span, 80.0 / span),
        )
        return cp + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-7, 1e1))

    total = None
    for branch in branches:
        weighted = _build_sklearn_branch(branch, omegas)
        total = weighted if total is None else total + weighted
    return total + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-7, 1e1))


def build_smt_kernel(tree: KernelTree, std_x: float, omegas: list[float]):
    """Build identifiable SMT WeightedSum kernel tree (optimizing M-1 free weights + theta)."""
    t = simplify_tree(tree)
    branches, is_cp = split_tree(t)
    if is_cp:
        raise ValueError("Changepoint trees require backend='sklearn'.")
    branch_kernels = []
    for branch in branches:
        leaves = [
            build_smt_leaf(name, dict(params), std_x, omegas) for name, params in branch
        ]
        branch_kernels.append(smt_product(leaves))
    if len(branch_kernels) == 1:
        return branch_kernels[0]
    return WeightedSum(branch_kernels)


@dataclass
class FittedKernelModel:
    """Result of fitting one weighted kernel tree in the inner bilevel optimization."""

    tree: KernelTree
    tree_label: str
    backend: str
    trend: str
    log_transform: bool
    n_leaves: int
    n_params: int
    smoothness: str
    log_ml: float
    bic: float
    cvloo_rmse: float
    cvloo_nlpd: float
    weights: list[float] = field(default_factory=list)
    model: Any = None
    x_shift: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def predict_raw_space(self, X_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) in the GP modeling space (log-space if log_transform=True)."""
        Xn = np.asarray(X_new, dtype=float).reshape(-1, 1)
        if self.backend == "smt":
            mu = self.model.predict_values(Xn).ravel()
            var = np.maximum(self.model.predict_variances(Xn).ravel(), 1e-12)
            std = np.sqrt(var)
        else:
            mu, std = self.model.predict(Xn - self.x_shift, return_std=True)
            mu = np.asarray(mu, dtype=float).ravel()
            std = np.maximum(np.asarray(std, dtype=float).ravel(), 1e-12)
        return mu, std

    def predict(
        self, X_new: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (point_pred, std_approx, lo95, hi95) in original target units.

        Note: when log_transform=True, point_pred = exp(mu) is the log-normal median
        and [exp(mu - 1.96*s), exp(mu + 1.96*s)] is the exact 95% predictive interval.
        """
        mu, std = self.predict_raw_space(X_new)
        lo = mu - 1.96 * std
        hi = mu + 1.96 * std
        if self.log_transform:
            return np.exp(mu), np.exp(mu) * std, np.exp(lo), np.exp(hi)
        return mu, std, lo, hi


def fit_weighted_tree_gp(
    tree: KernelTree,
    X_train: np.ndarray,
    y_train: np.ndarray,
    backend: str = "smt",
    trend: str = "linear",
    log_transform: bool = False,
    omegas: list[float] | None = None,
    n_start: int = 3,
    seed: int = 0,
) -> FittedKernelModel:
    """Fit a weighted kernel tree GP (inner problem) and score exact log-ML, BIC, and exact CVLOO."""
    tree = simplify_tree(tree)
    X = np.asarray(X_train, dtype=float).reshape(-1, 1)
    y = np.asarray(y_train, dtype=float).ravel()
    yy = np.log(np.maximum(y, 1e-12)) if log_transform else y
    n = len(yy)
    om = list(omegas) if omegas is not None else spectral_period_hints(X, yy, k=3)
    label = tree_canonical_str(tree)
    smooth = smoothness_class(tree)

    if backend == "smt":
        std_x = max(float(np.std(X)), 1e-6)
        k = build_smt_kernel(tree, std_x=std_x, omegas=om)
        n_th = int(np.atleast_1d(k.theta).size)
        poly_deg = {"constant": 1, "linear": 2, "quadratic": 3}.get(trend, 1)
        sm = KRG(
            print_global=False,
            corr=k,
            poly=trend,
            hyper_opt="Cobyla",
            n_start=n_start,
            theta_bounds=[1e-6, 1e2],
            pow_exp_power=2.0,
            eval_noise=True,
        )
        sm.set_training_values(X, yy)
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            sm.train()

        log_ml = exact_log_ml_smt(sm, log_transform=log_transform, y_log=yy)
        n_params = (
            n_th + poly_deg + 2
        )  # identifiable kernel params + trend + sigma^2 + noise
        bic = float(-2.0 * log_ml + n_params * np.log(max(n, 2)))
        loo = exact_cvloo_smt(sm)
        weights = (
            [float(round(x, 4)) for x in k.normalized_weights]
            if isinstance(k, WeightedSum)
            else [1.0]
        )
        return FittedKernelModel(
            tree=tree,
            tree_label=label,
            backend="smt",
            trend=trend,
            log_transform=log_transform,
            n_leaves=tree_n_leaves(tree),
            n_params=n_params,
            smoothness=smooth,
            log_ml=log_ml,
            bic=bic,
            cvloo_rmse=loo["CVLOO_RMSE"],
            cvloo_nlpd=loo["CVLOO_NLPD"],
            weights=weights,
            model=sm,
        )

    if backend == "sklearn":
        x_shift = float(X.min())
        Xs = X - x_shift
        x_span = max(float(Xs.max() - Xs.min()), 1e-3)
        kernel = build_sklearn_kernel(tree, omegas=om, x_span=x_span)
        # Non-stationary envelopes / changepoints target physical zero equilibrium;
        # disabling mean-centering prevents damped ringdowns from reverting to y_train.mean().
        use_norm_y = smooth != "nonstationary"
        gpr = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=max(0, int(n_start) - 1),
            normalize_y=use_norm_y,
            random_state=seed,
        )
        gpr.fit(Xs, yy)
        log_ml = float(gpr.log_marginal_likelihood_value_)
        if use_norm_y:
            y_std_sk = max(float(np.std(yy)), 1e-12)
            log_ml -= n * np.log(y_std_sk)
        if log_transform:
            log_ml -= float(np.sum(yy))
        n_params = len(gpr.kernel_.theta) + (1 if use_norm_y else 0)
        bic = float(-2.0 * log_ml + n_params * np.log(max(n, 2)))
        loo = exact_cvloo_sklearn(gpr, yy)
        extra = {}
        if is_changepoint_tree(tree):
            cp_k = gpr.kernel_.k1
            if isinstance(cp_k, ChangepointKernel):
                extra["changepoint_x0"] = float(cp_k.x0 + x_shift)
                extra["changepoint_steepness"] = float(cp_k.steepness)
        return FittedKernelModel(
            tree=tree,
            tree_label=label,
            backend="sklearn",
            trend="zero" if not use_norm_y else "zero(normalized)",
            log_transform=log_transform,
            n_leaves=tree_n_leaves(tree),
            n_params=n_params,
            smoothness=smooth,
            log_ml=log_ml,
            bic=bic,
            cvloo_rmse=loo["CVLOO_RMSE"],
            cvloo_nlpd=loo["CVLOO_NLPD"],
            weights=[],
            model=gpr,
            x_shift=x_shift,
            extra=extra,
        )

    raise ValueError(f"Unsupported backend {backend!r}; choose 'smt' or 'sklearn'.")


# ---------------------------------------------------------------------------
# Additive Posterior Component Decomposition (Carl Rasmussen-style Interpretability)
# ---------------------------------------------------------------------------


def _flatten_sklearn_sum(k) -> list:
    """Flatten nested sklearn Sum(a, b) excluding WhiteKernel into additive signal branches."""
    from sklearn.gaussian_process.kernels import Sum

    if isinstance(k, WhiteKernel):
        return []
    if isinstance(k, Sum):
        return _flatten_sklearn_sum(k.k1) + _flatten_sklearn_sum(k.k2)
    return [k]


def decompose_additive_components(
    fitted: FittedKernelModel,
    X_train: np.ndarray,
    X_grid: np.ndarray,
) -> dict[str, Any]:
    """Decompose posterior mean and marginal std into interpretable physical components.

    For an additive GP f(x) = m(x) + sum_j f_j(x) with covariance K = sum_j K_j + noise:
        E[f_j(x_*) | y] = K_j(x_*, X) alpha,
        Var[f_j(x_*) | y] = diag(K_j(x_*, x_*) - K_j(x_*, X) K^{-1} K_j(X, x_*)),
    ensuring exact reconstruction m(x_*) + sum_j E[f_j(x_*) | y] == E[f(x_*) | y].
    Also supports ChangepointKernel by separating pre-changepoint and post-changepoint regimes.
    """
    Xtr = np.asarray(X_train, dtype=float).reshape(-1, 1)
    Xg = np.asarray(X_grid, dtype=float).reshape(-1, 1)
    branches, _is_cp = split_tree(fitted.tree)
    components: list[dict[str, Any]] = []

    if fitted.backend == "smt":
        sm = fitted.model
        X_offset = np.asarray(sm.X_offset, dtype=float).ravel()
        X_scale = np.asarray(sm.X_scale, dtype=float).ravel()
        y_mean = float(np.asarray(sm.y_mean).ravel()[0])
        y_std = float(np.asarray(sm.y_std).ravel()[0])
        sigma2_raw = float(np.asarray(sm.optimal_par["sigma2"]).ravel()[0])
        gamma = np.asarray(sm.optimal_par["gamma"], dtype=float).ravel()
        beta = np.asarray(sm.optimal_par["beta"], dtype=float).ravel()
        C_mat = np.asarray(sm.optimal_par["C"], dtype=float)
        Q = np.asarray(sm.optimal_par["Q"], dtype=float)
        if Q.ndim == 1:
            Q = Q.reshape(-1, 1)

        Xtr_n = (Xtr - X_offset) / X_scale
        Xg_n = (Xg - X_offset) / X_scale
        # Pairwise lags (n_grid * n_train, 1)
        dx = (Xg_n[:, None, :] - Xtr_n[None, :, :]).reshape(-1, Xtr.shape[1])

        # Trend contribution
        f_g = sm._regression_types[sm.options["poly"]](Xg_n)
        mu_trend = y_mean + y_std * (f_g @ beta).ravel()
        components.append(
            {
                "name": f"Trend ({fitted.trend})",
                "mean": mu_trend,
                "std": np.zeros_like(mu_trend),
                "weight": float("nan"),
            }
        )

        # Kernel branch contributions
        corr = sm.corr
        if isinstance(corr, WeightedSum):
            w_norm = corr.normalized_weights
            b_vals = corr.branch_values(dx)
            b_names = [_format_branch(b) for b in sorted(branches)]
        else:
            w_norm = np.array([1.0])
            b_vals = [np.atleast_2d(corr(dx)).reshape(-1, 1)]
            b_names = [_format_branch(branches[0])]

        for j, (val_vec, bname, wj) in enumerate(zip(b_vals, b_names, w_norm)):
            K_star = val_vec.reshape(len(Xg), len(Xtr))
            mu_j = y_std * (K_star @ gamma)
            # Marginal component posterior variance: sigma2_raw * (wj - ||C^{-1} K_star^T||^2 + ||Q^T C^{-1} K_star^T||^2)
            V = np.linalg.solve(C_mat, K_star.T)
            proj = Q.T @ V
            var_j = sigma2_raw * np.maximum(
                wj - np.sum(V**2, axis=0) + np.sum(proj**2, axis=0), 0.0
            )
            components.append(
                {
                    "name": f"Branch {j + 1}: {bname} (w={wj:.2f})",
                    "mean": mu_j,
                    "std": np.sqrt(var_j),
                    "weight": float(wj),
                }
            )

        mu_total, std_total = fitted.predict_raw_space(Xg)
        recon = sum(c["mean"] for c in components)
        max_recon_err = float(np.max(np.abs(recon - mu_total)))
        return {
            "X_grid": Xg.ravel(),
            "mu_total": mu_total,
            "std_total": std_total,
            "components": components,
            "max_recon_err": max_recon_err,
        }

    # scikit-learn backend
    gpr = fitted.model
    Xtr_s = Xtr - fitted.x_shift
    Xg_s = Xg - fitted.x_shift
    L = np.asarray(gpr.L_, dtype=float)
    alpha = np.asarray(gpr.alpha_, dtype=float).ravel()
    raw_mean = getattr(gpr, "_y_train_mean", 0.0)
    raw_std = getattr(gpr, "_y_train_std", None)
    y_mean = 0.0 if raw_mean is None else float(np.asarray(raw_mean).ravel()[0])
    y_std = 1.0 if raw_std is None else float(np.asarray(raw_std).ravel()[0])

    if abs(y_mean) > 1e-12:
        components.append(
            {
                "name": "Mean offset",
                "mean": np.full(len(Xg), y_mean, dtype=float),
                "std": np.zeros(len(Xg), dtype=float),
                "weight": float("nan"),
            }
        )

    signal_terms = _flatten_sklearn_sum(gpr.kernel_)
    if len(signal_terms) == 1 and isinstance(signal_terms[0], ChangepointKernel):
        cp_k = signal_terms[0]
        A_star, B_star = cp_k.regime_matrices(Xg_s, Xtr_s)
        A_diag_mat, B_diag_mat = cp_k.regime_matrices(Xg_s, Xg_s)
        x0_phys = cp_k.x0 + fitted.x_shift
        for K_star, K_gg, label in [
            (
                A_star,
                np.diag(A_diag_mat),
                f"Pre-changepoint (t < {x0_phys:.2f}): {_format_branch(branches[0])}",
            ),
            (
                B_star,
                np.diag(B_diag_mat),
                f"Post-changepoint (t > {x0_phys:.2f}): {_format_branch(branches[1])}",
            ),
        ]:
            mu_j = y_std * (K_star @ alpha)
            V = np.linalg.solve(L, K_star.T)
            var_j = (y_std**2) * np.maximum(K_gg - np.sum(V**2, axis=0), 0.0)
            components.append(
                {
                    "name": label,
                    "mean": mu_j,
                    "std": np.sqrt(var_j),
                    "weight": float("nan"),
                }
            )
    else:
        for j, term in enumerate(signal_terms):
            K_star = term(Xg_s, Xtr_s)
            K_diag = term.diag(Xg_s)
            mu_j = y_std * (K_star @ alpha)
            V = np.linalg.solve(L, K_star.T)
            var_j = (y_std**2) * np.maximum(K_diag - np.sum(V**2, axis=0), 0.0)
            b_txt = _format_branch(branches[j]) if j < len(branches) else repr(term)
            components.append(
                {
                    "name": f"Branch {j + 1}: {b_txt}",
                    "mean": mu_j,
                    "std": np.sqrt(var_j),
                    "weight": float("nan"),
                }
            )

    mu_total, std_total = fitted.predict_raw_space(Xg)
    recon = sum(c["mean"] for c in components)
    max_recon_err = float(np.max(np.abs(recon - mu_total)))
    return {
        "X_grid": Xg.ravel(),
        "mu_total": mu_total,
        "std_total": std_total,
        "components": components,
        "max_recon_err": max_recon_err,
    }


# ---------------------------------------------------------------------------
# Bounded Weighted-Tree Genetic Operators, MAP-Elites, CKS & Random Search
# ---------------------------------------------------------------------------


def _sample_leaf(
    rng: np.random.Generator, vocab: tuple[str, ...], omegas: list[float]
) -> Leaf:
    name = str(vocab[int(rng.integers(len(vocab)))])
    if name in ("PER", "SM") and omegas:
        w = float(omegas[int(rng.integers(len(omegas)))])
        return make_leaf(name, omega=w)
    return make_leaf(name)


def random_weighted_tree(
    rng: np.random.Generator,
    vocab: tuple[str, ...],
    omegas: list[float],
    max_width: int = 3,
    max_depth: int = 2,
    allow_changepoint: bool = False,
) -> KernelTree:
    """Sample a random algebraically simplified bounded weighted kernel tree."""
    if allow_changepoint and max_width >= 2 and rng.random() < 0.25:
        d1 = int(rng.integers(1, max_depth + 1))
        d2 = int(rng.integers(1, max_depth + 1))
        b1 = tuple(_sample_leaf(rng, vocab, omegas) for _ in range(d1))
        b2 = tuple(_sample_leaf(rng, vocab, omegas) for _ in range(d2))
        return make_changepoint_tree(b1, b2)

    width = int(rng.integers(1, max_width + 1))
    branches: list[Branch] = []
    for _ in range(width):
        depth = int(rng.integers(1, max_depth + 1))
        factors = tuple(_sample_leaf(rng, vocab, omegas) for _ in range(depth))
        branches.append(factors)
    return simplify_tree(tuple(branches))


def mutate_weighted_tree(
    tree: KernelTree,
    rng: np.random.Generator,
    vocab: tuple[str, ...],
    omegas: list[float],
    max_width: int = 3,
    max_depth: int = 2,
    allow_changepoint: bool = False,
) -> KernelTree:
    """Structure-preserving mutation respecting width/depth bounds and algebraic simplification."""
    raw_branches, is_cp = split_tree(tree)
    branches = [list(b) for b in raw_branches]
    r = float(rng.random())

    if allow_changepoint and max_width >= 2 and r < 0.18:
        if is_cp:
            # Unwrap CP back to additive sum or swap pre/post order
            if rng.random() < 0.5:
                return make_changepoint_tree(tuple(branches[1]), tuple(branches[0]))
            return simplify_tree((tuple(branches[0]), tuple(branches[1])))
        if len(branches) >= 2:
            return make_changepoint_tree(tuple(branches[0]), tuple(branches[1]))
        # Pair existing branch with a new regime leaf
        other = (_sample_leaf(rng, vocab, omegas),)
        return (
            make_changepoint_tree(tuple(branches[0]), other)
            if rng.random() < 0.5
            else make_changepoint_tree(other, tuple(branches[0]))
        )

    if r < 0.45:
        # Mutate one leaf in a random branch
        bi = int(rng.integers(len(branches)))
        fi = int(rng.integers(len(branches[bi])))
        branches[bi][fi] = _sample_leaf(rng, vocab, omegas)
    elif not is_cp and r < 0.63 and len(branches) < max_width:
        # Add a new weighted additive branch
        branches.append([_sample_leaf(rng, vocab, omegas)])
    elif not is_cp and r < 0.74 and len(branches) > 1:
        # Prune one additive branch
        branches.pop(int(rng.integers(len(branches))))
    elif r < 0.90:
        # Multiply a factor onto an existing branch (up to max_depth)
        bi = int(rng.integers(len(branches)))
        if len(branches[bi]) < max_depth:
            branches[bi].append(_sample_leaf(rng, vocab, omegas))
        elif len(branches[bi]) > 1:
            branches[bi].pop(int(rng.integers(len(branches[bi]))))
    else:
        # Drop a factor from a product branch (or replace leaf)
        bi = int(rng.integers(len(branches)))
        if len(branches[bi]) > 1:
            branches[bi].pop(int(rng.integers(len(branches[bi]))))
        else:
            branches[bi][0] = _sample_leaf(rng, vocab, omegas)

    if is_cp and len(branches) == 2:
        return make_changepoint_tree(tuple(branches[0]), tuple(branches[1]))
    return simplify_tree(tuple(tuple(b) for b in branches))


def crossover_weighted_trees(
    a: KernelTree,
    b: KernelTree,
    rng: np.random.Generator,
    max_width: int = 3,
    max_depth: int = 2,
    allow_changepoint: bool = False,
    allow_multiplicative: bool = False,
) -> KernelTree:
    """Branch-level crossover combining additive, multiplicative, or changepoint terms."""
    ba, cp_a = split_tree(a)
    bb, cp_b = split_tree(b)
    # Multiplicative niche recombination: multiply one branch from parent A with one from parent B
    # (critical for crossing epistatic valleys such as EXPD [nonstationary] x PER [periodic]).
    if allow_multiplicative and rng.random() < 0.45:
        b1 = ba[int(rng.integers(len(ba)))]
        b2 = bb[int(rng.integers(len(bb)))]
        if len(b1) + len(b2) <= max_depth:
            return simplify_tree((b1 + b2,))
    pool = list(ba) + list(bb)
    rng.shuffle(pool)
    if allow_changepoint and (cp_a or cp_b) and len(pool) >= 2 and rng.random() < 0.5:
        return make_changepoint_tree(pool[0], pool[1])
    width = int(rng.integers(1, min(max_width, len(pool)) + 1))
    return simplify_tree(tuple(pool[:width]))


def seed_trees(
    vocab: tuple[str, ...],
    omegas: list[float],
    max_width: int,
    max_depth: int,
    seed_mode: str = "elementary",
) -> list[KernelTree]:
    """Generate initial kernel seeds.

    - `seed_mode="elementary"` (DEFAULT, zero expert bias): ONLY single elementary depth-1 leaves
      (SE, M32, M52, RQ, PER[w0], PER[w1], SM[w0], LIN, EXPD, EXPG). Every composite structure
      (PER*SE, PER+SE, EXPD*PER, CP(...)) must be discovered genuinely by search!
    - `seed_mode="structured"`: legacy warm-start including 2-leaf motifs.
    """
    seeds: list[KernelTree] = []
    w0 = omegas[0] if omegas else 2.0 * np.pi
    for leaf_name in vocab:
        if leaf_name in ("PER", "SM"):
            seeds.append(((make_leaf(leaf_name, omega=w0),),))
            # Also expose secondary FFT harmonic if detected (crucial for multi-mode flutter!)
            if leaf_name == "PER" and len(omegas) >= 2:
                seeds.append(((make_leaf("PER", omega=omegas[1]),),))
        else:
            seeds.append(((make_leaf(leaf_name),),))

    if seed_mode == "structured":
        if "PER" in vocab:
            if max_depth >= 2 and "SE" in vocab:
                seeds.append(((make_leaf("PER", omega=w0), make_leaf("SE")),))
            if max_width >= 2 and "SE" in vocab:
                seeds.append(((make_leaf("SE"),), (make_leaf("PER", omega=w0),)))
        if "EXPD" in vocab and "PER" in vocab and max_depth >= 2:
            seeds.append(((make_leaf("EXPD", rate=0.35), make_leaf("PER", omega=w0)),))
        if "EXPG" in vocab and "PER" in vocab and max_depth >= 2:
            seeds.append(((make_leaf("EXPG", rate=0.35), make_leaf("PER", omega=w0)),))

    # Deduplicate canonically
    uniq: list[KernelTree] = []
    seen: set[str] = set()
    for t in seeds:
        st = simplify_tree(t)
        key = tree_canonical_str(st)
        if key not in seen:
            seen.add(key)
            uniq.append(st)
    return uniq


def compute_pareto_front(models: list[FittedKernelModel]) -> list[FittedKernelModel]:
    """Return non-dominated Pareto front minimizing (BIC, CVLOO_RMSE) jointly."""
    valid = [m for m in models if np.isfinite(m.bic) and np.isfinite(m.cvloo_rmse)]
    front: list[FittedKernelModel] = []
    for m in valid:
        dominated = any(
            (o.bic <= m.bic and o.cvloo_rmse <= m.cvloo_rmse)
            and (o.bic < m.bic or o.cvloo_rmse < m.cvloo_rmse)
            for o in valid
        )
        if not dominated:
            front.append(m)
    return sorted(front, key=lambda m: m.bic)


@dataclass
class MapElitesResult:
    """Output of a kernel-cooking search run (MAP-Elites, CKS, or Random Search)."""

    archive: dict[tuple[int, str], FittedKernelModel]
    evaluated: dict[str, FittedKernelModel]
    best_bic: FittedKernelModel
    best_cvloo: FittedKernelModel
    omegas: list[float]
    method: str = "MAP-Elites"
    history: list[dict[str, Any]] = field(default_factory=list)
    pareto_front: list[FittedKernelModel] = field(default_factory=list)

    def archive_dataframe(self) -> pd.DataFrame:
        rows = []
        for (comp, smooth), m in sorted(self.archive.items()):
            rows.append(
                {
                    "n_leaves": comp,
                    "smoothness": smooth,
                    "kernel_tree": m.tree_label,
                    "weights": m.weights,
                    "log_ML": round(m.log_ml, 3),
                    "BIC": round(m.bic, 3),
                    "CVLOO_RMSE": round(m.cvloo_rmse, 5),
                    "CVLOO_NLPD": round(m.cvloo_nlpd, 4),
                    "n_params": m.n_params,
                }
            )
        return pd.DataFrame(rows)

    def history_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)


def _make_evaluator(
    case: TimeSeriesCase,
    backend: str,
    trend: str,
    omegas: list[float],
    n_start: int,
    seed: int,
    archive: dict[tuple[int, str], FittedKernelModel],
    evaluated: dict[str, FittedKernelModel],
    history: list[dict[str, Any]],
):
    def evaluate(tree: KernelTree) -> FittedKernelModel | None:
        st = simplify_tree(tree)
        key = tree_canonical_str(st)
        if key in evaluated:
            return evaluated[key]
        try:
            fit = fit_weighted_tree_gp(
                tree=st,
                X_train=case.X_train,
                y_train=case.y_train,
                backend=backend,
                trend=trend,
                log_transform=case.log_transform,
                omegas=omegas,
                n_start=n_start,
                seed=seed,
            )
            if not np.isfinite(fit.bic):
                return None
            evaluated[key] = fit
            cell = (fit.n_leaves, fit.smoothness)
            if cell not in archive or fit.bic < archive[cell].bic:
                archive[cell] = fit

            best_bic_so_far = min(m.bic for m in evaluated.values())
            valid_loo = [
                m.cvloo_rmse for m in evaluated.values() if np.isfinite(m.cvloo_rmse)
            ]
            best_loo_so_far = min(valid_loo) if valid_loo else float("inf")
            history.append(
                {
                    "eval": len(evaluated),
                    "kernel_tree": fit.tree_label,
                    "bic": fit.bic,
                    "cvloo_rmse": fit.cvloo_rmse,
                    "best_bic": best_bic_so_far,
                    "best_cvloo": best_loo_so_far,
                    "n_cells": len(archive),
                }
            )
            return fit
        except Exception:
            return None

    return evaluate


def _finalize_search(
    case: TimeSeriesCase,
    backend: str,
    method: str,
    archive: dict[tuple[int, str], FittedKernelModel],
    evaluated: dict[str, FittedKernelModel],
    history: list[dict[str, Any]],
    omegas: list[float],
    verbose: bool,
) -> MapElitesResult:
    if not evaluated:
        raise RuntimeError(f"{method} failed to fit any valid kernel on {case.name}.")
    best_bic = min(evaluated.values(), key=lambda m: m.bic)
    valid_loo = [m for m in evaluated.values() if np.isfinite(m.cvloo_rmse)]
    best_cvloo = min(valid_loo, key=lambda m: m.cvloo_rmse) if valid_loo else best_bic
    pareto = compute_pareto_front(list(archive.values()))
    if verbose:
        print(
            f"[{method} | {case.name} | {backend}] "
            f"fitted={len(evaluated)} cells={len(archive)} pareto={len(pareto)} "
            f"best_BIC={best_bic.bic:.2f} ({best_bic.tree_label}) | "
            f"best_CVLOO={best_cvloo.cvloo_rmse:.4f} ({best_cvloo.tree_label})"
        )
    return MapElitesResult(
        archive=archive,
        evaluated=evaluated,
        best_bic=best_bic,
        best_cvloo=best_cvloo,
        omegas=omegas,
        method=method,
        history=history,
        pareto_front=pareto,
    )


def map_elites_kernel_cooking(
    case: TimeSeriesCase,
    backend: str = "smt",
    trend: str | None = None,
    max_width: int = 3,
    max_depth: int = 2,
    budget: int = 28,
    n_start: int = 3,
    seed: int = 42,
    seed_mode: str = "elementary",
    allow_changepoint: bool = False,
    allow_multiplicative_crossover: bool = False,
    verbose: bool = True,
) -> MapElitesResult:
    """Quality-Diversity MAP-Elites search over bounded weighted kernel trees.

    Initialized from elementary depth-1 leaves by default (`seed_mode="elementary"`),
    so every composite kernel is genuinely discovered by mutation and crossover.
    """
    rng = np.random.default_rng(seed)
    yy = np.log(np.maximum(case.y_train, 1e-12)) if case.log_transform else case.y_train
    omegas = spectral_period_hints(case.X_train, yy, k=3)
    if not omegas and case.known_periods:
        omegas = [2.0 * np.pi / p for p in case.known_periods]

    vocab = SMT_LEAF_VOCAB if backend == "smt" else SKLEARN_LEAF_VOCAB
    tr = trend or case.default_trend
    use_cp = bool(allow_changepoint and backend == "sklearn")

    archive: dict[tuple[int, str], FittedKernelModel] = {}
    evaluated: dict[str, FittedKernelModel] = {}
    history: list[dict[str, Any]] = []
    evaluate = _make_evaluator(
        case, backend, tr, omegas, n_start, seed, archive, evaluated, history
    )

    # 1. Elementary depth-1 seeds
    for t in seed_trees(
        vocab, omegas, max_width=max_width, max_depth=max_depth, seed_mode=seed_mode
    ):
        if len(evaluated) >= budget:
            break
        evaluate(t)

    # 2. MAP-Elites variation loop until evaluation budget is reached
    attempts = 0
    while len(evaluated) < budget and attempts < budget * 12:
        attempts += 1
        elites = list(archive.values())
        if not elites or rng.random() < 0.15:
            cand = random_weighted_tree(
                rng,
                vocab,
                omegas,
                max_width=max_width,
                max_depth=max_depth,
                allow_changepoint=use_cp,
            )
        elif len(elites) >= 2 and rng.random() < 0.45:
            p1 = elites[int(rng.integers(len(elites)))].tree
            p2 = elites[int(rng.integers(len(elites)))].tree
            cand = crossover_weighted_trees(
                p1,
                p2,
                rng,
                max_width=max_width,
                max_depth=max_depth,
                allow_changepoint=use_cp,
                allow_multiplicative=allow_multiplicative_crossover,
            )
        else:
            p1 = elites[int(rng.integers(len(elites)))].tree
            cand = mutate_weighted_tree(
                p1,
                rng,
                vocab,
                omegas,
                max_width=max_width,
                max_depth=max_depth,
                allow_changepoint=use_cp,
            )
        evaluate(cand)

    return _finalize_search(
        case, backend, "MAP-Elites", archive, evaluated, history, omegas, verbose
    )


def cks_greedy_kernel_cooking(
    case: TimeSeriesCase,
    backend: str = "smt",
    trend: str | None = None,
    max_width: int = 3,
    max_depth: int = 2,
    budget: int = 28,
    n_start: int = 3,
    seed: int = 42,
    allow_changepoint: bool = False,
    verbose: bool = True,
) -> MapElitesResult:
    """Greedy Compositional Kernel Search (CKS, Duvenaud et al. ICML 2013) at equal budget.

    Starts from elementary depth-1 kernels, then greedily expands the best-BIC tree via
    branch addition (`+ leaf`), factor multiplication (`* leaf`), and optional `CP(best -> leaf)`.
    """
    rng = np.random.default_rng(seed)
    yy = np.log(np.maximum(case.y_train, 1e-12)) if case.log_transform else case.y_train
    omegas = spectral_period_hints(case.X_train, yy, k=3)
    if not omegas and case.known_periods:
        omegas = [2.0 * np.pi / p for p in case.known_periods]

    vocab = SMT_LEAF_VOCAB if backend == "smt" else SKLEARN_LEAF_VOCAB
    tr = trend or case.default_trend
    use_cp = bool(allow_changepoint and backend == "sklearn")

    archive: dict[tuple[int, str], FittedKernelModel] = {}
    evaluated: dict[str, FittedKernelModel] = {}
    history: list[dict[str, Any]] = []
    evaluate = _make_evaluator(
        case, backend, tr, omegas, n_start, seed, archive, evaluated, history
    )

    elem_seeds = seed_trees(
        vocab, omegas, max_width=max_width, max_depth=max_depth, seed_mode="elementary"
    )
    elem_leaves = [t[0][0] for t in elem_seeds]
    for t in elem_seeds:
        if len(evaluated) >= budget:
            break
        evaluate(t)

    # Greedy stagewise expansions from best current tree
    expanded_keys: set[str] = set()
    while len(evaluated) < budget:
        candidates_ranked = sorted(
            (m for m in evaluated.values() if m.tree_label not in expanded_keys),
            key=lambda m: m.bic,
        )
        if not candidates_ranked:
            break
        parent = candidates_ranked[0]
        expanded_keys.add(parent.tree_label)
        p_branches, p_cp = split_tree(parent.tree)

        neighbors: list[KernelTree] = []
        for lf in elem_leaves:
            if not p_cp:
                # 1. Multiply leaf onto any branch respecting max_depth
                for bi, br in enumerate(p_branches):
                    if len(br) < max_depth:
                        nb = list(p_branches)
                        nb[bi] = br + (lf,)
                        neighbors.append(simplify_tree(tuple(nb)))
                # 2. Add new branch respecting max_width
                if len(p_branches) < max_width:
                    neighbors.append(simplify_tree(p_branches + ((lf,),)))
                # 3. Wrap single branch into Changepoint(parent -> lf) or CP(lf -> parent)
                if use_cp and len(p_branches) == 1:
                    neighbors.append(make_changepoint_tree(p_branches[0], (lf,)))
                    neighbors.append(make_changepoint_tree((lf,), p_branches[0]))
            else:
                # Expand pre or post regime of Changepoint
                if len(p_branches[0]) < max_depth:
                    neighbors.append(
                        make_changepoint_tree(p_branches[0] + (lf,), p_branches[1])
                    )
                if len(p_branches[1]) < max_depth:
                    neighbors.append(
                        make_changepoint_tree(p_branches[0], p_branches[1] + (lf,))
                    )

        rng.shuffle(neighbors)
        progressed = False
        for cand in neighbors:
            if len(evaluated) >= budget:
                break
            if tree_canonical_str(cand) not in evaluated:
                evaluate(cand)
                progressed = True
        if not progressed:
            break

    return _finalize_search(
        case, backend, "CKS-Greedy", archive, evaluated, history, omegas, verbose
    )


def random_search_kernel_cooking(
    case: TimeSeriesCase,
    backend: str = "smt",
    trend: str | None = None,
    max_width: int = 3,
    max_depth: int = 2,
    budget: int = 28,
    n_start: int = 3,
    seed: int = 42,
    allow_changepoint: bool = False,
    verbose: bool = True,
) -> MapElitesResult:
    """Random Search over bounded weighted kernel trees at equal evaluation budget."""
    rng = np.random.default_rng(seed)
    yy = np.log(np.maximum(case.y_train, 1e-12)) if case.log_transform else case.y_train
    omegas = spectral_period_hints(case.X_train, yy, k=3)
    if not omegas and case.known_periods:
        omegas = [2.0 * np.pi / p for p in case.known_periods]

    vocab = SMT_LEAF_VOCAB if backend == "smt" else SKLEARN_LEAF_VOCAB
    tr = trend or case.default_trend
    use_cp = bool(allow_changepoint and backend == "sklearn")

    archive: dict[tuple[int, str], FittedKernelModel] = {}
    evaluated: dict[str, FittedKernelModel] = {}
    history: list[dict[str, Any]] = []
    evaluate = _make_evaluator(
        case, backend, tr, omegas, n_start, seed, archive, evaluated, history
    )

    # Start with elementary leaves for identical cold-start floor, then sample uniformly at random
    for t in seed_trees(
        vocab, omegas, max_width=max_width, max_depth=max_depth, seed_mode="elementary"
    ):
        if len(evaluated) >= budget:
            break
        evaluate(t)

    attempts = 0
    while len(evaluated) < budget and attempts < budget * 12:
        attempts += 1
        cand = random_weighted_tree(
            rng,
            vocab,
            omegas,
            max_width=max_width,
            max_depth=max_depth,
            allow_changepoint=use_cp,
        )
        evaluate(cand)

    return _finalize_search(
        case, backend, "Random-Search", archive, evaluated, history, omegas, verbose
    )
