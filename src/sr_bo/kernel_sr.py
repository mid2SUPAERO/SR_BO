"""Bilevel Kernel Cooking via Weighted Kernel Trees, Evolutionary Search, and MAP-Elites.

Implements the weighted-tree kernel representation decided for AeroBest 2027:
    K_tree = w_1 * B_1 + w_2 * B_2 + ... + w_M * B_M,
where each branch B_j is a product of up to `max_depth` base kernels and M <= `max_width`.
Supports both SMT (`KRG` with joint (w, theta) optimization + SpectralMixture / RatQuad)
and scikit-learn (`GPR` with analytic gradients + non-stationary `ExpEnvelope`).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import io
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel as C,
    DotProduct,
    ExpSineSquared,
    Matern,
    RBF,
    RationalQuadratic,
    WhiteKernel,
)
from smt.surrogate_models import KRG

from .datasets import TimeSeriesCase
from .kernels import (
    ExpEnvelope,
    WeightedSum,
    build_smt_leaf,
    smt_product,
    spectral_period_hints,
)
from .metrics import exact_cvloo_sklearn, exact_cvloo_smt

warnings.filterwarnings("ignore")

# Canonical tree representation:
#   Leaf   = (name: str, params_tuple: tuple[tuple[str, float], ...])
#   Branch = tuple[Leaf, ...]         # multiplicative product, len <= max_depth
#   Tree   = tuple[Branch, ...]       # weighted additive sum, len <= max_width
Leaf = tuple[str, tuple[tuple[str, float], ...]]
Branch = tuple[Leaf, ...]
KernelTree = tuple[Branch, ...]

SMT_LEAF_VOCAB = ("SE", "M32", "M52", "PER", "RQ", "SM")
SKLEARN_LEAF_VOCAB = ("SE", "M32", "PER", "RQ", "LIN", "EXPG", "EXPD")
SMOOTHNESS_CLASSES = ("rough", "smooth", "periodic", "nonstationary")


def make_leaf(name: str, **params: float) -> Leaf:
    items = tuple(sorted((k, round(float(v), 5)) for k, v in params.items()))
    return (name, items)


def tree_n_leaves(tree: KernelTree) -> int:
    return sum(len(branch) for branch in tree)


def tree_canonical_str(tree: KernelTree) -> str:
    """Canonical human-readable string (invariant to branch/factor permutations)."""
    branch_strs = []
    for branch in tree:
        factors = []
        for name, params in branch:
            pdict = dict(params)
            if name in ("PER", "SM") and "omega" in pdict:
                period = 2.0 * np.pi / max(pdict["omega"], 1e-9)
                factors.append(f"{name}[P={period:.2f}]")
            else:
                factors.append(name)
        branch_strs.append("*".join(sorted(factors)))
    return " + ".join(f"w{i+1}*{b}" for i, b in enumerate(sorted(branch_strs)))


def smoothness_class(tree: KernelTree) -> str:
    """Classify kernel tree into 4 behavioral niches for MAP-Elites."""
    names = {leaf[0] for branch in tree for leaf in branch}
    if "EXPG" in names or "EXPD" in names:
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
        return RationalQuadratic(length_scale=1.0, alpha=1.0, length_scale_bounds=(1e-2, 1e3))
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
        return ExpEnvelope(rate=rate, rate_bounds=(1e-3, 2.0), sign=+1.0)
    if name == "EXPD":
        rate = pdict.get("rate", 0.35)
        return ExpEnvelope(rate=rate, rate_bounds=(1e-3, 2.0), sign=-1.0)
    raise ValueError(f"Unknown sklearn leaf: {name!r}")


def build_sklearn_kernel(tree: KernelTree, omegas: list[float]):
    """Build weighted additive sklearn kernel with independent branch amplitudes w_j."""
    total = None
    for branch in tree:
        prod = _build_sklearn_leaf(branch[0], omegas)
        for leaf in branch[1:]:
            prod = prod * _build_sklearn_leaf(leaf, omegas)
        weighted = C(1.0, (1e-4, 1e4)) * prod
        total = weighted if total is None else total + weighted
    return total + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-7, 1e1))


def build_smt_kernel(tree: KernelTree, std_x: float, omegas: list[float]):
    """Build SMT WeightedSum kernel tree (optimizing branch weights w and theta jointly)."""
    branch_kernels = []
    for branch in tree:
        leaves = [build_smt_leaf(name, dict(params), std_x, omegas) for name, params in branch]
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

    def predict(self, X_new: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean, std, lo95, hi95) in original target units."""
        Xn = np.asarray(X_new, dtype=float).reshape(-1, 1)
        if self.backend == "smt":
            mu = self.model.predict_values(Xn).ravel()
            var = np.maximum(self.model.predict_variances(Xn).ravel(), 1e-12)
            std = np.sqrt(var)
        else:
            mu, std = self.model.predict(Xn - self.x_shift, return_std=True)
            mu = np.asarray(mu, dtype=float).ravel()
            std = np.maximum(np.asarray(std, dtype=float).ravel(), 1e-12)

        lo = mu - 1.96 * std
        hi = mu + 1.96 * std
        if self.log_transform:
            # Lognormal mean/median interval in original positive units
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
    """Fit a weighted kernel tree GP (inner problem) and score MLE, BIC, and exact CVLOO."""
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
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sm.train()

        # SMT optimal_rlf is log10-reduced likelihood on standardized y; convert to Gaussian log-ML
        y_std = max(float(np.std(yy)), 1e-12)
        rlf = float(np.asarray(sm.optimal_rlf_value).ravel()[0])
        log_ml = (
            rlf * np.log(10.0)
            - n * np.log(y_std)
            - 0.5 * n * (1.0 + np.log(2.0 * np.pi))
        )
        if log_transform:
            log_ml -= float(np.sum(yy))
        n_params = n_th + poly_deg + 2  # kernel params + trend + sigma^2 + noise
        bic = float(-2.0 * log_ml + n_params * np.log(max(n, 2)))
        loo = exact_cvloo_smt(sm)
        weights = (
            list(np.round(k.normalized_weights, 4))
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
            log_ml=float(log_ml),
            bic=bic,
            cvloo_rmse=loo["CVLOO_RMSE"],
            cvloo_nlpd=loo["CVLOO_NLPD"],
            weights=weights,
            model=sm,
        )

    if backend == "sklearn":
        x_shift = float(X.min())
        Xs = X - x_shift
        kernel = build_sklearn_kernel(tree, omegas=om)
        # Non-stationary exponential envelopes decay/grow relative to physical zero equilibrium;
        # avoid centering to y_train.mean() which biases damped ringdowns away from 0.
        use_norm_y = smooth != "nonstationary"
        gpr = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=max(3, n_start),
            normalize_y=use_norm_y,
            random_state=seed,
        )
        gpr.fit(Xs, yy)
        log_ml = float(gpr.log_marginal_likelihood_value_)
        if use_norm_y:
            # Convert normalized-y log-ML back to raw y scale so BIC is comparable across all kernels
            y_std_sk = max(float(np.std(yy)), 1e-12)
            log_ml -= n * np.log(y_std_sk)
        if log_transform:
            log_ml -= float(np.sum(yy))
        n_params = int(len(gpr.kernel_.theta)) + 1
        bic = float(-2.0 * log_ml + n_params * np.log(max(n, 2)))
        loo = exact_cvloo_sklearn(gpr, yy)
        return FittedKernelModel(
            tree=tree,
            tree_label=label,
            backend="sklearn",
            trend="zero(normalized)",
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
        )

    raise ValueError(f"Unsupported backend {backend!r}; choose 'smt' or 'sklearn'.")


# ---------------------------------------------------------------------------
# Bounded Weighted-Tree Genetic Operators & MAP-Elites Quality-Diversity Search
# ---------------------------------------------------------------------------


def _sample_leaf(rng: np.random.Generator, vocab: tuple[str, ...], omegas: list[float]) -> Leaf:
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
) -> KernelTree:
    """Sample a random bounded weighted kernel tree (1..max_width branches, 1..max_depth factors)."""
    width = int(rng.integers(1, max_width + 1))
    branches: list[Branch] = []
    for _ in range(width):
        depth = int(rng.integers(1, max_depth + 1))
        factors = tuple(_sample_leaf(rng, vocab, omegas) for _ in range(depth))
        branches.append(factors)
    return tuple(branches)


def mutate_weighted_tree(
    tree: KernelTree,
    rng: np.random.Generator,
    vocab: tuple[str, ...],
    omegas: list[float],
    max_width: int = 3,
    max_depth: int = 2,
) -> KernelTree:
    """Structure-preserving mutation respecting width and depth bounds."""
    branches = [list(b) for b in tree]
    r = float(rng.random())
    if r < 0.35:
        # Mutate one leaf in a random branch
        bi = int(rng.integers(len(branches)))
        fi = int(rng.integers(len(branches[bi])))
        branches[bi][fi] = _sample_leaf(rng, vocab, omegas)
    elif r < 0.55 and len(branches) < max_width:
        # Add a new weighted additive branch
        branches.append([_sample_leaf(rng, vocab, omegas)])
    elif r < 0.70 and len(branches) > 1:
        # Prune one additive branch
        branches.pop(int(rng.integers(len(branches))))
    elif r < 0.85:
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
    return tuple(tuple(b) for b in branches)


def crossover_weighted_trees(
    a: KernelTree,
    b: KernelTree,
    rng: np.random.Generator,
    max_width: int = 3,
) -> KernelTree:
    """Branch-level crossover combining additive terms from parent trees."""
    pool = list(a) + list(b)
    rng.shuffle(pool)
    width = int(rng.integers(1, min(max_width, len(pool)) + 1))
    return tuple(pool[:width])


def seed_trees(vocab: tuple[str, ...], omegas: list[float], max_width: int, max_depth: int) -> list[KernelTree]:
    """Principled initial seeds covering rough, smooth, periodic, and non-stationary niches."""
    seeds: list[KernelTree] = []
    w0 = omegas[0] if omegas else 2.0 * np.pi
    for leaf_name in ("SE", "M32", "RQ"):
        if leaf_name in vocab:
            seeds.append(((make_leaf(leaf_name),),))
    if "PER" in vocab:
        seeds.append(((make_leaf("PER", omega=w0),),))
        if max_depth >= 2 and "SE" in vocab:
            seeds.append(((make_leaf("PER", omega=w0), make_leaf("SE")),))
        if max_width >= 2 and "SE" in vocab:
            seeds.append(((make_leaf("SE"),), (make_leaf("PER", omega=w0),)))
        if max_width >= 2 and max_depth >= 2 and "SE" in vocab and "M32" in vocab:
            seeds.append(((make_leaf("PER", omega=w0), make_leaf("SE")), (make_leaf("M32"),)))
    if "SM" in vocab:
        seeds.append(((make_leaf("SM", omega=w0),),))
        if max_width >= 2 and "SE" in vocab:
            seeds.append(((make_leaf("SE"),), (make_leaf("SM", omega=w0),)))
    if "EXPD" in vocab and "PER" in vocab and max_depth >= 2:
        seeds.append(((make_leaf("EXPD", rate=0.35), make_leaf("PER", omega=w0)),))
    if "EXPG" in vocab and "PER" in vocab and max_depth >= 2:
        seeds.append(((make_leaf("EXPG", rate=0.35), make_leaf("PER", omega=w0)),))
    return seeds


@dataclass
class MapElitesResult:
    """Output of MAP-Elites Kernel Cooking: full 2D archive + best BIC & CVLOO elites."""

    archive: dict[tuple[int, str], FittedKernelModel]
    evaluated: dict[str, FittedKernelModel]
    best_bic: FittedKernelModel
    best_cvloo: FittedKernelModel
    omegas: list[float]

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


def map_elites_kernel_cooking(
    case: TimeSeriesCase,
    backend: str = "smt",
    trend: str | None = None,
    max_width: int = 3,
    max_depth: int = 2,
    budget: int = 24,
    n_start: int = 3,
    seed: int = 42,
    verbose: bool = True,
) -> MapElitesResult:
    """Quality-Diversity MAP-Elites search over bounded weighted kernel trees.

    Archive axes:
      - Axis 1 (complexity): number of leaves in [1, max_width * max_depth]
      - Axis 2 (smoothness): {'rough', 'smooth', 'periodic', 'nonstationary'}
    Fitness per niche: BIC (penalized log-marginal likelihood), while also recording
    exact analytical CVLOO RMSE & CVLOO NLPD for multi-objective model selection.
    """
    rng = np.random.default_rng(seed)
    yy = np.log(np.maximum(case.y_train, 1e-12)) if case.log_transform else case.y_train
    omegas = spectral_period_hints(case.X_train, yy, k=3)
    if not omegas and case.known_periods:
        omegas = [2.0 * np.pi / p for p in case.known_periods]

    vocab = SMT_LEAF_VOCAB if backend == "smt" else SKLEARN_LEAF_VOCAB
    tr = trend or case.default_trend

    archive: dict[tuple[int, str], FittedKernelModel] = {}
    evaluated: dict[str, FittedKernelModel] = {}

    def evaluate(tree: KernelTree) -> FittedKernelModel | None:
        key = tree_canonical_str(tree)
        if key in evaluated:
            return evaluated[key]
        try:
            fit = fit_weighted_tree_gp(
                tree=tree,
                X_train=case.X_train,
                y_train=case.y_train,
                backend=backend,
                trend=tr,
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
            return fit
        except Exception:
            return None

    # 1. Seed diverse initial structures
    for t in seed_trees(vocab, omegas, max_width=max_width, max_depth=max_depth):
        if len(evaluated) >= budget:
            break
        evaluate(t)

    # 2. MAP-Elites variation loop until evaluation budget is reached
    attempts = 0
    while len(evaluated) < budget and attempts < budget * 6:
        attempts += 1
        elites = list(archive.values())
        if not elites or rng.random() < 0.2:
            cand = random_weighted_tree(rng, vocab, omegas, max_width=max_width, max_depth=max_depth)
        elif len(elites) >= 2 and rng.random() < 0.35:
            p1 = elites[int(rng.integers(len(elites)))].tree
            p2 = elites[int(rng.integers(len(elites)))].tree
            cand = crossover_weighted_trees(p1, p2, rng, max_width=max_width)
        else:
            p1 = elites[int(rng.integers(len(elites)))].tree
            cand = mutate_weighted_tree(p1, rng, vocab, omegas, max_width=max_width, max_depth=max_depth)
        evaluate(cand)

    if not evaluated:
        raise RuntimeError(f"MAP-Elites failed to fit any valid kernel on {case.name}.")

    best_bic = min(evaluated.values(), key=lambda m: m.bic)
    valid_loo = [m for m in evaluated.values() if np.isfinite(m.cvloo_rmse)]
    best_cvloo = min(valid_loo, key=lambda m: m.cvloo_rmse) if valid_loo else best_bic

    if verbose:
        print(
            f"[MAP-Elites | {case.name} | {backend}] "
            f"fitted={len(evaluated)} cells={len(archive)} "
            f"best_BIC={best_bic.bic:.2f} ({best_bic.tree_label}) | "
            f"best_CVLOO={best_cvloo.cvloo_rmse:.4f} ({best_cvloo.tree_label})"
        )
    return MapElitesResult(
        archive=archive,
        evaluated=evaluated,
        best_bic=best_bic,
        best_cvloo=best_cvloo,
        omegas=omegas,
    )
