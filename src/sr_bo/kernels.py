"""Custom SMT composite/spectral/weighted kernels and non-stationary/changepoint sklearn kernels."""

from __future__ import annotations

import numpy as np
from sklearn.gaussian_process.kernels import Hyperparameter
from sklearn.gaussian_process.kernels import Kernel as SklearnKernel
from smt.kernels import Kernel as SmtKernel
from smt.kernels import Matern32, Matern52, PowExp, SquarSinExp


def period_theta(X: np.ndarray, period: float) -> float:
    """Convert physical period P to SMT standardized SquarSinExp frequency parameter theta2.

    SMT standardizes X by std(X) internally; SquarSinExp = exp(-t1 * sin^2(t2 * d))
    has period pi / t2 in standardized coordinates, so t2 = pi * std(X) / P.
    """
    std_x = float(np.std(X))
    return float(np.pi * std_x / max(period, 1e-9))


def spectral_period_hints(t: np.ndarray, y: np.ndarray, k: int = 3) -> list[float]:
    """Estimate top-k dominant angular frequencies omega = 2*pi/P from the detrended periodogram."""
    u = np.asarray(t, dtype=float).ravel()
    yv = np.asarray(y, dtype=float).ravel()
    if len(u) < 8:
        return []
    # Remove linear trend before FFT
    p = np.polyfit(u, yv, 1)
    r = yv - np.polyval(p, u)
    # Resample onto uniform grid in case points are slightly non-uniform
    u_grid = np.linspace(u.min(), u.max(), len(u))
    r_grid = np.interp(u_grid, u, r)
    dt = float(u_grid[1] - u_grid[0])
    if dt <= 0:
        return []
    freqs = np.fft.rfftfreq(len(r_grid), d=dt)
    power = np.abs(np.fft.rfft(r_grid)) ** 2
    power[0] = 0.0
    # Keep frequencies representing at least 1.5 cycles over the training span
    span = float(u.max() - u.min())
    valid = np.where((freqs >= 1.5 / max(span, 1e-9)) & (freqs <= 0.45 / dt))[0]
    if len(valid) == 0:
        return []
    order = valid[np.argsort(power[valid])[::-1]]
    omegas: list[float] = []
    for idx in order:
        w = float(2.0 * np.pi * freqs[idx])
        if all(abs(w - prev) / max(prev, 1e-9) > 0.15 for prev in omegas):
            omegas.append(w)
        if len(omegas) >= k:
            break
    return omegas


# ---------------------------------------------------------------------------
# SMT 2.x Stationary Composite, Spectral & Identifiable Weighted Kernels
# Use native upstream SMT implementations (PR #863 & PR #864) when installed,
# with API-compatible local fallbacks for current PyPI SMT releases.
# ---------------------------------------------------------------------------

try:
    from smt.kernels import RatQuad, SpectralMixture, SquarExp

    USING_UPSTREAM_SMT_SPECTRAL = True
except ImportError:
    USING_UPSTREAM_SMT_SPECTRAL = False

    class RatQuad(SmtKernel):
        """Product Rational Quadratic correlation kernel for SMT KRG (fallback for SMT PR #863).

        r(d) = prod_{p=1}^D (1 + d_p^2 / (2 * alpha_p * s_p))^(-alpha_p),
        with theta = [alpha_1..alpha_D, s_1..s_D].
        """

        def __init__(self, theta=(1.0, 1.0)):
            super().__init__(np.asarray(theta, dtype=float).ravel())

        def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
            d_arr = np.atleast_2d(np.asarray(d, dtype=float))
            n = self.theta.shape[0]
            alpha = np.maximum(self.theta[: n // 2], 1e-12).reshape(1, -1)
            scale = np.maximum(self.theta[n // 2 :], 1e-12).reshape(1, -1)
            u = 1.0 + (d_arr**2) / (2.0 * alpha * scale)
            r = np.prod(u ** (-alpha), axis=1, keepdims=True)
            return np.atleast_2d(r).reshape(-1, 1)

    class SpectralMixture(SmtKernel):
        """Normalized Bochner Spectral Mixture kernel (fallback for SMT PR #863).

        Fixes w_1 = 1 for identifiability, leaving (Q - 1) + 2*Q*D parameters:
            theta = [w_2..w_Q, v_{1,1}..v_{Q,D}, mu_{1,1}..mu_{Q,D}].
        """

        def __init__(
            self,
            theta=(0.05, 0.5),
            n_components: int | None = None,
            n_dims: int = 1,
        ):
            arr = np.asarray(theta, dtype=float).ravel()
            d_dim = int(n_dims)
            if d_dim < 1:
                raise ValueError(f"n_dims must be >= 1, got {n_dims}.")
            per_comp = 1 + 2 * d_dim
            if n_components is None:
                if (arr.size + 1) % per_comp != 0:
                    raise ValueError(
                        f"SpectralMixture theta length must equal (Q-1)+2*Q*D, got {arr.size}"
                    )
                n_components = (arr.size + 1) // per_comp
            expected = (int(n_components) - 1) + 2 * int(n_components) * d_dim
            if arr.size != expected:
                raise ValueError(
                    f"Expected theta length {expected} for Q={n_components}, D={d_dim}, got {arr.size}"
                )
            self.n_dims = d_dim
            self.n_components = int(n_components)
            super().__init__(arr)

        @property
        def normalized_weights(self) -> np.ndarray:
            if self.n_components == 1:
                return np.array([1.0], dtype=float)
            raw = np.concatenate(
                [[1.0], np.maximum(self.theta[: self.n_components - 1], 1e-12)]
            )
            return raw / float(np.sum(raw))

        @classmethod
        def from_periodogram(
            cls, X: np.ndarray, y: np.ndarray, n_components: int = 2
        ) -> SpectralMixture:
            """Initialize spectral mixture frequencies from detrended FFT periodogram (ddof=1)."""
            X_arr = np.atleast_2d(np.asarray(X, dtype=float))
            if X_arr.shape[0] == 1 and X_arr.shape[1] > 1:
                X_arr = X_arr.T
            yv = np.asarray(y, dtype=float).ravel()
            n_dims = X_arr.shape[1]
            q = int(n_components)
            mus_per_dim = []
            for p in range(n_dims):
                xp = X_arr[:, p]
                std_x = max(float(np.std(xp, ddof=1)), 1e-6) if xp.size > 1 else 1.0
                ux, inv = np.unique(xp, return_inverse=True)
                y_agg = np.bincount(inv, weights=yv) / np.bincount(inv)
                omegas = spectral_period_hints(ux, y_agg, k=q)
                mus_p = [max(w * std_x / (2.0 * np.pi), 1e-3) for w in omegas]
                while len(mus_p) < q:
                    mus_p.append(0.05 * (len(mus_p) + 1))
                mus_per_dim.append(mus_p[:q])
            ws = [1.0] * max(q - 1, 0)
            vs = [0.02] * (q * n_dims)
            mus = [mus_per_dim[p][c] for c in range(q) for p in range(n_dims)]
            return cls(theta=ws + vs + mus, n_components=q, n_dims=n_dims)

        def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
            q = self.n_components
            d_arr = np.atleast_2d(np.asarray(d, dtype=float))
            D = self.n_dims
            n_w = q - 1
            th = np.maximum(self.theta, 1e-12)
            w = np.concatenate([[1.0], th[:n_w]]) if n_w > 0 else np.array([1.0])
            v = th[n_w : n_w + q * D].reshape(q, D)
            mu = th[n_w + q * D : n_w + 2 * q * D].reshape(q, D)
            d3 = d_arr[:, None, :D]
            gauss = np.exp(-2.0 * (np.pi**2) * (d3**2) * v[None, :, :])
            osc = np.cos(2.0 * np.pi * d3 * mu[None, :, :])
            comp = np.prod(gauss * osc, axis=2)  # (N, Q)
            num = np.sum(w[None, :] * comp, axis=1, keepdims=True)
            return num / float(np.sum(w))

    class SquarExp(SmtKernel):
        """Smooth Squared-Exponential correlation kernel exp(-sum_p theta_p * d_p^2) (fallback for SMT PR #863)."""

        def __init__(self, theta=(0.5,)):
            super().__init__(np.atleast_1d(np.asarray(theta, dtype=float)).ravel())

        def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
            d_arr = np.atleast_2d(np.asarray(d, dtype=float))
            th = np.maximum(np.atleast_1d(self.theta), 1e-12).reshape(1, -1)
            r = np.exp(-np.sum(th * (d_arr**2), axis=1, keepdims=True))
            return np.atleast_2d(r).reshape(-1, 1)


try:
    from smt.kernels import ANOVAKernel, NormalizedKernel, WeightedSum
    from smt.kernels import DimKernel as SmtDimKernel

    USING_UPSTREAM_SMT_COMPOSITION = True
except ImportError:
    from itertools import combinations

    from smt.kernels import Constant, Product, Sum

    USING_UPSTREAM_SMT_COMPOSITION = False

    def _needs_normalization(corr: SmtKernel) -> bool:
        if isinstance(corr, (Sum, Constant)):
            return True
        if isinstance(corr, Product):
            return _needs_normalization(corr.corr1) or _needs_normalization(corr.corr2)
        if isinstance(corr, SmtDimKernel):
            return _needs_normalization(corr.base_kernel)
        return False

    class NormalizedKernel(SmtKernel):
        """Renormalize any positive-at-zero SMT composite kernel to [-1, 1] (fallback for SMT PR #864)."""

        def __init__(self, corr: SmtKernel):
            self.corr = corr
            self.nbaddition = 0

        @property
        def theta(self) -> np.ndarray:
            return np.asarray(self.corr.theta, dtype=float).ravel()

        @theta.setter
        def theta(self, values) -> None:
            self.corr.theta = np.asarray(values, dtype=float).ravel()

        def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
            d_arr = np.atleast_2d(np.asarray(d, dtype=float))
            z = float(
                np.asarray(
                    self.corr(np.zeros((1, d_arr.shape[1]))), dtype=float
                ).ravel()[0]
            )
            if z <= 0.0:
                raise ValueError(f"NormalizedKernel requires corr(0) > 0, got {z}.")
            return np.asarray(self.corr(d_arr), dtype=float).reshape(-1, 1) / z

    class SmtDimKernel(SmtKernel):
        """Coordinate-subset wrapper for native SMT correlation kernels (fallback for SMT PR #864 DimKernel)."""

        def __init__(self, base_kernel: SmtKernel, dims: int | tuple[int, ...]):
            self.base_kernel = base_kernel
            self.dims = (
                (int(dims),)
                if isinstance(dims, (int, np.integer))
                else tuple(int(i) for i in dims)
            )
            if not self.dims:
                raise ValueError("SmtDimKernel requires at least one dimension index.")
            super().__init__(
                np.atleast_1d(np.asarray(base_kernel.theta, dtype=float)).ravel()
            )

        @property
        def theta(self) -> np.ndarray:
            return np.atleast_1d(
                np.asarray(self.base_kernel.theta, dtype=float)
            ).ravel()

        @theta.setter
        def theta(self, values) -> None:
            self.base_kernel.theta = np.asarray(values, dtype=float).ravel()

        def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
            d_sub = np.abs(
                np.atleast_2d(np.asarray(d, dtype=float))[:, list(self.dims)]
            )
            return np.atleast_2d(self.base_kernel(d_sub)).reshape(-1, 1)

    class WeightedSum(SmtKernel):
        """Identifiable convex-weighted combination of SMT correlation branches (fallback for SMT PR #864)."""

        def __init__(
            self, branches: list[SmtKernel], weights: list[float] | None = None
        ):
            if not branches:
                raise ValueError("WeightedSum requires at least one branch kernel.")
            self.branches = [
                NormalizedKernel(b) if _needs_normalization(b) else b for b in branches
            ]
            self._branch_sizes = [
                int(np.atleast_1d(b.theta).size) for b in self.branches
            ]
            m = len(self.branches)
            if weights is None:
                self._free_weights = np.ones(max(m - 1, 0), dtype=float)
            else:
                w_arr = np.asarray(weights, dtype=float).ravel()
                if w_arr.size != m:
                    raise ValueError(f"Expected {m} weights, got {w_arr.size}")
                if np.any(w_arr <= 0.0) or not np.all(np.isfinite(w_arr)):
                    raise ValueError(
                        "WeightedSum requires finite, strictly positive weights."
                    )
                self._free_weights = (
                    (w_arr[1:] / w_arr[0]) if m > 1 else np.empty(0, dtype=float)
                )
            super().__init__(self._pack_theta())

        def _pack_theta(self) -> np.ndarray:
            parts = []
            if self._free_weights.size > 0:
                parts.append(self._free_weights)
            parts.extend(np.atleast_1d(b.theta) for b in self.branches)
            return np.concatenate(parts)

        @property
        def theta(self) -> np.ndarray:
            return self._pack_theta()

        @theta.setter
        def theta(self, values) -> None:
            arr = np.asarray(values, dtype=float).ravel()
            n_free = max(len(self.branches) - 1, 0)
            if n_free > 0:
                self._free_weights = np.maximum(arr[:n_free], 1e-12)
            offset = n_free
            for branch, sz in zip(self.branches, self._branch_sizes):
                branch.theta = arr[offset : offset + sz]
                offset += sz

        @property
        def normalized_weights(self) -> np.ndarray:
            if len(self.branches) == 1:
                return np.array([1.0], dtype=float)
            raw = np.concatenate([[1.0], np.maximum(self._free_weights, 1e-12)])
            return raw / float(np.sum(raw))

        def branch_values(self, d) -> list[np.ndarray]:
            """Evaluate each weighted branch w_j * K_j(d) individually (for posterior decomposition)."""
            w_norm = self.normalized_weights
            return [
                wj * np.atleast_2d(branch(d)).reshape(-1, 1)
                for wj, branch in zip(w_norm, self.branches)
            ]

        def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
            acc = None
            for weighted_val in self.branch_values(d):
                acc = weighted_val if acc is None else acc + weighted_val
            return acc

    def ANOVAKernel(
        n_dims: int, max_order: int = 2, base_factory=None, weights=None
    ) -> WeightedSum:
        """Construct a renormalized additive/interaction kernel in [-1, 1] (fallback for SMT PR #864)."""
        n_dims = int(n_dims)
        max_order = int(max_order)
        if n_dims < 1:
            raise ValueError(f"n_dims must be >= 1, got {n_dims}.")
        if max_order < 1 or max_order > n_dims:
            raise ValueError(f"max_order must lie in [1, {n_dims}], got {max_order}.")
        make_base = base_factory or (lambda dim: Matern52([0.5]))
        branches: list[SmtKernel] = []
        for order in range(1, max_order + 1):
            for subset in combinations(range(n_dims), order):
                branch: SmtKernel = SmtDimKernel(make_base(subset[0]), subset[0])
                for dim in subset[1:]:
                    branch = branch * SmtDimKernel(make_base(dim), dim)
                branches.append(branch)
        return WeightedSum(branches, weights=weights)


def build_smt_anova_kernel(
    n_dims: int,
    include_interactions: bool = True,
    base_factory=None,
) -> WeightedSum:
    """Build a renormalized additive/interaction correlation kernel in native SMT.

    Uses ``SquarExp([0.5])`` per coordinate by default for smooth benchmark consistency
    with ``experiments/exp_smt_anova.py`` and delegates to ``ANOVAKernel``.
    """
    make_base = base_factory or (lambda dim: SquarExp([0.5]))
    max_order = 2 if (include_interactions and n_dims >= 2) else 1
    return ANOVAKernel(n_dims=n_dims, max_order=max_order, base_factory=make_base)


# ---------------------------------------------------------------------------
# Non-Stationary, Changepoint & Dimensional Kernels for scikit-learn GPR
# ---------------------------------------------------------------------------


class ExpEnvelope(SklearnKernel):
    """Non-stationary exponential envelope kernel: k(t, t') = exp(sign * rate * (t + t')).

    Multiplying a periodic kernel by ExpEnvelope produces an exact GP prior for
    damped (sign = -1) or growing (sign = +1) aeroelastic flutter oscillations.
    """

    def __init__(
        self,
        rate: float = 0.35,
        rate_bounds: tuple[float, float] = (1e-3, 3.0),
        sign: float = -1.0,
    ):
        self.rate = float(rate)
        self.rate_bounds = rate_bounds
        self.sign = float(sign)

    @property
    def hyperparameter_rate(self):
        return Hyperparameter("rate", "numeric", self.rate_bounds)

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = np.atleast_2d(X)
        Y = X if Y is None else np.atleast_2d(Y)
        S = X[:, :1] + Y[:, :1].T
        K = np.exp(np.clip(self.sign * self.rate * S, -50.0, 50.0))
        if eval_gradient:
            if self.hyperparameter_rate.fixed:
                return K, np.empty((X.shape[0], X.shape[0], 0))
            return K, (K * self.sign * self.rate * S)[:, :, None]
        return K

    def diag(self, X):
        X = np.atleast_2d(X)
        return np.exp(np.clip(2.0 * self.sign * self.rate * X[:, 0], -50.0, 50.0))

    def is_stationary(self) -> bool:
        return False

    def __repr__(self) -> str:
        tag = "EXPG" if self.sign > 0 else "EXPD"
        return f"{tag}(rate={self.rate:.3g})"


class ChangepointKernel(SklearnKernel):
    """Sigmoidal changepoint covariance operator (Lloyd et al., AAAI 2014):

        K_CP(t, t') = (1 - s(t)) K_1(t, t') (1 - s(t')) + s(t) K_2(t, t') s(t'),
        s(t) = 1 / (1 + exp(-steepness * (t - x0))),

    with exact analytic gradients wrt log(x0), log(steepness), and all inner kernel
    hyperparameters for L-BFGS-B optimization in scikit-learn GPR.
    """

    def __init__(
        self,
        k1: SklearnKernel,
        k2: SklearnKernel,
        x0: float = 1.0,
        x0_bounds: tuple[float, float] = (1e-2, 1e3),
        steepness: float = 5.0,
        steepness_bounds: tuple[float, float] = (0.2, 50.0),
    ):
        self.k1 = k1
        self.k2 = k2
        self.x0 = float(x0)
        self.x0_bounds = x0_bounds
        self.steepness = float(steepness)
        self.steepness_bounds = steepness_bounds

    @property
    def hyperparameter_x0(self):
        return Hyperparameter("x0", "numeric", self.x0_bounds)

    @property
    def hyperparameter_steepness(self):
        return Hyperparameter("steepness", "numeric", self.steepness_bounds)

    @property
    def hyperparameters(self):
        r = [self.hyperparameter_x0, self.hyperparameter_steepness]
        for hp in self.k1.hyperparameters:
            r.append(
                Hyperparameter(
                    f"k1__{hp.name}", hp.value_type, hp.bounds, hp.n_elements, hp.fixed
                )
            )
        for hp in self.k2.hyperparameters:
            r.append(
                Hyperparameter(
                    f"k2__{hp.name}", hp.value_type, hp.bounds, hp.n_elements, hp.fixed
                )
            )
        return r

    @property
    def theta(self):
        parts = []
        if not self.hyperparameter_x0.fixed:
            parts.append(np.array([np.log(self.x0)], dtype=float))
        if not self.hyperparameter_steepness.fixed:
            parts.append(np.array([np.log(self.steepness)], dtype=float))
        parts.append(self.k1.theta)
        parts.append(self.k2.theta)
        return np.concatenate(parts)

    @theta.setter
    def theta(self, theta):
        idx = 0
        if not self.hyperparameter_x0.fixed:
            self.x0 = float(np.exp(theta[idx]))
            idx += 1
        if not self.hyperparameter_steepness.fixed:
            self.steepness = float(np.exp(theta[idx]))
            idx += 1
        n1 = len(self.k1.theta)
        self.k1.theta = theta[idx : idx + n1]
        self.k2.theta = theta[idx + n1 :]

    @property
    def bounds(self):
        parts = []
        if not self.hyperparameter_x0.fixed:
            parts.append(np.log(np.atleast_2d(self.x0_bounds)))
        if not self.hyperparameter_steepness.fixed:
            parts.append(np.log(np.atleast_2d(self.steepness_bounds)))
        if self.k1.bounds.size > 0:
            parts.append(self.k1.bounds)
        if self.k2.bounds.size > 0:
            parts.append(self.k2.bounds)
        return np.vstack(parts) if parts else np.empty((0, 2))

    def _sigmoid(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(self.steepness * (X[:, 0] - self.x0), -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    def regime_matrices(self, X: np.ndarray, Y: np.ndarray | None = None):
        """Return (A*K1, B*K2) separately for additive posterior regime decomposition."""
        X = np.atleast_2d(X)
        Y_eff = X if Y is None else np.atleast_2d(Y)
        b_x = self._sigmoid(X)
        b_y = self._sigmoid(Y_eff)
        a_x = 1.0 - b_x
        a_y = 1.0 - b_y
        K1 = self.k1(X, Y_eff)
        K2 = self.k2(X, Y_eff)
        return (a_x[:, None] * a_y[None, :]) * K1, (b_x[:, None] * b_y[None, :]) * K2

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        X = np.atleast_2d(X)
        if Y is None:
            b = self._sigmoid(X)
            a = 1.0 - b
            A = a[:, None] * a[None, :]
            B = b[:, None] * b[None, :]
            if eval_gradient:
                K1, dK1 = self.k1(X, eval_gradient=True)
                K2, dK2 = self.k2(X, eval_gradient=True)
                K = A * K1 + B * K2
                grads = []
                sb = b * a  # sigma * (1 - sigma)
                if not self.hyperparameter_x0.fixed:
                    # d(b)/d(log x0) = x0 * (-steepness * b * (1-b))
                    db = -self.x0 * self.steepness * sb
                    da = -db
                    dA = da[:, None] * a[None, :] + a[:, None] * da[None, :]
                    dB = db[:, None] * b[None, :] + b[:, None] * db[None, :]
                    grads.append((dA * K1 + dB * K2)[:, :, None])
                if not self.hyperparameter_steepness.fixed:
                    # d(b)/d(log steepness) = steepness * (t - x0) * b * (1-b)
                    db = self.steepness * (X[:, 0] - self.x0) * sb
                    da = -db
                    dA = da[:, None] * a[None, :] + a[:, None] * da[None, :]
                    dB = db[:, None] * b[None, :] + b[:, None] * db[None, :]
                    grads.append((dA * K1 + dB * K2)[:, :, None])
                if dK1.shape[2] > 0:
                    grads.append(A[:, :, None] * dK1)
                if dK2.shape[2] > 0:
                    grads.append(B[:, :, None] * dK2)
                dK = (
                    np.concatenate(grads, axis=2)
                    if grads
                    else np.empty((X.shape[0], X.shape[0], 0))
                )
                return K, dK
            return A * self.k1(X) + B * self.k2(X)

        if eval_gradient:
            raise ValueError("Gradient can only be evaluated when Y is None.")
        Y = np.atleast_2d(Y)
        b_x = self._sigmoid(X)
        b_y = self._sigmoid(Y)
        a_x = 1.0 - b_x
        a_y = 1.0 - b_y
        return (a_x[:, None] * a_y[None, :]) * self.k1(X, Y) + (
            b_x[:, None] * b_y[None, :]
        ) * self.k2(X, Y)

    def diag(self, X):
        X = np.atleast_2d(X)
        b = self._sigmoid(X)
        a = 1.0 - b
        return (a**2) * self.k1.diag(X) + (b**2) * self.k2.diag(X)

    def is_stationary(self) -> bool:
        return False

    def __repr__(self) -> str:
        return f"CP(x0={self.x0:.3g}, s={self.steepness:.3g}; {self.k1} -> {self.k2})"


class DimKernel(SklearnKernel):
    """Wrap any sklearn kernel to act on a single input dimension `dim` (for d > 1 ANOVA trees)."""

    def __init__(self, base_kernel: SklearnKernel, dim: int = 0):
        self.base_kernel = base_kernel
        self.dim = int(dim)

    @property
    def hyperparameters(self):
        return [
            Hyperparameter(
                f"base__{hp.name}", hp.value_type, hp.bounds, hp.n_elements, hp.fixed
            )
            for hp in self.base_kernel.hyperparameters
        ]

    @property
    def theta(self):
        return self.base_kernel.theta

    @theta.setter
    def theta(self, theta):
        self.base_kernel.theta = theta

    @property
    def bounds(self):
        return self.base_kernel.bounds

    def __call__(self, X, Y=None, eval_gradient: bool = False):
        Xd = np.atleast_2d(X)[:, [self.dim]]
        Yd = None if Y is None else np.atleast_2d(Y)[:, [self.dim]]
        return self.base_kernel(Xd, Yd, eval_gradient=eval_gradient)

    def diag(self, X):
        Xd = np.atleast_2d(X)[:, [self.dim]]
        return self.base_kernel.diag(Xd)

    def is_stationary(self) -> bool:
        return self.base_kernel.is_stationary()

    def __repr__(self) -> str:
        return f"{self.base_kernel}[d={self.dim}]"


def smt_product(leaves: list[SmtKernel]) -> SmtKernel:
    """Multiply a non-empty list of SMT kernels left-to-right."""
    acc = leaves[0]
    for leaf in leaves[1:]:
        acc = acc * leaf
    return acc


def build_smt_leaf(
    name: str, params: dict, std_x: float, omegas: list[float]
) -> SmtKernel:
    """Instantiate an elementary SMT correlation leaf from its symbolic spec."""
    if name == "SE":
        return PowExp([0.5])
    if name == "M32":
        return Matern32([1.0])
    if name == "M52":
        return Matern52([1.0])
    if name == "RQ":
        return RatQuad([1.0, 1.0])
    if name == "PER":
        w = params.get("omega", omegas[0] if omegas else 2.0 * np.pi)
        return SquarSinExp([1.0, max(w * std_x / 2.0, 1e-3)])
    if name == "SM":
        w = params.get("omega", omegas[0] if omegas else 2.0 * np.pi)
        mu = max(w * std_x / (2.0 * np.pi), 1e-3)
        return SpectralMixture(theta=[0.02, mu], n_components=1, n_dims=1)
    raise ValueError(f"Unknown SMT leaf kernel: {name!r}")
