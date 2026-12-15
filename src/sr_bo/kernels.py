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
# ---------------------------------------------------------------------------


class RatQuad(SmtKernel):
    """Rational Quadratic correlation kernel for SMT KRG.

    k(d) = (1 + sum(d^2) / (2 * alpha * scale))^(-alpha),  with theta = [alpha, scale].
    """

    def __init__(self, theta=(1.0, 1.0)):
        super().__init__(np.asarray(theta, dtype=float))

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        n = self.theta.shape[0]
        alpha = np.maximum(self.theta[: n // 2], 1e-6)
        scale = np.maximum(self.theta[n // 2 :], 1e-6)
        r = (1.0 + np.sum(d**2, axis=1, keepdims=True) / (2.0 * alpha * scale)) ** (
            -alpha
        )
        return np.atleast_2d(r).reshape(-1, 1)


class SpectralMixture(SmtKernel):
    """Spectral Mixture correlation kernel (Wilson & Adams, ICML 2013) for SMT KRG.

    For d-dimensional lags `d` of shape (N, D):
        k_SM(d) = [sum_{q=1}^Q w_q * prod_{p=1}^D exp(-2*pi^2 * d_p^2 * v_{q,p}) * cos(2*pi * d_p * mu_{q,p})]
                  / [sum_{q=1}^Q w_q],
    normalized so k_SM(0) = 1. Positive-definite in all dimensions by Bochner's theorem.
    In 1D (D=1), theta has length 3*Q: [w_1..w_Q, v_1..v_Q, mu_1..mu_Q].
    For D > 1, theta has length Q*(1 + 2*D): [w (Q), v (Q*D), mu (Q*D)].
    """

    def __init__(
        self,
        theta=(1.0, 0.05, 0.5),
        n_components: int | None = None,
        n_dims: int = 1,
    ):
        arr = np.asarray(theta, dtype=float).ravel()
        per_comp = 1 + 2 * int(n_dims)
        if arr.size % per_comp != 0:
            raise ValueError(
                f"SpectralMixture theta length must be Q*(1+2*D)={per_comp}*Q, got {arr.size}"
            )
        self.n_dims = int(n_dims)
        self.n_components = n_components or (arr.size // per_comp)
        super().__init__(arr)

    @classmethod
    def from_periodogram(
        cls, X: np.ndarray, y: np.ndarray, n_components: int = 2
    ) -> SpectralMixture:
        """Initialize spectral mixture frequencies from the detrended FFT periodogram (1D)."""
        X_arr = np.asarray(X, dtype=float)
        n_dims = 1 if X_arr.ndim == 1 else X_arr.shape[1]
        std_x = max(float(np.std(X_arr[:, 0] if n_dims > 1 else X_arr)), 1e-6)
        omegas = spectral_period_hints(
            X_arr[:, 0] if n_dims > 1 else X_arr, y, k=n_components
        )
        mus_1d = [max(w * std_x / (2.0 * np.pi), 1e-3) for w in omegas]
        while len(mus_1d) < n_components:
            mus_1d.append(0.05 * (len(mus_1d) + 1))
        ws = [1.0 / n_components] * n_components
        vs = [0.02] * (n_components * n_dims)
        mus = []
        for m in mus_1d[:n_components]:
            mus.extend([m] * n_dims)
        return cls(theta=ws + vs + mus, n_components=n_components, n_dims=n_dims)

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        q = self.n_components
        d_arr = np.atleast_2d(np.asarray(d, dtype=float))
        D = d_arr.shape[1]
        th = np.maximum(self.theta, 1e-8)
        w = th[:q]
        if D == 1 or self.n_dims == 1:
            v = th[q : 2 * q]
            mu = th[2 * q : 3 * q]
            d_sq = d_arr[:, :1] ** 2  # (N, 1)
            d_lin = d_arr[:, :1]  # (N, 1)
            gauss = np.exp(-2.0 * (np.pi**2) * d_sq * v[None, :])
            osc = np.cos(2.0 * np.pi * d_lin * mu[None, :])
            comp = gauss * osc
        else:
            v = th[q : q + q * D].reshape(q, D)
            mu = th[q + q * D : q + 2 * q * D].reshape(q, D)
            # (N, 1, D) vs (1, Q, D) -> product across D
            d3 = d_arr[:, None, :]
            gauss = np.exp(-2.0 * (np.pi**2) * (d3**2) * v[None, :, :])
            osc = np.cos(2.0 * np.pi * d3 * mu[None, :, :])
            comp = np.prod(gauss * osc, axis=2)  # (N, Q)

        num = np.sum(w[None, :] * comp, axis=1, keepdims=True)
        denom = float(np.sum(w))
        return num / max(denom, 1e-12)


class SquarExp(SmtKernel):
    """Smooth Squared-Exponential correlation kernel exp(-sum_p theta_p * d_p^2) for SMT KRG.

    Guarantees C^infty smoothness even when composed inside WeightedSum / SmtDimKernel
    (where SMT passes absolute lags d = |x - x'| rather than pre-squared lags).
    """

    def __init__(self, theta=(0.5,)):
        super().__init__(np.atleast_1d(np.asarray(theta, dtype=float)))

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d_arr = np.atleast_2d(np.asarray(d, dtype=float))
        th = np.maximum(np.atleast_1d(self.theta), 1e-8).reshape(1, -1)
        r = np.exp(-np.sum(th * (d_arr**2), axis=1, keepdims=True))
        return np.atleast_2d(r).reshape(-1, 1)


class SmtDimKernel(SmtKernel):
    """Coordinate-subset wrapper for native SMT ANOVA correlation kernels.

    Applies any SMT correlation kernel (SquarExp, PowExp, Matern32, Matern52, RatQuad,
    SquarSinExp, SpectralMixture) strictly to absolute lag columns `|d[:, dims]|`,
    preserving unit diagonal k(0) = 1 and [-1, 1] correlation bounds.
    """

    def __init__(self, base_kernel: SmtKernel, dims: int | tuple[int, ...]):
        self.base_kernel = base_kernel
        self.dims = (
            (int(dims),) if isinstance(dims, int) else tuple(int(i) for i in dims)
        )
        super().__init__(np.atleast_1d(np.asarray(base_kernel.theta, dtype=float)))

    @property
    def theta(self) -> np.ndarray:
        return np.atleast_1d(np.asarray(self.base_kernel.theta, dtype=float))

    @theta.setter
    def theta(self, values) -> None:
        self.base_kernel.theta = np.atleast_1d(np.asarray(values, dtype=float))

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d_sub = np.abs(np.atleast_2d(np.asarray(d, dtype=float))[:, list(self.dims)])
        return np.atleast_2d(self.base_kernel(d_sub)).reshape(-1, 1)


def build_smt_anova_kernel(
    n_dims: int,
    include_interactions: bool = True,
    base_factory=None,
) -> WeightedSum:
    """Build a normalized functional ANOVA correlation kernel in native SMT:

        R_ANOVA(d) = (sum_p w_p k_p(d_p) + sum_{p<q} w_{pq} k_{pq,1}(d_p) k_{pq,2}(d_q)) / sum(w),

    guaranteed PSD with R_ANOVA(0) = 1 and R_ANOVA(d) in [-1, 1] for all d in R^{n_dims}.
    """
    make_base = base_factory or (lambda dim: SquarExp([0.5]))
    branches: list[SmtKernel] = []
    # 1st-order main effects
    for p in range(n_dims):
        branches.append(SmtDimKernel(make_base(p), dims=p))
    # 2nd-order pairwise interactions
    if include_interactions and n_dims >= 2:
        for p in range(n_dims):
            for q in range(p + 1, n_dims):
                b_pq = SmtDimKernel(make_base(p), dims=p) * SmtDimKernel(
                    make_base(q), dims=q
                )
                branches.append(b_pq)
    return WeightedSum(branches)


class WeightedSum(SmtKernel):
    """Identifiable convex-weighted additive composition of SMT kernel branches:

        K(d) = (K_1(d) + sum_{j=2}^M w_j * K_j(d)) / (1 + sum_{j=2}^M w_j),

    Fixing w_1 = 1 removes scale invariance (eliminating the flat direction in COBYLA
    and matching the exact M - 1 free branch-weight degrees of freedom in BIC).
    The M - 1 free weights and all leaf hyperparameters theta_j are concatenated inside
    self.theta and optimized jointly in the inner bilevel MLE problem.
    Normalized so K(0) = 1.
    """

    def __init__(self, branches: list[SmtKernel], weights: list[float] | None = None):
        if not branches:
            raise ValueError("WeightedSum requires at least one branch kernel.")
        self.branches = list(branches)
        self._branch_sizes = [int(np.atleast_1d(b.theta).size) for b in self.branches]
        m = len(self.branches)
        if weights is None:
            self._free_weights = np.ones(max(m - 1, 0), dtype=float)
        else:
            w_arr = np.maximum(np.asarray(weights, dtype=float).ravel(), 1e-6)
            if w_arr.size != m:
                raise ValueError(f"Expected {m} weights, got {w_arr.size}")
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
            self._free_weights = np.maximum(arr[:n_free], 1e-8)
        offset = n_free
        for branch, sz in zip(self.branches, self._branch_sizes):
            branch.theta = arr[offset : offset + sz]
            offset += sz

    @property
    def normalized_weights(self) -> np.ndarray:
        if len(self.branches) == 1:
            return np.array([1.0], dtype=float)
        raw = np.concatenate([[1.0], np.maximum(self._free_weights, 1e-8)])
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
        return SpectralMixture(theta=[1.0, 0.02, mu], n_components=1)
    raise ValueError(f"Unknown SMT leaf kernel: {name!r}")
