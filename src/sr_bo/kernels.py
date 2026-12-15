"""Custom SMT composite/spectral/weighted kernels and non-stationary sklearn kernels."""

from __future__ import annotations

import numpy as np
from sklearn.gaussian_process.kernels import Hyperparameter, Kernel as SklearnKernel
from smt.kernels import Kernel as SmtKernel, Matern32, Matern52, PowExp, SquarSinExp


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
# SMT 2.x Stationary Composite, Spectral & Weighted Kernels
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
        r = (1.0 + np.sum(d**2, axis=1, keepdims=True) / (2.0 * alpha * scale)) ** (-alpha)
        return np.atleast_2d(r).reshape(-1, 1)


class SpectralMixture(SmtKernel):
    """1D/dD Spectral Mixture correlation kernel (Wilson & Adams, ICML 2013) for SMT KRG.

    k_SM(d) = (sum_{q=1}^Q w_q * exp(-2*pi^2 * ||d||^2 * v_q) * cos(2*pi * (d . 1) * mu_q))
              / (sum_{q=1}^Q w_q),
    normalized so k_SM(0) = 1. Positive-definite by Bochner's theorem.
    Parameter layout in theta (length 3*Q): [w_1..w_Q, v_1..v_Q, mu_1..mu_Q].
    """

    def __init__(self, theta=(1.0, 0.05, 0.5), n_components: int | None = None):
        arr = np.asarray(theta, dtype=float).ravel()
        if arr.size % 3 != 0:
            raise ValueError(f"SpectralMixture theta length must be 3*Q, got {arr.size}")
        self.n_components = n_components or (arr.size // 3)
        super().__init__(arr)

    @classmethod
    def from_periodogram(cls, X: np.ndarray, y: np.ndarray, n_components: int = 2) -> "SpectralMixture":
        """Initialize spectral mixture frequencies from the detrended FFT periodogram."""
        std_x = max(float(np.std(X)), 1e-6)
        omegas = spectral_period_hints(X, y, k=n_components)
        # Convert angular frequency omega (physical units) to standardized linear frequency mu
        # cos(2*pi * mu * d_std) = cos(omega * d_phys) => mu = omega * std_x / (2*pi)
        mus = [max(w * std_x / (2.0 * np.pi), 1e-3) for w in omegas]
        while len(mus) < n_components:
            mus.append(0.05 * (len(mus) + 1))
        ws = [1.0 / n_components] * n_components
        vs = [0.02] * n_components
        return cls(theta=ws + vs + mus[:n_components], n_components=n_components)

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        q = self.n_components
        th = np.maximum(self.theta, 1e-8)
        w = th[:q]
        v = th[q : 2 * q]
        mu = th[2 * q : 3 * q]

        d_arr = np.asarray(d, dtype=float)
        d_sq = np.sum(d_arr**2, axis=1, keepdims=True)  # (N, 1)
        d_lin = np.sum(d_arr, axis=1, keepdims=True)    # (N, 1)

        # Broadcast across Q components: (N, Q)
        gauss = np.exp(-2.0 * (np.pi**2) * d_sq * v[None, :])
        osc = np.cos(2.0 * np.pi * d_lin * mu[None, :])
        num = np.sum(w[None, :] * gauss * osc, axis=1, keepdims=True)
        denom = float(np.sum(w))
        return num / max(denom, 1e-12)


class WeightedSum(SmtKernel):
    """Convex-weighted additive composition of SMT kernel branches:

        K(d) = (sum_{j=1}^M w_j * K_j(d)) / (sum_{j=1}^M w_j),

    where each branch K_j can be an elementary kernel or a Product of kernels.
    Weights w_j and branch hyperparameters theta_j are concatenated inside self.theta
    so SMT's inner MLE optimizer fits (w, theta) jointly in the bilevel loop.
    Normalized so K(0) = 1.
    """

    def __init__(self, branches: list[SmtKernel], weights: list[float] | None = None):
        if not branches:
            raise ValueError("WeightedSum requires at least one branch kernel.")
        self.branches = list(branches)
        self._branch_sizes = [int(np.atleast_1d(b.theta).size) for b in self.branches]
        m = len(self.branches)
        w_init = np.ones(m, dtype=float) if weights is None else np.asarray(weights, dtype=float)
        if w_init.size != m:
            raise ValueError(f"Expected {m} weights, got {w_init.size}")
        self._weights = np.maximum(w_init, 1e-6)
        super().__init__(self._pack_theta())

    def _pack_theta(self) -> np.ndarray:
        parts = [self._weights] + [np.atleast_1d(b.theta) for b in self.branches]
        return np.concatenate(parts)

    @property
    def theta(self) -> np.ndarray:
        return self._pack_theta()

    @theta.setter
    def theta(self, values) -> None:
        arr = np.atleast_1d(np.asarray(values, dtype=float))
        m = len(self.branches)
        self._weights = np.maximum(arr[:m], 1e-8)
        offset = m
        for branch, sz in zip(self.branches, self._branch_sizes):
            branch.theta = arr[offset : offset + sz]
            offset += sz

    @property
    def normalized_weights(self) -> np.ndarray:
        w = np.maximum(self._weights, 1e-8)
        return w / float(np.sum(w))

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        w_norm = self.normalized_weights
        acc = None
        for wj, branch in zip(w_norm, self.branches):
            val = np.atleast_2d(branch(d)).reshape(-1, 1)
            acc = wj * val if acc is None else acc + wj * val
        return acc


# ---------------------------------------------------------------------------
# Non-Stationary Exponential Envelope Kernel for scikit-learn GPR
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


def smt_product(leaves: list[SmtKernel]) -> SmtKernel:
    """Multiply a non-empty list of SMT kernels left-to-right."""
    acc = leaves[0]
    for leaf in leaves[1:]:
        acc = acc * leaf
    return acc


def build_smt_leaf(name: str, params: dict, std_x: float, omegas: list[float]) -> SmtKernel:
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
        return SpectralMixture([1.0, 0.02, mu], n_components=1)
    raise ValueError(f"Unknown SMT leaf: {name!r}")
