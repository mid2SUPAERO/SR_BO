# %% [markdown]
# # Symbolic Regression × Bayesian Optimization — pedagogical 1D / 2D examples
#
# This notebook accompanies the note `sr_bo_tutorial.tex`. It shows how to
# combine
#
# * **Symbolic Regression (SR)** with [PySR](https://github.com/astroautomata/PySR),
# * **Efficient Global Optimization (EGO)** with [SMT](https://smt.readthedocs.io/en/latest/_src_docs/applications/ego.html) for *unconstrained* problems,
# * **EGOBOX** ([egobox](https://github.com/relf/egobox)) for *constrained* problems,
#
# and how to **modify Expected Improvement (EI)** to tune the
# exploration–exploitation trade-off.
#
# | § | Problem | Dim. | Constraints | BO library |
# |---|---------|------|-------------|------------|
# | 1 | The tunable EI family on a toy GP | 1D | – | SMT (KRG) |
# | 2 | Forrester function | 1D | none | SMT `EGO` (subclassed) |
# | 3 | Branin function | 2D | none | SMT `EGO` (subclassed) |
# | 4 | Forrester + 1 constraint | 1D | 1 | egobox `Egor` + `Gpx` |
# | 5 | Gramacy et al. toy problem | 2D | 2 | egobox `Egor` + `Gpx` |
#
# **The coupling used everywhere** ("SR-trend kriging"):
#
# $$\hat y(\mathbf x)= g_{\mathrm{SR}}(\mathbf x) + \mu_r(\mathbf x),\qquad \hat\sigma(\mathbf x)=\sigma_r(\mathbf x),$$
#
# where $g_{\mathrm{SR}}$ is the closed-form expression found by SR on the
# data collected so far and $(\mu_r,\sigma_r)$ is a Gaussian process fitted on the
# residuals $r_i = y_i - g_{\mathrm{SR}}(\mathbf x_i)$. The SR model supplies an
# interpretable trend; the GP supplies the uncertainty that EI needs.
#
# **The modified EI** (weighted EI with an improvement margin $\xi$):
#
# $$\mathrm{EI}_{w,\xi}(\mathbf x)=2\Big[w\,(f_{\min}-\hat y-\xi)\,\Phi(z)+(1-w)\,\hat\sigma\,\varphi(z)\Big],\qquad z=\frac{f_{\min}-\hat y-\xi}{\hat\sigma}.$$
#
# $w=0.5,\ \xi=0$ is the classical EI; $w\to 0$ explores, $w\to 1$ exploits.

# %% [markdown]
# ## 0. Setup
#
# ```bash
# pip install smt egobox pysr matplotlib sympy scipy
# python -c "import pysr"   # first import installs Julia + SymbolicRegression.jl
# ```
#
# PySR runs on a Julia back-end. If Julia cannot be installed (offline machine,
# firewall…), the notebook falls back automatically to a **tiny sparse
# dictionary SR** (orthogonal matching pursuit over a library of candidate terms,
# in the spirit of SINDy). It is only a stand-in so the notebook always runs; set
# `SR_BACKEND = "pysr"` to force PySR.

# %%
import itertools
import os
import time
import warnings

import egobox as egx
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.optimize import minimize
from scipy.stats import norm, qmc
from smt.applications import EGO
from smt.design_space import DesignSpace
from smt.surrogate_models import KRG

warnings.filterwarnings("ignore")
np.set_printoptions(precision=4, suppress=True)

SR_BACKEND = os.environ.get("SR_BACKEND", "auto")  # "auto" | "pysr" | "dict"
N_SEEDS = int(os.environ.get("N_SEEDS", 3))  # repetitions for convergence curves

HAVE_PYSR = False
if SR_BACKEND in ("auto", "pysr"):
    try:
        from pysr import PySRRegressor

        HAVE_PYSR = True
    except Exception as e:  # Julia missing / download blocked ...
        if SR_BACKEND == "pysr":
            raise
        print(
            "PySR unavailable -> using the fallback dictionary SR.\n  reason:",
            repr(e)[:160],
        )
BACKEND = "pysr" if HAVE_PYSR else "dict"
print("SR backend:", BACKEND)

# colours (fixed categorical order) and plotting defaults
C = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
]
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)

# %% [markdown]
# ### 0.1 Symbolic-regression wrappers
#
# Both wrappers expose the same tiny interface: `fit(X, y)`, `predict(X)`,
# `expr` (a SymPy expression).
#
# *Complexity cap.* With only a handful of points SR can **interpolate** the
# data; the residuals are then ~0 and the GP becomes over-confident, which kills
# exploration. We therefore cap the expression complexity as a function of the
# number of samples $n$ (PySR: pick on the Pareto front among equations whose
# complexity $\le c_0 + n$; dictionary SR: at most $0.4\,n$ terms, chosen by
# leave-one-out error).


# %%
class PySRSurrogate:
    """PySR with a sample-size dependent complexity cap on the Pareto front."""

    def __init__(self, var_names=None, cap0=5, **pysr_kwargs):
        defaults = {
            "niterations": 40,
            "populations": 15,
            "maxsize": 25,
            "binary_operators": ["+", "-", "*", "/"],
            "unary_operators": ["sin", "cos", "square"],
            "model_selection": "best",
            "verbosity": 0,
            "progress": False,
            "warm_start": True,
            "random_state": 0,
            "deterministic": True,
            "parallelism": "serial",
        }
        defaults.update(pysr_kwargs)
        self.model = PySRRegressor(**defaults)
        self.var_names, self.cap0, self.idx = var_names, cap0, None

    def fit(self, X, y):
        X = np.atleast_2d(X)
        y = np.ravel(y)
        kw = {"variable_names": self.var_names} if self.var_names else {}
        self.model.fit(X, y, **kw)
        eqs = self.model.equations_
        ok = eqs[eqs["complexity"] <= self.cap0 + len(y)]
        if len(ok) == 0:
            ok = eqs
        self.idx = int(ok["score"].idxmax())  # best score inside the cap
        return self

    def predict(self, X):
        return np.ravel(self.model.predict(np.atleast_2d(X), index=self.idx))

    @property
    def expr(self):
        return self.model.sympy(index=self.idx)


class DictSR:
    """Fallback SR: greedy sparse regression (OMP) over a library of candidate terms.

    Library = monomials of total degree <= poly_degree, plus sin/cos(k x_i) for k in
    freqs, optionally multiplied by the monomials (trig_times_poly=True).
    The number of terms is chosen by leave-one-out error (+ a small parsimony penalty).
    """

    def __init__(
        self,
        nx,
        poly_degree=2,
        freqs=(),
        trig_times_poly=False,
        var_names=None,
        max_frac=0.4,
        parsimony=0.02,
    ):
        self.v = sp.symbols(var_names or [f"x{i}" for i in range(nx)])
        mon = [sp.Integer(1)]
        for d in range(1, poly_degree + 1):
            for c in itertools.combinations_with_replacement(self.v, d):
                mon.append(sp.Mul(*c))
        trig = [f(k * xi) for xi in self.v for k in freqs for f in (sp.sin, sp.cos)]
        terms = list(mon) + (
            list(trig) if not trig_times_poly else [m * t for t in trig for m in mon]
        )
        self.terms = terms
        self._f = [sp.lambdify(self.v, t, "numpy") for t in terms]
        self.max_frac, self.parsimony = max_frac, parsimony

    def _phi(self, X):
        X = np.atleast_2d(X)
        cols = [np.broadcast_to(f(*X.T), (X.shape[0],)) for f in self._f]
        return np.column_stack(cols).astype(float)

    def fit(self, X, y):
        y = np.ravel(y).astype(float)
        P = self._phi(X)
        scale = np.linalg.norm(P, axis=0) + 1e-12
        Pn = P / scale
        n = len(y)
        kmax = max(1, min(int(self.max_frac * n), P.shape[1]))
        sel, best = [0], None  # always keep the constant term
        for k in range(1, kmax + 1):
            A = Pn[:, sel]
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            res = y - A @ coef
            H = A @ np.linalg.pinv(A)
            loo = np.mean((res / np.clip(1 - np.diag(H), 1e-3, None)) ** 2)
            crit = loo * (1 + self.parsimony * k)
            if best is None or crit < best[0]:
                best = (crit, list(sel), coef.copy())
            if k == kmax:
                break
            # order-recursive matching pursuit: add the term that most reduces the residual
            Q, _ = np.linalg.qr(A)
            R = Pn - Q @ (Q.T @ Pn)  # candidates orthogonalised w.r.t. selection
            nr = np.linalg.norm(R, axis=0)
            gain = np.where(
                nr > 1e-8, (R.T @ res) ** 2 / np.maximum(nr, 1e-12) ** 2, -1
            )
            gain[sel] = -1
            sel.append(int(np.argmax(gain)))
        _, sel, coef = best
        self.sel, self.coef = sel, coef / scale[sel]
        return self

    def predict(self, X):
        return self._phi(X)[:, self.sel] @ self.coef

    @property
    def expr(self):
        e = sum(
            sp.Float(c, 4) * self.terms[j]
            for c, j in zip(self.coef, self.sel)
            if abs(c) > 1e-8 * max(1, np.abs(self.coef).max())
        )
        return e if e != 0 else sp.Integer(0)


def make_sr(nx, var_names=None, pysr_kw=None, dict_kw=None):
    """Factory returning a fresh SR surrogate for the active backend."""
    if BACKEND == "pysr":
        return PySRSurrogate(var_names=var_names, **(pysr_kw or {}))
    return DictSR(nx, var_names=var_names, **(dict_kw or {}))


# %% [markdown]
# ### 0.2 The tunable EI family and weight schedules


# %%
def ei_family(mu, sigma, fmin, w=0.5, xi=0.0):
    """Weighted EI with margin xi.  w=0.5, xi=0  ->  classical EI.

    2 * [ w (fmin - mu - xi) Phi(z) + (1 - w) sigma phi(z) ],  z = (fmin - mu - xi)/sigma
    """
    mu, sigma = np.ravel(mu), np.maximum(np.ravel(sigma), 1e-12)
    imp = fmin - mu - xi
    z = imp / sigma
    return 2.0 * (w * imp * norm.cdf(z) + (1.0 - w) * sigma * norm.pdf(z))


def sched_constant(w):
    return lambda k, n: w


def sched_linear(w_start=0.1, w_end=0.9):
    """explore first, exploit at the end"""
    return lambda k, n: w_start + (w_end - w_start) * k / max(n - 1, 1)


def sched_cyclic(ws=(0.1, 0.5, 0.9)):
    """Sobester et al. (2005)-style cycling through weights"""
    return lambda k, n: ws[k % len(ws)]


def unique_rows(X, Y, tol=1e-9):
    """drop (near-)duplicate samples before fitting a GP"""
    keep = []
    for i in range(len(X)):
        if all(np.linalg.norm(X[i] - X[j]) > tol for j in keep):
            keep.append(i)
    return X[keep], Y[keep]


# %% [markdown]
# ## 1. What does $w$ do? — the EI family on a toy 1D GP
#
# Forrester function $f(x)=(6x-2)^2\sin(12x-4)$ on $[0,1]$, a kriging model on
# 5 points, and the criterion for several $w$. Small $w$ pushes the next sample
# to the most uncertain region; large $w$ pulls it towards the predicted minimum.


# %%
def forrester(x):
    x = np.atleast_2d(x)
    return ((6 * x[:, :1] - 2) ** 2) * np.sin(12 * x[:, :1] - 4)


xt = np.array([[0.0], [0.25], [0.5], [0.62], [1.0]])
yt = forrester(xt)
gp = KRG(print_global=False, theta0=[1e-1])
gp.set_training_values(xt, yt)
gp.train()
xx = np.linspace(0, 1, 801)[:, None]
mu, s = (
    gp.predict_values(xx).ravel(),
    np.sqrt(np.maximum(gp.predict_variances(xx).ravel(), 0)),
)

fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax[0].plot(xx, forrester(xx), color="0.35", ls="--", lw=1.5, label="true $f$")
ax[0].plot(xx, mu, color=C[0], label=r"kriging $\hat y$")
ax[0].fill_between(
    xx.ravel(),
    mu - 2 * s,
    mu + 2 * s,
    color=C[0],
    alpha=0.15,
    label=r"$\pm2\hat\sigma$",
)
ax[0].plot(xt, yt, "o", color="k", ms=6, label="samples")
ax[0].legend(ncol=4, loc="upper left")
ax[0].set_ylabel("$f(x)$")
for i, w in enumerate([0.1, 0.3, 0.5, 0.7, 0.9]):
    a = np.maximum(ei_family(mu, s, yt.min(), w=w), 0)  # w>0.5 can be <0 where mu>fmin
    a = a / a.max()
    ax[1].plot(xx, a, color=C[i], label=f"w={w}")
    ax[1].axvline(xx[np.argmax(a), 0], color=C[i], lw=1, ls=":")
ax[1].set_ylabel("normalised $\\max(\\mathrm{EI}_{w},0)$")
ax[1].set_xlabel("$x$")
ax[1].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
ax[0].set_title("Exploration (small w) vs exploitation (large w)")
plt.tight_layout()
plt.show()

for w in [0.1, 0.3, 0.5, 0.7, 0.9]:
    print(
        f"w={w:.1f}  ->  next x = {xx[np.argmax(ei_family(mu, s, yt.min(), w=w)), 0]:.3f}"
    )

# %% [markdown]
# The margin $\xi$ acts differently: it asks for an improvement of at least
# $\xi$, which lowers the value of points whose mean is only marginally below
# $f_{\min}$ and therefore also favours uncertain regions.

# %%
fig, ax = plt.subplots(figsize=(8, 2.8))
rng_y = yt.max() - yt.min()
for i, xi in enumerate([0.0, 0.05, 0.2, 0.5]):
    a = ei_family(mu, s, yt.min(), w=0.5, xi=xi * rng_y)
    ax.plot(xx, a / a.max(), color=C[i], label=rf"$\xi$={xi}$\,\Delta y$")
ax.set_xlabel("$x$")
ax.set_ylabel(r"normalised $\mathrm{EI}_{\xi}$")
ax.legend(ncol=4)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Unconstrained 1D — SMT `EGO` with a modified EI, with and without SR
#
# SMT's `EGO` computes its criterion in the method `EGO.EI(points, ...)` and
# trains the GP in `EGO._train_gpr(x, y)`. Sub-classing these two methods is
# enough to
#
# * replace EI by $\mathrm{EI}_{w,\xi}$ with a schedule $w_k$ (`TunableEGO`),
# * use the SR-trend kriging surrogate (`SRTunableEGO`).
#
# A small floor on $\hat\sigma$ ($10^{-3}\,\mathrm{std}(y)$) keeps the
# criterion informative when SR has found the exact law (residuals ≈ 0): EI then
# simply drives the search to the minimum of $g_{\mathrm{SR}}$.


# %%
class TunableEGO(EGO):
    """SMT EGO whose EI is replaced by the weighted EI family."""

    def __init__(self, w=0.5, xi=0.0, w_schedule=None, sigma_floor=1e-3, **kwargs):
        super().__init__(**kwargs)
        self.w_schedule = w_schedule or sched_constant(w)
        self.xi, self.sigma_floor = xi, sigma_floor
        self.k, self.w_hist = -1, []

    # --- surrogate ---------------------------------------------------------
    def _train_gpr(self, x_data, y_data):
        self.k += 1
        self._y = np.atleast_2d(y_data)[:, :1]
        self.w_hist.append(self.w_schedule(self.k, self.options["n_iter"]))
        xu, yu = unique_rows(np.atleast_2d(x_data), self._y)
        self._fit_models(xu, yu)

    def _fit_models(self, x, y):
        self.gpr.set_training_values(x, y)
        self.gpr.train()

    def _mean_std(self, points):
        mu = self.gpr.predict_values(points).ravel()
        s = np.sqrt(np.maximum(self.gpr.predict_variances(points).ravel(), 0.0))
        return mu, s

    # --- criterion (overrides SMT's EI) ----------------------------------------
    def EI(self, points, enable_tunneling=False, x_data=None):
        points = np.atleast_2d(points)
        mu, s = self._mean_std(points)
        s = np.maximum(s, self.sigma_floor * (np.std(self._y) + 1e-12))
        return ei_family(mu, s, self._y.min(), w=self.w_hist[-1], xi=self.xi).reshape(
            -1, 1
        )


class SRTunableEGO(TunableEGO):
    """TunableEGO + SR-trend kriging: y_hat = g_SR(x) + GP(residuals).

    sigma_mode = "raw"      : std from a GP on the raw data (conservative, default)
                 "residual" : std of the residual GP (trusts SR fully)
    gate = True : the SR mean is used only while it forecasts the next samples at least
                  as well as the plain GP (prequential check, window of 3 points).
    """

    def __init__(
        self,
        sr_factory=None,
        sr_every=3,
        sigma_mode="raw",
        gate=True,
        window=3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.sr_factory, self.sr_every, self.sigma_mode = (
            sr_factory,
            sr_every,
            sigma_mode,
        )
        self.gate, self.window = gate, window
        self.sr, self.expr_hist, self.trust_hist = None, [], []
        self.err_h, self.err_p, self.use_sr, self.forecast = [], [], True, None
        self.gpr_raw = None  # created once SMT has set self.gpr

    def _fit_models(self, x, y):
        if self.forecast is not None:  # score the forecasts of the last point
            mh, mp = self.forecast
            self.err_h.append(abs(mh - self._y[-1, 0]))
            self.err_p.append(abs(mp - self._y[-1, 0]))
        if self.sr is None or self.k % self.sr_every == 0:
            self.sr = self.sr_factory().fit(x, y.ravel())
            self.expr_hist.append((len(y), self.sr.expr))
        r = y - self.sr.predict(x).reshape(-1, 1)
        self.gpr.set_training_values(x, r)  # residual GP -> mean correction
        self.gpr.train()
        if self.gpr_raw is None:
            self.gpr_raw = KRG(
                design_space=self.gpr.design_space, print_global=False, n_start=5
            )
        self.gpr_raw.set_training_values(
            x, y
        )  # raw GP -> honest uncertainty / reference
        self.gpr_raw.train()
        if self.gate and self.err_h:
            w = self.window
            self.use_sr = np.mean(self.err_h[-w:]) <= np.mean(self.err_p[-w:])
        self.trust_hist.append(bool(self.use_sr))

    def _hybrid_mean(self, points):
        return self.gpr.predict_values(points).ravel() + self.sr.predict(points)

    def _mean_std(self, points):
        s_raw = np.sqrt(np.maximum(self.gpr_raw.predict_variances(points).ravel(), 0.0))
        if not self.use_sr:
            return self.gpr_raw.predict_values(points).ravel(), s_raw
        s_res = np.sqrt(np.maximum(self.gpr.predict_variances(points).ravel(), 0.0))
        return self._hybrid_mean(points), (s_raw if self.sigma_mode == "raw" else s_res)

    def _find_best_point(self, x_data=None, y_data=None, enable_tunneling=False):
        x_new, ok = super()._find_best_point(x_data, y_data, enable_tunneling)
        if ok:
            xn = np.atleast_2d(x_new)
            self.forecast = (
                self._hybrid_mean(xn)[0],
                self.gpr_raw.predict_values(xn).ravel()[0],
            )
        return x_new, ok


def run_smt_ego(fun, xlimits, xdoe, n_iter, cls=TunableEGO, seed=0, **kw):
    ds = DesignSpace(xlimits)
    gpr = KRG(design_space=ds, print_global=False, n_start=5)
    ego = cls(
        fun=fun, n_iter=n_iter, xdoe=xdoe, surrogate=gpr, n_start=20, seed=seed, **kw
    )
    t0 = time.time()
    x_opt, y_opt, _, x_data, y_data = ego.optimize(fun=fun)
    return {
        "ego": ego,
        "x_opt": x_opt,
        "y_opt": float(y_opt[0]),
        "X": x_data,
        "Y": y_data[:, 0],
        "time": time.time() - t0,
    }


def best_so_far(y):
    return np.minimum.accumulate(np.ravel(y))


# %% [markdown]
# ### 2.1 SR configuration for Forrester
#
# PySR is given the operators that the "physics" suggests (here `sin` and
# `square`). The fallback library contains $x^p\sin(kx)$ and $x^p\cos(kx)$,
# $p\le 2$, $k=1..12$ (exact law inside the library, but 75 candidate terms).

# %%
sr_forrester = lambda: make_sr(
    1,
    var_names=["x"],
    pysr_kw={
        "binary_operators": ["+", "-", "*"],
        "unary_operators": ["sin", "square"],
        "maxsize": 15,
    },
    dict_kw={"poly_degree": 2, "freqs": range(1, 13), "trig_times_poly": True},
)

xlim1 = np.array([[0.0, 1.0]])
xdoe1 = np.array([[0.05], [0.3], [0.55], [0.95]])  # same initial DOE for every variant
N_ITER1 = 12

variants1 = {
    "EI (w=0.5)": {"cls": TunableEGO, "w": 0.5},
    "explore (w=0.1)": {"cls": TunableEGO, "w": 0.1},
    "exploit (w=0.9)": {"cls": TunableEGO, "w": 0.9},
    "linear 0.1→0.9": {"cls": TunableEGO, "w_schedule": sched_linear(0.1, 0.9)},
    "SR + EI (w=0.5)": {
        "cls": SRTunableEGO,
        "w": 0.5,
        "sr_factory": sr_forrester,
        "sr_every": 3,
    },
    "SR + linear 0.1→0.9": {
        "cls": SRTunableEGO,
        "w_schedule": sched_linear(0.1, 0.9),
        "sr_factory": sr_forrester,
        "sr_every": 3,
    },
}
res1 = {
    name: run_smt_ego(forrester, xlim1, xdoe1, N_ITER1, **kw)
    for name, kw in variants1.items()
}
F1_STAR = -6.020740
for name, r in res1.items():
    print(
        f"{name:22s} x*={r['x_opt'][0]:.4f}  f*={r['y_opt']:+.4f}  gap={r['y_opt'] - F1_STAR:.2e}  ({r['time']:.1f}s)"
    )

# %%
fig, axs = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
for ax, (name, r) in zip(axs.ravel(), res1.items()):
    ax.plot(xx, forrester(xx), color="0.35", ls="--", lw=1.2)
    n0 = len(xdoe1)
    ax.plot(r["X"][:n0], r["Y"][:n0], "s", color="k", ms=6, label="DOE")
    sc = ax.scatter(
        r["X"][n0:, 0],
        r["Y"][n0:],
        c=np.arange(N_ITER1),
        cmap="Blues",
        vmin=-4,
        edgecolor="k",
        s=40,
        zorder=3,
        label="EGO iterates",
    )
    if isinstance(r["ego"], SRTunableEGO):
        g = r["ego"].sr.predict(xx)
        ax.plot(xx, g, color=C[1], lw=1.5, label=r"final $g_{SR}$")
    ax.set_title(name, fontsize=10)
    ax.set_ylim(-8, 17)
axs[0, 0].legend(loc="upper left", fontsize=8)
axs[1, 1].set_xlabel("$x$")
plt.suptitle("Forrester 1D — where each variant sampled (darker = later)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Expressions discovered along the way** (number of samples → $g_{\mathrm{SR}}$).
# The true law is $(6x-2)^2\sin(12x-4)$.

# %%
for n, e in res1["SR + EI (w=0.5)"]["ego"].expr_hist:
    print(f"n={n:2d}:  g_SR(x) = {sp.N(e, 4)}")

# %% [markdown]
# ### 2.2 Convergence over several random initial designs


# %%
def convergence_study(
    fun, xlim, n_doe, n_iter, variants, f_star, runner, n_seeds=N_SEEDS
):
    curves = {k: [] for k in variants}
    for seed in range(n_seeds):
        sampler = qmc.LatinHypercube(d=len(xlim), seed=seed)
        xdoe = qmc.scale(sampler.random(n_doe), xlim[:, 0], xlim[:, 1])
        for name, kw in variants.items():
            r = runner(fun, xlim, xdoe, n_iter, seed=seed, **kw)
            curves[name].append(best_so_far(r["Y"]) - f_star)
    return {k: np.array(v) for k, v in curves.items()}


def plot_convergence(curves, n_doe, title):
    _fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (name, cv) in enumerate(curves.items()):
        it = np.arange(cv.shape[1]) - n_doe + 1
        med = np.median(cv, axis=0)
        ax.semilogy(it, np.maximum(med, 1e-8), color=C[i], label=name)
        ax.fill_between(
            it,
            np.maximum(cv.min(0), 1e-8),
            np.maximum(cv.max(0), 1e-8),
            color=C[i],
            alpha=0.08,
        )
    ax.axvline(0, color="0.5", lw=1)
    ax.set_xlabel("iteration (0 = end of DOE)")
    ax.set_ylabel(r"$f_{best}-f^\star$ (median, min–max band)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.show()


cv1 = convergence_study(forrester, xlim1, 4, N_ITER1, variants1, F1_STAR, run_smt_ego)
plot_convergence(cv1, 4, f"Forrester 1D — {N_SEEDS} random DOEs")

# %% [markdown]
# ## 3. Unconstrained 2D — Branin with SMT `EGO`
#
# $$f(x_1,x_2)=a(x_2-bx_1^2+cx_1-r)^2+s(1-t)\cos x_1+s,$$
# $a=1,\ b=5.1/(4\pi^2),\ c=5/\pi,\ r=6,\ s=10,\ t=1/(8\pi)$, on
# $[-5,10]\times[0,15]$. Three global minima, $f^\star\approx 0.397887$ —
# a good test of exploration.


# %%
def branin(x):
    x = np.atleast_2d(x)
    x1, x2 = x[:, 0], x[:, 1]
    a, b, c, r, s, t = 1, 5.1 / (4 * np.pi**2), 5 / np.pi, 6, 10, 1 / (8 * np.pi)
    return (
        a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s
    ).reshape(-1, 1)


sr_branin = lambda: make_sr(
    2,
    var_names=["x1", "x2"],
    pysr_kw={
        "binary_operators": ["+", "-", "*"],
        "unary_operators": ["cos", "square"],
        "maxsize": 25,
        "niterations": 60,
    },
    dict_kw={"poly_degree": 4, "freqs": [1, 2]},
)

xlim2 = np.array([[-5.0, 10.0], [0.0, 15.0]])
xdoe2 = qmc.scale(qmc.LatinHypercube(d=2, seed=1).random(8), xlim2[:, 0], xlim2[:, 1])
N_ITER2 = 20
F2_STAR = 0.397887

variants2 = {
    "EI (w=0.5)": {"cls": TunableEGO, "w": 0.5},
    "explore (w=0.1)": {"cls": TunableEGO, "w": 0.1},
    "exploit (w=0.9)": {"cls": TunableEGO, "w": 0.9},
    "cyclic (.1,.5,.9)": {"cls": TunableEGO, "w_schedule": sched_cyclic()},
    "SR + EI (w=0.5)": {
        "cls": SRTunableEGO,
        "w": 0.5,
        "sr_factory": sr_branin,
        "sr_every": 4,
    },
    "SR + cyclic": {
        "cls": SRTunableEGO,
        "w_schedule": sched_cyclic(),
        "sr_factory": sr_branin,
        "sr_every": 4,
    },
}
res2 = {
    name: run_smt_ego(branin, xlim2, xdoe2, N_ITER2, **kw)
    for name, kw in variants2.items()
}
for name, r in res2.items():
    print(
        f"{name:20s} x*={r['x_opt']}  f*={r['y_opt']:.5f}  gap={r['y_opt'] - F2_STAR:.2e}  ({r['time']:.1f}s)"
    )

# %%
g1, g2 = np.meshgrid(np.linspace(-5, 10, 151), np.linspace(0, 15, 151))
G = np.c_[g1.ravel(), g2.ravel()]
FB = branin(G).reshape(g1.shape)
minima = np.array([[-np.pi, 12.275], [np.pi, 2.275], [9.42478, 2.475]])

fig, axs = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
for ax, (name, r) in zip(axs.ravel(), res2.items()):
    ax.contour(g1, g2, np.log1p(FB), levels=20, colors="0.6", linewidths=0.7)
    ax.plot(xdoe2[:, 0], xdoe2[:, 1], "s", color="k", ms=5)
    ax.scatter(
        r["X"][8:, 0],
        r["X"][8:, 1],
        c=np.arange(N_ITER2),
        cmap="Blues",
        vmin=-6,
        edgecolor="k",
        s=36,
        zorder=3,
    )
    ax.plot(minima[:, 0], minima[:, 1], "*", color=C[1], ms=13, mec="k")
    ax.set_title(f"{name}\n$f_{{best}}$={r['y_opt']:.4f}", fontsize=10)
for a in axs[1]:
    a.set_xlabel("$x_1$")
for a in axs[:, 0]:
    a.set_ylabel("$x_2$")
plt.suptitle("Branin 2D — samples (squares: DOE, dots: iterates, stars: global minima)")
plt.tight_layout()
plt.show()

print("SR expression history (SR + EI):")
for n, e in res2["SR + EI (w=0.5)"]["ego"].expr_hist:
    print(f"  n={n:2d}: {sp.N(sp.expand(e), 4)}")
print(
    "true (expanded):",
    sp.N(
        sp.expand(
            (
                sp.Symbol("x2")
                - 5.1 / (4 * sp.pi**2) * sp.Symbol("x1") ** 2
                + 5 / sp.pi * sp.Symbol("x1")
                - 6
            )
            ** 2
            + 10 * (1 - 1 / (8 * sp.pi)) * sp.cos(sp.Symbol("x1"))
            + 10
        ),
        4,
    ),
)

# %%
cv2 = convergence_study(branin, xlim2, 8, N_ITER2, variants2, F2_STAR, run_smt_ego)
plot_convergence(cv2, 8, f"Branin 2D — {N_SEEDS} random DOEs")

# %% [markdown]
# ## 4. Constrained problems with EGOBOX
#
# `egobox.Egor` handles constraints natively (surrogate per constraint; by
# default the infill sub-problem imposes $\hat\mu_{c_j}(\mathbf x)\le 0$,
# optionally weighted by the probability of feasibility with `cstr_infill=True`).
# Its infill criteria (`EI`, `LOG_EI`, `WB2`, `WB2S`) are implemented in Rust
# and cannot be replaced from Python, so we use **two levels**:
#
# 1. *baseline*: `Egor(..., infill_strategy=EI)` as-is;
# 2. *modified*: a short ask–tell loop built on egobox's GP `egx.Gpx` (one per
#    output, on SR residuals) with the feasibility-weighted tunable criterion
#
# $$a(\mathbf x)=\mathrm{EI}_{w,\xi}(\mathbf x)\;\prod_{j=1}^{m}\Phi\!\left(\frac{-\hat\mu_{c_j}(\mathbf x)}{\hat\sigma_{c_j}(\mathbf x)}\right),$$
#
# and, while no feasible point is known, $a=\prod_j \mathrm{PoF}_j$
# (feasibility first). SR is applied to the objective **and** to each constraint,
# so we also obtain closed-form approximations of the constraints.


# %%
class Output:
    """one output (objective or constraint): optional SR trend + egobox Gpx on residuals.

    sigma_mode = "raw"      : predictive std taken from a GP on the raw data (conservative)
                 "residual" : std of the residual GP (trusts SR fully)
    gate = True : the SR-trend mean is used only while it predicts the *next* samples
                  (before seeing them) at least as well as the plain GP does.
    """

    def __init__(self, sr_factory=None, seed=0, sigma_mode="raw", gate=True, window=3):
        self.sr_factory, self.sr, self.seed, self.expr_hist = sr_factory, None, seed, []
        self.sigma_mode, self.gate, self.window = sigma_mode, gate, window
        self.err_h, self.err_p, self.use_sr, self.trust_hist = [], [], True, []

    def fit(self, X, y, refit_sr):
        y = np.ravel(y)
        if self.sr is not None and len(y) > self.n_fit:  # score the forecasts
            mh, mp = self.forecast
            self.err_h.append(abs(mh - y[-1]))
            self.err_p.append(abs(mp - y[-1]))
        if self.sr_factory is not None and (self.sr is None or refit_sr):
            self.sr = self.sr_factory().fit(X, y)
            self.expr_hist.append((len(y), self.sr.expr))
        self.scale = np.std(y) + 1e-12
        self.gp_raw = egx.Gpx.builder(seed=self.seed).fit(X, y)
        if self.sr is not None:
            self.gp = egx.Gpx.builder(seed=self.seed).fit(X, y - self.sr.predict(X))
            if self.gate and self.err_h:
                w = self.window
                self.use_sr = np.mean(self.err_h[-w:]) <= np.mean(self.err_p[-w:])
            self.trust_hist.append(bool(self.use_sr))
        self.n_fit = len(y)
        return self

    def _hybrid(self, X):
        m, s = self.gp.predict(X, return_std=True)
        return np.ravel(m) + self.sr.predict(X), np.ravel(s)

    def predict(self, X):
        X = np.atleast_2d(X)
        mp, sp_ = self.gp_raw.predict(X, return_std=True)
        mp, sp_ = np.ravel(mp), np.ravel(sp_)
        if self.sr is None or not self.use_sr:
            m, s = mp, sp_
        else:
            m, s = self._hybrid(X)
            if self.sigma_mode == "raw":
                s = sp_
        return m, np.maximum(s, 1e-3 * self.scale)

    def remember_forecast(self, x):
        """store both forecasts at the point about to be evaluated"""
        if self.sr is not None:
            x = np.atleast_2d(x)
            self.forecast = (
                self._hybrid(x)[0][0],
                float(np.ravel(self.gp_raw.predict(x))[0]),
            )


def maximize_acq(acq, xlim, X_data, rng, n_cand=3000, n_local=5):
    """dense LHS screening + L-BFGS-B polishing; avoids re-sampling existing points"""
    lo, hi = xlim[:, 0], xlim[:, 1]
    cand = qmc.scale(qmc.LatinHypercube(d=len(xlim), seed=rng).random(n_cand), lo, hi)
    a = acq(cand)
    starts = cand[np.argsort(-a)[:n_local]]
    best_x, best_a = starts[0], a.max()
    for x0 in starts:
        res = minimize(
            lambda x: -acq(x[None, :])[0],
            x0,
            bounds=list(zip(lo, hi)),
            method="L-BFGS-B",
        )
        if -res.fun > best_a:
            best_x, best_a = res.x, -res.fun
    span = hi - lo
    if (
        np.min(np.linalg.norm((X_data - best_x) / span, axis=1)) < 1e-6
    ):  # duplicate -> next best cand.
        for x in cand[np.argsort(-a)]:
            if np.min(np.linalg.norm((X_data - x) / span, axis=1)) > 1e-6:
                return x
    return best_x


def tunable_cego(
    fun,
    xlim,
    x_doe,
    n_iter,
    n_cstr,
    sr_factories=None,
    w=0.5,
    w_schedule=None,
    xi=0.0,
    sr_every=3,
    sigma_mode="raw",
    gate=True,
    tol=1e-4,
    seed=0,
):
    """Constrained EGO with egobox Gpx surrogates, optional SR trends and tunable EI."""
    sched = w_schedule or sched_constant(w)
    rng = np.random.default_rng(seed)
    X = np.atleast_2d(x_doe).copy()
    Y = fun(X)
    outs = [
        Output(sr_factories[j] if sr_factories else None, seed, sigma_mode, gate)
        for j in range(1 + n_cstr)
    ]
    w_hist = []
    for k in range(n_iter):
        Xu, Yu = unique_rows(X, Y)
        for j, o in enumerate(outs):
            o.fit(Xu, Yu[:, j], refit_sr=(k % sr_every == 0))
        feas = np.all(Y[:, 1:] <= tol, axis=1)
        wk = sched(k, n_iter)
        w_hist.append(wk)

        def acq(x):
            x = np.atleast_2d(x)
            pof = np.ones(len(x))
            for o in outs[1:]:
                m, s = o.predict(x)
                pof *= norm.cdf(-m / s)
            if not feas.any():
                return pof
            m0, s0 = outs[0].predict(x)
            return ei_family(m0, s0, Y[feas, 0].min(), w=wk, xi=xi) * pof

        x_new = maximize_acq(acq, xlim, X, rng)
        for o in outs:
            o.remember_forecast(x_new)
        X = np.vstack([X, x_new])
        Y = np.vstack([Y, fun(x_new[None, :])])
    return dict(X=X, Y=Y, outs=outs, w_hist=w_hist, **best_feasible(X, Y, tol))


def best_feasible(X, Y, tol=1e-4):
    feas = np.all(Y[:, 1:] <= tol, axis=1)
    if not feas.any():
        return {"x_opt": None, "y_opt": np.inf}
    i = np.where(feas)[0][np.argmin(Y[feas, 0])]
    return {"x_opt": X[i], "y_opt": float(Y[i, 0])}


def best_feasible_curve(Y, tol=1e-4):
    f = np.where(np.all(Y[:, 1:] <= tol, axis=1), Y[:, 0], np.inf)
    return np.minimum.accumulate(f)


def run_egor(fun, xlim, x_doe, n_iter, n_cstr, seed=0, **kw):
    egor = egx.Egor(xlim.tolist(), n_cstr=n_cstr, x_doe=x_doe, seed=seed, **kw)
    res = egor.minimize(fun, max_iters=n_iter)
    X, Y = res.result.x_doe, res.result.y_doe
    return dict(X=X, Y=Y, **best_feasible(X, Y))


# %% [markdown]
# ### 4.1 Constrained 1D: Forrester subject to $c(x)=\sin(10x)+0.2\le 0$
#
# The feasible set is $x\in[0.3342,\,0.6081]$: both the global minimum
# ($x\approx0.757$) and the local one ($x\approx0.143$) are infeasible, and the
# constrained optimum sits on the boundary, $x^\star\approx0.6081$.


# %%
def forrester_c(x):
    x = np.atleast_2d(x)
    return np.hstack([forrester(x), np.sin(10 * x[:, :1]) + 0.2])


x_star1c = (2 * np.pi - np.arcsin(0.2)) / 10  # right end of the feasible interval
F1C_STAR = float(forrester([[x_star1c]])[0, 0])
print(f"constrained optimum x* = {x_star1c:.4f}, f* = {F1C_STAR:.4f}")

sr_c1 = lambda: make_sr(
    1,
    var_names=["x"],
    pysr_kw={
        "binary_operators": ["+", "-", "*"],
        "unary_operators": ["sin"],
        "maxsize": 10,
    },
    dict_kw={"poly_degree": 1, "freqs": range(1, 13)},
)
xdoe1c = np.array([[0.05], [0.3], [0.55], [0.95]])
N_ITER1C = 10

res1c = {
    "Egor EI (built-in)": run_egor(
        forrester_c, xlim1, xdoe1c, N_ITER1C, 1, infill_strategy=egx.InfillStrategy.EI
    ),
    "Egor WB2S (built-in)": run_egor(
        forrester_c, xlim1, xdoe1c, N_ITER1C, 1, infill_strategy=egx.InfillStrategy.WB2S
    ),
    "Gpx + EI·PoF (w=0.5)": tunable_cego(
        forrester_c, xlim1, xdoe1c, N_ITER1C, 1, w=0.5
    ),
    "Gpx + EI·PoF (w=0.9)": tunable_cego(
        forrester_c, xlim1, xdoe1c, N_ITER1C, 1, w=0.9
    ),
    "SR+Gpx (w=0.5)": tunable_cego(
        forrester_c,
        xlim1,
        xdoe1c,
        N_ITER1C,
        1,
        sr_factories=[sr_forrester, sr_c1],
        w=0.5,
    ),
    "SR+Gpx linear .1→.9": tunable_cego(
        forrester_c,
        xlim1,
        xdoe1c,
        N_ITER1C,
        1,
        sr_factories=[sr_forrester, sr_c1],
        w_schedule=sched_linear(0.1, 0.9),
    ),
}
for name, r in res1c.items():
    xo = "None" if r["x_opt"] is None else f"{np.ravel(r['x_opt'])[0]:.4f}"
    print(f"{name:22s} x*={xo}  f*={r['y_opt']:+.4f}  gap={r['y_opt'] - F1C_STAR:.2e}")

# %%
fig, axs = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
feas_band = (np.sin(10 * xx[:, 0]) + 0.2) <= 0
for ax, (name, r) in zip(axs.ravel(), res1c.items()):
    ax.fill_between(
        xx[:, 0], -8, 17, where=feas_band, color=C[2], alpha=0.12, label="feasible"
    )
    ax.plot(xx, forrester(xx), color="0.35", ls="--", lw=1.2)
    n0 = len(xdoe1c)
    ax.plot(r["X"][:n0, 0], r["Y"][:n0, 0], "s", color="k", ms=6)
    ax.scatter(
        r["X"][n0:, 0],
        r["Y"][n0:, 0],
        c=np.arange(len(r["X"]) - n0),
        cmap="Blues",
        vmin=-4,
        edgecolor="k",
        s=40,
        zorder=3,
    )
    ax.plot([x_star1c], [F1C_STAR], "*", color=C[1], ms=14, mec="k", zorder=4)
    ax.set_title(name, fontsize=10)
    ax.set_ylim(-8, 17)
axs[0, 0].legend(loc="upper left", fontsize=8)
plt.suptitle("Constrained Forrester — samples (star: constrained optimum)")
plt.tight_layout()
plt.show()

r = res1c["SR+Gpx (w=0.5)"]
print("objective SR :", sp.N(r["outs"][0].sr.expr, 4))
print("constraint SR:", sp.N(r["outs"][1].sr.expr, 4), "   (true: sin(10x) + 0.2)")

# %% [markdown]
# ### 4.2 Constrained 2D: the Gramacy et al. (2016) toy problem
#
# $$\min_{\mathbf x\in[0,1]^2} x_1+x_2\quad\text{s.t.}\quad
# c_1=\tfrac32-x_1-2x_2-\tfrac12\sin\!\big(2\pi(x_1^2-2x_2)\big)\le0,\qquad
# c_2=x_1^2+x_2^2-\tfrac32\le0.$$
#
# The objective is linear (trivial for SR), $c_2$ is a quadratic (easy for SR),
# $c_1$ is wiggly: SR typically recovers its linear part and the GP models the
# rest — the hybrid surrogate degrades gracefully. Best known solution
# $\mathbf x^\star\approx(0.1954,\,0.4044)$, $f^\star\approx0.5998$.


# %%
def gramacy(x):
    x = np.atleast_2d(x)
    x1, x2 = x[:, 0], x[:, 1]
    c1 = 1.5 - x1 - 2 * x2 - 0.5 * np.sin(2 * np.pi * (x1**2 - 2 * x2))
    c2 = x1**2 + x2**2 - 1.5
    return np.column_stack([x1 + x2, c1, c2])


F2C_STAR = 0.5998
sr_g = lambda: make_sr(
    2,
    var_names=["x1", "x2"],
    pysr_kw={
        "binary_operators": ["+", "-", "*"],
        "unary_operators": ["sin", "square"],
        "maxsize": 20,
        "niterations": 60,
    },
    dict_kw={"poly_degree": 2, "freqs": [2 * sp.pi, 4 * sp.pi]},
)
xlim2c = np.array([[0.0, 1.0], [0.0, 1.0]])
xdoe2c = qmc.LatinHypercube(d=2, seed=3).random(8)
N_ITER2C = 25

variants2c = {
    "Egor EI (built-in)": ("egor", {"infill_strategy": egx.InfillStrategy.EI}),
    "Egor EI + PoF": (
        "egor",
        {"infill_strategy": egx.InfillStrategy.EI, "cstr_infill": True},
    ),
    "Gpx + EI·PoF (w=0.5)": ("cego", {"w": 0.5}),
    "SR+Gpx (w=0.5)": ("cego", {"sr_factories": [sr_g] * 3, "w": 0.5}),
    "SR+Gpx (w=0.8)": ("cego", {"sr_factories": [sr_g] * 3, "w": 0.8}),
    "SR+Gpx linear .1→.9": (
        "cego",
        {"sr_factories": [sr_g] * 3, "w_schedule": sched_linear(0.1, 0.9)},
    ),
}


def runner2c(kind, xdoe, seed, **kw):
    if kind == "egor":
        return run_egor(gramacy, xlim2c, xdoe, N_ITER2C, 2, seed=seed, **kw)
    return tunable_cego(gramacy, xlim2c, xdoe, N_ITER2C, 2, seed=seed, **kw)


res2c = {
    name: runner2c(kind, xdoe2c, 0, **kw) for name, (kind, kw) in variants2c.items()
}
for name, r in res2c.items():
    print(
        f"{name:22s} x*={r['x_opt']}  f*={r['y_opt']:.4f}  gap={r['y_opt'] - F2C_STAR:+.2e}"
    )

# %%
h1, h2 = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201))
GG = gramacy(np.c_[h1.ravel(), h2.ravel()])
feas2 = (np.all(GG[:, 1:] <= 0, axis=1)).reshape(h1.shape)
fig, axs = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
for ax, (name, r) in zip(axs.ravel(), res2c.items()):
    ax.contourf(h1, h2, feas2, levels=[0.5, 1.5], colors=[C[2]], alpha=0.15)
    ax.contour(
        h1, h2, GG[:, 0].reshape(h1.shape), levels=12, colors="0.7", linewidths=0.6
    )
    ax.contour(
        h1, h2, GG[:, 1].reshape(h1.shape), levels=[0], colors=[C[6]], linewidths=1.2
    )
    ax.contour(
        h1, h2, GG[:, 2].reshape(h1.shape), levels=[0], colors=[C[1]], linewidths=1.2
    )
    ax.plot(xdoe2c[:, 0], xdoe2c[:, 1], "s", color="k", ms=5)
    n0 = len(xdoe2c)
    ax.scatter(
        r["X"][n0:, 0],
        r["X"][n0:, 1],
        c=np.arange(len(r["X"]) - n0),
        cmap="Blues",
        vmin=-6,
        edgecolor="k",
        s=34,
        zorder=3,
    )
    ax.plot([0.1954], [0.4044], "*", color=C[3], ms=14, mec="k", zorder=4)
    ax.set_title(f"{name}\n$f_{{best}}$={r['y_opt']:.4f}", fontsize=10)
for a in axs[1]:
    a.set_xlabel("$x_1$")
for a in axs[:, 0]:
    a.set_ylabel("$x_2$")
plt.suptitle(
    "Gramacy 2D — green: feasible set, violet: $c_1=0$, orange: $c_2=0$, star: optimum"
)
plt.tight_layout()
plt.show()

r = res2c["SR+Gpx (w=0.5)"]
for j, lab in enumerate(["objective", "c1", "c2"]):
    print(f"{lab:9s} g_SR = {sp.N(r['outs'][j].sr.expr, 4)}")

# %%
curves = {k: [] for k in variants2c}
for seed in range(N_SEEDS):
    xd = qmc.LatinHypercube(d=2, seed=100 + seed).random(8)
    for name, (kind, kw) in variants2c.items():
        rr = runner2c(kind, xd, seed, **kw)
        curves[name].append(best_feasible_curve(rr["Y"]) - F2C_STAR)
curves = {k: np.array(v) for k, v in curves.items()}
fig, ax = plt.subplots(figsize=(8, 3.8))
for i, (name, cv) in enumerate(curves.items()):
    it = np.arange(cv.shape[1]) - 8 + 1
    med = np.median(cv, axis=0)
    ax.semilogy(it, np.clip(med, 1e-5, 10), color=C[i], label=name)
ax.axvline(0, color="0.5", lw=1)
ax.set_xlabel("iteration (0 = end of DOE)")
ax.set_ylabel(r"best feasible $f - f^\star$ (median, clipped)")
ax.set_title(
    f"Gramacy 2D — {N_SEEDS} random DOEs (curve starts at first feasible point)"
)
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Take-aways
#
# * **$w$ is a single, interpretable knob.** $w<0.5$ spreads samples (useful for
#   multimodal Branin and to discover the constraint boundary), $w>0.5$ refines
#   the incumbent. Schedules (linear, cyclic) hedge against a bad fixed choice.
# * **$\xi$** is an alternative knob, but it is scale dependent: express it as a
#   fraction of the observed range of $y$.
# * **SR-trend kriging** helps when the response follows a compact law: once
#   $g_{\mathrm{SR}}$ is right, the residual GP is almost flat and EI goes
#   straight to the optimum of the formula; when SR is wrong or partial, the GP
#   corrects it and BO still converges.
# * **Do not let SR interpolate**: cap the complexity with the sample size,
#   otherwise $\sigma_r\approx0$ and exploration collapses (this is an
#   *exploitation* bias that comes on top of $w$).
# * The constraint expressions found by SR are by-products that are often more
#   valuable to an engineer than the optimum itself.
# * With egobox, the built-in criteria (EI, LOG_EI, WB2, WB2S) are fast and
#   robust; the Python ask–tell loop on `egx.Gpx` is the simple way to plug in a
#   custom criterion.
