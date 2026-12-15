# SR_BO — Symbolic Regression × Bayesian Optimization

This folder holds three related pieces of work. They form one path:

1. **`sr_bo_tutorial1/`**: symbolic regression (SR) used *inside* Bayesian optimization (BO).
2. **`sr_bo_tutorial2/`**: the roles swapped. BO drives the SR search, and SR designs the GP kernel.
3. **`Aerobest25/`**: the SMT kernel tutorial (AEROBEST 2025), benchmarked against an LSTM. A second version applies the kernel-SR pipeline of Tutorial 2 to real time series.

```
SR_BO/
├── README.md                     ← this file
├── sr_bo_tutorial1/              Tutorial 1: SR inside BO (SR-trend kriging + tunable EI)
│   ├── sr_bo_tutorial.ipynb      main notebook
│   ├── sr_bo_tutorial.py         same notebook as a plain Python script (jupytext "percent" format)
│   ├── sr_bo_tutorial.tex        companion LaTeX note
│   ├── sr_bo_tutorial.pdf        compiled note
│   └── figs/f1.png … f9.png      figures exported from the notebook, used by the .tex
├── sr_bo_tutorial2/              Tutorial 2: BO as SR's search engine, SR as kernel designer
│   ├── sr_bo_v2_kernels.ipynb    main notebook
│   ├── sr_bo_v2_kernels.tex      companion LaTeX note
│   ├── sr_bo_v2_kernels.pdf      compiled note
│   └── figs/f1.png … f5.png      figures exported from the notebook, used by the .tex
└── Aerobest25/                   AEROBEST 2025: SMT kernel engineering + benchmark
    ├── SMT_Kernel_tutorial_benchmark.ipynb          kernel tutorial + GP vs LSTM benchmark
    ├── SMT_Kernel_tutorial_benchmark_FirstTrySR.ipynb   same, plus "kernel cooking" by SR
    └── airline-passengers.csv    airline dataset (144 months, 1949–1960), local copy
```

---

## 1. `sr_bo_tutorial1/` — Symbolic Regression meets Bayesian Optimization

**Idea.** Two simple changes to EGO (Efficient Global Optimization):

* **SR-trend kriging.** SR fits a closed-form law $g_{SR}(x)$ on the data collected so far. A GP fits the residuals $r_i = y_i - g_{SR}(x_i)$. The prediction is $\hat y = g_{SR} + \mu_r$ and the uncertainty is $\hat\sigma = \sigma_r$. SR gives an interpretable trend, and the GP gives the uncertainty that EI needs.
* **Tunable Expected Improvement.** A weighted EI with an improvement margin:
  $\mathrm{EI}_{w,\xi} = 2[\,w(f_{min}-\hat y-\xi)\Phi(z) + (1-w)\hat\sigma\varphi(z)\,]$.
  With $w=0.5,\ \xi=0$ this is classical EI. $w\to0$ explores and $w\to1$ exploits. Constant, linear and cyclic schedules for $w$ are provided.

| File | Content |
|---|---|
| `sr_bo_tutorial.ipynb` | The tutorial notebook. Run this one. |
| `sr_bo_tutorial.py` | Script version of the notebook (cells marked `# %%`). Useful for diffs, or for running without Jupyter. Can be re-paired with the notebook using `jupytext`. |
| `sr_bo_tutorial.tex` / `.pdf` | Companion note: motivation, kriging and EI background, PySR, the weighted EI and its schedules, SR-trend kriging and why it needs safeguards, constraints, implementation (subclassing SMT `EGO`, PySR set-up, EGOBOX ask–tell loop, fallback SR), examples, take-aways and exercises. |
| `figs/f1.png … f9.png` | Notebook figures included in the note. Among them: the EI family (f1), Forrester 1D runs (f3), Branin 2D (f5), constrained Forrester (f7), Gramacy constrained 2D (f8, f9). |

**Notebook sections**

| § | Problem | Dim. | Constraints | BO library |
|---|---|---|---|---|
| 0 | Setup, SR wrappers (`PySRSurrogate`, fallback `DictSR`), `ei_family` and weight schedules | – | – | – |
| 1 | Effect of $w$ and $\xi$ on a toy GP | 1D | – | SMT `KRG` |
| 2 | Forrester function + convergence over random DOEs | 1D | none | SMT `EGO` subclassed (`TunableEGO`, `SRTunableEGO`) |
| 3 | Branin function (3 global minima) | 2D | none | SMT `EGO` subclassed |
| 4.1 | Forrester s.t. $\sin(10x)+0.2\le0$ | 1D | 1 | egobox `Egor` + custom ask–tell loop on `Gpx` |
| 4.2 | Gramacy et al. (2016) toy problem | 2D | 2 | egobox `Egor` + `Gpx` |
| 5 | Take-aways | | | |

Main take-aways: $w$ is one interpretable knob for exploration and exploitation. $\xi$ depends on the scale of $y$, so give it as a fraction of the observed range. **Cap the SR complexity with the sample size**, because when SR interpolates, $\sigma_r\to0$ and exploration collapses. The constraint laws found by SR are a useful by-product for engineers.

---

## 2. `sr_bo_tutorial2/` — SR ⇄ BO, version 2: swapping the roles

Test case: the growing damped sine of `GPdampedsine.ipynb`,
$y = e^{0.4t}\sin(2\pi t) + \varepsilon$, $\varepsilon\sim\mathcal N(0,0.1^2)$. There are 40 training points on $[0,5]$ and an extrapolation test on $[5,8]$. A stationary kernel cannot extrapolate the growing amplitude. The best hand-picked kernel (`ExpSineSquared × DotProduct`) reaches a test MSE of about 24.

| File | Content |
|---|---|
| `sr_bo_v2_kernels.ipynb` | The notebook (Parts A and B below). |
| `figs/f1.png … f5.png` | Notebook figures included in the note (`\graphicspath{{figs/}}`): training data and extrapolation region (f1), distribution of $J$ over the 1200 template structures (f2), best $J$ vs evaluations for BO / GA / random search (f3), BIC vs test MSE of every kernel visited by the evolutionary search (f4), extrapolation on $[5,8]$ with 95% bands: hand-picked vs evolved vs compiled kernel (f5). |
| `sr_bo_v2_kernels.tex` / `.pdf` | Companion note: the problem, Part A (why BO-over-SR is hard, the template, the bilevel objective and parsimony, searchers at equal budget), Part B (kernels are expressions, the missing exponential-envelope leaf, evolutionary kernel SR, compiling an SR expression into a kernel), discussion. |

**Part A — BO as SR's search engine (hard).** A fixed grammar template is turned into 5 categorical variables, which gives 1200 structures. The constants are fitted inside the objective (bilevel). `egobox.Egor` with `ENUM` variables is compared with a small GA and with random search at equal budget. The whole landscape is evaluated once and cached in `template_landscape_1d_v2.pkl` (created on the first run), so every searcher's result can be ranked exactly.

**Part B — SR designs the GP kernel (easier).**
* B0: a non-stationary `ExpEnvelope` kernel (`EXPG`) is added to the kernel grammar.
* B1: baselines, the best hand-picked kernels of the original notebook.
* B2: evolutionary SR over kernel trees (at most 4 leaves, with + and ×), scored by BIC. In the spirit of Duvenaud et al. 2013.
* B3: an SR expression is *compiled* into a kernel. Each product factor becomes a kernel factor, and the SR constants become the initial hyperparameters.
* B4: side-by-side extrapolation and a summary table (BIC and test MSE).

Main take-aways: SR → kernel pays off. The search finds `EXPG × PER`, which is the true structure, and it extrapolates far better. Compiling the expression gives that structure in one shot. BO over a template beats random search and the GA, but only modestly. Free-form expressions would need better GP representations of expressions, which is still open research.

---

## 3. `Aerobest25/` — SMT kernel tutorial (AEROBEST 2025)

Based on the SMT Kernels tutorial by N. Gonel, P. Saves (ONERA/DTIS/M2CI) and J. Morlier (ISAE-SUPAERO, ICA). The tutorial dates from October 2025 (SMT 2.10) and was updated in April 2026 for SMT 2.13 and numpy 2.4.

| File | Content |
|---|---|
| `SMT_Kernel_tutorial_benchmark.ipynb` | **(1) Kernel tutorial:** Mauna Loa CO₂ forecasting with SMT `KRG`. It defines a custom `Rat_quad` (rational quadratic) kernel by subclassing `Kernel`, builds the composite kernel `Matern32 + SquarSinExp·PowExp + Rat_quad`, and forecasts. **(2) Benchmark:** *GP plain* (SMT defaults) vs *GP cooked* (hand-built composite kernel) vs *LSTM* (PyTorch, with a recursive forecaster) on two test cases. Mauna Loa CO₂ trains on 80% and forecasts the last 20%. Airline passengers trains on 96 months and forecasts 48, with the GP on $\log y$. Results are given as RMSE and interval score. |
| `SMT_Kernel_tutorial_benchmark_FirstTrySR.ipynb` | Everything above, **plus kernel cooking by symbolic regression**, with the pipeline of Tutorial 2: (1) SR on the training data (PySR if available, otherwise the BO-driven template SR of v2 through `egobox`); (2) the SR law is compiled into trend + envelope + SMT kernel tree; (3) evolutionary kernel SR over SMT kernel trees, seeded by the compiled tree, with forecast validation. It ends with a diagnostic that scores the hand-made recipes with the same BIC, to explain why SR does not match the expert's RMSE. |
| `airline-passengers.csv` | Monthly airline passengers in thousands, 1949-01 → 1960-12 (columns `Month`, `Passengers`). The notebooks download it from GitHub first and use this copy when offline. |

Main findings (FirstTrySR notebook):
* Kernel cooking is what makes the GP forecast. Without it, $\theta\to0$ and the GP ignores the yearly cycle and is over-confident. The hand-cooked kernel cuts the error 2–5×.
* Cooking includes initialisation. SMT standardises inputs, so a period $P$ must be entered as $\theta=\pi\,\mathrm{std}(t)/P$.
* SR finds the yearly period with no hint (1.000 and 1.006 years). It gives the best-calibrated models: on Mauna Loa its interval score is about 7.5, against 11.7 hand-cooked and 62.6 plain. The expert keeps the best RMSE.
* The remaining gap comes from the **trend**, not the kernel. The SR-evolved kernel with the expert's quadratic trend matches the expert on Mauna Loa.

---

## How the three parts connect

```
Tutorial 1  SR inside BO         g_SR(x) + GP(residuals)  →  tunable EI  →  EGO / EGOBOX
     │
Tutorial 2  roles swapped        A: BO searches SR structures
     │                           B: SR searches / compiles GP kernels
     │
Aerobest25  application          hand-cooked SMT kernels vs plain GP vs LSTM
                                 + (FirstTrySR) Tutorial-2 kernel SR on real time series
```

## Installation

```bash
pip install smt egobox pysr sympy scipy matplotlib scikit-learn joblib   # tutorials 1 & 2
pip install polars pandas torch statsmodels                              # Aerobest25 notebooks
python -c "import pysr"   # first import installs Julia + SymbolicRegression.jl
```

PySR needs Julia. If Julia cannot be installed (offline machine, firewall), the notebooks fall back on their own: Tutorial 1 uses a small sparse-dictionary SR (OMP, in the style of SINDy), and the Aerobest FirstTrySR notebook uses the template SR of Tutorial 2. In Tutorial 1, set `SR_BACKEND = "pysr"` to force PySR. The Mauna Loa data comes from OpenML (`data_id=41187`), with `statsmodels.datasets.co2` as the offline fallback.

## Suggested reading order

1. `sr_bo_tutorial1/sr_bo_tutorial.pdf`, then the notebook.
2. `sr_bo_tutorial2/sr_bo_v2_kernels.pdf`, then the notebook.
3. `Aerobest25/SMT_Kernel_tutorial_benchmark.ipynb`, then `..._FirstTrySR.ipynb`.
