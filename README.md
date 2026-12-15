# SR_BO — Symbolic Regression × Bayesian Optimization & Bilevel Kernel Cooking

Collaborative research repository (**ISAE-SUPAERO · IRIT · ECCOMAS AeroBest 2027**) on **automated Gaussian Process (GP) kernel design** via **Symbolic Regression (SR)**, **identifiable weighted kernel trees**, **Spectral Mixture & Changepoint kernels**, **Quality-Diversity MAP-Elites**, **additive posterior decomposition**, and **closed-loop Progressive SR-BO**, complementing earlier SR ⇄ BO tutorials (`sr_bo_tutorial1/`, `sr_bo_tutorial2/`) and AeroBest 2025 benchmarks (`Aerobest25/`).

---

## Repository Structure

```text
SR_BO/
├── README.md                          # Project overview, verified benchmarks & quickstart
├── pyproject.toml                     # Installable package metadata (`pip install -e .`)
├── requirements.txt                   # Core Python dependencies (SMT, egobox, scipy, sklearn, sympy)
├── .gitignore
├── src/
│   └── sr_bo/                         # Modular Kernel Cooking & SR-BO Python library
│       ├── datasets.py                # Unified offline loaders + NOAA / TSDL hooks
│       ├── kernels.py                 # SMT SquarExp, RatQuad, dD SpectralMixture, SmtDimKernel ANOVA,
│       │                              # identifiable WeightedSum (omega_1=1, R in [-1,1]) + sklearn ExpEnvelope/CP/DimKernel
│       ├── kernel_sr.py               # Algebraic simplification, elementary-seeded MAP-Elites, CKS-Greedy,
│       │                              # Random Search, cross-niche multiplicative crossover, decomposition
│       ├── metrics.py                 # Exact SMT log-ML, exact Dubrule/RW CVLOO, exact log-normal NLPD, IS95
│       ├── baselines.py               # Plain GP, Hand-Cooked GP (incl. 2-mode & CP), SMT Spectral Mixture
│       └── bo.py                      # Closed-loop Progressive Kernel-Cooking Bayesian Optimization (EI)
├── tests/
│   └── test_math.py                   # Machine-precision unit tests (<1e-9 gradients, <1e-11 log-ML & CVLOO)
├── data/                              # Self-contained offline CSV benchmark datasets (see data/README.md)
│   ├── mauna_loa_co2.csv              # Mauna Loa monthly CO2 (1958–2002, 521 pts)
│   ├── airline_traffic.csv            # Airline Passenger Traffic (1949–1960, 144 pts, Box-Jenkins / TSDL)
│   ├── damped_flutter.csv             # Analytical damped & growing aeroelastic flutter (train [0,5], test [5.15,8])
│   ├── hale_gust_response.csv         # Real HALE wing gust trajectories (3 spanwise nodes, extracted from HALE.pickle)
│   ├── sinc_1d.csv                    # Cardinal sine benchmark (AeroBest 2025)
│   └── legacy/                        # Archived raw attachments (co2.dat, stl_co2.csv, AirPassengers.html)
├── experiments/                       # Reproducible benchmark scripts & verified outputs
│   ├── run_benchmark.py               # Unified 8-case elementary-seeded 1D benchmark suite
│   ├── exp_search_comparison.py       # 5-seed head-to-head: MAP-Elites vs CKS-Greedy vs Random Search (B=28)
│   ├── exp_crossover_ablation.py      # 5-seed epistasis ablation: additive-only vs cross-niche multiplicative crossover
│   ├── exp_decomposition.py           # Rasmussen-style posterior decomposition & 2D spatio-temporal HALE ANOVA
│   ├── exp_smt_anova.py               # Native SMT renormalized weighted ANOVA (R in [-1, 1]) on 3D Ishigami
│   ├── exp_sr_bo.py                   # 5-seed closed-loop Progressive SR-BO vs Plain BO & Fixed Periodic BO
│   ├── exp_mauna_loa.py               # Standalone Mauna Loa runner
│   ├── exp_traffic.py                 # Standalone Airline Traffic runner
│   ├── exp_damped_flutter.py          # Standalone analytical flutter & HALE runner
│   └── results/                       # Verified CSV/JSON tables, MAP-Elites archives & all figures
├── paper/                             # ECCOMAS AeroBest 2027 abstract & complete LaTeX manuscript
│   ├── abstract_aerobest2027.txt      # Plain-text abstract ready for online portal (deadline 18 Dec 2026)
│   ├── main.tex                       # Full manuscript (AeroBest_paper.cls, 5 tables, 7 figures, 19 verified refs)
│   ├── references.bib                 # Verified BibTeX bibliography with DOIs & URLs
│   ├── AeroBest_paper.cls             # Official ECCOMAS AeroBest LaTeX class (updated for 2027)
│   └── figures/                       # Synced figures from experiments/results/
├── notebooks/                         # Reference & legacy tutorial notebooks / scripts
├── sr_bo_tutorial1/                   # Tutorial 1: SR inside BO (SR-trend kriging + tunable EI)
├── sr_bo_tutorial2/                   # Tutorial 2: BO as SR's search engine & SR as GP kernel designer
└── Aerobest25/                        # AeroBest 2025 SMT kernel benchmarks (GP vs LSTM vs FirstTrySR)
```

---

## Key Methodological Building Blocks (`src/sr_bo/`)

1. **Renormalized Identifiable Weighted ANOVA Trees (`WeightedSum` with $\omega_1=1$, $R_T(d) \in [-1, 1]$) & Algebraic Simplification:**
   $$R_T(d) = \frac{\sum_{j=1}^{M} \omega_j \prod_{\ell=1}^{D_j} k_{j,\ell}(d_{S_{j,\ell}})}{\sum_{j=1}^{M} \omega_j}, \qquad \omega_1 = 1,\; \omega_j > 0,\; 1 \le M \le W_{\max},\; 1 \le D_j \le D_{\max}.$$
   Renormalizing by $\sum_j \omega_j$ guarantees PSD preservation, exact unit diagonal $R_T(0)=1$, and strict correlation bounds $R_T(d) \in [-1, 1]$ for any arbitrary additive/multiplicative or functional ANOVA combination (even with negative-valued `SpectralMixture` leaves), while fixing $\omega_1=1$ removes scale invariance in COBYLA and gives the exact $M-1$ free weights in BIC.
2. **Spectral, Non-Stationary, Changepoint & Additive/Interaction Kernels:**
   - **SMT (`smt >= 2.10` + upstream PRs [`SMTorg/smt#863`](https://github.com/SMTorg/smt/pull/863) & [`SMTorg/smt#864`](https://github.com/SMTorg/smt/pull/864)):** `SquarExp`, `RatQuad`, identifiable $d$-dimensional Bochner **`SpectralMixture`** ($w_1=1$, FFT-initialized), **`NormalizedKernel`**, **`WeightedSum`**, **`DimKernel`** (aliased as `SmtDimKernel`), and **`ANOVAKernel`**. `src/sr_bo/kernels.py` imports the upstream analytic-derivative SMT kernels automatically when installed and falls back transparently to API-compatible local implementations on PyPI SMT releases.
   - **Analytic-gradient `sklearn` kernels** (verified to $<10^{-8}$ in `tests/test_math.py`): **`ExpEnvelope`** (`EXPD`/`EXPG`), sigmoidal **`ChangepointKernel`** (`CP(B1 -> B2)`), and **`DimKernel`** for $d>1$ ANOVA.
3. **Exact Mathematical Scoring & Posterior Decomposition (verified to $<10^{-11}$ in `tests/test_math.py`):**
   - Exact raw-scale Gaussian profile log-ML (`exact_log_ml_smt`), exact analytical Dubrule/RW CVLOO (`exact_cvloo_smt` & `exact_cvloo_sklearn`), exact log-normal NLPD, and closed-form Rasmussen-style additive/changepoint posterior component decomposition (`decompose_additive_components`).
4. **Elementary-Seeded MAP-Elites, Cross-Niche Multiplicative Recombination & Progressive SR-BO:**
   - All search methods (`map_elites_kernel_cooking`, `cks_greedy_kernel_cooking`, `random_search_kernel_cooking`) start strictly from elementary depth-1 leaves (zero pre-assembled composite seeds).
   - Cross-niche multiplicative recombination ($B_a \times B_b$) directly pairs complementary behavioral elites (e.g., `EXPD` and `PER`) to cross epistatic valleys.
   - `run_progressive_sr_bo` expands tree complexity bounds progressively with sample count $n$ inside closed-loop Expected Improvement.

---

## Verified Benchmark Highlights (`experiments/results/`)

### 1. Eight 1D Cross-Domain Benchmarks (`benchmark_summary.csv`, elementary seeds only)

| Benchmark Case | Backend | Plain GP RMSE | Hand-Cooked RMSE | MAP-Elites (best) RMSE | Cov95 | Best IS95 | Best Discovered Tree (MAP-Elites) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mauna Loa CO₂** (quad.) | `smt` | 10.357 | **0.681** | 3.847 *(B=20)* | 0.61 | 11.09 *(HC)* | `w1*SE + w2*SM[P=0.50]` |
| **Mauna Loa CO₂** (zero-trend) | `sklearn` | **2.403** *(CVLOO 2.06)* | 3.986 *(CVLOO 0.24)* | 14.582 *(B=18)* | 0.10 | 9.33 *(Plain)* | `w1*PER[P=0.50]*RQ` |
| **Airline Traffic** (TSDL, log) | `smt` | 196.94 | **56.07** | 57.69 *(LOO)* / 61.34 *(BIC)* | **1.00** | **261.9** *(ME)* | `w1*PER[P=1.00]*SE` *(best BIC & IS95)* |
| **Cardinal Sine `sinc`** | `smt` | 0.0243 | 0.0001 | **0.0000** | **1.00** | **0.000** | `w1*RQ*SM[P=2.93]` *(+ SM Q=2: 0.0000)* |
| **Damped Flutter** | `sklearn` | 0.0838 | **0.0047** | **0.0047** *(18× vs Plain)* | **1.00** | **0.077** | `w1*EXPD*PER[P=1.03]` |
| **Growing Flutter** | `sklearn` | 11.125 | **0.1274** | 4.647 *(seed 42)* | 0.65 | 0.549 *(HC)* | `w1*PER[P=0.85]*RQ` |
| **HALE Post-Gust Ringdown** | `sklearn` | 0.4679 | 0.1381 *(cov95 0.05)* | **0.0603** *(7.8× vs Plain!)* | **1.00** | **2.769** *(ME)* | `w1*EXPD + w2*M32*SE` *(best CVLOO)* |
| **HALE Full Gust Ep. 0** | `sklearn` | 0.2443 | **0.1182** *(CP)* | 1.2607 *(undamped CP)* | 0.24 | **1.795** *(HC)* | `CP(RQ -> PER[P=1.70])` *(BIC -428.7)* |

### 2. Multi-Seed Epistasis Ablation (`crossover_ablation_summary.csv`, 5 seeds, B=28, elementary seeds)

- Greedy **CKS** gets deterministically trapped **5/5 times** on Damped Flutter (`PER*SE`, RMSE `0.0837`, IQR `0.00`) because standalone `EXPD` (BIC `+44`) and `PER` (`+52`) both score far worse than `SE` (`-51`).
- Enabling **cross-niche multiplicative recombination (`B_a * B_b`)** inside MAP-Elites raises exact `EXPD*PER` recovery from **1/5 to 5/5 (100%)**, cutting median RMSE from **`0.0838` to `0.0047` (IQR `0.0000`)** and median BIC from `-82.1` to `-149.0`.

### 3. Multidimensional Weighted ANOVA: Native SMT 3D Ishigami & 2D HALE (`smt_anova_ishigami_summary.csv`, `hale_2d_anova_summary.csv`)

**Native SMT `KRG` on 3D Ishigami ($n_{\text{train}}=80, n_{\text{test}}=1000$, 3 seeds, $R_T(d) \in [-1, 1]$):**

| Native SMT Correlation Kernel | BIC | CVLOO RMSE | Test RMSE | $R^2$ | Cov95 | IS95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Product `SE` ($k_1 k_2 k_3$) | 360.8 | 1.4631 | 1.3958 | 0.8576 | 0.920 | 6.385 |
| Additive ANOVA (3 main effects) | 468.8 | 2.0235 | 1.8616 | 0.7300 | 0.611 | 20.031 |
| Weighted 2nd-Order ANOVA (6 terms) | 145.5 | 0.0877 | 0.0807 | 0.9995 | 0.885 | 0.136 |
| **Pruned Sparse ANOVA ($\tilde{\omega}_j \ge 0.05$)** | **84.2** | **0.0601** | **0.0593** *(23.5×)* | **0.9998** | **0.933** | **0.120** *(53×)* |

**Joint 2D Spatio-Temporal HALE Wing Surrogate (3 spanwise stations):**

| 2D Model | BIC | CVLOO RMSE | Test RMSE | Test MAE | Cov95 | IS95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2D Isotropic `SE(t, z)` | -627.4 | 0.00812 | 0.1175 | 0.0961 | 1.00 | 1.935 |
| 2D Separable `SE(t)*SE(z)` | -628.6 | 0.00811 | 0.1168 | 0.0963 | 1.00 | 1.992 |
| **2D Changepoint ANOVA `CP(SE->EXPD*PER)(t)*SE(z)`** | **-756.3** | **0.00592** | **0.0656** | **0.0428** | 0.61 | **0.920** |

### 4. Closed-Loop Progressive SR-BO (`sr_bo_summary.csv`, 5 seeds, $n=7 \to 27$)

- On **Modulated Flutter**, `Progressive SR-BO` nearly halves mid-budget simple regret vs. `Plain BO (SE + EI)` (`0.0177` vs. `0.0314` at 10 iterations) and converges ~5 evaluations earlier by growing tree complexity from $L=1$ to $L=3$ as observations accumulate.

---

## Quickstart & Reproduction

```bash
pip install -r requirements.txt
pip install -e .

# 1. Verify exact gradients, SMT log-ML, Dubrule CVLOO & log-normal NLPD (<1e-9 / <1e-11)
python tests/test_math.py

# 2. Run all experimental suites (100% offline)
python experiments/run_benchmark.py
python experiments/exp_search_comparison.py
python experiments/exp_crossover_ablation.py
python experiments/exp_decomposition.py
python experiments/exp_smt_anova.py
python experiments/exp_sr_bo.py
```

---

## ECCOMAS AeroBest 2027 Manuscript (`paper/`)

- **Plain-text abstract (deadline 18 Dec 2026):** [`paper/abstract_aerobest2027.txt`](paper/abstract_aerobest2027.txt)
- **Full manuscript (deadline 19 Feb 2027):** [`paper/main.tex`](paper/main.tex) + [`paper/references.bib`](paper/references.bib) using [`AeroBest_paper.cls`](paper/AeroBest_paper.cls) (upload `paper/` directly to Overleaf or run `cd paper && make`).

---

## Background Tutorials & Earlier Work

1. **`sr_bo_tutorial1/`**: SR inside BO (*SR-trend kriging* $g_{\text{SR}}(x) + \mathcal{GP}(\text{residuals})$ + tunable Expected Improvement on Forrester, Branin, and constrained Gramacy).
2. **`sr_bo_tutorial2/`**: Swapping the roles — BO (`egobox.Egor`) over a discrete SR grammar template, and evolutionary SR / expression compilation in kernel space on growing damped sine.
3. **`Aerobest25/`**: AeroBest 2025 SMT kernel tutorial (Gonel, Saves & Morlier, arXiv:2507.09694) benchmarked against a PyTorch LSTM and initial SR kernel cooking (`FirstTrySR`).
