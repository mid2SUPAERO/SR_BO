# SR_BO — Symbolic Regression × Bayesian Optimization & Bilevel Kernel Cooking

Collaborative research repository (**ISAE-SUPAERO · IRIT · AeroBest 2027**) on **automated Gaussian Process (GP) kernel design** via **Symbolic Regression (SR)**, **weighted kernel trees**, **Spectral Mixture kernels in SMT**, and **MAP-Elites** quality-diversity search, combining earlier SR ⇄ BO tutorials (`sr_bo_tutorial1/`, `sr_bo_tutorial2/`) and AeroBest 2025 benchmarks (`Aerobest25/`).

---

## Repository Structure

```text
SR_BO/
├── README.md                          # Project overview, benchmark results & quickstart
├── pyproject.toml                     # Installable package metadata (`pip install -e .`)
├── requirements.txt                   # Core Python dependencies (SMT, egobox, scipy, sklearn, sympy)
├── .gitignore
├── src/
│   └── sr_bo/                         # Modular Kernel Cooking Python library
│       ├── datasets.py                # Unified offline loaders + NOAA / TSDL hooks
│       ├── kernels.py                 # SMT RatQuad, SpectralMixture, WeightedSum + sklearn ExpEnvelope
│       ├── kernel_sr.py               # Bounded weighted kernel trees & 2D MAP-Elites (BIC + exact CVLOO)
│       ├── metrics.py                 # RMSE, MAE, R2, cov95, IS95, NLPD, exact analytical CVLOO (SMT & sklearn)
│       └── baselines.py               # Plain GP, expert Hand-Cooked GP, SMT Spectral Mixture GP
├── data/                              # Self-contained offline CSV benchmark datasets (see data/README.md)
│   ├── mauna_loa_co2.csv              # Mauna Loa monthly CO2 (1958–2002, 521 pts)
│   ├── airline_traffic.csv            # Airline Passenger Traffic (1949–1960, 144 pts, Box-Jenkins / TSDL)
│   ├── damped_flutter.csv             # Analytical damped & growing aeroelastic flutter (train [0,5], test [5.15,8])
│   ├── hale_gust_response.csv         # Real HALE wing aeroelastic gust trajectories (extracted from HALE.pickle)
│   ├── sinc_1d.csv                    # Cardinal sine benchmark (AeroBest 2025)
│   └── legacy/                        # Archived raw attachments (co2.dat, stl_co2.csv, AirPassengers.html)
├── experiments/                       # Reproducible benchmark scripts & verified outputs
│   ├── run_benchmark.py               # Unified CLI runner across all test cases
│   ├── exp_mauna_loa.py               # Mauna Loa CO2 (SMT weighted trees + MAP-Elites)
│   ├── exp_traffic.py                 # Airline Passenger Traffic (log-space SMT + MAP-Elites)
│   ├── exp_damped_flutter.py          # Analytical damped/growing flutter + HALE wing gust & ringdown
│   └── results/                       # Verified summary CSV/JSON, MAP-Elites archives & forecast figures
├── paper/                             # ECCOMAS AeroBest 2027 abstract & LaTeX manuscript
│   ├── abstract_aerobest2027.txt      # Plain-text abstract ready for online portal (deadline Dec 18, 2026)
│   ├── main.tex                       # Full-paper skeleton (AeroBest_paper.cls) with verified tables & figures
│   ├── references.bib                 # Verified BibTeX bibliography (DOIs & URLs)
│   ├── AeroBest_paper.cls             # Official ECCOMAS AeroBest LaTeX class (updated for 2027)
│   └── figures/                       # Synced forecast figures from experiments/results/
├── notebooks/                         # Reference & legacy tutorial notebooks / scripts
│   ├── kernel_cookbook.ipynb
│   ├── SMT_Kernel_tutorial.ipynb
│   ├── SMT_Kernel_Hale.ipynb
│   ├── CO2_data_modelisation.py
│   └── hale_periodic_gp.py
├── sr_bo_tutorial1/                   # Tutorial 1: SR inside BO (SR-trend kriging + tunable EI)
├── sr_bo_tutorial2/                   # Tutorial 2: BO as SR's search engine & SR as GP kernel designer
└── Aerobest25/                        # AeroBest 2025 SMT kernel benchmarks (GP vs LSTM vs FirstTrySR)
```

---

## Key Methodological Building Blocks (`src/sr_bo/`)

1. **Weighted Kernel Trees (`WeightedSum` in SMT & weighted additive trees in `sklearn`):**
   $$K_{\text{tree}}(d) = \frac{\sum_{j=1}^{M} w_j \prod_{\ell=1}^{D_j} K_{j,\ell}(d)}{\sum_{j=1}^{M} w_j}, \qquad 1 \le M \le W_{\max},\quad 1 \le D_j \le D_{\max}.$$
   Complexity is controlled directly via width ($W_{\max}$) and depth ($D_{\max}$) bounds, while branch weights $w$ and kernel hyperparameters $\theta$ are fitted **jointly** in the inner bilevel maximum-likelihood problem.
2. **Native Spectral & Non-Stationary Kernels:**
   - **SMT (`smt >= 2.10`):** `RatQuad`, **`SpectralMixture`** (Wilson & Adams, ICML 2013, initialized from the detrended FFT periodogram), and **`WeightedSum`** alongside `PowExp`, `Matern32`, `Matern52`, and `SquarSinExp`.
   - **Non-stationary envelopes (`sklearn`):** analytic-gradient **`ExpEnvelope`** (`EXPD` / `EXPG`, $k(t,t') = e^{\pm\lambda(t+t')}$) for damped and growing aeroelastic flutter extrapolation.
3. **2D MAP-Elites Quality-Diversity Search (`BIC` + Exact Analytical `CVLOO`):**
   Maintains an archive of top kernel trees indexed by `(complexity = n_leaves, smoothness ∈ {rough, smooth, periodic, nonstationary})`, scoring both **BIC / log-marginal likelihood** and **exact analytical Dubrule/Kriging Leave-One-Out CV** (`exact_cvloo_smt` / `exact_cvloo_sklearn`) with zero extra GP refits.

---

## Verified Benchmark Results (`experiments/results/benchmark_summary.csv`)

Reproduced offline with `python experiments/run_benchmark.py --budget 14 --n-start 2 --seed 42` (`budget=18, n_start=3` for the 3 fast `sklearn` flutter cases):

| Benchmark Case | Backend | Plain GP RMSE | Hand-Cooked GP RMSE | SMT Spectral Mix. RMSE | MAP-Elites (best BIC) RMSE | MAP-Elites Best BIC Kernel Tree | Cov95 | Exact CVLOO (MAP-Elites) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **Mauna Loa CO₂** (1958–2002) | `smt` | 10.357 | 0.656 | 3.858 | **0.572** *(IS95 4.97)* | `w1*PER[P=1.00]*SE` | 1.00 | 0.256 *(best LOO: 0.254)* |
| **Airline Traffic** (1949–1960, TSDL) | `smt` | 196.94 | 56.73 | 78.45 | **48.06** | `w1*PER[P=1.00] + w2*SE` | 1.00 | 0.031 (log) |
| **Damped Flutter** ($e^{-0.35t}\sin 2\pi t$) | `sklearn` | 0.0838 | **0.0047** | — | **0.0047** *(IS95 0.077)* | `w1*EXPD*PER[P=1.03]` | 1.00 | 0.0201 |
| **Growing Flutter** ($e^{+0.40t}\sin 2\pi t$) | `sklearn` | 11.125 | **0.1275** | — | **0.4610** *(24× vs Plain)* | `w1*EXPG*PER[P=1.03]` | 0.75 | 0.1031 |
| **HALE Post-Gust Ringdown** (wingtip) | `sklearn` | 0.4679 | **0.1723** | — | 0.5099 | `w1*PER[P=0.70] + w2*SE` | 1.00 | 0.0011 |
| **HALE Full Gust Ep. 0** (wingtip) | `smt` | **0.2882** | 0.4123 | 0.9293 | 0.6720 | `w1*M52` | 1.00 | 0.0045 |

**Key insights from these runs:**
- On **Mauna Loa** and **Airline Traffic**, bilevel MAP-Elites over SMT weighted kernel trees **outperforms both Plain GP and the hand-crafted AeroBest 2025 expert recipes** in forecast RMSE (and achieves 4.97 Interval Score on Mauna Loa vs. 11.16 hand-cooked). On Mauna Loa, BIC selects multiplicative `PER*SE` (0.572 RMSE) whereas exact CVLOO slightly prefers additive `PER + SE` (0.254 vs. 0.256 CVLOO, 0.751 RMSE), illustrating the value of logging both criteria in the archive.
- On **Analytical Damped & Growing Flutter**, once equilibrium mean-centering is disabled for non-stationary leaves, **both** BIC and exact analytical CVLOO automatically recover the true physical envelopes (`EXPD*PER` and `EXPG*PER`), cutting extrapolation RMSE by **18×–24×** over a plain GP.
- On **Real HALE Aeroelastic Wing Ringdown** (`HALE_50_2st2m_unitloads_tr.pickle`), the damped flutter kernel `EXPD*PER` reduces extrapolation RMSE by **2.7×** (`0.468 → 0.172`), while both the short-window ringdown (47 training points) and full gust transient motivate changepoint and multi-mode non-stationary kernels as our next step.

---

## ECCOMAS AeroBest 2027 Manuscript (`paper/`)

- **Plain-text abstract (deadline 18 Dec 2026):** [`paper/abstract_aerobest2027.txt`](paper/abstract_aerobest2027.txt)
- **Full paper draft (deadline 19 Feb 2027):** [`paper/main.tex`](paper/main.tex) + [`paper/references.bib`](paper/references.bib) using the official [`AeroBest_paper.cls`](paper/AeroBest_paper.cls) template (compile with `cd paper && make` or upload `paper/` to Overleaf).

---

## Quickstart & Installation

```bash
pip install -r requirements.txt
pip install -e .

# Run the unified benchmark suite (all 6 core cases, 100% offline)
python experiments/run_benchmark.py

# Or run individual test cases
python experiments/exp_mauna_loa.py
python experiments/exp_traffic.py
python experiments/exp_damped_flutter.py
```

### External Data Extensions (TSDL & Carl Rasmussen Climate Note)
- **TSDL (648 classic series, `FinYang/tsdl`):** export any series (e.g., road/internet `traffic`, `airline`, `mauna`) from R as 2-column CSV and load via `sr_bo.load_tsdl_csv("path/to/series.csv")` (see `data/README.md`).
- **Up-to-date NOAA Mauna Loa CO₂ (1958–present):** `sr_bo.datasets.fetch_noaa_mauna_loa()` (complementing Carl Rasmussen's climate note [`onepointfive.html`](https://mlg.eng.cam.ac.uk/carl/climate/onepointfive.html)).

---

## Background Tutorials & Earlier Work

1. **`sr_bo_tutorial1/`**: SR inside BO (*SR-trend kriging* $g_{\text{SR}}(x) + \mathcal{GP}(\text{residuals})$ + tunable Expected Improvement on Forrester, Branin, and constrained Gramacy).
2. **`sr_bo_tutorial2/`**: Swapping the roles — BO (`egobox.Egor`) over a discrete SR grammar template, and evolutionary SR / expression compilation in kernel space on growing damped sine.
3. **`Aerobest25/`**: AeroBest 2025 SMT kernel tutorial (Gonel, Saves & Morlier, arXiv:2507.09694) benchmarked against a PyTorch LSTM and initial SR kernel cooking (`FirstTrySR`).
