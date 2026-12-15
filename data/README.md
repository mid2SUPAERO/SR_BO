# Benchmark Datasets (`data/`)

All core benchmark datasets are stored here in lightweight, self-contained CSV format so every experiment runs **100% offline and reproducibly** without downloading external archives.

| File | Benchmark Case | Size | Origin & Provenance |
| :--- | :--- | :---: | :--- |
| `mauna_loa_co2.csv` | **Mauna Loa CO₂** (1958–2002) | 521 monthly points | Keeling / NOAA Mauna Loa Observatory (OpenML `data_id=41187`, Rasmussen & Williams 2006 §5.4.3, Gonel et al. AeroBest 2025). |
| `airline_traffic.csv` | **Airline Passenger Traffic** (1949–1960) | 144 monthly points | Box, Jenkins & Reinsel Series G / TSDL (`AirPassengers`), benchmarked in Duvenaud et al. (2013) and Gonel et al. (AeroBest 2025). |
| `damped_flutter.csv` | **Analytical Damped & Growing Flutter** | 60 points (40 train `[0,5]`, 20 extrap `[5.15,8]`) | Synthetic aeroelastic flutter dynamics: decaying oscillation $e^{-0.35t}\sin(2\pi t)+\varepsilon$ and growing flutter instability $e^{+0.4t}\sin(2\pi t)+\varepsilon$ (`sr_bo_tutorial2`). |
| `hale_gust_response.csv` | **HALE Wing Aeroelastic Gust Response** | 1,125 time steps (3 wing stations) | Extracted from `HALE_50_2st2m_unitloads_tr.pickle` (`mcolombo1980/GNNDataset`, AIAA 2023-2570): vertical displacement (channel 10) at inboard (`node 1`), mid-span (`node 4`), and wing-tip (`node 8`) across episodes 0–2 (`SMT_Kernel_Hale.ipynb`). |
| `sinc_1d.csv` | **Cardinal Sine (`sinc`)** | 41 train / 200 test | Analytic validation case from Gonel, Saves & Morlier (AeroBest 2025, Eq. 19). |
| `legacy/` | Original reference attachments | — | `co2.dat`, `stl_co2.csv`, `AirPassengers.html` archived from the project email exchange. |

## Additional External Data Hooks

1. **Up-to-date NOAA Mauna Loa CO₂ & Carl Rasmussen's CO₂–Temperature analysis:**
   - Monthly Mauna Loa CO₂ (1958–present): `https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv`
   - Carl Rasmussen's climate note (*When will we reach long term average +1.5°C?*): `https://mlg.eng.cam.ac.uk/carl/climate/onepointfive.html`
   - Helper in `src/sr_bo/datasets.py`: `fetch_noaa_mauna_loa()`.
2. **Time Series Data Library (TSDL — 648 classic series, including additional road/internet traffic series):**
   - Official R package: `https://github.com/FinYang/tsdl` (`https://pkg.yangzhuoranyang.com/tsdl/`).
   - Export any TSDL series to CSV from R and load directly via `sr_bo.datasets.load_tsdl_csv(path)`:
     ```r
     # remotes::install_github("FinYang/tsdl")
     library(tsdl)
     traffic_sub <- subset(tsdl, description = "traffic")
     # Export series k to CSV (columns: t, y)
     s <- traffic_sub[[1]]
     write.csv(data.frame(t = as.numeric(time(s)), y = as.numeric(s)), "data/tsdl_traffic.csv", row.names = FALSE)
     ```
3. **Full HALE Aeroelastic Pickle (37.6 MB, gitignored):**
   - Source: `https://github.com/mcolombo1980/GNNDataset` (`HALE_50_2st2m_unitloads_tr.zip`).
   - Place locally in `data/raw/HALE_50_2st2m_unitloads_tr.pickle` if additional gust episodes beyond `hale_gust_response.csv` are needed.
