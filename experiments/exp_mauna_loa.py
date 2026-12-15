"""Mauna Loa CO2 Kernel Cooking experiment (SMT weighted trees + Spectral Mixture + MAP-Elites)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from run_benchmark import RESULTS_DIR, run_single_case

if __name__ == "__main__":
    rows, archive = run_single_case(
        "mauna_loa", backend="smt", budget=18, n_start=3, seed=42
    )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "exp_mauna_loa_summary.csv", index=False)
    print("\nMAP-Elites Archive (Mauna Loa):")
    print(archive.to_string(index=False))
