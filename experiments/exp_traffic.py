"""Airline Passenger Traffic (TSDL / AeroBest 2025) Kernel Cooking experiment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from run_benchmark import RESULTS_DIR, run_single_case

if __name__ == "__main__":
    rows, archive = run_single_case(
        "traffic", backend="smt", budget=18, n_start=3, seed=42
    )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "exp_traffic_summary.csv", index=False)
    print("\nMAP-Elites Archive (Traffic):")
    print(archive.to_string(index=False))
