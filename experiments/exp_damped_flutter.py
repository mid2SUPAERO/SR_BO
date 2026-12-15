"""Aeroelastic Flutter benchmarks: analytical damped/growing flutter + real HALE wing gust response."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from run_benchmark import RESULTS_DIR, run_single_case

if __name__ == "__main__":
    all_rows = []
    for case_name, backend in [
        ("damped_flutter_damped", "sklearn"),
        ("damped_flutter_growth", "sklearn"),
        ("hale_ringdown", "sklearn"),
        ("hale_gust", "smt"),
    ]:
        rows, archive = run_single_case(
            case_name, backend=backend, budget=18, n_start=3, seed=42
        )
        all_rows.extend(rows)
        print(f"\nMAP-Elites Archive ({case_name}):")
        print(archive.to_string(index=False))
    pd.DataFrame(all_rows).to_csv(
        RESULTS_DIR / "exp_damped_flutter_summary.csv", index=False
    )
