"""CLI script to collect interactive trajectory datasets and run EDA across all 7 games."""

from __future__ import annotations

import time
from src.data_analysis.eda import run_full_eda


def main() -> None:
    t0 = time.time()
    print("=== Data Layer: Collecting Multi-Policy Trajectory Datasets & Running EDA ===")
    df, details = run_full_eda(output_dir="results/eda", seed=2026)
    elapsed = time.time() - t0
    print(f"\nCompleted full EDA across 7 games in {elapsed:.1f}s.")
    print(f"Total transitions sampled: {int(df['transitions'].sum()):,}")
    print("\nSummary saved to results/eda/eda_summary.csv and results/eda/eda_details.json")


if __name__ == "__main__":
    main()
