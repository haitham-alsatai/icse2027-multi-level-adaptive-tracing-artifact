from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mlat_bench.io import write_csv
from mlat_bench.metrics import evaluate_assignments


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MLAT-Bench active-level assignments")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--incidents", type=Path, required=True)
    parser.add_argument("--rotation", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    features = pd.read_csv(args.features)
    assignments = pd.read_csv(args.assignments)
    incidents = pd.read_csv(args.incidents)
    incidents = incidents[incidents["split_rotation"].eq(args.rotation)]
    case_results, summary = evaluate_assignments(features, assignments, incidents)
    write_csv(args.output / "case_results.csv", case_results)
    write_csv(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()

