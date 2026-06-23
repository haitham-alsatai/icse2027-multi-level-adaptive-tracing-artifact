from __future__ import annotations

import argparse
from pathlib import Path

from mlat_bench.benchmark import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete MLAT-Bench baseline inventory")
    parser.add_argument("--local-artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rotations", default="0,1,2")
    parser.add_argument("--quantiles", default="0.90,0.95,0.99")
    parser.add_argument("--persistences", default="1,2")
    parser.add_argument("--profile", choices=["strict_causal_v1", "paper_legacy_v1"], default="strict_causal_v1")
    args = parser.parse_args()
    run_benchmark(args.local_artifacts, args.output, [int(x) for x in args.rotations.split(",")], [float(x) for x in args.quantiles.split(",")], [int(x) for x in args.persistences.split(",")], args.profile)


if __name__ == "__main__":
    main()
