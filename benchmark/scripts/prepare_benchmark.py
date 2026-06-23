from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlat_bench.preparation import prepare_aiops, prepare_gaia


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Prepare private MLAT-Bench artifacts")
    result.add_argument("--track", choices=["gaia", "aiops", "both"], default="both")
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--gaia-trace", type=Path)
    result.add_argument("--gaia-metric", type=Path)
    result.add_argument("--gaia-runs", type=Path)
    result.add_argument("--aiops-features", type=Path)
    result.add_argument("--aiops-cases", type=Path)
    return result


def require(paths: list[Path | None], names: list[str]) -> list[Path]:
    missing = [name for path, name in zip(paths, names, strict=True) if path is None]
    if missing:
        raise SystemExit(f"Missing required arguments: {', '.join(missing)}")
    return [path for path in paths if path is not None]


def main() -> None:
    args = parser().parse_args()
    manifests = []
    if args.track in {"gaia", "both"}:
        trace, metric, runs = require(
            [args.gaia_trace, args.gaia_metric, args.gaia_runs],
            ["--gaia-trace", "--gaia-metric", "--gaia-runs"],
        )
        manifests.append(prepare_gaia(trace, metric, runs, args.output))
    if args.track in {"aiops", "both"}:
        features, cases = require(
            [args.aiops_features, args.aiops_cases],
            ["--aiops-features", "--aiops-cases"],
        )
        manifests.append(prepare_aiops(features, cases, args.output))
    print(json.dumps(manifests, indent=2))


if __name__ == "__main__":
    main()

