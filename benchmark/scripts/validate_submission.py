from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlat_bench.submission import validate_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an MLAT-Bench policy submission")
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "mlat_bench" / "resources" / "policy_submission_schema.json",
    )
    args = parser.parse_args()
    print(json.dumps(validate_submission(args.submission, args.schema, args.features), indent=2))


if __name__ == "__main__":
    main()
