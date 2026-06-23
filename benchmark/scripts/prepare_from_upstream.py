from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate MLAT-Bench prerequisites from official upstream layouts")
    parser.add_argument("--track", choices=["gaia", "aiops"], required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["preflight", "full"], default="preflight")
    parser.add_argument("--chunk-rows", type=int, default=200_000)
    args = parser.parse_args()
    env = os.environ.copy()
    env["MLAT_SOURCE_OUTPUT"] = str(args.output.resolve())
    if args.track == "gaia":
        script = ROOT / "source_preparation" / "gaia" / "upstream_to_service_minute_reference.py"
        env["MLAT_GAIA_UPSTREAM_ROOT"] = str(args.upstream_root.resolve())
        env["MLAT_AGGREGATE_ONLY"] = "1"
        command = [sys.executable, str(script)]
    else:
        script = ROOT / "source_preparation" / "aiops" / "upstream_to_component_minute_reference.py"
        env["MLAT_AIOPS_UPSTREAM_ROOT"] = str(args.upstream_root.resolve())
        env["MLAT_AIOPS_SOURCE_MATRIX"] = str(ROOT / "source_preparation" / "aiops" / "expected_source_matrix.csv")
        command = [sys.executable, str(script), "--mode", args.mode, "--chunk-rows", str(args.chunk_rows)]
        if args.mode == "full":
            command += ["--confirm", "I_APPROVE_THE_25_GIB_CORRECTION_SCAN"]
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
