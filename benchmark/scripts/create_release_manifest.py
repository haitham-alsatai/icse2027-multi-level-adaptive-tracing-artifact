from __future__ import annotations

import json
from pathlib import Path

from mlat_bench.io import sha256_file, write_json


EXCLUDED_PARTS = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "anonymous_release",
    "anonymous_release_final",
    "build",
    "dist",
    "mlat_bench.egg-info",
    "local_artifacts",
    "private_actions",
    "prepared_private",
    "evaluator_private",
    "release",
    "revalidation",
}
EXCLUDED_NAMES = {
    "aiops_paper_acceptance_reference.py",
    "aiops_paper_legacy_reference.py",
    "gaia_paper_legacy_reference.py",
    "gaia_paper_metric_correction_reference.py",
}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / "manifests" / "release_file_manifest.json"
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root)
        if (
            path == manifest_path
            or path.name in EXCLUDED_NAMES
            or any(part in EXCLUDED_PARTS for part in relative.parts)
        ):
            continue
        rows.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    write_json(
        manifest_path,
        {
            "benchmark": "MLAT-Bench",
            "version": "0.3.0-rc3",
            "release_mode": "regenerable_core",
            "file_count": len(rows),
            "files": rows,
        },
    )
    print(json.dumps({"file_count": len(rows), "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
