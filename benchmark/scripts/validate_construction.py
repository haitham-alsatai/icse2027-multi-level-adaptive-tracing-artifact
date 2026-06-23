from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from mlat_bench.io import sha256_file, write_csv, write_json
from mlat_bench.schema import validate_prepared_features
from mlat_bench.splits import assert_split_integrity


REQUIRED_PUBLIC = [
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "DATA_CARD.md",
    "BENCHMARK_SPEC.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "configs/gaia.yaml",
    "configs/aiops.yaml",
    "configs/cost_profiles.yaml",
    "configs/policy_submission_schema.json",
    "docs/COMMON_SCHEMA.md",
    "docs/METRICS.md",
    "mlat_bench/simulator.py",
    "mlat_bench/metrics.py",
    "scripts/prepare_benchmark.py",
    "scripts/evaluate_actions.py",
]


def check(rows: list[dict[str, object]], name: str, passed: bool, details: str) -> None:
    rows.append({"check": name, "status": "pass" if passed else "fail", "details": details})


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    local = root / "local_artifacts"
    rows: list[dict[str, object]] = []
    missing = [path for path in REQUIRED_PUBLIC if not (root / path).exists()]
    check(rows, "required_public_files", not missing, f"missing={missing}")

    schema = json.loads((root / "configs" / "policy_submission_schema.json").read_text(encoding="utf-8"))
    check(rows, "submission_schema_json", schema.get("title") == "MLAT-Bench policy submission", schema.get("title", ""))

    forbidden = re.compile(r"(?:[A-Za-z]:\\|/mnt/|/home/|/Users/)")
    offenders = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if path.resolve() == Path(__file__).resolve():
            continue
        if not path.is_file() or any(part in {"local_artifacts", "private_actions", "__pycache__"} for part in relative.parts):
            continue
        if path.suffix.lower() not in {".md", ".py", ".json", ".yaml", ".yml", ".csv", ".toml", ".cff", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if forbidden.search(text):
            offenders.append(relative.as_posix())
    check(rows, "no_absolute_paths_in_public_files", not offenders, f"offenders={offenders}")

    track_inputs = [
        ("gaia_microservice_v1", "gaia_features.csv", "gaia_incident_splits.csv"),
        ("aiops_multimodal_v1", "aiops_features.csv", "aiops_incident_splits.csv"),
    ]
    for track_id, feature_name, split_name in track_inputs:
        features = pd.read_csv(local / "prepared_private" / feature_name)
        splits = pd.read_csv(local / "evaluator_private" / split_name)
        try:
            validate_prepared_features(features, track_id)
            valid_features = True
            feature_details = f"rows={len(features)}; entities={features.entity_id.nunique()}"
        except Exception as exc:  # pragma: no cover - diagnostic path
            valid_features = False
            feature_details = repr(exc)
        check(rows, f"{track_id}_feature_schema", valid_features, feature_details)
        try:
            assert_split_integrity(splits)
            valid_splits = True
            split_details = f"canonical={splits.case_id.nunique()}; rows={len(splits)}"
        except Exception as exc:  # pragma: no cover - diagnostic path
            valid_splits = False
            split_details = repr(exc)
        check(rows, f"{track_id}_split_integrity", valid_splits, split_details)
        check(
            rows,
            f"{track_id}_three_rotations",
            set(splits["split_rotation"]) == {0, 1, 2},
            str(sorted(splits["split_rotation"].unique().tolist())),
        )

    summary_path = root / "expected_results" / "construction_smoke_summary.csv"
    summary = pd.read_csv(summary_path)
    check(rows, "smoke_tracks", set(summary["track_id"]) == {item[0] for item in track_inputs}, f"rows={len(summary)}")
    check(rows, "smoke_level_metrics_separated", all(f"early_hit_rate_l{level}" in summary for level in (2, 3, 4)), "L2/L3/L4")
    check(rows, "smoke_cost_metrics_present", "clean_weighted_excess_cost" in summary, "primary cost present")

    release_manifest = json.loads((root / "manifests" / "release_file_manifest.json").read_text(encoding="utf-8"))
    private_in_release = [
        row["path"] for row in release_manifest["files"]
        if any(token in row["path"] for token in ("prepared_private", "evaluator_private", "private_actions"))
    ]
    check(rows, "private_rows_excluded_from_release_manifest", not private_in_release, str(private_in_release))

    validation = pd.DataFrame(rows)
    output = root / "manifests" / "step10c_construction_validation.csv"
    write_csv(output, validation)
    write_json(
        root / "manifests" / "step10c_construction_validation_manifest.json",
        {
            "checks": len(validation),
            "passed": int(validation["status"].eq("pass").sum()),
            "failed": int(validation["status"].eq("fail").sum()),
            "validation_csv_sha256": sha256_file(output),
        },
    )
    print(validation.to_string(index=False))
    if validation["status"].eq("fail").any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
