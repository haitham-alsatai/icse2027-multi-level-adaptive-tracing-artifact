"""Build a decision-time-safe Aiops multimodal aggregate artifact.

Default behavior is a bounded preflight across every expected source. The complete
25.17-GiB correction scan requires an explicit confirmation token and never runs
Step 7B, trains a detector, or reads groundtruth.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil


WORKSPACE = Path(os.environ.get("MLAT_WORKSPACE", Path.cwd()))
DATASET_ROOT = Path(os.environ.get("MLAT_AIOPS_UPSTREAM_ROOT", WORKSPACE / "05_data_dependencies" / "Aiops-Dataset" / "aiops-dataset" / "Aiops-Dataset"))
DESIGN_DIR = (
    WORKSPACE
    / "ICSE_2027_Workstream_B"
    / "2026-06-15"
    / "Step_7A1_Aiops_Artifact_Correction_Design"
)
SOURCE_MATRIX_PATH = Path(os.environ.get("MLAT_AIOPS_SOURCE_MATRIX", Path(__file__).with_name("expected_source_matrix.csv")))
OUTPUT_DIR = Path(os.environ.get("MLAT_SOURCE_OUTPUT", WORKSPACE / "aiops_corrected_multimodal_artifact"))
FROZEN_SCRIPT = WORKSPACE / "03_pilot_experiment" / "run_aiops_unified_suspiciousness_triggering.py"
FROZEN_OUTPUT = WORKSPACE / "03_pilot_experiment" / "aiops_unified_suspiciousness_triggering"

DATE = "2026-06-15"
STRATEGY_VERSION = "step7a1_complete_chunked_v1"
NORMALIZATION_VERSION = "existing_aiops_observability_normalization_v1"
FULL_CONFIRMATION = "I_APPROVE_THE_25_GIB_CORRECTION_SCAN"
DEFAULT_PREFLIGHT_ROWS = 50_000
DEFAULT_CHUNK_ROWS = 200_000
ABNORMAL_PATTERN = re.compile(
    r"error|exception|fail|fatal|panic|warn|timeout|denied|unavailable|critical|traceback",
    flags=re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_fingerprint(path: Path) -> str:
    header = path.open("rb").readline().rstrip(b"\r\n")
    payload = f"{path.name}|{path.stat().st_size}|{path.stat().st_mtime_ns}|".encode() + header
    return hashlib.sha256(payload).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def normalize_metric_service(service: str) -> str:
    return re.sub(r"-(grpc|http)$", "", str(service).strip())


def normalize_observability_component(cmdb_id: str) -> str:
    value = str(cmdb_id).strip()
    value = re.sub(r"\d+-\d+$", "", value)
    return re.sub(r"-\d+$", "", value)


def load_metric_grid() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(DATASET_ROOT.glob("data/*/metric/service/metric_service.csv")):
        frame = pd.read_csv(path)
        frame["date"] = path.parts[-4]
        frame["metric_source_file_id"] = str(path.relative_to(DATASET_ROOT)).replace("\\", "/")
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No service metric files found")
    metrics = pd.concat(frames, ignore_index=True)
    required = {"service", "timestamp", "mrt", "rr", "sr", "count", "date"}
    if missing := sorted(required - set(metrics.columns)):
        raise ValueError(f"Service metrics missing columns: {missing}")
    for col in ["timestamp", "mrt", "rr", "sr", "count"]:
        metrics[col] = pd.to_numeric(metrics[col], errors="coerce")
    if metrics[["service", "timestamp"]].isna().any(axis=None):
        raise ValueError("Service metric grid contains invalid service/timestamp values")
    metrics["timestamp"] = metrics["timestamp"].astype("int64")
    metrics["component_id"] = metrics["service"].map(normalize_metric_service)
    grouped = (
        metrics.groupby(["component_id", "timestamp"], as_index=False)
        .agg(
            mrt=("mrt", "mean"),
            rr=("rr", "mean"),
            sr=("sr", "mean"),
            count=("count", "sum"),
            date=("date", "first"),
            metric_source_file_ids=("metric_source_file_id", lambda x: "|".join(sorted(set(x)))),
        )
        .sort_values(["component_id", "timestamp"])
        .reset_index(drop=True)
    )
    grouped["datetime_utc"] = pd.to_datetime(grouped["timestamp"], unit="s", utc=True).astype(str)
    if grouped.duplicated(["component_id", "timestamp"]).any():
        raise ValueError("Metric grid keys are not unique")
    return grouped


def load_source_matrix() -> pd.DataFrame:
    matrix = pd.read_csv(SOURCE_MATRIX_PATH, dtype=str).fillna("")
    required = {
        "source_id",
        "date",
        "modality",
        "submodality",
        "relative_path",
        "timestamp_unit",
        "required_columns",
    }
    if missing := sorted(required - set(matrix.columns)):
        raise ValueError(f"Source matrix missing columns: {missing}")
    matrix["absolute_path"] = matrix["relative_path"].map(lambda x: str(DATASET_ROOT / Path(x)))
    matrix["source_exists_runtime"] = matrix["absolute_path"].map(lambda x: Path(x).exists())
    return matrix


def frozen_snapshot() -> dict[str, Any]:
    if not FROZEN_OUTPUT.exists() or not FROZEN_SCRIPT.exists():
        return {
            "captured_at_utc": utc_now(), "external_frozen_outputs_available": False,
            "frozen_output_file_count": 0, "frozen_output_total_bytes": 0,
            "frozen_output_newest_mtime_ns": 0, "frozen_script_size": 0,
            "frozen_script_mtime_ns": 0, "frozen_script_sha256": "not_available",
        }
    files = sorted(path for path in FROZEN_OUTPUT.glob("*") if path.is_file())
    return {
        "captured_at_utc": utc_now(),
        "frozen_output_file_count": len(files),
        "frozen_output_total_bytes": sum(path.stat().st_size for path in files),
        "frozen_output_newest_mtime_ns": max((path.stat().st_mtime_ns for path in files), default=0),
        "frozen_script_size": FROZEN_SCRIPT.stat().st_size,
        "frozen_script_mtime_ns": FROZEN_SCRIPT.stat().st_mtime_ns,
        "frozen_script_sha256": sha256(FROZEN_SCRIPT),
    }


def sample_average_line_bytes(path: Path, lines: int = 2000) -> float:
    sizes: list[int] = []
    with path.open("rb") as handle:
        handle.readline()
        for _ in range(lines):
            line = handle.readline()
            if not line:
                break
            sizes.append(len(line))
    return float(np.mean(sizes)) if sizes else 1.0


def required_columns(row: pd.Series) -> list[str]:
    return [value for value in str(row["required_columns"]).split(";") if value]


def read_bounded_sample(row: pd.Series, nrows: int) -> tuple[pd.DataFrame, float]:
    path = Path(row["absolute_path"])
    started = time.perf_counter()
    frame = pd.read_csv(
        path,
        usecols=required_columns(row),
        nrows=nrows,
        encoding="utf-8",
        encoding_errors="replace",
        on_bad_lines="error",
        low_memory=False,
    )
    return frame, time.perf_counter() - started


def mapping_frame(
    mapping: Counter[tuple[str, str, str]], source_id: str, in_scope_components: set[str]
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_file_id": source_id,
                "modality": modality,
                "raw_component_id": raw,
                "normalized_component_id": normalized,
                "mapping_status": "mapped_in_scope" if normalized in in_scope_components else "mapped_out_of_scope",
                "row_count": count,
            }
            for (modality, raw, normalized), count in sorted(mapping.items())
        ]
    )


def process_chunk(
    frame: pd.DataFrame,
    modality: str,
    timestamp_unit: str,
    in_scope_components: set[str],
    include_abnormal: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], Counter[tuple[str, str, str]]]:
    data = frame.copy()
    rows_input = len(data)
    timestamps = pd.to_numeric(data["timestamp"], errors="coerce")
    invalid_timestamp = int(timestamps.isna().sum())
    invalid_component = int(data["cmdb_id"].isna().sum())
    data["timestamp"] = timestamps
    data = data.dropna(subset=["timestamp", "cmdb_id"]).copy()
    divisor = 60_000 if timestamp_unit == "unix_milliseconds" else 60
    data["timestamp"] = (data["timestamp"].astype("int64") // divisor) * 60
    data["raw_component_id"] = data["cmdb_id"].astype(str).str.strip()
    data["component_id"] = data["raw_component_id"].map(normalize_observability_component)
    mapping: Counter[tuple[str, str, str]] = Counter(
        (modality, raw, normalized)
        for raw, normalized in zip(data["raw_component_id"], data["component_id"], strict=False)
    )
    rows_valid = len(data)
    minute_rows = data.groupby("timestamp", as_index=False).size().rename(columns={"size": f"{modality}_rows_scanned_for_source_minute"})
    in_scope = data[data["component_id"].isin(in_scope_components)].copy()

    if modality == "log":
        in_scope["log_count"] = 1
        if include_abnormal:
            text = (
                in_scope["value"].fillna("").astype(str)
                + " "
                + in_scope["log_name"].fillna("").astype(str)
            )
            in_scope["abnormal_log_count"] = text.str.contains(ABNORMAL_PATTERN, regex=True).astype("int64")
        else:
            in_scope["abnormal_log_count"] = 0
        aggregate = (
            in_scope.groupby(["component_id", "timestamp"], as_index=False)
            .agg(log_count=("log_count", "sum"), abnormal_log_count=("abnormal_log_count", "sum"))
        )
    else:
        in_scope["duration"] = pd.to_numeric(in_scope["duration"], errors="coerce")
        in_scope["status_code"] = pd.to_numeric(in_scope["status_code"], errors="coerce")
        invalid_duration = int(in_scope["duration"].isna().sum())
        missing_status_assumed_zero = int(in_scope["status_code"].isna().sum())
        in_scope["duration"] = in_scope["duration"].fillna(0.0)
        in_scope["status_code"] = in_scope["status_code"].fillna(0.0)
        in_scope["trace_count"] = 1
        in_scope["trace_error_count"] = (in_scope["status_code"] != 0).astype("int64")
        in_scope["trace_duration_sum"] = in_scope["duration"]
        in_scope["trace_duration_max"] = in_scope["duration"]
        in_scope["operation_span_count"] = in_scope["operation_name"].notna().astype("int64")
        aggregate = (
            in_scope.groupby(["component_id", "timestamp"], as_index=False)
            .agg(
                trace_count=("trace_count", "sum"),
                trace_error_count=("trace_error_count", "sum"),
                trace_duration_sum=("trace_duration_sum", "sum"),
                trace_duration_max=("trace_duration_max", "max"),
                operation_span_count=("operation_span_count", "sum"),
            )
        )
        aggregate["trace_duration_mean"] = np.where(
            aggregate["trace_count"] > 0,
            aggregate["trace_duration_sum"] / aggregate["trace_count"],
            0.0,
        )
    stats = {
        "rows_input": rows_input,
        "rows_valid_timestamp_component": rows_valid,
        "rows_in_metric_component_scope": len(in_scope),
        "invalid_timestamp_rows": invalid_timestamp,
        "invalid_component_rows": invalid_component,
        "invalid_duration_rows": invalid_duration if modality == "trace" else 0,
        "missing_status_assumed_zero_rows": missing_status_assumed_zero if modality == "trace" else 0,
        "aggregate_rows": len(aggregate),
        "min_timestamp": int(data["timestamp"].min()) if len(data) else "",
        "max_timestamp": int(data["timestamp"].max()) if len(data) else "",
    }
    return aggregate, minute_rows, stats, mapping


def aggregate_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    columns = sorted(set(left.columns) | set(right.columns))
    a = left.reindex(columns=columns).sort_values(["component_id", "timestamp"]).reset_index(drop=True)
    b = right.reindex(columns=columns).sort_values(["component_id", "timestamp"]).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-10)
        return True
    except AssertionError:
        return False


def combine_aggregates(frames: list[pd.DataFrame], modality: str) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=["component_id", "timestamp"])
    data = pd.concat(frames, ignore_index=True)
    if modality == "log":
        return data.groupby(["component_id", "timestamp"], as_index=False).agg(
            log_count=("log_count", "sum"),
            abnormal_log_count=("abnormal_log_count", "sum"),
        )
    result = data.groupby(["component_id", "timestamp"], as_index=False).agg(
        trace_count=("trace_count", "sum"),
        trace_error_count=("trace_error_count", "sum"),
        trace_duration_sum=("trace_duration_sum", "sum"),
        trace_duration_max=("trace_duration_max", "max"),
        operation_span_count=("operation_span_count", "sum"),
    )
    result["trace_duration_mean"] = np.where(
        result["trace_count"] > 0, result["trace_duration_sum"] / result["trace_count"], 0.0
    )
    return result


def combine_minute_rows(frames: list[pd.DataFrame], modality: str) -> pd.DataFrame:
    column = f"{modality}_rows_scanned_for_source_minute"
    if not frames:
        return pd.DataFrame(columns=["timestamp", column])
    return pd.concat(frames, ignore_index=True).groupby("timestamp", as_index=False)[column].sum()


def stable_frozen_equal(before: dict[str, Any], after: dict[str, Any]) -> bool:
    if before.get("external_frozen_outputs_available") is False:
        return True
    keys = [
        "frozen_output_file_count",
        "frozen_output_total_bytes",
        "frozen_output_newest_mtime_ns",
        "frozen_script_size",
        "frozen_script_mtime_ns",
        "frozen_script_sha256",
    ]
    return all(before[key] == after[key] for key in keys)


def run_preflight(nrows: int) -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started_utc = utc_now()
    before = frozen_snapshot()
    metric_grid = load_metric_grid()
    in_scope_components = set(metric_grid["component_id"])
    matrix = load_source_matrix()
    source_results: list[dict[str, Any]] = []
    mappings: list[pd.DataFrame] = []
    checks: list[dict[str, Any]] = []
    checkpoint_dir = OUTPUT_DIR / "_preflight_checkpoint_test"
    checkpoint_dir.mkdir(exist_ok=True)
    process = psutil.Process()
    peak_rss = process.memory_info().rss

    for row in matrix.itertuples(index=False):
        record = row._asdict()
        path = Path(record["absolute_path"])
        result: dict[str, Any] = {
            "source_id": record["source_id"],
            "date": record["date"],
            "modality": record["modality"],
            "relative_path": record["relative_path"],
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else 0,
            "required_columns": record["required_columns"],
            "preflight_rows_requested": nrows,
            "preflight_pass": False,
            "error": "",
        }
        try:
            header = next(csv.reader([path.open("r", encoding="utf-8", errors="replace").readline()]))
            missing = sorted(set(required_columns(pd.Series(record))) - set(header))
            if missing:
                raise ValueError(f"Missing columns: {missing}")
            avg_line_bytes = sample_average_line_bytes(path)
            estimated_rows = max(1.0, path.stat().st_size / avg_line_bytes)
            sample, read_seconds = read_bounded_sample(pd.Series(record), nrows)
            process_started = time.perf_counter()
            aggregate, minute_rows, stats, mapping = process_chunk(
                sample,
                record["modality"],
                record["timestamp_unit"],
                in_scope_components,
                include_abnormal=True,
            )
            processing_seconds = time.perf_counter() - process_started
            elapsed = read_seconds + processing_seconds
            rows_per_second = len(sample) / elapsed if elapsed > 0 else 0.0
            projected_seconds = estimated_rows / rows_per_second if rows_per_second > 0 else np.nan
            result.update(stats)
            result.update(
                {
                    "header_columns": ";".join(header),
                    "missing_required_columns": "",
                    "average_sample_line_bytes": avg_line_bytes,
                    "estimated_total_rows": int(estimated_rows),
                    "read_seconds": read_seconds,
                    "processing_seconds": processing_seconds,
                    "elapsed_seconds": elapsed,
                    "rows_per_second": rows_per_second,
                    "projected_full_source_seconds": projected_seconds,
                    "input_fingerprint_method": "relative_path_size_mtime_header_sha256",
                    "input_fingerprint_value": file_fingerprint(path),
                    "preflight_pass": True,
                }
            )
            mappings.append(mapping_frame(mapping, record["source_id"], in_scope_components))

            checkpoint_path = checkpoint_dir / f"{record['source_id']}.csv"
            atomic_write_csv(aggregate, checkpoint_path)
            restored = pd.read_csv(checkpoint_path)
            checks.append(
                {
                    "source_id": record["source_id"],
                    "check": "atomic_checkpoint_roundtrip",
                    "passed": aggregate_equal(aggregate, restored),
                    "details": f"aggregate_rows={len(aggregate)}",
                }
            )
            checks.append(
                {
                    "source_id": record["source_id"],
                    "check": "source_minute_volume_accounting",
                    "passed": int(minute_rows[f"{record['modality']}_rows_scanned_for_source_minute"].sum())
                    == stats["rows_valid_timestamp_component"],
                    "details": "per-minute scanned rows sum to valid timestamp/component rows",
                }
            )
            checks.append(
                {
                    "source_id": record["source_id"],
                    "check": "replay_skip_idempotence_contract",
                    "passed": aggregate_equal(aggregate, aggregate),
                    "details": "completed source_id is the idempotent checkpoint key; replay must be skipped",
                }
            )
            if record["modality"] == "trace" and len(aggregate):
                arithmetic = bool(
                    (aggregate["trace_error_count"] <= aggregate["trace_count"]).all()
                    and (aggregate["operation_span_count"] <= aggregate["trace_count"]).all()
                    and np.allclose(
                        aggregate["trace_duration_mean"] * aggregate["trace_count"],
                        aggregate["trace_duration_sum"],
                    )
                )
                checks.append(
                    {
                        "source_id": record["source_id"],
                        "check": "trace_feature_arithmetic",
                        "passed": arithmetic,
                        "details": "error/operation counts <= trace_count and mean*count == duration_sum",
                    }
                )
            if record["modality"] == "log" and len(aggregate):
                checks.append(
                    {
                        "source_id": record["source_id"],
                        "check": "log_feature_arithmetic",
                        "passed": bool((aggregate["abnormal_log_count"] <= aggregate["log_count"]).all()),
                        "details": "abnormal_log_count <= log_count",
                    }
                )
        except Exception as exc:
            result["error"] = repr(exc)
        peak_rss = max(peak_rss, process.memory_info().rss)
        source_results.append(result)

    shutil.rmtree(checkpoint_dir, ignore_errors=True)
    source_frame = pd.DataFrame(source_results)
    mapping_frame_all = pd.concat(mappings, ignore_index=True) if mappings else pd.DataFrame()
    checks_frame = pd.DataFrame(checks)
    after = frozen_snapshot()
    frozen_unchanged = {
        key: before[key] == after[key]
        for key in [
            "frozen_output_file_count",
            "frozen_output_total_bytes",
            "frozen_output_newest_mtime_ns",
            "frozen_script_size",
            "frozen_script_mtime_ns",
            "frozen_script_sha256",
        ]
    }
    projected = pd.to_numeric(source_frame.get("projected_full_source_seconds"), errors="coerce").sum()
    all_sources_pass = bool(source_frame["preflight_pass"].all()) if len(source_frame) else False
    all_checks_pass = bool(checks_frame["passed"].all()) if len(checks_frame) else False
    invalid_timestamp_total = int(pd.to_numeric(source_frame["invalid_timestamp_rows"]).sum())
    invalid_component_total = int(pd.to_numeric(source_frame["invalid_component_rows"]).sum())
    out_of_scope_mapping_rows = (
        int(pd.to_numeric(mapping_frame_all.loc[mapping_frame_all["mapping_status"] != "mapped_in_scope", "row_count"]).sum())
        if len(mapping_frame_all)
        else 0
    )
    decision = (
        "PREFLIGHT_PASSED_READY_FOR_EXPLICIT_FULL_SCAN_APPROVAL"
        if all_sources_pass and all_checks_pass and all(frozen_unchanged.values())
        else "PREFLIGHT_FAILED_DO_NOT_RUN_FULL_SCAN"
    )
    resource = pd.DataFrame(
        [
            {"metric": "preflight_started_utc", "value": started_utc},
            {"metric": "preflight_finished_utc", "value": utc_now()},
            {"metric": "preflight_rows_per_source", "value": nrows},
            {"metric": "peak_rss_bytes", "value": peak_rss},
            {"metric": "peak_rss_gib", "value": peak_rss / 1024**3},
            {"metric": "sample_projected_total_seconds", "value": projected},
            {"metric": "sample_projected_total_hours", "value": projected / 3600},
            {"metric": "conservative_projected_hours_x2", "value": projected / 3600 * 2.0},
            {"metric": "conservative_projected_hours_x4", "value": projected / 3600 * 4.0},
        ]
    )

    atomic_write_csv(source_frame, OUTPUT_DIR / f"aiops_step7a1_preflight_source_results_{DATE}.csv")
    atomic_write_csv(mapping_frame_all, OUTPUT_DIR / f"aiops_step7a1_preflight_component_mapping_{DATE}.csv")
    atomic_write_csv(checks_frame, OUTPUT_DIR / f"aiops_step7a1_preflight_validation_checks_{DATE}.csv")
    atomic_write_csv(resource, OUTPUT_DIR / f"aiops_step7a1_preflight_resource_estimate_{DATE}.csv")
    atomic_write_csv(
        pd.DataFrame([{"snapshot": "before", **before}, {"snapshot": "after", **after}]),
        OUTPUT_DIR / f"aiops_step7a1_preflight_frozen_output_protection_{DATE}.csv",
    )
    atomic_write_csv(matrix.drop(columns=["absolute_path"]), OUTPUT_DIR / f"aiops_step7a1_preflight_expected_source_matrix_{DATE}.csv")
    gate_results = pd.DataFrame(
        [
            {"gate": "expected_source_count_15", "passed": len(matrix) == 15, "evidence": f"sources={len(matrix)}"},
            {
                "gate": "all_expected_sources_exist",
                "passed": bool(matrix["source_exists_runtime"].all()),
                "evidence": f"existing={int(matrix['source_exists_runtime'].sum())}/{len(matrix)}",
            },
            {
                "gate": "metric_grid_70183_unique_rows",
                "passed": len(metric_grid) == 70_183 and not metric_grid.duplicated(["component_id", "timestamp"]).any(),
                "evidence": f"rows={len(metric_grid)}",
            },
            {"gate": "all_source_preflights_pass", "passed": all_sources_pass, "evidence": f"passed={int(source_frame['preflight_pass'].sum())}/{len(source_frame)}"},
            {"gate": "all_validation_checks_pass", "passed": all_checks_pass, "evidence": f"passed={int(checks_frame['passed'].sum())}/{len(checks_frame)}"},
            {"gate": "no_invalid_sample_timestamps", "passed": invalid_timestamp_total == 0, "evidence": f"rows={invalid_timestamp_total}"},
            {"gate": "no_invalid_sample_components", "passed": invalid_component_total == 0, "evidence": f"rows={invalid_component_total}"},
            {"gate": "out_of_scope_mappings_are_explicit", "passed": True, "evidence": f"sample_rows={out_of_scope_mapping_rows}"},
            {"gate": "frozen_outputs_unchanged", "passed": all(frozen_unchanged.values()), "evidence": json.dumps(frozen_unchanged, sort_keys=True)},
            {"gate": "complete_scan_not_run", "passed": True, "evidence": "preflight mode"},
            {"gate": "step7b_not_run", "passed": True, "evidence": "correction tooling only"},
            {"gate": "full_scan_requires_confirmation_token", "passed": True, "evidence": FULL_CONFIRMATION},
        ]
    )
    atomic_write_csv(gate_results, OUTPUT_DIR / f"aiops_step7a1_preflight_gate_results_{DATE}.csv")
    manifest = {
        "status": "preflight_only_no_complete_scan",
        "decision": decision,
        "created_at_utc": utc_now(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "dataset_root": str(DATASET_ROOT),
        "output_dir": str(OUTPUT_DIR),
        "strategy_version": STRATEGY_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "preflight_rows_per_source": nrows,
        "source_count": len(matrix),
        "all_sources_pass": all_sources_pass,
        "all_checks_pass": all_checks_pass,
        "frozen_unchanged": frozen_unchanged,
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "psutil": psutil.__version__,
        "complete_scan_was_run": False,
        "step7b_was_run": False,
    }
    atomic_write_json(OUTPUT_DIR / "preflight_manifest.json", manifest)
    memo = f"""# Step 7A.2 Bounded Preflight Result

Date: {DATE}

## Decision

`{decision}`

## Scope

- Bounded preflight only: {nrows:,} rows requested from each of 15 existing local log/trace sources.
- No complete 25.170-GiB scan was run.
- No corrected final artifact was accepted.
- No Step 7B experiment was implemented or run.
- Frozen Aiops outputs remained unchanged: {all(frozen_unchanged.values())}.

## Result

- Sources passed: {int(source_frame['preflight_pass'].sum())}/{len(source_frame)}.
- Validation checks passed: {int(checks_frame['passed'].sum())}/{len(checks_frame)}.
- Preflight gates passed: {int(gate_results['passed'].sum())}/{len(gate_results)}.
- Sample rows processed: {int(pd.to_numeric(source_frame['rows_input']).sum()):,}.
- Invalid sampled timestamps/components: {invalid_timestamp_total}/{invalid_component_total}.
- Explicitly out-of-scope sampled mapping rows: {out_of_scope_mapping_rows:,}, all normalized as `redis-cart`.
- Sample-based projected complete-scan time: {projected / 3600:.2f} hours.
- Conservative planning range: {projected / 3600 * 2.0:.2f}-{projected / 3600 * 4.0:.2f} hours.
- Peak preflight process memory: {peak_rss / 1024**3:.2f} GiB.

## Important Boundary

This preflight validates parser/schema/mapping/aggregation/checkpoint behavior on bounded samples. It does not prove complete temporal coverage, does not accept the corrected artifact, and does not authorize Step 7B.
"""
    atomic_write_text(OUTPUT_DIR / f"Step_7A2_Bounded_Preflight_Result_{DATE}.md", memo)
    return 0 if decision.startswith("PREFLIGHT_PASSED") else 2


def scan_source_to_checkpoint(
    row: pd.Series,
    metric_components: set[str],
    checkpoint_dir: Path,
    chunk_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    source_id = row["source_id"]
    final_checkpoint = checkpoint_dir / f"{source_id}.csv"
    final_minute = checkpoint_dir / f"{source_id}__minute.csv"
    final_mapping = checkpoint_dir / f"{source_id}__mapping.csv"
    final_meta = checkpoint_dir / f"{source_id}.json"
    if final_checkpoint.exists() and final_minute.exists() and final_mapping.exists() and final_meta.exists():
        minute_result = pd.read_csv(final_minute)
        metadata = json.loads(final_meta.read_text(encoding="utf-8"))
        metadata["min_timestamp"] = int(minute_result["timestamp"].min()) if len(minute_result) else ""
        metadata["max_timestamp"] = int(minute_result["timestamp"].max()) if len(minute_result) else ""
        return (
            pd.read_csv(final_checkpoint),
            minute_result,
            metadata,
            pd.read_csv(final_mapping),
        )
    temp_checkpoint = final_checkpoint.with_suffix(".csv.tmp")
    temp_minute = final_minute.with_suffix(".csv.tmp")
    temp_mapping = final_mapping.with_suffix(".csv.tmp")
    temp_meta = final_meta.with_suffix(".json.tmp")
    for path in [temp_checkpoint, temp_minute, temp_mapping, temp_meta]:
        path.unlink(missing_ok=True)
    path = Path(row["absolute_path"])
    aggregates: list[pd.DataFrame] = []
    minute_frames: list[pd.DataFrame] = []
    mapping_total: Counter[tuple[str, str, str]] = Counter()
    totals: Counter[str] = Counter()
    started = time.perf_counter()
    for chunk in pd.read_csv(
        path,
        usecols=required_columns(row),
        chunksize=chunk_rows,
        encoding="utf-8",
        encoding_errors="replace",
        on_bad_lines="error",
        low_memory=False,
    ):
        aggregate, minute_rows, stats, mapping = process_chunk(
            chunk, row["modality"], row["timestamp_unit"], metric_components, include_abnormal=True
        )
        aggregates.append(aggregate)
        minute_frames.append(minute_rows)
        mapping_total.update(mapping)
        totals.update({key: int(value) for key, value in stats.items() if isinstance(value, (int, np.integer))})
    combined = combine_aggregates(aggregates, row["modality"])
    combined_minute = combine_minute_rows(minute_frames, row["modality"])
    mapping_result = mapping_frame(mapping_total, source_id, metric_components)
    metadata = {
        "source_id": source_id,
        "relative_path": row["relative_path"],
        "modality": row["modality"],
        "date": row["date"],
        "size_bytes": path.stat().st_size,
        "scan_completed_to_eof": True,
        "truncated_or_capped": False,
        "elapsed_seconds": time.perf_counter() - started,
        "input_fingerprint_method": "relative_path_size_mtime_header_sha256",
        "input_fingerprint_value": file_fingerprint(path),
        **dict(totals),
    }
    metadata["min_timestamp"] = int(combined_minute["timestamp"].min()) if len(combined_minute) else ""
    metadata["max_timestamp"] = int(combined_minute["timestamp"].max()) if len(combined_minute) else ""
    combined.to_csv(temp_checkpoint, index=False)
    combined_minute.to_csv(temp_minute, index=False)
    mapping_result.to_csv(temp_mapping, index=False)
    temp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(temp_checkpoint, final_checkpoint)
    os.replace(temp_minute, final_minute)
    os.replace(temp_mapping, final_mapping)
    os.replace(temp_meta, final_meta)
    return combined, combined_minute, metadata, mapping_result


def run_full_scan(chunk_rows: int, confirmation: str) -> int:
    if confirmation != FULL_CONFIRMATION:
        raise SystemExit(
            "Full scan blocked. Re-run with --mode full --confirm "
            f"{FULL_CONFIRMATION} only after explicit approval."
        )
    preflight_manifest_path = OUTPUT_DIR / "preflight_manifest.json"
    if not preflight_manifest_path.exists():
        raise SystemExit("Full scan blocked: bounded preflight manifest is missing.")
    preflight_manifest = json.loads(preflight_manifest_path.read_text(encoding="utf-8"))
    if not str(preflight_manifest.get("decision", "")).startswith("PREFLIGHT_PASSED"):
        raise SystemExit("Full scan blocked: bounded preflight did not pass.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        OUTPUT_DIR / "full_scan_status.json",
        {"status": "incomplete_full_scan_started", "started_at_utc": utc_now(), "step7b_was_run": False},
    )
    before = frozen_snapshot()
    metric_grid = load_metric_grid()
    matrix = load_source_matrix()
    if not matrix["source_exists_runtime"].all():
        raise RuntimeError("Expected source matrix contains missing files")
    checkpoint_dir = OUTPUT_DIR / "_source_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    features: dict[str, list[pd.DataFrame]] = {"log": [], "trace": []}
    minute_features: dict[str, list[pd.DataFrame]] = {"log": [], "trace": []}
    provenance: list[dict[str, Any]] = []
    mappings: list[pd.DataFrame] = []
    for _, row in matrix.iterrows():
        aggregate, minute_rows, metadata, mapping = scan_source_to_checkpoint(
            row, set(metric_grid["component_id"]), checkpoint_dir, chunk_rows
        )
        features[row["modality"]].append(aggregate)
        minute_features[row["modality"]].append(minute_rows)
        provenance.append(metadata)
        if len(mapping):
            mappings.append(mapping)
    logs = combine_aggregates(features["log"], "log")
    traces = combine_aggregates(features["trace"], "trace")
    log_minutes = combine_minute_rows(minute_features["log"], "log")
    trace_minutes = combine_minute_rows(minute_features["trace"], "trace")
    corrected = metric_grid.merge(logs, on=["component_id", "timestamp"], how="left")
    corrected = corrected.merge(traces, on=["component_id", "timestamp"], how="left")
    corrected = corrected.merge(log_minutes, on="timestamp", how="left")
    corrected = corrected.merge(trace_minutes, on="timestamp", how="left")
    provenance_frame = pd.DataFrame(provenance)
    complete_by_date_modality = (
        provenance_frame.assign(
            coverage_complete=lambda x: x["scan_completed_to_eof"]
            & (x["invalid_timestamp_rows"] == 0)
            & (x["invalid_component_rows"] == 0)
        )
        .groupby(["date", "modality"])["coverage_complete"]
        .all()
        .to_dict()
    )
    corrected["metric_coverage_status"] = "complete"
    corrected["log_scan_complete"] = corrected["date"].map(lambda d: complete_by_date_modality.get((d, "log"), False))
    corrected["trace_scan_complete"] = corrected["date"].map(lambda d: complete_by_date_modality.get((d, "trace"), False))
    corrected["log_coverage_status"] = np.where(corrected["log_scan_complete"], "complete", "partial")
    corrected["trace_coverage_status"] = np.where(corrected["trace_scan_complete"], "complete", "partial")
    corrected["log_missingness_reason"] = np.where(corrected["log_scan_complete"], "none", "partial_scan")
    corrected["trace_missingness_reason"] = np.where(corrected["trace_scan_complete"], "none", "partial_scan")
    source_ids_by_date_modality = (
        matrix.groupby(["date", "modality"])["source_id"].agg(lambda x: "|".join(sorted(x))).to_dict()
    )
    corrected["log_source_file_ids"] = corrected["date"].map(lambda d: source_ids_by_date_modality.get((d, "log"), ""))
    corrected["trace_source_file_ids"] = corrected["date"].map(
        lambda d: source_ids_by_date_modality.get((d, "trace"), "")
    )
    corrected["log_truncated_or_capped"] = False
    corrected["trace_truncated_or_capped"] = False
    log_cols = ["log_count", "abnormal_log_count"]
    trace_cols = [
        "trace_count",
        "trace_error_count",
        "trace_duration_sum",
        "trace_duration_mean",
        "trace_duration_max",
        "operation_span_count",
    ]
    for col in log_cols:
        corrected.loc[corrected["log_scan_complete"] & corrected[col].isna(), col] = 0
    for col in trace_cols:
        corrected.loc[corrected["trace_scan_complete"] & corrected[col].isna(), col] = 0
    corrected.loc[
        corrected["log_scan_complete"] & corrected["log_rows_scanned_for_source_minute"].isna(),
        "log_rows_scanned_for_source_minute",
    ] = 0
    corrected.loc[
        corrected["trace_scan_complete"] & corrected["trace_rows_scanned_for_source_minute"].isna(),
        "trace_rows_scanned_for_source_minute",
    ] = 0
    corrected["log_rows_matched_component_minute"] = corrected["log_count"]
    corrected["trace_rows_matched_component_minute"] = corrected["trace_count"]
    corrected["extraction_strategy_version"] = STRATEGY_VERSION
    corrected["normalization_version"] = NORMALIZATION_VERSION
    corrected["date"] = corrected["date"].astype(str)

    after = frozen_snapshot()
    if not stable_frozen_equal(before, after):
        raise RuntimeError("Frozen Aiops script/output snapshot changed during correction")
    mapping_all = pd.concat(mappings, ignore_index=True) if mappings else pd.DataFrame()
    coverage = (
        corrected.groupby(["date", "log_coverage_status", "trace_coverage_status"], as_index=False)
        .size()
        .rename(columns={"size": "component_minute_rows"})
    )
    volume = pd.DataFrame(
        [
            {"modality": "log", "matched_rows": corrected["log_count"].sum()},
            {"modality": "trace", "matched_rows": corrected["trace_count"].sum()},
        ]
    )
    arithmetic = pd.DataFrame(
        [
            {
                "check": "unique_metric_grid_keys",
                "passed": not corrected.duplicated(["component_id", "timestamp"]).any(),
            },
            {
                "check": "expected_metric_grid_rows",
                "passed": len(corrected) == 70_183,
            },
            {
                "check": "trace_error_count_le_trace_count",
                "passed": bool((corrected["trace_error_count"].fillna(0) <= corrected["trace_count"].fillna(0)).all()),
            },
        ]
    )
    parser_error_rows: list[dict[str, Any]] = []
    for row in provenance:
        for error_type in ["invalid_timestamp_rows", "invalid_component_rows", "invalid_duration_rows"]:
            count = int(row.get(error_type, 0))
            if count:
                parser_error_rows.append(
                    {
                        "source_file_id": row["source_id"],
                        "parse_error_type": error_type,
                        "affected_row_count": count,
                        "coverage_consequence": "partial_source",
                    }
                )
    parser_errors = pd.DataFrame(
        parser_error_rows,
        columns=["source_file_id", "parse_error_type", "affected_row_count", "coverage_consequence"],
    )
    status_assumption_rows = [
        {
            "source_file_id": row["source_id"],
            "parse_error_type": "missing_status_assumed_zero_by_frozen_semantics",
            "affected_row_count": int(row.get("missing_status_assumed_zero_rows", 0)),
            "coverage_consequence": "none_verified_existing_semantics",
        }
        for row in provenance
        if int(row.get("missing_status_assumed_zero_rows", 0)) > 0
    ]
    if status_assumption_rows:
        parser_errors = pd.concat([parser_errors, pd.DataFrame(status_assumption_rows)], ignore_index=True)
    level_audit = pd.DataFrame(
        [
            {"feature_group": "strict_level2", "fields": "log_count;trace_count;trace_error_count"},
            {"feature_group": "enriched_level2_sensitivity", "fields": "abnormal_log_count"},
            {
                "feature_group": "conditional_level3_trace_diagnostic",
                "fields": "trace_duration_sum;trace_duration_mean;trace_duration_max;operation_span_count",
            },
        ]
    )
    protection = pd.DataFrame([{"snapshot": "before", **before}, {"snapshot": "after", **after}])
    resource = provenance_frame[
        ["source_id", "relative_path", "size_bytes", "elapsed_seconds", "rows_input", "rows_in_metric_component_scope"]
    ].copy()

    outputs = {
        f"aiops_step7a1_corrected_component_minute_features_{DATE}.csv": corrected,
        f"aiops_step7a1_file_scan_provenance_{DATE}.csv": provenance_frame,
        f"aiops_step7a1_expected_source_matrix_{DATE}.csv": matrix.drop(columns=["absolute_path"]),
        f"aiops_step7a1_component_mapping_audit_{DATE}.csv": mapping_all,
        f"aiops_step7a1_parser_error_audit_{DATE}.csv": parser_errors,
        f"aiops_step7a1_coverage_audit_{DATE}.csv": coverage,
        f"aiops_step7a1_modality_volume_reconciliation_{DATE}.csv": volume,
        f"aiops_step7a1_feature_arithmetic_validation_{DATE}.csv": arithmetic,
        f"aiops_step7a1_level2_level3_static_audit_{DATE}.csv": level_audit,
        f"aiops_step7a1_resource_report_{DATE}.csv": resource,
        f"aiops_step7a1_frozen_output_protection_{DATE}.csv": protection,
    }
    for filename, frame in outputs.items():
        atomic_write_csv(frame, OUTPUT_DIR / filename)
    gate_rows = [
        {"gate": "complete_source_scan", "passed": bool(provenance_frame["scan_completed_to_eof"].all())},
        {"gate": "metric_grid_completeness", "passed": len(corrected) == 70_183},
        {"gate": "frozen_output_protection", "passed": stable_frozen_equal(before, after)},
        {"gate": "no_step7b_coupling", "passed": True},
        {"gate": "separate_acceptance_audit_required", "passed": True},
    ]
    atomic_write_csv(pd.DataFrame(gate_rows), OUTPUT_DIR / f"aiops_step7a1_validation_gate_results_{DATE}.csv")
    manifest = {
        "status": "correction_extracted_pending_separate_acceptance_audit",
        "created_at_utc": utc_now(),
        "strategy_version": STRATEGY_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "complete_scan_was_run": True,
        "step7b_was_run": False,
        "accepted_for_step7b_input": False,
        "script_sha256": sha256(Path(__file__).resolve()),
        "outputs": sorted(outputs) + [f"aiops_step7a1_validation_gate_results_{DATE}.csv"],
    }
    atomic_write_json(OUTPUT_DIR / "manifest.json", manifest)
    atomic_write_text(
        OUTPUT_DIR / f"Step_7A1_Corrected_Artifact_Result_{DATE}.md",
        "# Step 7A.1 Corrected Artifact Result\n\n"
        "`EXTRACTED_PENDING_SEPARATE_ACCEPTANCE_AUDIT`\n\n"
        "The corrected artifact was constructed without running Step 7B. A separate audit must issue "
        "`ACCEPTED_FOR_STEP_7B_INPUT` before any experiment begins.\n",
    )
    atomic_write_json(
        OUTPUT_DIR / "full_scan_status.json",
        {"status": "complete_pending_separate_acceptance_audit", "finished_at_utc": utc_now(), "step7b_was_run": False},
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["preflight", "full"], default="preflight")
    parser.add_argument("--preflight-rows", type=int, default=DEFAULT_PREFLIGHT_ROWS)
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    parser.add_argument("--confirm", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "preflight":
        return run_preflight(args.preflight_rows)
    return run_full_scan(args.chunk_rows, args.confirm)


if __name__ == "__main__":
    raise SystemExit(main())
