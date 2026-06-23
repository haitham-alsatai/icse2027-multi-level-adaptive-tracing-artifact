from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .io import sha256_file, stable_frame_hash, write_csv, write_json
from .schema import validate_prepared_features
from .splits import canonicalize_incidents, grouped_stratified_rotations


GAIA_TRACK = "gaia_microservice_v1"
AIOPS_TRACK = "aiops_multimodal_v1"
GAIA_SOURCE_VERSION = "238a9e24ae0b69e7e05dff112652a3fa62db88fd"
AIOPS_SOURCE_VERSION = "788264b2d312441b450b1562db1f2efe3c41401e"
GAIA_PAIRS = {
    ("qr_expired", "mobservice1"),
    ("qr_expired", "mobservice2"),
    ("memory", "dbservice1"),
    ("memory", "dbservice2"),
    ("memory", "mobservice1"),
    ("memory", "mobservice2"),
    ("memory", "webservice1"),
    ("memory", "webservice2"),
    ("file_move", "webservice1"),
    ("file_move", "webservice2"),
}
GAIA_SPLIT_CAPS = {"qr_expired": 80, "memory": 20, "file_move": 7}


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _add_common_fields(
    frame: pd.DataFrame,
    track_id: str,
    source_version: str,
    entity_column: str,
    timestamp_column: str,
    availability_mask: str | None,
) -> pd.DataFrame:
    result = frame.copy()
    result["entity_id"] = result[entity_column].astype(str)
    result["timestamp_utc"] = pd.to_numeric(result[timestamp_column], errors="raise").astype("int64")
    result = result.sort_values(["entity_id", "timestamp_utc"], kind="mergesort").reset_index(drop=True)
    gap = result.groupby("entity_id")["timestamp_utc"].diff().ne(60)
    segment_number = gap.groupby(result["entity_id"]).cumsum().astype(int)
    result["continuity_segment_id"] = [
        f"{track_id}::{entity}::s{segment}"
        for entity, segment in zip(result["entity_id"], segment_number, strict=True)
    ]
    result["decision_index"] = result.groupby("continuity_segment_id").cumcount().astype(int)
    result["track_id"] = track_id
    result["source_version"] = source_version
    result["decision_interval_seconds"] = 60
    result["source_day"] = pd.to_datetime(result["timestamp_utc"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    if availability_mask is not None:
        result["availability_mask"] = availability_mask
    result["provenance_group_id"] = result["source_day"].map(lambda day: f"day::{_short_hash(day)}")
    result["row_id"] = [
        f"{track_id}::{_short_hash(f'{entity}|{timestamp}')}"
        for entity, timestamp in zip(result["entity_id"], result["timestamp_utc"], strict=True)
    ]
    return result


def parse_gaia_incidents(run_table: pd.DataFrame) -> pd.DataFrame:
    duration_pattern = re.compile(r"start at ([\d\-: .]+) and lasts ([\d.]+) seconds")
    move_pattern = re.compile(r"start with ([\d\-: .]+), last for ([\d.]+) seconds")
    rows: list[dict[str, object]] = []
    for row in run_table.itertuples(index=False):
        entity = str(row.service)
        message = str(row.message)
        fault = None
        timestamp = None
        duration = None
        if "[memory_anomalies]" in message:
            fault = "memory"
            match = duration_pattern.search(message)
            if match:
                timestamp = pd.to_datetime(match.group(1)).floor("min")
                duration = min(float(match.group(2)), 600.0)
        elif "file moving program" in message.lower():
            fault = "file_move"
            match = move_pattern.search(message)
            if match:
                timestamp = pd.to_datetime(match.group(1)).floor("min")
                duration = min(float(match.group(2)), 600.0)
        elif "qr code expired" in message.lower():
            fault = "qr_expired"
            match = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", message)
            if match:
                timestamp = pd.to_datetime(match.group(1)).floor("min")
                duration = 30.0
        if fault is None or timestamp is None or (fault, entity) not in GAIA_PAIRS:
            continue
        onset = int(timestamp.timestamp())
        end = int((timestamp + pd.Timedelta(seconds=duration)).ceil("min").timestamp())
        rows.append(
            {
                "case_id": f"source::{fault}::{entity}::{onset}",
                "entity_id": entity,
                "fault_type": fault,
                "onset_timestamp_utc": onset,
                "window_end_timestamp_utc": end,
                "source_end_semantics": "parsed_or_policy_approximation",
            }
        )
    return pd.DataFrame(rows)


def prepare_gaia(
    trace_file: Path,
    metric_file: Path,
    run_file: Path,
    output_dir: Path,
) -> dict[str, object]:
    trace = pd.read_csv(trace_file, parse_dates=["minute"])
    metric = pd.read_csv(metric_file, parse_dates=["minute"])
    data = trace.merge(metric, on=["service", "minute"], how="outer")
    selected_entities = sorted({entity for _, entity in GAIA_PAIRS})
    data = data[data["service"].isin(selected_entities)].copy()
    numeric = [
        "max_latency_ms", "mean_latency_ms", "error_rows", "trace_rows", "cpu", "memory",
        "trace_bytes", "metric_samples", "metric_bytes",
    ]
    for column in numeric:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in ["max_latency_ms", "mean_latency_ms", "error_rows", "trace_rows"]:
        data[column] = data[column].fillna(0)
    data["timestamp_raw"] = data["minute"].map(lambda value: int(pd.Timestamp(value).timestamp()))
    prepared = _add_common_fields(
        data, GAIA_TRACK, GAIA_SOURCE_VERSION, "service", "timestamp_raw", None
    )
    gaia_fields = {
        "L1": ["max_latency_ms", "mean_latency_ms", "error_rows"],
        "L2": ["trace_rows", "cpu", "memory"],
    }
    prepared["availability_mask"] = prepared.apply(
        lambda row: "|".join(
            f"{level}:{field}" for level, fields in gaia_fields.items()
            for field in fields if field in row.index and pd.notna(row[field])
        ), axis=1,
    )
    keep = [
        "track_id", "source_version", "row_id", "entity_id", "timestamp_utc", "decision_index",
        "continuity_segment_id", "decision_interval_seconds", "source_day", "availability_mask",
        "provenance_group_id", "max_latency_ms", "mean_latency_ms", "error_rows", "trace_rows",
        "cpu", "memory", "trace_bytes", "metric_samples", "metric_bytes",
    ]
    prepared = prepared[keep]
    validate_prepared_features(prepared, GAIA_TRACK)

    runs = pd.read_csv(run_file, usecols=["service", "message"])
    source_cases = parse_gaia_incidents(runs)
    canonical_candidates = canonicalize_incidents(
        source_cases,
        ["fault_type", "entity_id", "onset_timestamp_utc"],
        GAIA_TRACK,
    )
    selected_parts = []
    for (fault, _), group in canonical_candidates.groupby(["fault_type", "entity_id"], sort=True):
        # Preserve the paper's bounded case scope, but deduplicate before the cap.
        selected_parts.append(
            group.sort_values(["onset_timestamp_utc", "natural_key_hash"], kind="mergesort").head(
                3 * GAIA_SPLIT_CAPS[fault]
            )
        )
    canonical = pd.concat(selected_parts, ignore_index=True)
    splits = grouped_stratified_rotations(canonical, ["fault_type", "entity_id"])
    write_csv(output_dir / "prepared_private" / "gaia_features.csv", prepared)
    write_csv(output_dir / "evaluator_private" / "gaia_incident_splits.csv", splits)
    manifest = {
        "track_id": GAIA_TRACK,
        "profile_id": "strict_causal_v1",
        "feature_rows": len(prepared),
        "entities": int(prepared["entity_id"].nunique()),
        "source_incident_rows": len(source_cases),
        "canonical_candidate_incidents": len(canonical_candidates),
        "canonical_incidents": len(canonical),
        "duplicates_merged_before_selection": int(len(source_cases) - len(canonical_candidates)),
        "selection_rule": "deduplicate_then_first_3x_per_split_fault_cap_per_fault_entity",
        "split_rows": len(splits),
        "feature_schema": list(prepared.columns),
        "feature_hash": stable_frame_hash(prepared),
        "split_hash": stable_frame_hash(splits),
        "source_hashes": {
            "trace_service_minute": sha256_file(trace_file),
            "metric_service_minute": sha256_file(metric_file),
            "run_table": sha256_file(run_file),
        },
    }
    write_json(output_dir / "manifests" / "gaia_local_manifest.json", manifest)
    return manifest


def prepare_aiops(
    feature_file: Path,
    case_file: Path,
    output_dir: Path,
) -> dict[str, object]:
    data = pd.read_csv(feature_file)
    numeric = [
        "mrt", "rr", "sr", "count", "log_count", "trace_count", "trace_error_count",
        "trace_duration_mean", "trace_duration_max", "abnormal_log_count",
    ]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    prepared = _add_common_fields(
        data, AIOPS_TRACK, AIOPS_SOURCE_VERSION, "component_id", "timestamp", None
    )
    aiops_fields = {
        "L1": ["mrt", "rr", "sr", "count"],
        "L2": ["log_count", "trace_count", "trace_error_count", "abnormal_log_count"],
        "L3": ["trace_duration_mean", "trace_duration_max"],
    }
    prepared["availability_mask"] = prepared.apply(
        lambda row: "|".join(
            f"{level}:{field}" for level, fields in aiops_fields.items()
            for field in fields if field in row.index and pd.notna(row[field])
        ), axis=1,
    )
    keep = [
        "track_id", "source_version", "row_id", "entity_id", "timestamp_utc", "decision_index",
        "continuity_segment_id", "decision_interval_seconds", "source_day", "availability_mask",
        "provenance_group_id", "mrt", "rr", "sr", "count", "log_count", "trace_count",
        "trace_error_count", "trace_duration_mean", "trace_duration_max", "abnormal_log_count",
        "log_scan_complete", "trace_scan_complete", "log_coverage_status", "trace_coverage_status",
    ]
    prepared = prepared[keep]
    validate_prepared_features(prepared, AIOPS_TRACK)

    raw_cases = pd.read_csv(case_file)
    source_cases = pd.DataFrame(
        {
            "case_id": raw_cases["case_id"],
            "entity_id": raw_cases["component_id"].astype(str),
            "fault_type": raw_cases["failure_type"].astype(str),
            "onset_timestamp_utc": pd.to_numeric(raw_cases["timestamp"]).astype("int64"),
        }
    )
    source_cases["window_end_timestamp_utc"] = source_cases["onset_timestamp_utc"] + 300
    source_cases["source_end_semantics"] = "policy_window"
    canonical = canonicalize_incidents(
        source_cases,
        ["onset_timestamp_utc", "entity_id", "fault_type"],
        AIOPS_TRACK,
    )
    splits = grouped_stratified_rotations(canonical, ["fault_type", "entity_id"])
    write_csv(output_dir / "prepared_private" / "aiops_features.csv", prepared)
    write_csv(output_dir / "evaluator_private" / "aiops_incident_splits.csv", splits)
    manifest = {
        "track_id": AIOPS_TRACK,
        "profile_id": "strict_causal_v1",
        "feature_rows": len(prepared),
        "entities": int(prepared["entity_id"].nunique()),
        "source_incident_rows": len(source_cases),
        "canonical_incidents": len(canonical),
        "duplicates_merged": int(len(source_cases) - len(canonical)),
        "split_rows": len(splits),
        "feature_schema": list(prepared.columns),
        "feature_hash": stable_frame_hash(prepared),
        "split_hash": stable_frame_hash(splits),
        "source_hashes": {
            "corrected_component_minute_features": sha256_file(feature_file),
            "case_source": sha256_file(case_file),
        },
    }
    write_json(output_dir / "manifests" / "aiops_local_manifest.json", manifest)
    return manifest
