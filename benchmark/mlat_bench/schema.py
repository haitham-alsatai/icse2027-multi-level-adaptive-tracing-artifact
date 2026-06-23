from __future__ import annotations

import json
import pandas as pd


COMMON_FEATURE_COLUMNS = [
    "track_id",
    "source_version",
    "row_id",
    "entity_id",
    "timestamp_utc",
    "decision_index",
    "continuity_segment_id",
    "decision_interval_seconds",
    "source_day",
    "availability_mask",
    "provenance_group_id",
]

LEVEL_FIELDS = {
    "gaia_microservice_v1": {
        1: ["max_latency_ms", "mean_latency_ms", "error_rows"],
        2: ["trace_rows", "cpu", "memory"],
        3: [],
        4: [],
    },
    "aiops_multimodal_v1": {
        1: ["mrt", "rr", "sr", "count"],
        2: ["log_count", "trace_count", "trace_error_count"],
        3: ["trace_duration_mean", "trace_duration_max"],
        4: [],
    },
}

EVALUATOR_ONLY_COLUMNS = {
    "case_id",
    "fault_type",
    "onset_timestamp_utc",
    "window_end_timestamp_utc",
    "split",
    "split_rotation",
    "is_fault",
    "is_clean",
}


def validate_prepared_features(frame: pd.DataFrame, track_id: str) -> None:
    missing = set(COMMON_FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing common feature columns: {sorted(missing)}")
    expected = {field for fields in LEVEL_FIELDS[track_id].values() for field in fields}
    missing_features = expected - set(frame.columns)
    if missing_features:
        raise ValueError(f"Missing track features: {sorted(missing_features)}")
    if EVALUATOR_ONLY_COLUMNS.intersection(frame.columns):
        leaked = sorted(EVALUATOR_ONLY_COLUMNS.intersection(frame.columns))
        raise ValueError(f"Evaluator-only columns leaked into features: {leaked}")
    if frame["row_id"].duplicated().any():
        raise ValueError("row_id must be unique")
    if frame.duplicated(["entity_id", "timestamp_utc"]).any():
        raise ValueError("entity/timestamp rows must be unique")


def filtered_observation(row: pd.Series, track_id: str, level_before: int) -> dict[str, object]:
    visible = set(COMMON_FEATURE_COLUMNS)
    for level in range(1, level_before + 1):
        visible.update(LEVEL_FIELDS[track_id][level])
    observation = {
        name: row[name]
        for name in visible
        if name in row.index and not pd.isna(row[name])
    }
    observation["level_before"] = int(level_before)
    observation["feature_availability"] = {
        level: {
            field: bool(field in observation)
            for field in LEVEL_FIELDS[track_id][level]
        }
        for level in range(1, 5)
    }
    observation["available_fields"] = sorted(
        field for level in range(1, 5) for field in LEVEL_FIELDS[track_id][level]
        if field in observation
    )
    leaked = EVALUATOR_ONLY_COLUMNS.intersection(observation)
    if leaked:
        raise AssertionError(f"Filtered observation leaked evaluator fields: {sorted(leaked)}")
    return observation
