from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def incident_union_mask(features: pd.DataFrame, incidents: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=features.index)
    groups = {key: idx for key, idx in features.groupby("entity_id").groups.items()}
    for case in incidents.drop_duplicates("natural_key_hash").itertuples(index=False):
        idx = groups.get(case.entity_id)
        if idx is None:
            continue
        timestamp = features.loc[idx, "timestamp_utc"]
        selected = timestamp.between(case.onset_timestamp_utc, case.window_end_timestamp_utc)
        mask.loc[selected[selected].index] = True
    return mask


def evaluate_assignments(
    features: pd.DataFrame,
    assignments: pd.DataFrame,
    incidents: pd.DataFrame,
    evaluation_split: str = "eval",
    early_deadline_seconds: int = 60,
    weights: Mapping[int, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    weights = weights or {1: 1.0, 2: 2.0, 3: 5.0, 4: 10.0}
    merged = features[["row_id", "entity_id", "timestamp_utc"]].merge(
        assignments, on=["row_id", "entity_id", "timestamp_utc"], validate="one_to_one"
    )
    eval_cases = incidents[incidents["split"].eq(evaluation_split)].copy()
    case_rows: list[dict[str, object]] = []
    by_entity = {key: group for key, group in merged.groupby("entity_id")}
    for case in eval_cases.itertuples(index=False):
        stream = by_entity.get(case.entity_id, merged.iloc[0:0])
        window = stream[
            stream["timestamp_utc"].between(case.onset_timestamp_utc, case.window_end_timestamp_utc)
        ]
        result: dict[str, object] = {
            "track_id": case.track_id,
            "case_id": case.case_id,
            "fault_type": case.fault_type,
            "entity_id": case.entity_id,
            "onset_timestamp_utc": int(case.onset_timestamp_utc),
        }
        for threshold in (2, 3, 4):
            reached = window[window["active_level"].ge(threshold)]
            hit = not reached.empty
            first = int(reached["timestamp_utc"].min()) if hit else None
            delay = max(0, first - int(case.onset_timestamp_utc)) if first is not None else np.nan
            result[f"hit_l{threshold}"] = int(hit)
            result[f"early_l{threshold}"] = int(hit and delay <= early_deadline_seconds)
            result[f"delay_l{threshold}_seconds"] = delay
        case_rows.append(result)
    case_frame = pd.DataFrame(case_rows)

    all_incidents = incidents.drop_duplicates("natural_key_hash")
    clean_map = pd.DataFrame(
        {"row_id": features["row_id"], "is_clean": ~incident_union_mask(features, all_incidents)}
    )
    merged = merged.merge(clean_map, on="row_id", validate="one_to_one")
    clean_rows = merged[merged["is_clean"]].copy()
    summary: dict[str, object] = {
        "policy_id": assignments["policy_id"].iloc[0] if not assignments.empty else "unknown",
        "cases": len(case_frame),
        "clean_entity_units": len(clean_rows),
    }
    for threshold in (2, 3, 4):
        summary[f"hit_rate_l{threshold}"] = float(case_frame[f"hit_l{threshold}"].mean())
        summary[f"early_hit_rate_l{threshold}"] = float(case_frame[f"early_l{threshold}"].mean())
        summary[f"missed_cases_l{threshold}"] = int((1 - case_frame[f"hit_l{threshold}"]).sum())
        summary[f"median_delay_l{threshold}_seconds"] = float(
            case_frame[f"delay_l{threshold}_seconds"].median()
        )
        previous = clean_rows.groupby("entity_id")["active_level"].shift(1).fillna(1)
        entries = previous.lt(threshold) & clean_rows["active_level"].ge(threshold)
        summary[f"clean_entries_l{threshold}_per_10k"] = float(entries.sum() / max(len(clean_rows), 1) * 10000)
    for level in (1, 2, 3, 4):
        summary[f"level_{level}_units"] = int(merged["active_level"].eq(level).sum())
        summary[f"clean_level_{level}_units"] = int(clean_rows["active_level"].eq(level).sum())
    summary["level4_burden"] = summary["level_4_units"]
    summary["weighted_total_cost"] = float(merged["active_level"].map(weights).sum())
    summary["weighted_excess_cost"] = float(
        merged["active_level"].map(lambda level: weights[level] - weights[1]).sum()
    )
    summary["clean_weighted_excess_cost"] = float(
        clean_rows["active_level"].map(lambda level: weights[level] - weights[1]).sum()
    )
    return case_frame, pd.DataFrame([summary])
