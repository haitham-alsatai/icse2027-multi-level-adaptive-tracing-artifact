from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pandas as pd


KEY = ["entity_id", "decision_index", "timestamp_utc"]


def validate_submission(
    submission_path: Path,
    schema_path: Path,
    expected_features: Path,
) -> dict[str, object]:
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(submission)
    manifest = submission["manifest"]
    actions = pd.DataFrame(submission["actions"])
    features = pd.read_csv(expected_features, usecols=KEY + ["track_id"])

    for field in ("track_id", "profile_id", "split_rotation"):
        if not actions[field].eq(manifest[field]).all():
            raise ValueError(f"manifest/action {field} mismatch")
    if actions.duplicated(KEY).any():
        raise ValueError("duplicate action key")
    expected = features[KEY].sort_values(KEY).reset_index(drop=True)
    submitted = actions[KEY].sort_values(KEY).reset_index(drop=True)
    if len(expected) != len(submitted) or not expected.equals(submitted):
        raise ValueError("actions must cover the exact track decision grid")
    if not features["track_id"].eq(manifest["track_id"]).all():
        raise ValueError("submission track does not match expected feature track")

    family = manifest["policy_family"]
    if family == "binary" and not actions["requested_level"].isin([1, 4]).all():
        raise ValueError("binary submissions may request only Levels 1 and 4")
    if family in {"multi_level", "multi_level_modality"}:
        ordered = actions.sort_values(KEY)
        prior = ordered.groupby("entity_id")["requested_level"].shift(1).fillna(1)
        if ((ordered["requested_level"] - prior) > 1).any():
            raise ValueError("multi-level submissions may increase by at most one level per unit")
    return {
        "status": "valid",
        "policy_id": manifest["policy_id"],
        "track_id": manifest["track_id"],
        "profile_id": manifest["profile_id"],
        "actions": len(actions),
    }
