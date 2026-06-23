from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import jsonschema

from mlat_bench.submission import validate_submission


def fixtures(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    schema = Path(__file__).resolve().parents[1] / "configs" / "policy_submission_schema.json"
    features = tmp_path / "features.csv"
    pd.DataFrame([
        {"track_id": "gaia_microservice_v1", "entity_id": "s", "decision_index": 0, "timestamp_utc": 60},
        {"track_id": "gaia_microservice_v1", "entity_id": "s", "decision_index": 1, "timestamp_utc": 120},
    ]).to_csv(features, index=False)
    payload = {
        "manifest": {
            "submission_schema_version": "0.1.0", "policy_id": "p", "policy_version": "1",
            "policy_family": "multi_level", "track_id": "gaia_microservice_v1",
            "profile_id": "strict_causal_v1", "split_rotation": 0,
            "fit_regime": "no_fit", "random_seeds": [1],
        },
        "actions": [
            {"track_id": "gaia_microservice_v1", "profile_id": "strict_causal_v1", "split_rotation": 0,
             "entity_id": "s", "decision_index": 0, "timestamp_utc": 60, "requested_level": 1},
            {"track_id": "gaia_microservice_v1", "profile_id": "strict_causal_v1", "split_rotation": 0,
             "entity_id": "s", "decision_index": 1, "timestamp_utc": 120, "requested_level": 2},
        ],
    }
    submission = tmp_path / "submission.json"
    submission.write_text(json.dumps(payload), encoding="utf-8")
    return submission, schema, features, payload


def test_valid_submission(tmp_path: Path) -> None:
    submission, schema, features, _ = fixtures(tmp_path)
    assert validate_submission(submission, schema, features)["status"] == "valid"


@pytest.mark.parametrize("mutation", ["mismatch", "duplicate", "incomplete", "jump"])
def test_invalid_submission(tmp_path: Path, mutation: str) -> None:
    submission, schema, features, payload = fixtures(tmp_path)
    if mutation == "mismatch": payload["actions"][0]["track_id"] = "aiops_multimodal_v1"
    elif mutation == "duplicate": payload["actions"][1] = dict(payload["actions"][0])
    elif mutation == "incomplete": payload["actions"].pop()
    else: payload["actions"][1]["requested_level"] = 4
    submission.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((ValueError, jsonschema.ValidationError)):
        validate_submission(submission, schema, features)
