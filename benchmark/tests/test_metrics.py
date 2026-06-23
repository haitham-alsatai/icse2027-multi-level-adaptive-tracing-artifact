import pandas as pd

from mlat_bench.metrics import evaluate_assignments


def test_level_thresholds_are_not_pooled() -> None:
    features = pd.DataFrame(
        {
            "row_id": ["r0", "r1", "r2"],
            "entity_id": ["s"] * 3,
            "timestamp_utc": [0, 60, 120],
        }
    )
    assignments = pd.DataFrame(
        {
            "row_id": ["r0", "r1", "r2"],
            "entity_id": ["s"] * 3,
            "timestamp_utc": [0, 60, 120],
            "active_level": [1, 2, 3],
            "policy_id": ["p"] * 3,
        }
    )
    incidents = pd.DataFrame(
        [
            {
                "track_id": "t",
                "case_id": "c",
                "natural_key_hash": "h",
                "entity_id": "s",
                "fault_type": "f",
                "onset_timestamp_utc": 60,
                "window_end_timestamp_utc": 120,
                "split": "eval",
            }
        ]
    )
    _, summary = evaluate_assignments(features, assignments, incidents)
    row = summary.iloc[0]
    assert row["early_hit_rate_l2"] == 1.0
    assert row["early_hit_rate_l3"] == 1.0
    assert row["early_hit_rate_l4"] == 0.0

