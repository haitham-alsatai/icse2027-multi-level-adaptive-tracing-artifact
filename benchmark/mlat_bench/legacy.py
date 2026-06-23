from __future__ import annotations

import pandas as pd

from .policies import Policy
from .schema import filtered_observation, validate_prepared_features
from .simulator import _validated_request


def simulate_paper_legacy(
    features: pd.DataFrame,
    track_id: str,
    policy: Policy,
    split_rotation: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compatibility semantics used before strict causal correction.

    Actions apply to the current decision unit. This profile is intentionally
    separate from the benchmark's primary next-unit task.
    """
    validate_prepared_features(features, track_id)
    assignments, actions = [], []
    for entity, stream in features.sort_values(["entity_id", "timestamp_utc"]).groupby("entity_id"):
        policy.reset(str(entity))
        active = 1
        for _, row in stream.iterrows():
            observation = filtered_observation(row, track_id, active)
            requested, score, route, reason = policy.request(observation)
            requested = _validated_request(policy.family, active, int(requested), int(getattr(policy, "max_upward_step", 1)))
            active = requested
            assignments.append({
                "track_id": track_id, "profile_id": "paper_legacy_v1", "split_rotation": split_rotation,
                "row_id": row.row_id, "entity_id": entity, "decision_index": int(row.decision_index),
                "timestamp_utc": int(row.timestamp_utc), "active_level": active,
                "modality_route": route, "policy_id": policy.policy_id,
            })
            actions.append({
                "track_id": track_id, "profile_id": "paper_legacy_v1", "split_rotation": split_rotation,
                "entity_id": entity, "decision_index": int(row.decision_index),
                "timestamp_utc": int(row.timestamp_utc), "requested_level": requested,
                "modality_route": route, "policy_score": float(score), "reason_code": reason,
            })
    return pd.DataFrame(assignments), pd.DataFrame(actions)
