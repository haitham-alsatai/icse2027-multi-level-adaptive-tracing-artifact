from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .policies import Policy
from .schema import filtered_observation, validate_prepared_features


@dataclass
class EntityState:
    active_level: int = 1
    pending_level: int = 1
    previous_requested_level: int | None = None
    segment_id: str | None = None


def _validated_request(family: str, active: int, requested: int, max_upward_step: int = 1) -> int:
    if requested not in {1, 2, 3, 4}:
        raise ValueError(f"Invalid requested level: {requested}")
    if family == "binary":
        if requested not in {1, 4}:
            raise ValueError("Binary policies may request only Level 1 or Level 4")
        return requested
    if requested > active + max_upward_step:
        raise ValueError(
            f"Strict multi-level policy attempted {active}->{requested}; upward steps are limited to one"
        )
    return requested


def simulate_strict_causal(
    features: pd.DataFrame,
    track_id: str,
    policy: Policy,
    profile_id: str = "strict_causal_v1",
    split_rotation: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply each action on the next decision unit.

    The policy sees fields permitted by the level active before the decision.
    Newly unlocked fields can never affect the action that unlocked them.
    """
    validate_prepared_features(features, track_id)
    ordered = features.sort_values(["entity_id", "timestamp_utc"], kind="mergesort")
    states: dict[str, EntityState] = {}
    assignments: list[dict[str, object]] = []
    actions: list[dict[str, object]] = []

    for _, row in ordered.iterrows():
        entity = str(row["entity_id"])
        segment = str(row["continuity_segment_id"])
        state = states.setdefault(entity, EntityState())
        if state.segment_id != segment:
            state = EntityState(segment_id=segment)
            states[entity] = state
            policy.reset(entity)
        else:
            state.active_level = state.pending_level

        observation = filtered_observation(row, track_id, state.active_level)
        observation.update(
            {
                "profile_id": profile_id,
                "split_rotation": split_rotation,
                "previous_requested_level": state.previous_requested_level,
            }
        )
        requested, score, route, reason = policy.request(observation)
        requested = _validated_request(
            policy.family,
            state.active_level,
            int(requested),
            int(getattr(policy, "max_upward_step", 1)),
        )

        assignments.append(
            {
                "track_id": track_id,
                "profile_id": profile_id,
                "split_rotation": split_rotation,
                "row_id": row["row_id"],
                "entity_id": entity,
                "decision_index": int(row["decision_index"]),
                "timestamp_utc": int(row["timestamp_utc"]),
                "active_level": state.active_level,
                "modality_route": route,
                "policy_id": policy.policy_id,
            }
        )
        actions.append(
            {
                "track_id": track_id,
                "profile_id": profile_id,
                "split_rotation": split_rotation,
                "entity_id": entity,
                "decision_index": int(row["decision_index"]),
                "timestamp_utc": int(row["timestamp_utc"]),
                "requested_level": requested,
                "modality_route": route,
                "policy_score": float(score),
                "reason_code": reason,
            }
        )
        state.pending_level = requested
        state.previous_requested_level = requested
        state.segment_id = segment

    return pd.DataFrame(assignments), pd.DataFrame(actions)
