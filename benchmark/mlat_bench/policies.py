from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
import pandas as pd


class Policy(Protocol):
    policy_id: str
    family: str

    def reset(self, entity_id: str) -> None: ...

    def request(self, observation: dict[str, object]) -> tuple[int, float, str, str]: ...


@dataclass(frozen=True)
class ThresholdPolicyConfig:
    policy_id: str
    family: str
    q1: float = 0.95
    q2: float = 0.95
    q3: float = 0.95
    persistence: int = 1
    modality_aware: bool = False
    no_l2: bool = False
    no_l3: bool = False


class ThresholdPolicy:
    """Simple, transparent baseline for strict-causal construction tests."""

    def __init__(self, config: ThresholdPolicyConfig, fitted: dict[str, object]):
        self.config = config
        self.policy_id = config.policy_id
        self.family = "ablation" if config.no_l2 or config.no_l3 else config.family
        self.max_upward_step = 2 if config.no_l2 or config.no_l3 else 1
        self.fitted = fitted
        self._streak: dict[str, int] = {}

    def reset(self, entity_id: str) -> None:
        self._streak[entity_id] = 0

    def _severity(self, observation: dict[str, object], fields: list[str]) -> float:
        values: list[float] = []
        stats = self.fitted["stats"]
        for field in fields:
            if field not in observation or pd.isna(observation[field]):
                continue
            median, scale, direction = stats[field]
            raw = (float(observation[field]) - median) / scale
            values.append(max(0.0, direction * raw))
        return max(values, default=0.0)

    def request(self, observation: dict[str, object]) -> tuple[int, float, str, str]:
        track = str(observation["track_id"])
        level = int(observation["level_before"])
        entity = str(observation["entity_id"])
        fields = self.fitted["fields"]
        thresholds = self.fitted["thresholds"]

        if level == 1:
            score = self._severity(observation, fields["l1"])
            threshold = thresholds["l1"]
            target = 4 if self.family == "binary" else (3 if self.config.no_l2 else 2)
            route = "none"
        elif level == 2:
            score = self._severity(observation, fields["l2"])
            threshold = thresholds["l2"]
            target = 4 if self.config.no_l3 else 3
            if self.config.modality_aware and track == "aiops_multimodal_v1":
                log_score = self._severity(observation, ["log_count"])
                trace_score = self._severity(observation, ["trace_count", "trace_error_count"])
                route = "log" if log_score > trace_score else "trace"
            else:
                route = "both"
        else:
            level_key = "l3" if level == 3 else "l2"
            score = self._severity(observation, fields[level_key])
            threshold = thresholds[level_key]
            target = 4
            route = "both"

        self._streak[entity] = self._streak.get(entity, 0) + 1 if score >= threshold else 0
        if self._streak[entity] >= self.config.persistence:
            return target, score, route, f"{track}:{level}_threshold"
        return 1, score, "none", "below_threshold"


class EntityAwareThresholdPolicy(ThresholdPolicy):
    """Per-entity thresholds fitted only from that entity's train context."""

    def __init__(self, config: ThresholdPolicyConfig, fitted: dict[str, object], by_entity: dict[str, dict[str, object]]):
        super().__init__(config, fitted)
        self.by_entity = by_entity

    def request(self, observation: dict[str, object]) -> tuple[int, float, str, str]:
        original = self.fitted
        self.fitted = self.by_entity.get(str(observation["entity_id"]), original)
        try:
            return super().request(observation)
        finally:
            self.fitted = original


def _robust_stats(clean: pd.DataFrame, fields: list[str]) -> dict[str, tuple[float, float, float]]:
    result: dict[str, tuple[float, float, float]] = {}
    for field in fields:
        values = pd.to_numeric(clean[field], errors="coerce")
        median = float(values.median())
        scale = float(values.quantile(0.75) - values.quantile(0.25))
        if not np.isfinite(scale) or scale <= 0:
            scale = float(values.std())
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        direction = -1.0 if field in {"rr", "sr"} else 1.0
        result[field] = (median, scale, direction)
    return result


def fit_threshold_policy(
    features: pd.DataFrame,
    train_clean_mask: pd.Series,
    track_id: str,
    config: ThresholdPolicyConfig,
) -> dict[str, object]:
    fields = (
        {
            "l1": ["max_latency_ms", "mean_latency_ms", "error_rows"],
            "l2": ["trace_rows", "cpu", "memory"],
            "l3": ["trace_rows", "cpu", "memory"],
        }
        if track_id == "gaia_microservice_v1"
        else {
            "l1": ["mrt", "rr", "sr", "count"],
            "l2": ["log_count", "trace_count", "trace_error_count"],
            "l3": ["trace_duration_mean", "trace_duration_max"],
        }
    )
    all_fields = sorted({field for family in fields.values() for field in family})
    clean = features.loc[train_clean_mask, all_fields]
    if clean.empty:
        raise ValueError("No train-clean rows are available for fitting")
    stats = _robust_stats(clean, all_fields)

    def scores(field_list: list[str]) -> pd.Series:
        parts = []
        for field in field_list:
            median, scale, direction = stats[field]
            parts.append((direction * (clean[field] - median) / scale).clip(lower=0))
        return pd.concat(parts, axis=1).max(axis=1)

    fitted = {
        "policy": asdict(config),
        "track_id": track_id,
        "fields": fields,
        "stats": stats,
        "thresholds": {
            "l1": float(scores(fields["l1"]).quantile(config.q1)),
            "l2": float(scores(fields["l2"]).quantile(config.q2)),
            "l3": float(scores(fields["l3"]).quantile(config.q3)),
        },
    }
    return fitted


def fit_entity_threshold_policy(
    features: pd.DataFrame,
    train_clean_mask: pd.Series,
    track_id: str,
    config: ThresholdPolicyConfig,
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    global_fit = fit_threshold_policy(features, train_clean_mask, track_id, config)
    fits: dict[str, dict[str, object]] = {}
    for entity, indices in features.groupby("entity_id").groups.items():
        local_mask = train_clean_mask & features.index.isin(indices)
        if int(local_mask.sum()) >= 30:
            fits[str(entity)] = fit_threshold_policy(features, local_mask, track_id, config)
    return global_fit, fits


class AlwaysLevelPolicy:
    def __init__(self, requested_level: int):
        self.requested_level = requested_level
        self.family = "binary" if requested_level == 4 else "sanity"
        self.policy_id = f"always_l{requested_level}"

    def reset(self, entity_id: str) -> None:
        return None

    def request(self, observation: dict[str, object]) -> tuple[int, float, str, str]:
        return self.requested_level, 0.0, "both" if self.requested_level > 1 else "none", "fixed"
