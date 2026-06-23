from __future__ import annotations

import pandas as pd

from .metrics import incident_union_mask


def train_context_mask(
    features: pd.DataFrame,
    incidents_for_rotation: pd.DataFrame,
    lookback_seconds: int = 3600,
) -> pd.Series:
    """Select only pre-onset contexts attached to training incidents.

    This avoids the legacy practice of fitting normalization or quantiles from
    the full tune/evaluation timeline. All known incident windows are excluded.
    """
    selected = pd.Series(False, index=features.index)
    train_cases = incidents_for_rotation[incidents_for_rotation["split"].eq("train")]
    groups = {key: idx for key, idx in features.groupby("entity_id").groups.items()}
    for case in train_cases.itertuples(index=False):
        idx = groups.get(case.entity_id)
        if idx is None:
            continue
        timestamps = features.loc[idx, "timestamp_utc"]
        start = int(case.onset_timestamp_utc) - lookback_seconds
        end = int(case.onset_timestamp_utc) - 1
        local = timestamps.between(start, end)
        selected.loc[local[local].index] = True
    selected &= ~incident_union_mask(features, incidents_for_rotation)
    if not selected.any():
        raise ValueError("No train-only pre-onset context rows were selected")
    return selected

