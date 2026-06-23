from __future__ import annotations

import hashlib

import pandas as pd


SPLIT_ORDER = ("train", "tune", "eval")


def natural_key_hash(values: tuple[object, ...]) -> str:
    canonical = "|".join(str(value) for value in values)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def canonicalize_incidents(
    cases: pd.DataFrame,
    natural_key_columns: list[str],
    track_id: str,
) -> pd.DataFrame:
    """Merge duplicate source incidents before assigning any split."""
    missing = sorted(set(natural_key_columns) - set(cases.columns))
    if missing:
        raise ValueError(f"Missing natural-key columns: {missing}")

    ordered = cases.sort_values(natural_key_columns + ["case_id"], kind="mergesort").copy()
    grouped = ordered.groupby(natural_key_columns, dropna=False, sort=True)
    rows: list[dict[str, object]] = []
    for key, group in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        first = group.iloc[0].to_dict()
        digest = natural_key_hash(tuple(key_tuple))
        first["track_id"] = track_id
        first["case_id"] = f"{track_id}::{digest[:16]}"
        first["natural_key_hash"] = digest
        first["duplicate_source_count"] = int(len(group))
        rows.append(first)
    result = pd.DataFrame(rows)
    return result.sort_values(natural_key_columns, kind="mergesort").reset_index(drop=True)


def grouped_stratified_rotations(
    canonical_cases: pd.DataFrame,
    stratum_columns: list[str],
    rotations: tuple[int, ...] = (0, 1, 2),
) -> pd.DataFrame:
    """Create deterministic grouped train/tune/eval rotations.

    Cases are ordered by natural-key hash inside each stratum. Each case moves
    through every split over the three rotations when the stratum has at least
    three cases. Sparse strata are folded into a shared low-count stratum.
    """
    cases = canonical_cases.copy()
    if cases["natural_key_hash"].duplicated().any():
        raise ValueError("Canonical cases still contain duplicate natural keys")

    raw = cases[stratum_columns].astype(str).agg("::".join, axis=1)
    counts = raw.value_counts()
    cases["split_stratum"] = raw.where(raw.map(counts).ge(3), "low_count_strata")
    outputs: list[pd.DataFrame] = []
    for rotation in rotations:
        current = cases.copy()
        current["split_rotation"] = rotation
        current["split"] = ""
        for _, group in current.groupby("split_stratum", sort=True):
            ordered = group.sort_values("natural_key_hash", kind="mergesort")
            labels = [SPLIT_ORDER[(index + rotation) % 3] for index in range(len(ordered))]
            current.loc[ordered.index, "split"] = labels
        outputs.append(current)
    result = pd.concat(outputs, ignore_index=True)
    assert_split_integrity(result)
    return result.sort_values(
        ["split_rotation", "split", "split_stratum", "natural_key_hash"], kind="mergesort"
    ).reset_index(drop=True)


def assert_split_integrity(splits: pd.DataFrame) -> None:
    required = {"split_rotation", "split", "case_id", "natural_key_hash"}
    missing = required - set(splits.columns)
    if missing:
        raise ValueError(f"Split table is missing columns: {sorted(missing)}")
    if not set(splits["split"]).issubset(SPLIT_ORDER):
        raise ValueError("Unknown split label")
    for rotation, group in splits.groupby("split_rotation"):
        for key in ("case_id", "natural_key_hash"):
            memberships = group.groupby(key)["split"].nunique()
            if memberships.gt(1).any():
                bad = memberships[memberships.gt(1)].index[:5].tolist()
                raise ValueError(f"Rotation {rotation} has cross-split {key} overlap: {bad}")
        if group["case_id"].duplicated().any():
            raise ValueError(f"Rotation {rotation} contains duplicated canonical cases")

