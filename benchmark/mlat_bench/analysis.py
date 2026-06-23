from __future__ import annotations

import pandas as pd


def pareto_front(frame: pd.DataFrame, maximize: list[str], minimize: list[str]) -> pd.DataFrame:
    keep: list[bool] = []
    for index, row in frame.iterrows():
        dominated = False
        for other_index, other in frame.iterrows():
            if index == other_index:
                continue
            no_worse = all(other[col] >= row[col] for col in maximize) and all(
                other[col] <= row[col] for col in minimize
            )
            strictly_better = any(other[col] > row[col] for col in maximize) or any(
                other[col] < row[col] for col in minimize
            )
            if no_worse and strictly_better:
                dominated = True
                break
        keep.append(not dominated)
    result = frame.loc[keep].copy()
    result["is_pareto"] = True
    return result


def grouped_pareto_front(
    frame: pd.DataFrame,
    group_columns: list[str],
    maximize: list[str],
    minimize: list[str],
) -> pd.DataFrame:
    """Compute Pareto frontiers only inside comparable groups."""

    parts: list[pd.DataFrame] = []
    for _, group in frame.groupby(group_columns, dropna=False, sort=True):
        parts.append(pareto_front(group.reset_index(drop=True), maximize, minimize))
    if not parts:
        return frame.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)


def matched_binary(
    multi: pd.Series,
    binary_candidates: pd.DataFrame,
    match_column: str,
    secondary_columns: list[tuple[str, bool]],
) -> pd.Series:
    candidates = binary_candidates.copy()
    candidates["_distance"] = (candidates[match_column] - multi[match_column]).abs()
    sort_columns = ["_distance"] + [column for column, _ in secondary_columns] + ["policy_id"]
    ascending = [True] + [ascending for _, ascending in secondary_columns] + [True]
    return candidates.sort_values(sort_columns, ascending=ascending, kind="mergesort").iloc[0]


def matched_binary_table(frame: pd.DataFrame, match_column: str) -> pd.DataFrame:
    """Match each multi-level policy to the nearest binary policy per comparable group."""

    group_columns = ["track_id", "profile_id", "split_rotation", "cost_profile"]
    rows: list[dict[str, object]] = []
    for group_key, group in frame.groupby(group_columns, dropna=False, sort=True):
        binaries = group[group["policy_id"].str.startswith("binary_")].copy()
        multilevel = group[group["policy_id"].str.startswith("multilevel_")].copy()
        if binaries.empty or multilevel.empty:
            continue
        for _, multi in multilevel.iterrows():
            matched = matched_binary(
                multi,
                binaries,
                match_column,
                [
                    ("clean_weighted_excess_cost", True),
                    ("early_hit_rate_l4", False),
                ],
            )
            row = dict(zip(group_columns, group_key))
            row.update(
                {
                    "match_column": match_column,
                    "multi_policy_id": multi["policy_id"],
                    "matched_binary_policy_id": matched["policy_id"],
                    "multi_level4_burden": multi["level4_burden"],
                    "binary_level4_burden": matched["level4_burden"],
                    "delta_level4_burden": multi["level4_burden"] - matched["level4_burden"],
                    "multi_early_hit_rate_l2": multi["early_hit_rate_l2"],
                    "binary_early_hit_rate_l2": matched["early_hit_rate_l2"],
                    "delta_early_hit_rate_l2": multi["early_hit_rate_l2"] - matched["early_hit_rate_l2"],
                    "multi_early_hit_rate_l4": multi["early_hit_rate_l4"],
                    "binary_early_hit_rate_l4": matched["early_hit_rate_l4"],
                    "delta_early_hit_rate_l4": multi["early_hit_rate_l4"] - matched["early_hit_rate_l4"],
                    "multi_clean_weighted_excess_cost": multi["clean_weighted_excess_cost"],
                    "binary_clean_weighted_excess_cost": matched["clean_weighted_excess_cost"],
                    "delta_clean_weighted_excess_cost": multi["clean_weighted_excess_cost"]
                    - matched["clean_weighted_excess_cost"],
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)
