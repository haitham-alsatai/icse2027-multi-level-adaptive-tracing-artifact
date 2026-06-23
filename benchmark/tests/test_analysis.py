import pandas as pd
import pytest

from mlat_bench.analysis import grouped_pareto_front, matched_binary, matched_binary_table, pareto_front


def test_pareto_front() -> None:
    frame = pd.DataFrame(
        [
            {"policy_id": "a", "early": 0.8, "cost": 10},
            {"policy_id": "b", "early": 0.7, "cost": 12},
            {"policy_id": "c", "early": 0.6, "cost": 5},
        ]
    )
    result = pareto_front(frame, ["early"], ["cost"])
    assert set(result["policy_id"]) == {"a", "c"}


def test_matched_binary_uses_stable_ties() -> None:
    multi = pd.Series({"level4_burden": 10})
    binaries = pd.DataFrame(
        [
            {"policy_id": "b", "level4_burden": 9, "cost": 5},
            {"policy_id": "a", "level4_burden": 11, "cost": 5},
        ]
    )
    result = matched_binary(multi, binaries, "level4_burden", [("cost", True)])
    assert result["policy_id"] == "a"


def test_grouped_pareto_does_not_mix_tracks() -> None:
    frame = pd.DataFrame(
        [
            {"track_id": "gaia", "profile_id": "p", "split_rotation": 0, "cost_profile": "c", "policy_id": "gaia_a", "early": 0.8, "cost": 100},
            {"track_id": "gaia", "profile_id": "p", "split_rotation": 0, "cost_profile": "c", "policy_id": "gaia_b", "early": 0.7, "cost": 200},
            {"track_id": "aiops", "profile_id": "p", "split_rotation": 0, "cost_profile": "c", "policy_id": "aiops_a", "early": 0.6, "cost": 10},
        ]
    )
    result = grouped_pareto_front(
        frame,
        ["track_id", "profile_id", "split_rotation", "cost_profile"],
        ["early"],
        ["cost"],
    )
    assert set(result["policy_id"]) == {"gaia_a", "aiops_a"}


def test_matched_binary_table_emits_budget_and_delta_columns() -> None:
    frame = pd.DataFrame(
        [
            {"track_id": "t", "profile_id": "p", "split_rotation": 0, "cost_profile": "c", "policy_id": "binary_a", "level4_burden": 10, "early_hit_rate_l2": 0.5, "early_hit_rate_l4": 0.4, "clean_weighted_excess_cost": 100},
            {"track_id": "t", "profile_id": "p", "split_rotation": 0, "cost_profile": "c", "policy_id": "multilevel_a", "level4_burden": 11, "early_hit_rate_l2": 0.8, "early_hit_rate_l4": 0.4, "clean_weighted_excess_cost": 90},
        ]
    )
    result = matched_binary_table(frame, "level4_burden")
    assert result.loc[0, "matched_binary_policy_id"] == "binary_a"
    assert result.loc[0, "delta_early_hit_rate_l2"] == pytest.approx(0.3)
