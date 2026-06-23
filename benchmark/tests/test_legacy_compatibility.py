import pandas as pd

from scripts.check_legacy_compatibility import check_legacy_compatibility


def test_legacy_checker_filters_cost_and_averages_rotations() -> None:
    reference = pd.DataFrame(
        [
            {
                "track_id": "aiops_multimodal_v1",
                "policy_id": "aiops_binary_global_pareto",
                "early_hit_rate_l2": 0.5,
                "early_hit_rate_l3": 0.5,
                "early_hit_rate_l4": 0.5,
                "weighted_excess_cost": 10.0,
                "tolerance_rate": 1e-9,
                "tolerance_cost": 1e-9,
            }
        ]
    )
    observed = pd.DataFrame(
        [
            {
                "track_id": "aiops_multimodal_v1",
                "policy_id": "binary_global_pareto",
                "split_rotation": rotation,
                "cost_profile": cost_profile,
                "early_hit_rate_l2": 0.5,
                "early_hit_rate_l3": 0.5,
                "early_hit_rate_l4": 0.5,
                "weighted_excess_cost": 10.0 if cost_profile == "w_1_2_5_10" else 99.0,
            }
            for rotation in (0, 1, 2)
            for cost_profile in ("w_1_2_5_10", "w_1_5_20")
        ]
    )
    assert check_legacy_compatibility(observed, reference) == []
