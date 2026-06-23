from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def check_legacy_compatibility(observed: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    if "cost_profile" in observed:
        observed = observed[observed["cost_profile"].eq("w_1_2_5_10")].copy()
    if "split_rotation" in observed:
        observed = observed.groupby(["track_id", "policy_id"], as_index=False).agg(
            early_hit_rate_l2=("early_hit_rate_l2", "mean"),
            early_hit_rate_l3=("early_hit_rate_l3", "mean"),
            early_hit_rate_l4=("early_hit_rate_l4", "mean"),
            weighted_excess_cost=("weighted_excess_cost", "mean"),
        )
    metric_columns = ["track_id", "policy_id", "early_hit_rate_l2", "early_hit_rate_l3", "early_hit_rate_l4", "weighted_excess_cost"]
    observed = observed[metric_columns]
    aiops = observed["track_id"].eq("aiops_multimodal_v1") & ~observed["policy_id"].str.startswith("aiops_")
    observed.loc[aiops, "policy_id"] = "aiops_" + observed.loc[aiops, "policy_id"]
    merged = reference.merge(observed, on=["track_id", "policy_id"], suffixes=("_expected", "_observed"), validate="one_to_one")
    if len(merged) != len(reference):
        return ["missing legacy policies"]
    failures = []
    for row in merged.itertuples(index=False):
        for metric in ["early_hit_rate_l2", "early_hit_rate_l3", "early_hit_rate_l4"]:
            if abs(getattr(row, metric + "_expected") - getattr(row, metric + "_observed")) > row.tolerance_rate:
                failures.append(f"{row.policy_id}:{metric}")
        if abs(row.weighted_excess_cost_expected - row.weighted_excess_cost_observed) > row.tolerance_cost:
            failures.append(f"{row.policy_id}:weighted_excess_cost")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Check paper_legacy_v1 aggregate compatibility")
    parser.add_argument("--observed", type=Path, required=True, help="Legacy-profile policy_summary.csv")
    parser.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[1] / "mlat_bench" / "resources" / "paper_legacy_reference.csv")
    args = parser.parse_args()
    failures = check_legacy_compatibility(pd.read_csv(args.observed), pd.read_csv(args.reference))
    if failures:
        raise SystemExit("legacy compatibility failed: " + ", ".join(failures))
    print(f"paper_legacy_v1 compatibility passed for {len(pd.read_csv(args.reference))} policy summaries")


if __name__ == "__main__":
    main()
