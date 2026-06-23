from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mlat_bench.io import write_csv, write_json
from mlat_bench.metrics import evaluate_assignments
from mlat_bench.policies import (
    AlwaysLevelPolicy,
    ThresholdPolicy,
    ThresholdPolicyConfig,
    fit_threshold_policy,
)
from mlat_bench.simulator import simulate_strict_causal
from mlat_bench.workflow import train_context_mask


TRACK_FILES = {
    "gaia": ("gaia_microservice_v1", "gaia_features.csv", "gaia_incident_splits.csv"),
    "aiops": ("aiops_multimodal_v1", "aiops_features.csv", "aiops_incident_splits.csv"),
}


def configs(track: str) -> list[ThresholdPolicyConfig]:
    values = [
        ThresholdPolicyConfig("binary_global_q95", "binary"),
        ThresholdPolicyConfig("multilevel_global_q95", "multilevel"),
        ThresholdPolicyConfig("multilevel_no_l2_q95", "multilevel", no_l2=True),
        ThresholdPolicyConfig("multilevel_no_l3_q95", "multilevel", no_l3=True),
    ]
    if track == "aiops":
        values.append(
            ThresholdPolicyConfig(
                "multilevel_modality_aware_q95", "multilevel", modality_aware=True
            )
        )
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLAT-Bench construction smoke baselines")
    parser.add_argument("--local-artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rotation", type=int, default=0)
    args = parser.parse_args()
    summaries: list[pd.DataFrame] = []
    run_manifest: list[dict[str, object]] = []
    for short_track, (track_id, feature_name, incident_name) in TRACK_FILES.items():
        features = pd.read_csv(args.local_artifacts / "prepared_private" / feature_name)
        incidents = pd.read_csv(args.local_artifacts / "evaluator_private" / incident_name)
        rotation_cases = incidents[incidents["split_rotation"].eq(args.rotation)].copy()
        train_mask = train_context_mask(features, rotation_cases)
        policies = [AlwaysLevelPolicy(1), AlwaysLevelPolicy(4)]
        for config in configs(short_track):
            fitted = fit_threshold_policy(features, train_mask, track_id, config)
            policies.append(ThresholdPolicy(config, fitted))
        for policy in policies:
            assignments, actions = simulate_strict_causal(
                features, track_id, policy, split_rotation=args.rotation
            )
            case_frame, summary = evaluate_assignments(features, assignments, rotation_cases)
            summary.insert(0, "track_id", track_id)
            summary.insert(1, "split_rotation", args.rotation)
            summaries.append(summary)
            private = args.output / "private_actions" / track_id / policy.policy_id
            write_csv(private / "actions.csv", actions)
            write_csv(private / "case_results.csv", case_frame)
            run_manifest.append(
                {
                    "track_id": track_id,
                    "policy_id": policy.policy_id,
                    "feature_rows": len(features),
                    "action_rows": len(actions),
                    "eval_cases": len(case_frame),
                }
            )
    result = pd.concat(summaries, ignore_index=True)
    write_csv(args.output / "construction_smoke_summary.csv", result)
    write_json(args.output / "construction_smoke_manifest.json", run_manifest)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()

