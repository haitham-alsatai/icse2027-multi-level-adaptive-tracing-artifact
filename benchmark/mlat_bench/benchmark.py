from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterable

import pandas as pd

from .analysis import grouped_pareto_front, matched_binary_table
from .io import write_csv, write_json
from .legacy import simulate_paper_legacy
from .metrics import evaluate_assignments
from .policies import AlwaysLevelPolicy, EntityAwareThresholdPolicy, ThresholdPolicy, ThresholdPolicyConfig, fit_entity_threshold_policy, fit_threshold_policy
from .simulator import simulate_strict_causal
from .workflow import train_context_mask


TRACKS = {
    "gaia": ("gaia_microservice_v1", "gaia_features.csv", "gaia_incident_splits.csv"),
    "aiops": ("aiops_multimodal_v1", "aiops_features.csv", "aiops_incident_splits.csv"),
}
COSTS = {
    "w_1_2_5_10": {1: 1, 2: 2, 3: 5, 4: 10},
    "w_1_3_10": {1: 0, 2: 1, 3: 3, 4: 10},
    "w_1_5_20": {1: 0, 2: 1, 3: 5, 4: 20},
    "w_1_10_50": {1: 0, 2: 1, 3: 10, 4: 50},
}


def _objective(frame: pd.DataFrame, name: str) -> int:
    candidates = frame.copy()
    if name == "sensitivity":
        return int(candidates.sort_values(["early_hit_rate_l4", "clean_weighted_excess_cost"], ascending=[False, True]).index[0])
    max_early = candidates["early_hit_rate_l4"].max()
    if name == "cost":
        eligible = candidates[candidates["early_hit_rate_l4"].ge(0.9 * max_early)]
        return int(eligible.sort_values(["clean_weighted_excess_cost", "early_hit_rate_l4"], ascending=[True, False]).index[0])
    early_span = max(candidates["early_hit_rate_l4"].max() - candidates["early_hit_rate_l4"].min(), 1e-12)
    cost_span = max(candidates["clean_weighted_excess_cost"].max() - candidates["clean_weighted_excess_cost"].min(), 1e-12)
    candidates["utility"] = ((candidates["early_hit_rate_l4"] - candidates["early_hit_rate_l4"].min()) / early_span) - ((candidates["clean_weighted_excess_cost"] - candidates["clean_weighted_excess_cost"].min()) / cost_span)
    return int(candidates.sort_values(["utility", "early_hit_rate_l2"], ascending=[False, False]).index[0])


def run_benchmark(
    local_artifacts: Path,
    output: Path,
    rotations: Iterable[int] = (0, 1, 2),
    quantiles: Iterable[float] = (0.90, 0.95, 0.99),
    persistences: Iterable[int] = (1, 2),
    profile_id: str = "strict_causal_v1",
) -> None:
    candidate_rows, selected_rows, result_rows = [], [], []
    for short, (track_id, feature_name, incident_name) in TRACKS.items():
        features = pd.read_csv(local_artifacts / "prepared_private" / feature_name)
        incidents = pd.read_csv(local_artifacts / "evaluator_private" / incident_name)
        for rotation in rotations:
            cases = incidents[incidents.split_rotation.eq(rotation)].copy()
            train_mask = train_context_mask(features, cases) if profile_id == "strict_causal_v1" else pd.Series(True, index=features.index)
            simulator = simulate_strict_causal if profile_id == "strict_causal_v1" else simulate_paper_legacy
            family_runs: dict[str, list[tuple[ThresholdPolicyConfig, pd.DataFrame, pd.DataFrame]]] = {}
            families = [("binary", False), ("multilevel", False)]
            if short == "aiops": families.append(("multilevel_modality", True))
            for family, modality in families:
                runs = []
                for q in quantiles:
                    for persistence in persistences:
                        config = ThresholdPolicyConfig(f"candidate_{family}_q{q}_p{persistence}", "binary" if family == "binary" else "multilevel", q, q, q, persistence, modality_aware=modality)
                        fitted = fit_threshold_policy(features, train_mask, track_id, config)
                        policy = ThresholdPolicy(config, fitted)
                        assignments, _ = simulator(features, track_id, policy, split_rotation=rotation)
                        _, tune = evaluate_assignments(features, assignments, cases, evaluation_split="tune")
                        tune["q"] = q; tune["persistence"] = persistence; tune["family_grid"] = family
                        tune["track_id"] = track_id; tune["split_rotation"] = rotation
                        candidate_rows.append(tune)
                        runs.append((config, assignments, tune))
                family_runs[family] = runs

            entity_runs = []
            for q in quantiles:
                for persistence in persistences:
                    config = ThresholdPolicyConfig(f"candidate_binary_entity_q{q}_p{persistence}", "binary", q, q, q, persistence)
                    global_fit, entity_fits = fit_entity_threshold_policy(features, train_mask, track_id, config)
                    policy = EntityAwareThresholdPolicy(config, global_fit, entity_fits)
                    assignments, _ = simulator(features, track_id, policy, split_rotation=rotation)
                    _, tune = evaluate_assignments(features, assignments, cases, evaluation_split="tune")
                    tune["q"] = q; tune["persistence"] = persistence; tune["family_grid"] = "binary_entity"
                    tune["track_id"] = track_id; tune["split_rotation"] = rotation
                    candidate_rows.append(tune); entity_runs.append((config, assignments, tune))
            family_runs["binary_entity"] = entity_runs

            selections = [
                ("binary_sensitivity_first", "binary", "sensitivity"),
                ("binary_cost_aware", "binary", "cost"),
                ("binary_global_pareto", "binary", "pareto"),
                ("binary_entity_aware", "binary_entity", "pareto"),
                ("multilevel_global_threshold", "multilevel", "sensitivity"),
                ("multilevel_cost_aware", "multilevel", "cost"),
                ("multilevel_pareto", "multilevel", "pareto"),
            ]
            if short == "aiops": selections.append(("multilevel_modality_aware", "multilevel_modality", "pareto"))
            chosen_multi: ThresholdPolicyConfig | None = None
            for policy_id, family, objective in selections:
                runs = family_runs[family]
                tune_table = pd.concat([run[2] for run in runs], ignore_index=True)
                chosen_index = _objective(tune_table, objective)
                config, assignments, _ = runs[chosen_index]
                if policy_id == "multilevel_pareto": chosen_multi = config
                selected_rows.append({"track_id": track_id, "split_rotation": rotation, "profile_id": profile_id, "policy_id": policy_id, "objective": objective, "q": config.q1, "persistence": config.persistence, "selection_split": "tune"})
                assignments = assignments.copy(); assignments["policy_id"] = policy_id
                for cost_name, weights in COSTS.items():
                    _, summary = evaluate_assignments(features, assignments, cases, weights=weights)
                    summary["track_id"] = track_id; summary["split_rotation"] = rotation; summary["profile_id"] = profile_id; summary["policy_id"] = policy_id; summary["cost_profile"] = cost_name
                    result_rows.append(summary)

            sanity = [("always_l1", AlwaysLevelPolicy(1)), ("always_l4", AlwaysLevelPolicy(4))]
            for policy_id, policy in sanity:
                policy.policy_id = policy_id
                assignments, _ = simulator(features, track_id, policy, split_rotation=rotation)
                for cost_name, weights in COSTS.items():
                    _, summary = evaluate_assignments(features, assignments, cases, weights=weights)
                    summary["track_id"] = track_id; summary["split_rotation"] = rotation; summary["profile_id"] = profile_id; summary["policy_id"] = policy_id; summary["cost_profile"] = cost_name
                    result_rows.append(summary)

            if chosen_multi is not None:
                for policy_id, change in [("ablation_no_l2", {"no_l2": True}), ("ablation_no_l3", {"no_l3": True})]:
                    config = replace(chosen_multi, policy_id=policy_id, **change)
                    policy = ThresholdPolicy(config, fit_threshold_policy(features, train_mask, track_id, config))
                    assignments, _ = simulator(features, track_id, policy, split_rotation=rotation)
                    for cost_name, weights in COSTS.items():
                        _, summary = evaluate_assignments(features, assignments, cases, weights=weights)
                        summary["track_id"] = track_id; summary["split_rotation"] = rotation; summary["profile_id"] = profile_id; summary["policy_id"] = policy_id; summary["cost_profile"] = cost_name
                        result_rows.append(summary)

    candidates = pd.concat(candidate_rows, ignore_index=True)
    results = pd.concat(result_rows, ignore_index=True)
    write_csv(output / "candidate_tuning.csv", candidates)
    write_csv(output / "policy_selection.csv", pd.DataFrame(selected_rows))
    write_csv(output / "policy_summary.csv", results)
    write_csv(
        output / "pareto_front.csv",
        grouped_pareto_front(
            results,
            group_columns=["track_id", "profile_id", "split_rotation", "cost_profile"],
            maximize=["early_hit_rate_l2", "early_hit_rate_l4"],
            minimize=["clean_weighted_excess_cost", "level4_burden"],
        ),
    )
    write_csv(output / "matched_level4_budget.csv", matched_binary_table(results, "level4_burden"))
    write_csv(output / "matched_level4_early_hit.csv", matched_binary_table(results, "early_hit_rate_l4"))
    write_json(
        output / "run_manifest.json",
        {
            "profile_id": profile_id,
            "rotations": list(rotations),
            "quantiles": list(quantiles),
            "persistences": list(persistences),
            "cost_profiles": COSTS,
            "tune_only_selection": True,
            "candidate_rows": len(candidates),
            "result_rows": len(results),
            "pareto_grouping": ["track_id", "profile_id", "split_rotation", "cost_profile"],
            "matched_outputs": ["matched_level4_budget.csv", "matched_level4_early_hit.csv"],
        },
    )
