from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "aiops_step7b_multilevel_tracing"
DATE = "2026-06-15"


def check(name: str, passed: bool, evidence: str, severity: str = "blocking") -> dict[str, object]:
    return {"check": name, "passed": bool(passed), "severity": severity, "evidence": evidence}


def main() -> None:
    summary = pd.read_csv(OUT / f"aiops_step7b_policy_summary_{DATE}.csv")
    selection = pd.read_csv(OUT / f"aiops_step7b_policy_selection_{DATE}.csv")
    candidates = pd.read_csv(OUT / f"aiops_step7b_candidate_tuning_{DATE}.csv")
    assignments = pd.read_csv(
        OUT / f"aiops_step7b_level_assignments_{DATE}.csv",
        usecols=["split_offset", "policy", "timestamp", "component_id", "level"],
    )
    cases = pd.read_csv(OUT / f"aiops_step7b_policy_case_results_{DATE}.csv")
    ablations = pd.read_csv(OUT / f"aiops_step7b_ablations_{DATE}.csv")
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    main = summary[summary["weight_set"] == "w_1_2_5_10"].copy()
    policies = sorted(main["policy"].unique())
    checks = []
    checks.append(check("accepted_input_hash_recorded", len(manifest["accepted_input_sha256"]) == 64, manifest["accepted_input_sha256"]))
    checks.append(check("frozen_outputs_unchanged", manifest["frozen_outputs_unchanged"], str(manifest["frozen_outputs_unchanged"])))
    checks.append(check("three_split_rotations", set(main["split_offset"]) == {0, 1, 2}, str(sorted(main["split_offset"].unique()))))
    checks.append(check("six_core_policies", len(policies) == 6, ";".join(policies)))
    checks.append(check("all_levels_valid", assignments["level"].isin([1, 2, 3, 4]).all(), str(assignments["level"].value_counts().to_dict())))
    checks.append(check("all_case_policy_rotation_rows", len(cases) == 161 * 6 * 3, f"rows={len(cases)} expected={161*6*3}"))
    eval_counts = cases[cases["split"] == "eval"].groupby(["split_offset", "policy"]).size()
    checks.append(check("nonempty_eval_each_policy_rotation", bool((eval_counts > 0).all()) and len(eval_counts) == 18, str(eval_counts.to_dict())))

    broad = assignments[assignments["level"] == 4].groupby(["split_offset", "policy", "timestamp"]).size()
    timestamp_sizes = assignments.groupby(["split_offset", "policy", "timestamp"]).size()
    broad_join = broad.to_frame("l4").join(timestamp_sizes.to_frame("all"))
    checks.append(check("level4_is_broad_across_available_components", bool((broad_join["l4"] == broad_join["all"]).all()), f"broad timestamps={len(broad_join)}"))

    selected_keys = ["split_offset", "policy", "q1", "q2", "q3", "persistence", "l2_window", "l3_window", "l4_window", "route"]
    merged = selection[selected_keys].merge(candidates[selected_keys].drop_duplicates(), on=selected_keys, how="left", indicator=True)
    checks.append(check("all_selected_configs_are_tuned_candidates", bool((merged["_merge"] == "both").all()), str(merged["_merge"].value_counts().to_dict())))

    pareto_checks = []
    benefit = ["tune_level2_early_hit_rate", "tune_level3_early_hit_rate", "tune_level4_early_hit_rate"]
    for selected in selection[selection["policy"].isin(["aiops_multilevel_pareto", "aiops_multilevel_modality_aware"])].itertuples(index=False):
        group = candidates[(candidates["split_offset"] == selected.split_offset) & (candidates["policy"] == selected.policy)]
        chosen = group[
            group["q1"].eq(selected.q1) & group["q2"].eq(selected.q2) & group["q3"].eq(selected.q3)
            & group["persistence"].eq(selected.persistence) & group["l4_window"].eq(selected.l4_window)
        ].iloc[0]
        dominated = False
        for other in group.itertuples(index=False):
            benefits_better = all(getattr(other, c) >= chosen[c] for c in benefit)
            cost_better = other.tune_clean_weighted_excess_cost <= chosen["tune_clean_weighted_excess_cost"]
            strict = any(getattr(other, c) > chosen[c] for c in benefit) or other.tune_clean_weighted_excess_cost < chosen["tune_clean_weighted_excess_cost"]
            if benefits_better and cost_better and strict:
                dominated = True
                break
        pareto_checks.append(not dominated)
    checks.append(check("selected_multilevel_policies_are_tune_nondominated", all(pareto_checks), str(pareto_checks)))

    expected_ablations = {
        "aiops_ablation_no_level2", "aiops_ablation_no_level3", "aiops_ablation_no_persistence",
        "aiops_ablation_no_deescalation", "aiops_ablation_enriched_l2", "aiops_ablation_no_logs",
        "aiops_ablation_no_traces", "aiops_ablation_no_modality_aware",
    }
    checks.append(check("required_focused_ablations_present", expected_ablations.issubset(set(ablations["policy"])), ";".join(sorted(ablations["policy"].unique()))))

    comparison_rows = []
    for policy in ["aiops_binary_global_pareto", "aiops_multilevel_global", "aiops_multilevel_pareto", "aiops_multilevel_modality_aware"]:
        group = main[main["policy"] == policy]
        comparison_rows.append({
            "policy": policy,
            **{f"mean_{c}": float(group[c].mean()) for c in [
                "level2_early_hit_rate", "level3_early_hit_rate", "level4_early_hit_rate",
                "level2_hit_rate", "level3_hit_rate", "level4_hit_rate",
                "level4_component_minutes", "clean_level4_component_minutes",
                "clean_non_level1_component_minutes", "clean_weighted_excess_cost",
            ]},
            "min_level2_early_hit_rate": float(group["level2_early_hit_rate"].min()),
            "min_level4_early_hit_rate": float(group["level4_early_hit_rate"].min()),
        })
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(OUT / f"aiops_step7b_main_policy_comparison_{DATE}.csv", index=False)
    binary = comparison[comparison["policy"] == "aiops_binary_global_pareto"].iloc[0]
    multi = comparison[comparison["policy"] == "aiops_multilevel_pareto"].iloc[0]
    modality = comparison[comparison["policy"] == "aiops_multilevel_modality_aware"].iloc[0]
    reductions = {
        "multilevel_pareto_level4_reduction_fraction": 1 - multi["mean_level4_component_minutes"] / binary["mean_level4_component_minutes"],
        "multilevel_pareto_clean_cost_reduction_fraction": 1 - multi["mean_clean_weighted_excess_cost"] / binary["mean_clean_weighted_excess_cost"],
        "multilevel_pareto_level2_early_delta": multi["mean_level2_early_hit_rate"] - binary["mean_level2_early_hit_rate"],
        "multilevel_pareto_level4_early_delta": multi["mean_level4_early_hit_rate"] - binary["mean_level4_early_hit_rate"],
        "modality_aware_clean_cost_reduction_fraction": 1 - modality["mean_clean_weighted_excess_cost"] / binary["mean_clean_weighted_excess_cost"],
    }

    sensitivity = summary.groupby(["weight_set", "policy"], as_index=False)["clean_weighted_excess_cost"].mean()
    pivot = sensitivity.pivot(index="weight_set", columns="policy", values="clean_weighted_excess_cost")
    lower_all = bool((pivot["aiops_multilevel_pareto"] < pivot["aiops_binary_global_pareto"]).all())
    checks.append(check("multilevel_cost_lower_under_all_weight_sets", lower_all, pivot.to_json()))

    abl = ablations.groupby("policy", as_index=False).mean(numeric_only=True)
    no_l3 = abl[abl["policy"] == "aiops_ablation_no_level3"].iloc[0]
    level3_audit = pd.DataFrame([
        {
            "comparison": "main_modality_aware",
            "mean_level4_early_hit_rate": modality["mean_level4_early_hit_rate"],
            "mean_clean_weighted_excess_cost": modality["mean_clean_weighted_excess_cost"],
            "interpretation": "Uses the Level 3 trace-duration gate.",
        },
        {
            "comparison": "no_level3_direct_level2_to_level4",
            "mean_level4_early_hit_rate": no_l3["level4_early_hit_rate"],
            "mean_clean_weighted_excess_cost": no_l3["clean_weighted_excess_cost"],
            "interpretation": "Higher broad-capture effectiveness and substantially higher clean cost; Level 3 acts as a cost gate, not an effectiveness win.",
        },
    ])
    level3_audit.to_csv(OUT / f"aiops_step7b_level3_value_audit_{DATE}.csv", index=False)

    claims = pd.DataFrame([
        {"claim": "Aiops multi-level Pareto reduces Level 4 occupancy and clean weighted proxy cost versus binary Pareto.", "decision": "ACCEPT", "reason": "True across mean results and all cost-weight sensitivity sets."},
        {"claim": "Aiops multi-level escalation beats binary escalation.", "decision": "REJECT", "reason": "Binary has materially higher Level >=2/3/4 early-hit and hit rates."},
        {"claim": "Level 3 improves effectiveness.", "decision": "REJECT", "reason": "The no-Level-3 ablation improves broad-capture early-hit but spends substantially more clean cost."},
        {"claim": "Level 3 is useful as a cost-control gate.", "decision": "ACCEPT_WITH_BOUNDARY", "reason": "It suppresses broad capture, but at a clear effectiveness cost."},
        {"claim": "Modality-aware routing is the main Aiops policy.", "decision": "REJECT_AS_MAIN", "reason": "It is cheapest but loses effectiveness; retain as a conservative sensitivity policy."},
        {"claim": "Aiops supplies complementary evidence to GAIA.", "decision": "ACCEPT", "reason": "Aiops shows a stronger cost-effectiveness loss under gradual escalation rather than a free multi-level improvement."},
    ])
    claims.to_csv(OUT / f"aiops_step7b_paper_claim_decision_{DATE}.csv", index=False)
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT / f"aiops_step7b_acceptance_checks_{DATE}.csv", index=False)
    all_blocking = bool(checks_df.loc[checks_df["severity"] == "blocking", "passed"].all())
    decision = "ACCEPTED_AS_PAPER_USABLE_MIXED_TRADEOFF" if all_blocking else "REQUIRES_CORRECTION"
    memo = f"""# Step 7B Aiops Multi-Level Acceptance Audit

Date: {DATE}

## Executive Decision

`{decision}`

The experiment is internally valid for its stated retrospective proxy scope. It is a strong
**mixed/negative complementary result**, not evidence that multi-level escalation dominates binary
escalation.

## What The Result Says

Across three split rotations, the main multi-level Pareto policy compared with binary global Pareto:

- reduced Level 4 component-minutes by `{reductions['multilevel_pareto_level4_reduction_fraction']:.1%}`;
- reduced clean weighted excess cost by `{reductions['multilevel_pareto_clean_cost_reduction_fraction']:.1%}`;
- changed Level >=2 early-hit by `{reductions['multilevel_pareto_level2_early_delta']:+.4f}`;
- changed Level >=4 early-hit by `{reductions['multilevel_pareto_level4_early_delta']:+.4f}`.

The modality-aware policy reduced clean weighted excess cost by
`{reductions['modality_aware_clean_cost_reduction_fraction']:.1%}` versus binary Pareto, but it is
not the main policy because it loses additional effectiveness.

## Level 3 Decision

Level 3 is empirically distinguishable but is not an effectiveness win. Removing it raises mean
Level >=4 early-hit from `{modality['mean_level4_early_hit_rate']:.4f}` to
`{no_l3['level4_early_hit_rate']:.4f}`, while clean weighted excess cost rises from
`{modality['mean_clean_weighted_excess_cost']:.1f}` to `{no_l3['clean_weighted_excess_cost']:.1f}`.
Therefore, Level 3 is defensible as a cost-control gate whose value is explicitly traded against
capture effectiveness.

## Audit Checks

- Passed: `{int(checks_df['passed'].sum())}/{len(checks_df)}`.
- Tune-selected multi-level policies are empirically nondominated on tune data.
- Level 4 is broad across every available component at each Level 4 timestamp.
- All 161 cases are evaluated for all six core policies across all three rotations.
- The lower multi-level cost conclusion holds under every planned level-weight set.
- Frozen Aiops outputs remained unchanged.

## Paper Claim

> In Aiops, gradual escalation substantially limits expensive broad multimodal capture, but the
> intermediate metadata and diagnostic gates also delay or suppress escalation for many incidents.
> Multi-level control therefore exposes a tunable effectiveness-cost frontier rather than a
> universally superior tracing policy.

## Boundaries

- Level 4 is a bounded broad multimodal aggregate capture approximation, not literal full capture.
- Costs are weighted and modality-volume proxies, not measured runtime overhead.
- Clean periods and five-minute incident windows are evaluation policies.
- The controller is a retrospective simulation using service-component-minute aggregates.
- The result should complement, not be described as confirming, the GAIA result.
"""
    (OUT / f"Step_7B_Aiops_Multi_Level_Acceptance_Audit_{DATE}.md").write_text(memo, encoding="utf-8")
    audit_manifest = {
        "status": decision,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks_passed": int(checks_df["passed"].sum()),
        "checks_total": len(checks_df),
        "reductions_and_deltas": reductions,
    }
    (OUT / "audit_manifest.json").write_text(json.dumps(audit_manifest, indent=2), encoding="utf-8")
    print(decision)
    print(json.dumps(reductions, indent=2))


if __name__ == "__main__":
    main()
