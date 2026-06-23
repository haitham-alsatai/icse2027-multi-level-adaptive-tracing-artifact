from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent.parent
STEP6C_SCRIPT = ROOT / "run_gaia_step6c_multilevel_tracing.py"
STEP6C_OUT = ROOT / "gaia_step6c_multilevel_tracing"
OUT = ROOT / "gaia_step6d_audit_correction"

PRIMARY_EARLY_DEADLINE = 1
MAIN_WEIGHT_SET = "w_1_2_5_10"
MAIN_POLICIES = [
    "binary_global_pareto",
    "binary_sensitivity_first",
    "binary_cost_aware",
    "binary_fault_aware_pareto",
    "multilevel_global_threshold",
    "multilevel_pareto",
    "multilevel_cost_aware",
    "multilevel_sensitivity_first",
    "multilevel_fault_aware_pareto",
]


def load_step6c_module():
    spec = importlib.util.spec_from_file_location("step6c_module", STEP6C_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["step6c_module"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df.empty:
        return "_No rows._"
    display = df.head(max_rows).copy() if max_rows else df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
        else:
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else str(x))
    lines = [
        "| " + " | ".join(map(str, display.columns)) + " |",
        "| " + " | ".join(["---"] * len(display.columns)) + " |",
    ]
    for row in display.itertuples(index=False):
        lines.append("| " + " | ".join(map(str, row)) + " |")
    if max_rows and len(df) > max_rows:
        lines.append(f"\n_Only first {max_rows} of {len(df)} rows shown._")
    return "\n".join(lines)


def first_event(arr: np.ndarray, case, deadline: int) -> tuple[pd.Timestamp | pd.NaT, int, int, float]:
    if arr.size == 0:
        return pd.NaT, 0, 0, math.nan
    left = np.searchsorted(
        arr,
        np.datetime64(case.start_time - pd.Timedelta(minutes=1)),
        side="left",
    )
    right = np.searchsorted(arr, np.datetime64(case.end_time), side="right")
    if right <= left:
        return pd.NaT, 0, 0, math.nan
    first = pd.Timestamp(arr[left])
    delay = (first - case.start_time).total_seconds() / 60.0
    early = int(first <= case.start_time + pd.Timedelta(minutes=deadline))
    return first, 1, early, float(delay)


def evaluate_threshold_cases(
    data: pd.DataFrame,
    level: pd.Series,
    cases: pd.DataFrame,
    split_offset: int,
    policy: str,
    policy_family: str,
    threshold: int,
    fault_specific_levels: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    frame = data[["service", "minute"]].copy()
    frame["level"] = level.astype(int).values
    by_service = {
        service: np.array(group.loc[group["level"].ge(threshold), "minute"].values.astype("datetime64[m]"), dtype="datetime64[m]")
        for service, group in frame.groupby("service", sort=False)
    }
    by_fault_service: dict[str, dict[str, np.ndarray]] = {}
    if fault_specific_levels and threshold < 4:
        for fault, fault_level in fault_specific_levels.items():
            ff = data[["service", "minute"]].copy()
            ff["level"] = fault_level.astype(int).values
            by_fault_service[fault] = {
                service: np.array(group.loc[group["level"].ge(threshold), "minute"].values.astype("datetime64[m]"), dtype="datetime64[m]")
                for service, group in ff.groupby("service", sort=False)
            }

    rows = []
    for case in cases.itertuples(index=False):
        if fault_specific_levels and threshold < 4 and case.fault in by_fault_service:
            arr = by_fault_service[case.fault].get(case.service, np.array([], dtype="datetime64[m]"))
        else:
            arr = by_service.get(case.service, np.array([], dtype="datetime64[m]"))
        first, hit, early, delay = first_event(arr, case, PRIMARY_EARLY_DEADLINE)
        rows.append(
            {
                "split_offset": split_offset,
                "policy": policy,
                "policy_family": policy_family,
                "threshold_level": threshold,
                "fault": case.fault,
                "service": case.service,
                "case_id": case.case_id,
                "hit": hit,
                "early_hit": early,
                "first_time": first,
                "delay_minutes": delay,
            }
        )
    return pd.DataFrame(rows)


def summarize_case_threshold(results: pd.DataFrame, prefix: str) -> dict[str, object]:
    delays = results.loc[results["hit"].eq(1), "delay_minutes"]
    cases = len(results)
    return {
        f"{prefix}_hit_rate": float(results["hit"].mean()) if cases else 0.0,
        f"{prefix}_early_hit_rate": float(results["early_hit"].mean()) if cases else 0.0,
        f"missed_{prefix}_cases": int(results["hit"].eq(0).sum()),
        f"{prefix}_median_delay_minutes": float(delays.median()) if len(delays) else math.nan,
    }


def exact_clean_entries(data: pd.DataFrame, level: pd.Series) -> dict[str, object]:
    frame = data[["service", "minute", "is_any_fault"]].copy()
    frame["level"] = level.astype(int).values
    counts = {
        "clean_level2_entries_exact": 0,
        "clean_level3_entries_exact": 0,
        "clean_level4_entries_exact": 0,
        "all_level2_entries_exact": 0,
        "all_level3_entries_exact": 0,
        "all_level4_entries_exact": 0,
    }
    for _, group in frame.groupby("service", sort=False):
        prev = group["level"].shift(1).fillna(1).astype(int)
        entries = group["level"].gt(prev)
        for lev in [2, 3, 4]:
            exact = entries & group["level"].eq(lev)
            clean = exact & ~group["is_any_fault"]
            counts[f"clean_level{lev}_entries_exact"] += int(clean.sum())
            counts[f"all_level{lev}_entries_exact"] += int(exact.sum())
    clean_minutes = max(int((~data["is_any_fault"]).sum()), 1)
    for lev in [2, 3, 4]:
        counts[f"clean_level{lev}_entries_exact_per_10k_clean_minutes"] = (
            counts[f"clean_level{lev}_entries_exact"] / clean_minutes * 10000.0
        )
    return counts


def threshold_comparison_row(
    data: pd.DataFrame,
    level: pd.Series,
    cases: pd.DataFrame,
    split_offset: int,
    policy: str,
    policy_family: str,
    fault_specific_levels: dict[str, pd.Series] | None,
) -> tuple[dict[str, object], pd.DataFrame]:
    frames = []
    row: dict[str, object] = {
        "split_offset": split_offset,
        "policy": policy,
        "policy_family": policy_family,
        "cases": int(len(cases)),
    }
    prefixes = {
        2: "suspicious_escalation",
        3: "diagnostic_escalation",
        4: "full_capture",
    }
    for threshold, prefix in prefixes.items():
        results = evaluate_threshold_cases(
            data,
            level,
            cases,
            split_offset,
            policy,
            policy_family,
            threshold,
            fault_specific_levels=fault_specific_levels,
        )
        frames.append(results)
        row.update(summarize_case_threshold(results, prefix))
    return row, pd.concat(frames, ignore_index=True)


def reconstruct_data_and_splits(step6c):
    trace, metric, runs = step6c.read_inputs()
    pairs = step6c.selected_pairs_frame()
    selected_services = sorted(pairs["service"].unique().tolist())
    data = step6c.load_service_minute_data(trace, metric)
    data = step6c.add_rolling_features(data, selected_services)
    data = step6c.add_scores(data)
    windows = step6c.parse_fault_windows(runs)
    selected_windows = step6c.select_fault_windows(windows, pairs)
    data = step6c.mark_fault_minutes(data, selected_windows)
    splits = []
    for offset in step6c.SPLIT_OFFSETS:
        splits.append(step6c.split_cases(selected_windows, offset))
    case_metadata = pd.concat(splits, ignore_index=True)
    return data, case_metadata, selected_services


def config_from_selection(step6c, selection: pd.DataFrame, split_offset: int, policy: str):
    rows = selection[(selection["split_offset"].eq(split_offset)) & (selection["policy"].eq(policy))]
    if rows.empty:
        raise RuntimeError(f"No selection row for split {split_offset} policy {policy}")
    if rows["selection_scope"].iloc[0] == "fault_aware":
        return [step6c.row_to_config(row) for _, row in rows.iterrows()]
    return step6c.row_to_config(rows.iloc[0])


def corrected_summaries(step6c, data: pd.DataFrame, case_metadata: pd.DataFrame, selected_services: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selection = pd.read_csv(STEP6C_OUT / "gaia_step6c_policy_selection.csv")
    policy_summary = pd.read_csv(STEP6C_OUT / "gaia_step6c_policy_summary.csv")
    level_rows = []
    case_threshold_frames = []

    for split_offset in sorted(case_metadata["split_offset"].unique()):
        eval_cases = case_metadata[case_metadata["split_offset"].eq(split_offset) & case_metadata["split"].eq("eval")].copy()
        for policy in MAIN_POLICIES:
            config_or_configs = config_from_selection(step6c, selection, split_offset, policy)
            if isinstance(config_or_configs, list):
                binary = policy.startswith("binary")
                level, by_fault = step6c.assign_fault_aware_levels(data, config_or_configs, selected_services, binary=binary)
                policy_family = config_or_configs[0].policy_family
            else:
                config = config_or_configs
                policy_family = config.policy_family
                by_fault = None
                if policy_family == "binary":
                    level = step6c.assign_binary_levels(data, config, selected_services)
                else:
                    level = step6c.assign_levels(data, config, selected_services)

            corrected, threshold_cases = threshold_comparison_row(
                data,
                level,
                eval_cases,
                split_offset,
                policy,
                policy_family,
                by_fault,
            )
            base = policy_summary[
                policy_summary["split_offset"].eq(split_offset) & policy_summary["policy"].eq(policy)
            ].iloc[0].to_dict()
            corrected.update(
                {
                    "level1_service_minutes": int(base["level1_service_minutes"]),
                    "level2_service_minutes": int(base["level2_service_minutes"]),
                    "level3_service_minutes": int(base["level3_service_minutes"]),
                    "level4_service_minutes": int(base["level4_service_minutes"]),
                    "clean_level1_minutes": int(base["clean_level1_minutes"]),
                    "clean_level2_minutes": int(base["clean_level2_minutes"]),
                    "clean_level3_minutes": int(base["clean_level3_minutes"]),
                    "clean_level4_minutes": int(base["clean_level4_minutes"]),
                    "weighted_excess_cost": float(base["weighted_excess_cost"]),
                    "dataset_derived_excess_cost": float(base["dataset_derived_excess_cost"]),
                    "clean_weighted_excess_cost": float(base["clean_weighted_excess_cost"]),
                }
            )
            corrected.update(exact_clean_entries(data, level))
            corrected["total_non_level1_minutes"] = int(len(level) - int(base["level1_service_minutes"]))
            corrected["clean_non_level1_minutes"] = int(
                int(base["clean_level2_minutes"]) + int(base["clean_level3_minutes"]) + int(base["clean_level4_minutes"])
            )
            level_rows.append(corrected)
            case_threshold_frames.append(threshold_cases)

    return pd.DataFrame(level_rows), pd.concat(case_threshold_frames, ignore_index=True), selection


def build_binary_vs_multilevel(corrected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ref = corrected[corrected["policy"].eq("binary_global_pareto")]
    for row in corrected[corrected["policy_family"].eq("multi_level")].itertuples(index=False):
        binary = ref[ref["split_offset"].eq(row.split_offset)].iloc[0]
        rows.append(
            {
                "split_offset": row.split_offset,
                "binary_reference": "binary_global_pareto",
                "multi_level_policy": row.policy,
                "binary_full_capture_early_hit_rate": binary.full_capture_early_hit_rate,
                "multi_suspicious_escalation_early_hit_rate": row.suspicious_escalation_early_hit_rate,
                "multi_diagnostic_escalation_early_hit_rate": row.diagnostic_escalation_early_hit_rate,
                "multi_full_capture_early_hit_rate": row.full_capture_early_hit_rate,
                "binary_full_capture_hit_rate": binary.full_capture_hit_rate,
                "multi_suspicious_escalation_hit_rate": row.suspicious_escalation_hit_rate,
                "multi_diagnostic_escalation_hit_rate": row.diagnostic_escalation_hit_rate,
                "multi_full_capture_hit_rate": row.full_capture_hit_rate,
                "binary_level4_service_minutes": binary.level4_service_minutes,
                "multi_level4_service_minutes": row.level4_service_minutes,
                "level4_service_minutes_avoided": binary.level4_service_minutes - row.level4_service_minutes,
                "binary_weighted_excess_cost": binary.weighted_excess_cost,
                "multi_weighted_excess_cost": row.weighted_excess_cost,
                "weighted_excess_cost_delta": row.weighted_excess_cost - binary.weighted_excess_cost,
                "binary_total_non_level1_minutes": binary.total_non_level1_minutes,
                "multi_total_non_level1_minutes": row.total_non_level1_minutes,
                "non_level1_minutes_delta": row.total_non_level1_minutes - binary.total_non_level1_minutes,
                "binary_clean_non_level1_minutes": binary.clean_non_level1_minutes,
                "multi_clean_non_level1_minutes": row.clean_non_level1_minutes,
                "clean_non_level1_minutes_delta": row.clean_non_level1_minutes - binary.clean_non_level1_minutes,
                "binary_clean_level4_minutes": binary.clean_level4_minutes,
                "multi_clean_level2_minutes": row.clean_level2_minutes,
                "multi_clean_level3_minutes": row.clean_level3_minutes,
                "multi_clean_level4_minutes": row.clean_level4_minutes,
                "clean_level4_minutes_avoided": binary.clean_level4_minutes - row.clean_level4_minutes,
            }
        )
    return pd.DataFrame(rows)


def metric_definition_audit() -> pd.DataFrame:
    rows = [
        {
            "metric": "hit_rate",
            "step6c_definition": "First case event at level >= 2",
            "audit_decision": "Technically valid, but name is ambiguous.",
            "corrected_name": "suspicious_escalation_hit_rate",
        },
        {
            "metric": "early_hit_rate",
            "step6c_definition": "First case event at level >= 2 by 1-minute deadline",
            "audit_decision": "Technically valid only as early suspicious escalation.",
            "corrected_name": "suspicious_escalation_early_hit_rate",
        },
        {
            "metric": "level4_hit_rate",
            "step6c_definition": "First case event at level >= 4",
            "audit_decision": "Valid full-capture hit metric.",
            "corrected_name": "full_capture_hit_rate",
        },
        {
            "metric": "level4_early_hit_rate",
            "step6c_definition": "First case event at level >= 4 by 1-minute deadline",
            "audit_decision": "Valid full-capture early-hit metric.",
            "corrected_name": "full_capture_early_hit_rate",
        },
        {
            "metric": "missed_cases",
            "step6c_definition": "No level >= 2 event for a case",
            "audit_decision": "Valid but ambiguous.",
            "corrected_name": "missed_suspicious_escalation_cases",
        },
        {
            "metric": "level4_missed_cases",
            "step6c_definition": "No level >= 4 event for a case",
            "audit_decision": "Valid full-capture missed metric.",
            "corrected_name": "missed_full_capture_cases",
        },
        {
            "metric": "clean_level2_entries / clean_level3_entries",
            "step6c_definition": "Entries into level >= 2 / >= 3 threshold",
            "audit_decision": "Misleading for binary policies because direct Level 4 entries are counted as Level 2/3 entries.",
            "corrected_name": "clean_level2_entries_exact / clean_level3_entries_exact",
        },
        {
            "metric": "level occupancy",
            "step6c_definition": "Exact minutes at level 1, 2, 3, or 4",
            "audit_decision": "Valid.",
            "corrected_name": "unchanged",
        },
        {
            "metric": "weighted_excess_cost",
            "step6c_definition": "Sum of level weight minus Level 1 baseline",
            "audit_decision": "Valid proxy cost, but must be described as proxy-based.",
            "corrected_name": "unchanged",
        },
        {
            "metric": "dataset_derived_excess_cost",
            "step6c_definition": "Level multiplier times normalized trace/metric volume proxy",
            "audit_decision": "Valid as secondary proxy only.",
            "corrected_name": "unchanged with caveat",
        },
    ]
    return pd.DataFrame(rows)


def per_fault_summary(case_thresholds: pd.DataFrame) -> pd.DataFrame:
    prefix_map = {2: "suspicious", 3: "diagnostic", 4: "full_capture"}
    rows = []
    group_cols = ["split_offset", "policy", "policy_family", "fault", "threshold_level"]
    for keys, group in case_thresholds.groupby(group_cols, sort=True):
        split_offset, policy, family, fault, threshold = keys
        rows.append(
            {
                "split_offset": split_offset,
                "policy": policy,
                "policy_family": family,
                "fault": fault,
                "threshold_level": threshold,
                "threshold_name": prefix_map[int(threshold)],
                "cases": int(len(group)),
                "hit_rate": float(group["hit"].mean()),
                "early_hit_rate": float(group["early_hit"].mean()),
                "missed_cases": int(group["hit"].eq(0).sum()),
            }
        )
    return pd.DataFrame(rows)


def interpretation_decision(corrected: pd.DataFrame, binary_vs_multi: pd.DataFrame) -> pd.DataFrame:
    main = corrected[corrected["policy"].eq("multilevel_pareto")]
    binary = corrected[corrected["policy"].eq("binary_global_pareto")]
    rows = [
        {
            "question": "Are Step 6C results technically valid?",
            "decision": "Yes, but the main early_hit_rate is Level >= 2 and must be renamed.",
        },
        {
            "question": "Are metric definitions fair?",
            "decision": "Partly. Level >= 2, Level >= 3, and Level >= 4 must be reported separately.",
        },
        {
            "question": "Is binary vs multi-level apples-to-apples?",
            "decision": "Only when comparing binary full capture to multi-level full capture. Binary full capture vs multi-level Level >= 2 is intentionally cross-level and must be labeled as such.",
        },
        {
            "question": "Primary metric?",
            "decision": "Use a multi-metric presentation: suspicious escalation (>=2), diagnostic escalation (>=3), and full capture (>=4). Do not use one primary rate alone.",
        },
        {
            "question": "Does multi-level reduce Level 4/full-capture time?",
            "decision": "Yes, consistently versus binary global Pareto in the corrected table.",
        },
        {
            "question": "Does multi-level improve early full capture?",
            "decision": "No. It lowers early full-capture coverage compared with binary global Pareto.",
        },
        {
            "question": "Does multi-level still support May 22 framing?",
            "decision": "Yes. It supports an effectiveness-cost tradeoff framing, not a simple accuracy win.",
        },
        {
            "question": "Most paper-defensible policy?",
            "decision": "multilevel_pareto is the safest main policy because it is explicitly tradeoff-oriented; multilevel_global_threshold is a useful high-suspicious-escalation comparator.",
        },
        {
            "question": "Fault-aware multi-level role?",
            "decision": "Secondary only; it did not materially differ from multilevel_pareto in this correction and sparse file_move remains a caveat.",
        },
        {
            "question": "Rerun needed?",
            "decision": "No full rerun. Step 6D reconstructs selected policy assignments to compute Level >= 3 and exact clean-entry metrics into a separate audit folder.",
        },
    ]
    return pd.DataFrame(rows)


def make_figures(corrected: pd.DataFrame, binary_vs_multi: pd.DataFrame, clean_burden: pd.DataFrame) -> None:
    split0 = corrected[corrected["split_offset"].eq(0)].copy()
    policies = [
        "binary_global_pareto",
        "multilevel_global_threshold",
        "multilevel_pareto",
        "multilevel_cost_aware",
        "multilevel_sensitivity_first",
    ]
    fig_df = split0[split0["policy"].isin(policies)].set_index("policy")
    plt.figure(figsize=(10, 5))
    x = np.arange(len(fig_df))
    width = 0.25
    plt.bar(x - width, fig_df["suspicious_escalation_early_hit_rate"], width, label="Level >=2")
    plt.bar(x, fig_df["diagnostic_escalation_early_hit_rate"], width, label="Level >=3")
    plt.bar(x + width, fig_df["full_capture_early_hit_rate"], width, label="Level >=4")
    plt.xticks(x, fig_df.index, rotation=35, ha="right")
    plt.ylabel("Early-hit rate")
    plt.ylim(0, 1.05)
    plt.title("Step 6D Corrected Early-Hit by Escalation Threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_step6d_level2_vs_level3_vs_level4_early_hit.png", dpi=180)
    plt.close()

    fig_df = binary_vs_multi[binary_vs_multi["split_offset"].eq(0)].copy()
    plt.figure(figsize=(9, 5))
    plt.scatter(fig_df["multi_weighted_excess_cost"], fig_df["multi_diagnostic_escalation_early_hit_rate"], s=75, label="multi Level >=3")
    plt.scatter(fig_df["binary_weighted_excess_cost"], fig_df["binary_full_capture_early_hit_rate"], s=75, marker="x", label="binary Level 4")
    for row in fig_df.itertuples(index=False):
        plt.annotate(row.multi_level_policy.replace("multilevel_", ""), (row.multi_weighted_excess_cost, row.multi_diagnostic_escalation_early_hit_rate), fontsize=8)
    plt.xlabel("Weighted excess cost")
    plt.ylabel("Early-hit rate")
    plt.title("Corrected Binary vs Multi-Level Cost Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_step6d_corrected_binary_vs_multilevel_cost.png", dpi=180)
    plt.close()

    fig_df = clean_burden[clean_burden["split_offset"].eq(0) & clean_burden["policy"].isin(policies)].copy()
    pivot = fig_df.set_index("policy")[["clean_level2_minutes", "clean_level3_minutes", "clean_level4_minutes"]]
    pivot.plot(kind="bar", stacked=True, figsize=(10, 5), color=["#72b7b2", "#f2cf5b", "#e45756"])
    plt.ylabel("Clean service-minutes")
    plt.title("Clean Burden by Level (split 0)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / "fig_step6d_clean_burden_by_level.png", dpi=180)
    plt.close()


def write_memo(
    corrected: pd.DataFrame,
    binary_vs_multi: pd.DataFrame,
    metric_audit: pd.DataFrame,
    clean_burden: pd.DataFrame,
    per_fault: pd.DataFrame,
    decision: pd.DataFrame,
) -> None:
    split0 = corrected[corrected["split_offset"].eq(0)].copy()
    main_cols = [
        "policy",
        "policy_family",
        "suspicious_escalation_early_hit_rate",
        "diagnostic_escalation_early_hit_rate",
        "full_capture_early_hit_rate",
        "suspicious_escalation_hit_rate",
        "diagnostic_escalation_hit_rate",
        "full_capture_hit_rate",
        "level4_service_minutes",
        "weighted_excess_cost",
        "clean_non_level1_minutes",
    ]
    bv_cols = [
        "split_offset",
        "multi_level_policy",
        "binary_full_capture_early_hit_rate",
        "multi_suspicious_escalation_early_hit_rate",
        "multi_diagnostic_escalation_early_hit_rate",
        "multi_full_capture_early_hit_rate",
        "level4_service_minutes_avoided",
        "non_level1_minutes_delta",
        "clean_non_level1_minutes_delta",
        "clean_level4_minutes_avoided",
    ]
    text = [
        "# Step 6D: GAIA Multi-Level Audit And Correction",
        "",
        "Date: 2026-05-27",
        "",
        "## Executive Decision",
        "",
        "Step 6C is technically usable, but its headline interpretation must be corrected. The Step 6C `early_hit_rate` is an early suspicious-escalation metric for Level >= 2, not an early full-capture or diagnostic-tracing metric.",
        "",
        "The corrected paper-facing result is a partial but useful success: GAIA multi-level policies trigger low-level suspicious escalation earlier and reduce high-cost Level 4/full-capture time, but they do not improve early full-capture coverage. This supports the May 22 multi-level framing as an effectiveness-cost control problem, not as a simple accuracy win.",
        "",
        "No full rerun is needed. Step 6D recomputed corrected summaries from Step 6C selections and outputs in a separate audit folder.",
        "",
        "## Why Step 6D Was Needed",
        "",
        "Step 6C mixed two meanings of early evidence. For binary policies, any escalation is Level 4. For multi-level policies, `early_hit_rate` counted the first Level >= 2 event. Therefore, binary `early_hit_rate` and multi-level `early_hit_rate` were not semantically identical unless explicitly labeled.",
        "",
        "## Files Inspected",
        "",
        "- Step 6A and Step 6B design memos and supporting CSVs.",
        "- Step 6C script, manifest, result memo, policy summary, case results, level assignment table, level occupancy, clean burden, per-fault, robustness, cost/window/persistence/ablation, Pareto, and file-move sensitivity outputs.",
        "",
        "## Metric Definition Audit",
        "",
        markdown_table(metric_audit),
        "",
        "## What Step 6C Got Right",
        "",
        "- It correctly produced a multi-level GAIA simulation using existing GAIA data only.",
        "- It kept old GAIA outputs untouched.",
        "- It correctly separated Level 4 hit metrics in `level4_hit_rate` and `level4_early_hit_rate`.",
        "- It correctly showed that multi-level policies reduce Level 4 service-minutes compared with binary global Pareto.",
        "- It correctly documented that Levels 2-4 are retrospective approximations.",
        "",
        "## What Step 6C Overstated Or Named Unclearly",
        "",
        "- `early_hit_rate` should not be read as early full capture for multi-level policies.",
        "- `hit_rate` should not be read as diagnostic success; it is Level >= 2 suspicious escalation.",
        "- Clean Level 2/3 entry counts were misleading because direct Level 4 entries were counted as crossing Level 2/3 thresholds.",
        "- The result memo was too close to saying multi-level simply beats binary. The corrected interpretation is tradeoff-based.",
        "",
        "## Corrected Split-0 Results",
        "",
        markdown_table(split0[main_cols].sort_values(["policy_family", "policy"])),
        "",
        "## Corrected Binary Vs Multi-Level Interpretation",
        "",
        markdown_table(binary_vs_multi[bv_cols]),
        "",
        "## Clean Burden Interpretation",
        "",
        "Multi-level reduces Level 4 burden but spends additional time in Level 2 and Level 3. This is the intended mechanism, not a flaw by itself. It must be reported explicitly because it means the cost is shifted downward rather than eliminated.",
        "",
        markdown_table(clean_burden[clean_burden["split_offset"].eq(0)].sort_values(["policy_family", "policy"]), max_rows=14),
        "",
        "## Cost Model Interpretation",
        "",
        "The weighted level cost remains useful as a primary proxy because it distinguishes low, diagnostic, and full-capture overhead. Dataset-derived excess cost is usable only as a secondary proxy because it is based on normalized aggregate trace/metric volume, not measured runtime overhead.",
        "",
        "## Per-Fault Interpretation",
        "",
        "Per-fault corrected summaries are in `gaia_step6d_per_fault_corrected_summary.csv`. The main interpretation should continue to treat `file_move` cautiously because support is sparse. The corrected result is not a fault-aware breakthrough; it is a level-threshold and cost-control result.",
        "",
        "## Interpretation Decisions",
        "",
        markdown_table(decision),
        "",
        "## Corrected Claim",
        "",
        "Compared with binary minimal-to-full escalation, GAIA multi-level policies can trigger earlier low-level suspicious escalation and substantially reduce high-cost Level 4 capture, but this comes by spending time in Level 2/3 and does not necessarily improve early full-capture coverage. This supports multi-level adaptive tracing as an effectiveness-cost control problem rather than a simple accuracy win.",
        "",
        "## Recommended Next Step",
        "",
        "Use the Step 6D corrected tables, not the Step 6C headline table, when discussing the result with the supervisor. The next paper-facing step should be a concise supervisor update that presents the three-threshold view: Level >= 2 suspicious escalation, Level >= 3 diagnostic escalation, and Level >= 4 full capture.",
    ]
    (OUT / "Step_6D_GAIA_Multi_Level_Audit_Correction_2026-05-27.md").write_text("\n".join(text), encoding="utf-8")


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    step6c = load_step6c_module()
    data, case_metadata, selected_services = reconstruct_data_and_splits(step6c)

    corrected, case_thresholds, selection = corrected_summaries(step6c, data, case_metadata, selected_services)
    binary_vs_multi = build_binary_vs_multilevel(corrected)
    metric_audit = metric_definition_audit()
    clean_cols = [
        "split_offset",
        "policy",
        "policy_family",
        "clean_level2_minutes",
        "clean_level3_minutes",
        "clean_level4_minutes",
        "clean_non_level1_minutes",
        "clean_level2_entries_exact",
        "clean_level3_entries_exact",
        "clean_level4_entries_exact",
        "clean_level2_entries_exact_per_10k_clean_minutes",
        "clean_level3_entries_exact_per_10k_clean_minutes",
        "clean_level4_entries_exact_per_10k_clean_minutes",
        "clean_weighted_excess_cost",
    ]
    clean_burden = corrected[clean_cols].copy()
    per_fault = per_fault_summary(case_thresholds)
    decision = interpretation_decision(corrected, binary_vs_multi)

    corrected.to_csv(OUT / "gaia_step6d_corrected_policy_summary.csv", index=False)
    binary_vs_multi.to_csv(OUT / "gaia_step6d_corrected_binary_vs_multilevel.csv", index=False)
    case_thresholds.to_csv(OUT / "gaia_step6d_level_threshold_comparison.csv", index=False)
    clean_burden.to_csv(OUT / "gaia_step6d_clean_burden_audit.csv", index=False)
    per_fault.to_csv(OUT / "gaia_step6d_per_fault_corrected_summary.csv", index=False)
    metric_audit.to_csv(OUT / "gaia_step6d_metric_definition_audit.csv", index=False)
    decision.to_csv(OUT / "gaia_step6d_interpretation_decision.csv", index=False)

    make_figures(corrected, binary_vs_multi, clean_burden)
    write_memo(corrected, binary_vs_multi, metric_audit, clean_burden, per_fault, decision)

    manifest = {
        "experiment": "GAIA Step 6D multi-level audit correction",
        "status": "completed",
        "created_date": "2026-05-27",
        "workspace": str(WORKSPACE),
        "output_dir": str(OUT),
        "step6c_output_dir_read_only": str(STEP6C_OUT),
        "step6c_script_read_only": str(STEP6C_SCRIPT),
        "purpose": "Audit and correct Step 6C interpretation by separating Level >=2, Level >=3, and Level >=4 metrics.",
        "correction_rerun_type": "small selected-policy reconstruction only; no new tuning and no old outputs overwritten",
        "primary_decision": "Step 6C is paper-usable only with corrected metric names and a tradeoff interpretation.",
        "outputs": sorted(p.name for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json"),
        "limitations": [
            "Level >=3 was reconstructed from selected Step 6C policy configurations because Step 6C case_results only stored Level >=2 and Level >=4.",
            "Levels remain retrospective approximations over GAIA aggregates.",
            "Costs remain proxy-based.",
        ],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
