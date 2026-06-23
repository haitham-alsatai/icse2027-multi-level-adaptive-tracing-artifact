from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent.parent
OUTPUT = ROOT / "aiops_step7b_multilevel_tracing"
ARTIFACT_DIR = ROOT / "aiops_step7a1_corrected_multimodal_artifact"
FEATURE_FILE = ARTIFACT_DIR / "aiops_step7a1_corrected_component_minute_features_2026-06-15.csv"
ACCEPTANCE_MANIFEST = ARTIFACT_DIR / "manifest.json"
FROZEN_DIR = WORKSPACE / "03_pilot_experiment" / "aiops_unified_suspiciousness_triggering"
CASE_FILE = FROZEN_DIR / "aiops_case_splits.csv"
OLD_MANIFEST = FROZEN_DIR / "manifest.json"

SPLIT_OFFSETS = [0, 1, 2]
WINDOW_SECONDS = 300
EARLY_SECONDS = 60
MAIN_WEIGHTS = {1: 1.0, 2: 2.0, 3: 5.0, 4: 10.0}
WEIGHT_SETS = {
    "w_1_2_5_10": MAIN_WEIGHTS,
    "w_1_2_4_8": {1: 1.0, 2: 2.0, 3: 4.0, 4: 8.0},
    "w_1_3_9_27": {1: 1.0, 2: 3.0, 3: 9.0, 4: 27.0},
}
METRIC_FIELDS = ["mrt", "rr", "sr", "count"]
STRICT_L2_FIELDS = ["log_count", "trace_count", "trace_error_count"]
ENRICHED_L2_FIELDS = STRICT_L2_FIELDS + ["abnormal_log_count"]
L3_FIELDS = ["trace_duration_mean", "trace_duration_max"]
SIMULATION_CACHE: dict[int, dict[str, object]] = {}


@dataclass(frozen=True)
class Config:
    policy: str
    family: str
    q1: float
    q2: float
    q3: float
    persistence: int
    l2_window: int
    l3_window: int
    l4_window: int
    route: str = "global"
    no_l2: bool = False
    no_l3: bool = False
    no_persistence: bool = False
    no_deescalation: bool = False
    l2_features: str = "strict"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_snapshot() -> dict[str, object]:
    files = sorted(p for p in FROZEN_DIR.rglob("*") if p.is_file())
    return {
        "file_count": len(files),
        "total_bytes": sum(p.stat().st_size for p in files),
        "manifest_sha256": sha256(OLD_MANIFEST),
    }


def assign_splits(cases: pd.DataFrame, rotation_offset: int) -> pd.DataFrame:
    cases = cases.sort_values(["failure_type", "component_id", "timestamp", "case_id"]).copy()
    category_counts = cases.groupby("failure_type").size().to_dict()
    pair_counts = cases.groupby(["failure_type", "component_id"]).size().to_dict()
    strata = []
    for row in cases.itertuples(index=False):
        pair = (row.failure_type, row.component_id)
        if pair_counts.get(pair, 0) >= 3:
            strata.append(f"fault_component::{row.failure_type}::{row.component_id}")
        elif category_counts.get(row.failure_type, 0) >= 3:
            strata.append(f"fault_category::{row.failure_type}")
        else:
            strata.append("low_count_fault_categories")
    cases["split_stratum"] = strata
    cases["split"] = ""
    for _, group in cases.groupby("split_stratum", sort=True):
        n = len(group)
        if n == 1:
            values = ["eval"]
        elif n == 2:
            values = ["tune", "eval"]
        else:
            cycle = ["train", "tune", "eval"]
            values = [cycle[(i + rotation_offset) % 3] for i in range(n)]
        cases.loc[group.index, "split"] = values
    return cases


def mark_windows(data: pd.DataFrame, cases: pd.DataFrame) -> pd.Series:
    result = pd.Series(False, index=data.index)
    groups = {k: v for k, v in data.groupby("component_id").groups.items()}
    for case in cases.itertuples(index=False):
        idx = groups.get(case.component_id)
        if idx is None:
            continue
        ts = data.loc[idx, "timestamp"]
        result.loc[ts[(ts >= case.timestamp) & (ts <= case.timestamp + WINDOW_SECONDS)].index] = True
    return result


def robust_stats(clean: pd.DataFrame, fields: list[str]) -> tuple[dict, dict]:
    global_stats: dict[str, tuple[float, float]] = {}
    component_stats: dict[str, dict[str, tuple[float, float]]] = {}
    for field in fields:
        median = float(clean[field].median())
        scale = float(clean[field].quantile(0.75) - clean[field].quantile(0.25))
        if not math.isfinite(scale) or scale <= 0:
            scale = float(clean[field].std())
        global_stats[field] = (median, scale if math.isfinite(scale) and scale > 0 else 1.0)
    for component, group in clean.groupby("component_id"):
        component_stats[component] = {}
        for field in fields:
            median = float(group[field].median())
            scale = float(group[field].quantile(0.75) - group[field].quantile(0.25))
            if not math.isfinite(scale) or scale <= 0:
                scale = global_stats[field][1]
            component_stats[component][field] = (median, scale)
    return global_stats, component_stats


def add_scores(data: pd.DataFrame, train_cases: pd.DataFrame, all_cases: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["is_any_fault_window"] = mark_windows(data, all_cases)
    train_windows = mark_windows(data, train_cases)
    train_components = set(train_cases["component_id"])
    clean = data[(~train_windows) & data["component_id"].isin(train_components)]
    if clean.empty:
        clean = data[~train_windows]
    fields = METRIC_FIELDS + ENRICHED_L2_FIELDS + L3_FIELDS
    global_stats, component_stats = robust_stats(clean, fields)
    for field in fields:
        med = data["component_id"].map(
            lambda c: component_stats.get(c, {}).get(field, global_stats[field])[0]
        )
        scale = data["component_id"].map(
            lambda c: component_stats.get(c, {}).get(field, global_stats[field])[1]
        )
        z = (data[field] - med) / scale
        if field in {"rr", "sr"}:
            z = -z
        data[f"{field}_sev"] = z.clip(lower=0).replace([np.inf, -np.inf], 0).fillna(0)
    metric_cols = [f"{f}_sev" for f in METRIC_FIELDS]
    strict_cols = [f"{f}_sev" for f in STRICT_L2_FIELDS]
    enriched_cols = [f"{f}_sev" for f in ENRICHED_L2_FIELDS]
    l3_cols = [f"{f}_sev" for f in L3_FIELDS]
    data["l1_score"] = data[metric_cols].max(axis=1)
    data["l2_strict_score"] = data[strict_cols].max(axis=1)
    data["l2_enriched_score"] = data[enriched_cols].max(axis=1)
    data["l2_log_score"] = data["log_count_sev"]
    data["l2_trace_score"] = data[["trace_count_sev", "trace_error_count_sev"]].max(axis=1)
    data["l3_score"] = data[l3_cols].max(axis=1)
    return data


def quantile_thresholds(data: pd.DataFrame, train_cases: pd.DataFrame) -> dict[str, dict[float, float]]:
    train_windows = mark_windows(data, train_cases)
    clean = data[~train_windows]
    result = {}
    for score in ["l1_score", "l2_strict_score", "l2_enriched_score", "l2_log_score", "l2_trace_score", "l3_score"]:
        result[score] = {
            q: float(clean[score].quantile(q)) for q in [0.90, 0.95, 0.975, 0.99, 0.995]
        }
    return result


def candidate_configs(policy: str) -> list[Config]:
    if policy.startswith("aiops_binary"):
        return [
            Config(policy, "binary", q, 0.0, 0.0, p, 0, 0, w)
            for q in [0.90, 0.95, 0.975, 0.99, 0.995]
            for p in [1, 2]
            for w in [2, 5, 10]
        ]
    route = "modality_aware" if "modality_aware" in policy else "global"
    # A bounded, ordered severity grid avoids an uncontrolled 4x3x3 Cartesian search.
    # It still covers permissive, staged, conservative, and high-confidence escalation.
    threshold_paths = [
        (0.90, 0.90, 0.90),
        (0.95, 0.90, 0.90),
        (0.95, 0.95, 0.90),
        (0.95, 0.95, 0.95),
        (0.975, 0.95, 0.95),
        (0.99, 0.95, 0.95),
        (0.99, 0.99, 0.95),
        (0.99, 0.99, 0.99),
    ]
    configs = []
    for q1, q2, q3 in threshold_paths:
        for persistence in [1, 2]:
            for l4_window in [2, 5, 10]:
                configs.append(
                    Config(policy, "multilevel", q1, q2, q3, persistence, 2, 3, l4_window, route)
                )
    return configs


def config_thresholds(config: Config, thresholds: dict[str, dict[float, float]]) -> tuple[float, float, float]:
    l2_name = {
        "enriched": "l2_enriched_score",
        "log_only": "l2_log_score",
        "trace_only": "l2_trace_score",
    }.get(config.l2_features, "l2_strict_score")
    return (
        thresholds["l1_score"].get(config.q1, 0.0),
        thresholds[l2_name].get(config.q2, 0.0),
        thresholds["l3_score"].get(config.q3, 0.0),
    )


def simulation_arrays(data: pd.DataFrame) -> dict[str, object]:
    key = id(data)
    if key in SIMULATION_CACHE:
        return SIMULATION_CACHE[key]
    timestamps = np.sort(data["timestamp"].unique())
    components = sorted(data["component_id"].unique())
    time_pos = {value: i for i, value in enumerate(timestamps)}
    component_pos = {value: i for i, value in enumerate(components)}
    ti = data["timestamp"].map(time_pos).to_numpy(dtype=np.int32)
    ci = data["component_id"].map(component_pos).to_numpy(dtype=np.int16)
    shape = (len(timestamps), len(components))
    arrays: dict[str, object] = {
        "timestamps": timestamps,
        "components": components,
        "time_index": ti,
        "component_index": ci,
    }
    valid = np.zeros(shape, dtype=bool)
    valid[ti, ci] = True
    arrays["valid"] = valid
    for name in ["l1_score", "l2_strict_score", "l2_enriched_score", "l2_log_score", "l2_trace_score", "l3_score"]:
        matrix = np.zeros(shape, dtype=np.float64)
        matrix[ti, ci] = data[name].to_numpy(dtype=np.float64)
        arrays[name] = matrix
    SIMULATION_CACHE[key] = arrays
    return arrays


def simulate(data: pd.DataFrame, config: Config, thresholds: dict[str, dict[float, float]]) -> np.ndarray:
    t1, t2, t3 = config_thresholds(config, thresholds)
    arrays = simulation_arrays(data)
    timestamps = arrays["timestamps"]
    valid = arrays["valid"]
    l1 = arrays["l1_score"]
    l2_name = {
        "enriched": "l2_enriched_score",
        "log_only": "l2_log_score",
        "trace_only": "l2_trace_score",
    }.get(config.l2_features, "l2_strict_score")
    l2 = arrays[l2_name]
    if config.route == "modality_aware":
        l2 = arrays["l2_trace_score"]
    l3 = arrays["l3_score"]
    component_count = len(arrays["components"])
    level_matrix = np.ones(valid.shape, dtype=np.int8)
    state = np.ones(component_count, dtype=np.int8)
    timer = np.zeros(component_count, dtype=np.int16)
    l2_consecutive = np.zeros(component_count, dtype=np.int8)
    l3_consecutive = np.zeros(component_count, dtype=np.int8)
    global_l4_timer = 0
    last_ts = None
    needed = 1 if config.no_persistence else config.persistence
    for index, ts in enumerate(timestamps):
        if last_ts is not None and ts - last_ts > 60:
            state[:] = 1
            timer[:] = 0
            l2_consecutive[:] = 0
            l3_consecutive[:] = 0
            global_l4_timer = 0
        last_ts = ts
        active = valid[index]
        if global_l4_timer > 0:
            state[:] = 4
            timer[:] = global_l4_timer
            level_matrix[index, active] = 4
            global_l4_timer -= 1
            if global_l4_timer == 0:
                state[:] = 1
                timer[:] = 0
            continue
        if config.family == "binary":
            suspicious = active & (l1[index] >= t1)
            l2_consecutive[suspicious] += 1
            l2_consecutive[active & ~suspicious] = 0
            broad_trigger = bool(np.any(l2_consecutive >= needed))
        else:
            at1 = active & (state == 1)
            suspicious = at1 & (l1[index] >= t1)
            l2_consecutive[suspicious] += 1
            l2_consecutive[at1 & ~suspicious] = 0
            enter2 = at1 & (l2_consecutive >= needed)
            state[enter2] = 3 if config.no_l2 else 2
            timer[enter2] = config.l3_window if config.no_l2 else config.l2_window
            l2_consecutive[enter2] = 0

            at2 = active & (state == 2)
            confirmed = at2 & (l2[index] >= t2)
            l2_consecutive[confirmed] += 1
            l2_consecutive[at2 & ~confirmed] = 0
            enter3 = at2 & (l2_consecutive >= needed)
            broad_trigger = bool(np.any(enter3)) if config.no_l3 else False
            if not config.no_l3:
                state[enter3] = 3
                timer[enter3] = config.l3_window
            l2_consecutive[enter3] = 0
            remain2 = at2 & ~enter3
            timer[remain2] -= 1
            leave2 = remain2 & (timer <= 0)
            if not config.no_deescalation:
                state[leave2] = 1

            at3 = active & (state == 3)
            diagnostic = at3 & (l3[index] >= t3)
            l3_consecutive[diagnostic] += 1
            l3_consecutive[at3 & ~diagnostic] = 0
            enter4 = at3 & (l3_consecutive >= needed)
            broad_trigger = broad_trigger or bool(np.any(enter4))
            l3_consecutive[enter4] = 0
            remain3 = at3 & ~enter4
            timer[remain3] -= 1
            leave3 = remain3 & (timer <= 0)
            if not config.no_deescalation:
                state[leave3] = 2 if not config.no_l2 else 1
                timer[leave3] = config.l2_window if not config.no_l2 else 0
        if broad_trigger:
            state[:] = 4
            timer[:] = config.l4_window
            global_l4_timer = config.l4_window - 1
        level_matrix[index, active] = state[active]
    return level_matrix[arrays["time_index"], arrays["component_index"]]


def first_at_level(frame: pd.DataFrame, level: int, start: int, end: int) -> float:
    rows = frame[(frame["timestamp"] >= start - 59) & (frame["timestamp"] <= end) & (frame["level"] >= level)]
    return float(rows["timestamp"].min()) if len(rows) else math.nan


def case_results(data: pd.DataFrame, levels: np.ndarray, cases: pd.DataFrame, config: Config, offset: int) -> pd.DataFrame:
    frame = data[["component_id", "timestamp"]].copy()
    frame["level"] = levels
    groups = {k: v for k, v in frame.groupby("component_id")}
    rows = []
    for case in cases.itertuples(index=False):
        group = groups.get(case.component_id, frame.iloc[0:0])
        row = {
            "split_offset": offset,
            "policy": config.policy,
            "family": config.family,
            "case_id": case.case_id,
            "split": case.split,
            "component_id": case.component_id,
            "failure_type": case.failure_type,
            "fault_start_ts": case.timestamp,
        }
        for level in [2, 3, 4]:
            first = first_at_level(group, level, case.timestamp, case.timestamp + WINDOW_SECONDS)
            hit = int(math.isfinite(first))
            delay = max(0.0, first - case.timestamp) if hit else math.nan
            row[f"level{level}_hit"] = hit
            row[f"level{level}_early_hit"] = int(hit and delay <= EARLY_SECONDS)
            row[f"level{level}_delay_seconds"] = delay
        rows.append(row)
    return pd.DataFrame(rows)


def transition_counts(data: pd.DataFrame, levels: np.ndarray, clean_mask: pd.Series) -> dict[str, float]:
    frame = data[["component_id", "timestamp"]].copy()
    frame["level"] = levels
    frame["clean"] = clean_mask.values
    result = {}
    for level in [2, 3, 4]:
        total = clean = 0
        for _, group in frame.groupby("component_id", sort=False):
            prev = group["level"].shift(1).fillna(1)
            entries = group["level"].ge(level) & prev.lt(level)
            total += int(entries.sum())
            clean += int((entries & group["clean"]).sum())
        result[f"all_level{level}_entries"] = total
        result[f"clean_level{level}_entries"] = clean
    return result


def summarize(
    data: pd.DataFrame,
    levels: np.ndarray,
    cases_result: pd.DataFrame,
    config: Config,
    offset: int,
    clean_mask: pd.Series,
    weight_name: str = "w_1_2_5_10",
) -> dict[str, object]:
    weights = WEIGHT_SETS[weight_name]
    eval_cases = cases_result[cases_result["split"] == "eval"]
    row: dict[str, object] = {
        "split_offset": offset,
        "policy": config.policy,
        "family": config.family,
        "weight_set": weight_name,
        **asdict(config),
        "eval_cases": len(eval_cases),
        "clean_component_minutes": int(clean_mask.sum()),
    }
    for level in [2, 3, 4]:
        delays = eval_cases.loc[eval_cases[f"level{level}_hit"].eq(1), f"level{level}_delay_seconds"]
        row[f"level{level}_hit_rate"] = float(eval_cases[f"level{level}_hit"].mean())
        row[f"level{level}_early_hit_rate"] = float(eval_cases[f"level{level}_early_hit"].mean())
        row[f"level{level}_missed_cases"] = int(eval_cases[f"level{level}_hit"].eq(0).sum())
        row[f"median_level{level}_delay_seconds"] = float(delays.median()) if len(delays) else math.nan
    for level in [1, 2, 3, 4]:
        mask = levels == level
        row[f"level{level}_component_minutes"] = int(mask.sum())
        row[f"clean_level{level}_component_minutes"] = int((mask & clean_mask.values).sum())
    row["non_level1_component_minutes"] = int((levels >= 2).sum())
    row["clean_non_level1_component_minutes"] = int(((levels >= 2) & clean_mask.values).sum())
    row["weighted_excess_cost"] = float(sum(weights[int(x)] - weights[1] for x in levels))
    row["clean_weighted_excess_cost"] = float(
        sum(weights[int(x)] - weights[1] for x in levels[clean_mask.values])
    )
    row["selected_log_metadata_rows"] = float(data.loc[levels >= 2, "log_count"].sum())
    row["selected_trace_metadata_rows"] = float(data.loc[levels >= 2, "trace_count"].sum())
    row["selected_trace_diagnostic_rows"] = float(data.loc[levels >= 3, "trace_count"].sum())
    row["selected_broad_multimodal_rows"] = float(
        data.loc[levels >= 4, ["log_count", "trace_count"]].sum().sum()
    )
    transitions = transition_counts(data, levels, clean_mask)
    row.update(transitions)
    clean_count = max(int(clean_mask.sum()), 1)
    for level in [2, 3, 4]:
        row[f"clean_level{level}_entries_per_10k_clean_minutes"] = (
            transitions[f"clean_level{level}_entries"] / clean_count * 10000
        )
    return row


def tune_summary(
    data: pd.DataFrame,
    levels: np.ndarray,
    cases_result: pd.DataFrame,
    config: Config,
    offset: int,
    tune_clean_mask: pd.Series,
) -> dict[str, object]:
    tune = cases_result[cases_result["split"] == "tune"]
    row: dict[str, object] = {"split_offset": offset, **asdict(config), "tune_cases": len(tune)}
    for level in [2, 3, 4]:
        row[f"tune_level{level}_early_hit_rate"] = float(tune[f"level{level}_early_hit"].mean())
        row[f"tune_level{level}_hit_rate"] = float(tune[f"level{level}_hit"].mean())
    row["tune_clean_weighted_excess_cost"] = float(
        sum(MAIN_WEIGHTS[int(x)] - 1 for x in levels[tune_clean_mask.values])
    )
    row["tune_clean_level4_minutes"] = int(((levels == 4) & tune_clean_mask.values).sum())
    row["tune_clean_non_level1_minutes"] = int(((levels >= 2) & tune_clean_mask.values).sum())
    return row


def choose_candidate(candidates: pd.DataFrame, policy: str) -> pd.Series:
    table = candidates.copy()
    if policy == "aiops_multilevel_global":
        fixed = table[
            table["q1"].eq(0.95) & table["q2"].eq(0.95) & table["q3"].eq(0.95)
            & table["persistence"].eq(1) & table["l4_window"].eq(5)
        ]
        return fixed.iloc[0]
    if policy == "aiops_binary_sensitivity_first":
        return table.sort_values(
            ["tune_level4_early_hit_rate", "tune_level4_hit_rate", "tune_clean_weighted_excess_cost"],
            ascending=[False, False, True],
        ).iloc[0]
    if policy == "aiops_binary_cost_aware":
        best = table["tune_level4_early_hit_rate"].max()
        feasible = table[table["tune_level4_early_hit_rate"] >= max(0.0, best - 0.10)]
        return feasible.sort_values(["tune_clean_weighted_excess_cost", "tune_level4_hit_rate"], ascending=[True, False]).iloc[0]
    benefit_cols = (
        ["tune_level4_early_hit_rate", "tune_level4_hit_rate"]
        if policy.startswith("aiops_binary")
        else ["tune_level2_early_hit_rate", "tune_level3_early_hit_rate", "tune_level4_early_hit_rate"]
    )
    # Select the knee only from the empirical tune Pareto frontier.
    values = table[benefit_cols + ["tune_clean_weighted_excess_cost"]].to_numpy(dtype=float)
    nondominated = np.ones(len(table), dtype=bool)
    for i in range(len(table)):
        for j in range(len(table)):
            if i == j:
                continue
            benefits_better = np.all(values[j, :-1] >= values[i, :-1])
            cost_better = values[j, -1] <= values[i, -1]
            strictly_better = np.any(values[j, :-1] > values[i, :-1]) or values[j, -1] < values[i, -1]
            if benefits_better and cost_better and strictly_better:
                nondominated[i] = False
                break
    table = table.loc[nondominated].copy()
    for col in benefit_cols:
        lo, hi = table[col].min(), table[col].max()
        table[f"norm_{col}"] = (table[col] - lo) / (hi - lo) if hi > lo else 1.0
    cost = "tune_clean_weighted_excess_cost"
    lo, hi = table[cost].min(), table[cost].max()
    table["norm_cost"] = (table[cost] - lo) / (hi - lo) if hi > lo else 0.0
    table["ideal_distance"] = np.sqrt(
        sum((1 - table[f"norm_{c}"]) ** 2 for c in benefit_cols) + table["norm_cost"] ** 2
    )
    return table.sort_values(["ideal_distance", cost]).iloc[0]


def row_to_config(row: pd.Series) -> Config:
    keys = Config.__dataclass_fields__.keys()
    values = {k: row[k] for k in keys}
    for key in ["persistence", "l2_window", "l3_window", "l4_window"]:
        values[key] = int(values[key])
    for key in ["q1", "q2", "q3"]:
        values[key] = float(values[key])
    for key in ["no_l2", "no_l3", "no_persistence", "no_deescalation"]:
        values[key] = bool(values[key])
    return Config(**values)


def selected_assignment_table(data: pd.DataFrame, levels: np.ndarray, config: Config, offset: int) -> pd.DataFrame:
    frame = data[
        [
            "component_id", "timestamp", "datetime_utc", "is_any_fault_window",
            "l1_score", "l2_strict_score", "l2_enriched_score", "l2_trace_score", "l3_score",
            "log_count", "trace_count", "trace_error_count", "trace_duration_mean", "trace_duration_max",
        ]
    ].copy()
    frame.insert(0, "split_offset", offset)
    frame.insert(1, "policy", config.policy)
    frame["level"] = levels
    return frame


def events_table(assignments: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (offset, policy, component), group in assignments.groupby(["split_offset", "policy", "component_id"], sort=False):
        previous = 1
        for row in group.sort_values("timestamp").itertuples(index=False):
            if row.level != previous:
                rows.append({
                    "split_offset": offset, "policy": policy, "component_id": component,
                    "timestamp": row.timestamp, "datetime_utc": row.datetime_utc,
                    "from_level": previous, "to_level": row.level,
                    "is_any_fault_window": row.is_any_fault_window,
                })
                previous = row.level
    return pd.DataFrame(rows)


def ablation_configs(main: Config) -> list[Config]:
    return [
        replace(main, policy="aiops_ablation_no_level2", no_l2=True),
        replace(main, policy="aiops_ablation_no_level3", no_l3=True),
        replace(main, policy="aiops_ablation_no_persistence", no_persistence=True),
        replace(main, policy="aiops_ablation_no_deescalation", no_deescalation=True),
        replace(main, policy="aiops_ablation_enriched_l2", l2_features="enriched"),
        replace(main, policy="aiops_ablation_no_logs", l2_features="trace_only"),
        replace(main, policy="aiops_ablation_no_traces", l2_features="log_only", no_l3=True),
        replace(main, policy="aiops_ablation_no_modality_aware", route="global"),
    ]


def create_figures(summary: pd.DataFrame, ablations: pd.DataFrame) -> None:
    main = summary[(summary["weight_set"] == "w_1_2_5_10")].copy()
    grouped = main.groupby("policy", as_index=False).agg(
        l2_early=("level2_early_hit_rate", "mean"),
        l3_early=("level3_early_hit_rate", "mean"),
        l4_early=("level4_early_hit_rate", "mean"),
        clean_cost=("clean_weighted_excess_cost", "mean"),
        l4_minutes=("level4_component_minutes", "mean"),
        non_l1=("non_level1_component_minutes", "mean"),
    )
    labels = grouped["policy"].str.replace("aiops_", "", regex=False)
    x = np.arange(len(grouped))
    width = 0.25
    plt.figure(figsize=(13, 6))
    plt.bar(x - width, grouped["l2_early"], width, label="Level >=2")
    plt.bar(x, grouped["l3_early"], width, label="Level >=3")
    plt.bar(x + width, grouped["l4_early"], width, label="Level >=4")
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.ylabel("Mean eval early-hit rate")
    plt.title("Aiops Step 7B: Escalation Effectiveness by Threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "aiops_step7b_fig_threshold_early_hit.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(grouped["clean_cost"], grouped["l2_early"], s=90)
    for row in grouped.itertuples(index=False):
        plt.annotate(row.policy.replace("aiops_", ""), (row.clean_cost, row.l2_early), fontsize=8)
    plt.xlabel("Mean clean weighted excess cost")
    plt.ylabel("Mean Level >=2 early-hit rate")
    plt.title("Aiops Step 7B: Suspicious Escalation vs Clean Cost")
    plt.tight_layout()
    plt.savefig(OUTPUT / "aiops_step7b_fig_suspicious_early_vs_clean_cost.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.bar(labels, grouped["non_l1"], label="Non-Level-1 minutes")
    plt.bar(labels, grouped["l4_minutes"], label="Level 4 minutes")
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Mean component-minutes")
    plt.title("Aiops Step 7B: Burden Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "aiops_step7b_fig_burden_distribution.png", dpi=180)
    plt.close()

    if len(ablations):
        a = ablations.groupby("policy", as_index=False).agg(
            l2=("level2_early_hit_rate", "mean"), l4=("level4_early_hit_rate", "mean"),
            cost=("clean_weighted_excess_cost", "mean")
        )
        plt.figure(figsize=(11, 6))
        plt.scatter(a["cost"], a["l2"], s=90)
        for row in a.itertuples(index=False):
            plt.annotate(row.policy.replace("aiops_ablation_", ""), (row.cost, row.l2), fontsize=8)
        plt.xlabel("Mean clean weighted excess cost")
        plt.ylabel("Mean Level >=2 early-hit rate")
        plt.title("Aiops Step 7B: Multi-Level Ablations")
        plt.tight_layout()
        plt.savefig(OUTPUT / "aiops_step7b_fig_ablations.png", dpi=180)
        plt.close()


def write_result_memo(summary: pd.DataFrame, ablations: pd.DataFrame, frozen_before: dict, frozen_after: dict) -> None:
    main = summary[summary["weight_set"] == "w_1_2_5_10"]
    means = main.groupby("policy", as_index=False).mean(numeric_only=True)
    binary = means[means["policy"] == "aiops_binary_global_pareto"].iloc[0]
    multi = means[means["policy"] == "aiops_multilevel_pareto"].iloc[0]
    modality = means[means["policy"] == "aiops_multilevel_modality_aware"].iloc[0]
    def f(row, key): return f"{row[key]:.4f}"
    l4_avoided = binary["level4_component_minutes"] - multi["level4_component_minutes"]
    clean_l4_avoided = binary["clean_level4_component_minutes"] - multi["clean_level4_component_minutes"]
    clean_non_l1_change = multi["clean_non_level1_component_minutes"] - binary["clean_non_level1_component_minutes"]
    clean_non_l1_word = "additional" if clean_non_l1_change >= 0 else "fewer"
    decision = (
        "PAPER_USABLE_MIXED_TRADEOFF"
        if l4_avoided > 0 and multi["level2_early_hit_rate"] > 0
        else "NEGATIVE_OR_INCONCLUSIVE"
    )
    text = f"""# Step 7B: Aiops Service-Level/Multimodal Multi-Level Experiment

Date: 2026-06-15

## Executive Decision

`{decision}`

This experiment used the accepted corrected component-minute artifact read-only and compared fair
metric-triggered binary escalation against gradual multi-level escalation over three split rotations.
The result is interpreted as an effectiveness-cost tradeoff, not as a requirement that multi-level
must beat binary.

## Primary Mean Results Across Three Rotations

| policy | L>=2 early-hit | L>=3 early-hit | L>=4 early-hit | L4 component-minutes | clean weighted excess cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| binary global Pareto | {f(binary, 'level2_early_hit_rate')} | {f(binary, 'level3_early_hit_rate')} | {f(binary, 'level4_early_hit_rate')} | {binary['level4_component_minutes']:.1f} | {binary['clean_weighted_excess_cost']:.1f} |
| multi-level Pareto | {f(multi, 'level2_early_hit_rate')} | {f(multi, 'level3_early_hit_rate')} | {f(multi, 'level4_early_hit_rate')} | {multi['level4_component_minutes']:.1f} | {multi['clean_weighted_excess_cost']:.1f} |
| multi-level modality-aware | {f(modality, 'level2_early_hit_rate')} | {f(modality, 'level3_early_hit_rate')} | {f(modality, 'level4_early_hit_rate')} | {modality['level4_component_minutes']:.1f} | {modality['clean_weighted_excess_cost']:.1f} |

Compared with the binary global Pareto policy, the multi-level Pareto policy changed:

- Level 4 component-minutes by `{l4_avoided:.1f}` avoided;
- clean Level 4 component-minutes by `{clean_l4_avoided:.1f}` avoided;
- clean non-Level-1 component-minutes by `{abs(clean_non_l1_change):.1f}` {clean_non_l1_word} minutes.

## Interpretation Boundaries

- Level 1 is a service-metric aggregate proxy, not zero telemetry.
- Level 2 uses strict count/status metadata in the primary analysis. Regex-derived abnormal-log count
  is an enriched sensitivity ablation.
- Level 3 uses trace-duration evidence. `operation_span_count` is excluded because it is redundant
  with `trace_count` in the corrected artifact.
- Level 4 is a bounded broad multimodal aggregate capture approximation, not literal full capture.
- Fault labels are used for evaluation and split construction, never for policy routing.
- Costs are proxies, not measured runtime overhead.
- Clean periods are inferred outside policy fault windows.

## Frozen Output Protection

- Before: `{json.dumps(frozen_before, sort_keys=True)}`
- After: `{json.dumps(frozen_after, sort_keys=True)}`
- Unchanged: `{frozen_before == frozen_after}`

## Paper-Facing Decision

Use this result only with the separately reported Level >=2, Level >=3, and Level >=4 effectiveness
metrics and the explicit burden shift. Do not say that multi-level simply beats binary. Aiops remains
a complementary multimodal setting whose behavior may differ from GAIA.
"""
    (OUTPUT / "Step_7B_Aiops_Multi_Level_Results_2026-06-15.md").write_text(text, encoding="utf-8")


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty output folder: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    accepted = json.loads(ACCEPTANCE_MANIFEST.read_text(encoding="utf-8"))
    if not accepted.get("accepted_for_step7b_input"):
        raise RuntimeError("Corrected artifact is not accepted for Step 7B.")
    expected_hash = accepted["audit_outputs_sha256"][FEATURE_FILE.name]
    if sha256(FEATURE_FILE) != expected_hash:
        raise RuntimeError("Corrected artifact hash mismatch.")
    frozen_before = frozen_snapshot()
    data = pd.read_csv(FEATURE_FILE)
    cases_base = pd.read_csv(CASE_FILE)
    numeric = METRIC_FIELDS + ENRICHED_L2_FIELDS + L3_FIELDS
    for field in numeric:
        data[field] = pd.to_numeric(data[field], errors="coerce").fillna(0.0)
    data["timestamp"] = pd.to_numeric(data["timestamp"], errors="raise").astype(int)
    data = data.sort_values(["timestamp", "component_id"]).reset_index(drop=True)
    cases_base["timestamp"] = pd.to_numeric(cases_base["timestamp"], errors="raise").astype(int)

    candidate_rows, selection_rows, summary_rows = [], [], []
    case_frames, assignment_frames, ablation_rows, fault_rows = [], [], [], []
    selected_configs: dict[int, dict[str, Config]] = {}
    policies = [
        "aiops_binary_global_pareto",
        "aiops_binary_cost_aware",
        "aiops_binary_sensitivity_first",
        "aiops_multilevel_global",
        "aiops_multilevel_pareto",
        "aiops_multilevel_modality_aware",
    ]
    for offset in SPLIT_OFFSETS:
        print(f"[Step 7B] split rotation {offset}: scoring and tuning")
        cases = assign_splits(cases_base, offset)
        scored = add_scores(data, cases[cases["split"] == "train"], cases)
        thresholds = quantile_thresholds(scored, cases[cases["split"] == "train"])
        tune_known_cases = cases[cases["split"].isin(["train", "tune"])]
        tune_clean_mask = ~mark_windows(scored, tune_known_cases)
        all_clean_mask = ~mark_windows(scored, cases)
        selected_configs[offset] = {}
        for policy in policies:
            rows = []
            for config in candidate_configs(policy):
                levels = simulate(scored, config, thresholds)
                results = case_results(scored, levels, cases, config, offset)
                rows.append(tune_summary(scored, levels, results, config, offset, tune_clean_mask))
            candidate = pd.DataFrame(rows)
            candidate_rows.append(candidate)
            chosen_row = choose_candidate(candidate, policy)
            chosen = row_to_config(chosen_row)
            selected_configs[offset][policy] = chosen
            selection_rows.append({**asdict(chosen), "split_offset": offset, **{
                k: chosen_row[k] for k in chosen_row.index if str(k).startswith("tune_")
            }})
            levels = simulate(scored, chosen, thresholds)
            results = case_results(scored, levels, cases, chosen, offset)
            case_frames.append(results)
            for weight_name in WEIGHT_SETS:
                summary_rows.append(summarize(scored, levels, results, chosen, offset, all_clean_mask, weight_name))
            assignment_frames.append(selected_assignment_table(scored, levels, chosen, offset))
            eval_results = results[results["split"] == "eval"]
            for fault, group in eval_results.groupby("failure_type"):
                fault_rows.append({
                    "split_offset": offset, "policy": policy, "failure_type": fault, "cases": len(group),
                    **{f"level{l}_early_hit_rate": group[f"level{l}_early_hit"].mean() for l in [2, 3, 4]},
                    **{f"level{l}_hit_rate": group[f"level{l}_hit"].mean() for l in [2, 3, 4]},
                })
        print(f"[Step 7B] split rotation {offset}: required ablations")
        main_config = selected_configs[offset]["aiops_multilevel_modality_aware"]
        for config in ablation_configs(main_config):
            levels = simulate(scored, config, thresholds)
            results = case_results(scored, levels, cases, config, offset)
            ablation_rows.append(summarize(scored, levels, results, config, offset, all_clean_mask))

    candidates = pd.concat(candidate_rows, ignore_index=True)
    selections = pd.DataFrame(selection_rows)
    summaries = pd.DataFrame(summary_rows)
    cases_out = pd.concat(case_frames, ignore_index=True)
    assignments = pd.concat(assignment_frames, ignore_index=True)
    events = events_table(assignments)
    ablations = pd.DataFrame(ablation_rows)
    by_fault = pd.DataFrame(fault_rows)

    main_summary = summaries[summaries["weight_set"] == "w_1_2_5_10"].copy()
    robustness = main_summary.groupby("policy", as_index=False).agg(
        mean_level2_early_hit=("level2_early_hit_rate", "mean"),
        min_level2_early_hit=("level2_early_hit_rate", "min"),
        mean_level3_early_hit=("level3_early_hit_rate", "mean"),
        mean_level4_early_hit=("level4_early_hit_rate", "mean"),
        mean_level4_minutes=("level4_component_minutes", "mean"),
        mean_clean_weighted_cost=("clean_weighted_excess_cost", "mean"),
        mean_clean_non_level1_minutes=("clean_non_level1_component_minutes", "mean"),
    )
    occupancy_cols = [
        "split_offset", "policy", "weight_set", "level1_component_minutes", "level2_component_minutes",
        "level3_component_minutes", "level4_component_minutes", "clean_level1_component_minutes",
        "clean_level2_component_minutes", "clean_level3_component_minutes", "clean_level4_component_minutes",
        "non_level1_component_minutes", "clean_non_level1_component_minutes", "weighted_excess_cost",
        "clean_weighted_excess_cost",
    ]
    modality_cols = [
        "split_offset", "policy", "selected_log_metadata_rows", "selected_trace_metadata_rows",
        "selected_trace_diagnostic_rows", "selected_broad_multimodal_rows",
    ]
    candidates.to_csv(OUTPUT / "aiops_step7b_candidate_tuning_2026-06-15.csv", index=False)
    selections.to_csv(OUTPUT / "aiops_step7b_policy_selection_2026-06-15.csv", index=False)
    cases_out.to_csv(OUTPUT / "aiops_step7b_policy_case_results_2026-06-15.csv", index=False)
    summaries.to_csv(OUTPUT / "aiops_step7b_policy_summary_2026-06-15.csv", index=False)
    by_fault.to_csv(OUTPUT / "aiops_step7b_summary_by_fault_2026-06-15.csv", index=False)
    assignments.to_csv(OUTPUT / "aiops_step7b_level_assignments_2026-06-15.csv", index=False)
    events.to_csv(OUTPUT / "aiops_step7b_level_events_2026-06-15.csv", index=False)
    main_summary[occupancy_cols].to_csv(OUTPUT / "aiops_step7b_cost_and_occupancy_2026-06-15.csv", index=False)
    main_summary[modality_cols].to_csv(OUTPUT / "aiops_step7b_modality_volume_cost_2026-06-15.csv", index=False)
    robustness.to_csv(OUTPUT / "aiops_step7b_split_robustness_2026-06-15.csv", index=False)
    ablations.to_csv(OUTPUT / "aiops_step7b_ablations_2026-06-15.csv", index=False)
    create_figures(summaries, ablations)
    frozen_after = frozen_snapshot()
    if frozen_before != frozen_after:
        raise RuntimeError("Frozen Aiops outputs changed during Step 7B.")
    write_result_memo(summaries, ablations, frozen_before, frozen_after)
    outputs = sorted(p for p in OUTPUT.iterdir() if p.is_file())
    manifest = {
        "status": "step7b_complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "accepted_input_artifact": str(FEATURE_FILE),
        "accepted_input_sha256": expected_hash,
        "cases": len(cases_base),
        "component_minutes": len(data),
        "components": int(data["component_id"].nunique()),
        "split_offsets": SPLIT_OFFSETS,
        "level4_terminology": "bounded broad multimodal aggregate capture approximation",
        "frozen_outputs_unchanged": frozen_before == frozen_after,
        "outputs_sha256": {p.name: sha256(p) for p in outputs},
        "limitations": [
            "Costs are proxies rather than measured runtime overhead.",
            "Clean periods are inferred outside policy windows.",
            "Level 4 is not literal full capture.",
            "Level 3 uses trace-duration aggregates only.",
            "The simulation is retrospective, not a deployed controller.",
        ],
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Step 7B] complete: {OUTPUT}")


if __name__ == "__main__":
    main()
