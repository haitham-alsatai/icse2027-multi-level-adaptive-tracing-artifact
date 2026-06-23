from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent.parent
OUTPUT_DIR = ROOT / "gaia_step6c_multilevel_tracing"

TRACE_FILE = WORKSPACE / "05_data_dependencies" / "gaia_integrated_experiment" / "trace_service_minute.csv"
METRIC_FILE = WORKSPACE / "05_data_dependencies" / "gaia_integrated_experiment" / "metric_service_minute.csv"
RUN_FILE = WORKSPACE / "05_data_dependencies" / "gaia_run" / "run" / "run_table_2021-07.csv"
OLD_OUTPUT_DIR = WORKSPACE / "03_pilot_experiment" / "gaia_unified_cross_fault_triggering"

ROLLING_WINDOW = 10
TRIGGER_LOOKBACK_MINUTES = 1
EARLY_TRIGGER_DEADLINES = [0, 1, 2, 5]
PRIMARY_EARLY_DEADLINE = 1
SPLIT_OFFSETS = [0, 1, 2]
RANDOM_STATE = 7

SIGNAL_COLUMNS = [
    "max_latency_ms",
    "mean_latency_ms",
    "error_rows",
    "trace_rows",
    "cpu",
    "memory",
]

LEVEL1_SIGNALS = ["max_latency_ms", "mean_latency_ms", "error_rows"]
LEVEL2_SIGNALS = ["trace_rows", "cpu", "memory"]

CORE_FAULT_SERVICE_PAIRS = [
    ("qr_expired", "mobservice1"),
    ("qr_expired", "mobservice2"),
    ("memory", "dbservice1"),
    ("memory", "dbservice2"),
    ("memory", "mobservice1"),
    ("memory", "mobservice2"),
    ("memory", "webservice1"),
    ("memory", "webservice2"),
    ("file_move", "webservice1"),
    ("file_move", "webservice2"),
]

SPLIT_CAPS = {
    "qr_expired": 80,
    "memory": 20,
    "file_move": 7,
}

WEIGHT_SETS = {
    "w_1_2_5_10": {1: 1.0, 2: 2.0, 3: 5.0, 4: 10.0},
    "w_1_2_4_8": {1: 1.0, 2: 2.0, 3: 4.0, 4: 8.0},
    "w_1_3_9_27": {1: 1.0, 2: 3.0, 3: 9.0, 4: 27.0},
    "w_1_2_5_20": {1: 1.0, 2: 2.0, 3: 5.0, 4: 20.0},
}

MAIN_WEIGHT_SET = "w_1_2_5_10"


@dataclass(frozen=True)
class PolicyConfig:
    policy: str
    policy_family: str
    low_threshold: float
    medium_threshold: float
    high_threshold: float
    persistence: str
    level4_window_minutes: int
    cooldown_minutes: int
    objective: str
    fault: str = "global"
    no_level2: bool = False
    no_level3: bool = False
    no_persistence: bool = False
    no_cooldown: bool = False
    no_deescalation: bool = False


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trace = pd.read_csv(TRACE_FILE, parse_dates=["minute"])
    metric = pd.read_csv(METRIC_FILE, parse_dates=["minute"])
    runs = pd.read_csv(RUN_FILE, usecols=["service", "message"])
    return trace, metric, runs


def selected_pairs_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [{"fault": fault, "service": service, "scope": "core"} for fault, service in CORE_FAULT_SERVICE_PAIRS]
    )


def load_service_minute_data(trace: pd.DataFrame, metric: pd.DataFrame) -> pd.DataFrame:
    data = trace.merge(metric, on=["service", "minute"], how="outer")
    data = data.sort_values(["service", "minute"]).reset_index(drop=True)

    numeric_columns = sorted(
        set(SIGNAL_COLUMNS + ["latency_sum", "trace_bytes", "metric_samples", "metric_bytes"])
        & set(data.columns)
    )
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0.0)
    return data


def add_rolling_features(data: pd.DataFrame, selected_services: list[str]) -> pd.DataFrame:
    data = data[data["service"].isin(selected_services)].copy()
    data = data.sort_values(["service", "minute"]).reset_index(drop=True)
    parts: list[pd.DataFrame] = []
    for _, group in data.groupby("service", sort=False):
        group = group.copy()
        for signal in SIGNAL_COLUMNS:
            prev_mean = group[signal].rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).mean().shift(1)
            prev_std = (
                group[signal]
                .rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW)
                .std(ddof=0)
                .shift(1)
                .fillna(0.0)
            )
            denom = prev_std.clip(lower=1e-6)
            group[f"{signal}_prev_mean"] = prev_mean
            group[f"{signal}_prev_std"] = prev_std
            group[f"{signal}_z"] = ((group[signal] - prev_mean) / denom).replace([np.inf, -np.inf], np.nan)
            group[f"{signal}_delta"] = group[signal] - prev_mean
        parts.append(group)
    data = pd.concat(parts, ignore_index=True)
    data["minute_key"] = data["minute"].astype("datetime64[us]").astype("int64")
    return data


def parse_fault_windows(runs: pd.DataFrame) -> pd.DataFrame:
    memory_cpu_pattern = re.compile(r"start at ([\d\-: .]+) and lasts ([\d.]+) seconds")
    file_move_pattern = re.compile(r"start with ([\d\-: .]+), last for ([\d.]+) seconds")
    rows: list[dict[str, object]] = []

    for row in runs.itertuples(index=False):
        service = str(row.service)
        message = str(row.message)
        start = None
        end = None
        fault = None

        if "[memory_anomalies]" in message:
            match = memory_cpu_pattern.search(message)
            fault = "memory"
            if match:
                ts = pd.to_datetime(match.group(1))
                duration = min(float(match.group(2)), 600.0)
                start = ts.floor("min")
                end = (ts + pd.Timedelta(seconds=duration)).ceil("min")
        elif "file moving program" in message.lower():
            match = file_move_pattern.search(message)
            fault = "file_move"
            if match:
                ts = pd.to_datetime(match.group(1))
                duration = min(float(match.group(2)), 600.0)
                start = ts.floor("min")
                end = (ts + pd.Timedelta(seconds=duration)).ceil("min")
        elif "qr code expired" in message.lower():
            match = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", message)
            fault = "qr_expired"
            if match:
                ts = pd.to_datetime(match.group(1))
                start = ts.floor("min")
                end = (ts + pd.Timedelta(seconds=30)).ceil("min")

        if start is not None and end is not None:
            rows.append(
                {
                    "service": service,
                    "fault": fault,
                    "start_time": start,
                    "end_time": end,
                    "duration_minutes": (end - start).total_seconds() / 60.0,
                    "case_id": f"{fault}_{service}_{int(start.timestamp())}",
                }
            )
    windows = pd.DataFrame(rows)
    if windows.empty:
        return windows
    return windows.sort_values(["fault", "service", "start_time"]).reset_index(drop=True)


def select_fault_windows(windows: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    selected = windows.merge(pairs, on=["fault", "service"], how="inner")
    return selected.sort_values(["scope", "fault", "service", "start_time"]).reset_index(drop=True)


def split_cases(selected_windows: pd.DataFrame, split_offset: int) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for (scope, fault, service), group in selected_windows.groupby(["scope", "fault", "service"], sort=True):
        group = group.sort_values("start_time").reset_index(drop=True)
        cap = SPLIT_CAPS.get(fault, len(group) // 3)
        eval_part = group.iloc[split_offset % 3 :: 3].head(cap).copy()
        tune_part = group.iloc[(split_offset + 1) % 3 :: 3].head(cap).copy()
        train_part = group.iloc[(split_offset + 2) % 3 :: 3].head(cap).copy()
        eval_part["split"] = "eval"
        tune_part["split"] = "tune"
        train_part["split"] = "train"
        eval_part["split_offset"] = split_offset
        tune_part["split_offset"] = split_offset
        train_part["split_offset"] = split_offset
        parts.extend([eval_part, tune_part, train_part])
    split_df = pd.concat(parts, ignore_index=True)
    return split_df.sort_values(["scope", "fault", "service", "split", "start_time"]).reset_index(drop=True)


def mark_fault_minutes(data: pd.DataFrame, selected_windows: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["is_any_fault"] = False
    service_fault_minutes: dict[str, set[int]] = {service: set() for service in data["service"].unique()}
    for row in selected_windows.itertuples(index=False):
        minute_range = pd.date_range(row.start_time, row.end_time, freq="min")
        minute_keys = minute_range.astype("datetime64[us]").astype("int64")
        service_fault_minutes.setdefault(row.service, set()).update(int(value) for value in minute_keys)
    for service, keys in service_fault_minutes.items():
        mask = data["service"].eq(service)
        data.loc[mask, "is_any_fault"] = data.loc[mask, "minute_key"].isin(keys)
    return data


def add_scores(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    for signal in SIGNAL_COLUMNS:
        data[f"{signal}_z_pos"] = data[f"{signal}_z"].clip(lower=0).fillna(0.0)
    primary_stack = data[[f"{signal}_z_pos" for signal in LEVEL1_SIGNALS]]
    context_stack = data[[f"{signal}_z_pos" for signal in LEVEL2_SIGNALS]]
    data["primary_suspicion_score"] = primary_stack.max(axis=1)
    data["context_suspicion_score"] = context_stack.max(axis=1)
    data["combined_suspicion_score"] = np.maximum(
        data["primary_suspicion_score"], 0.75 * data["context_suspicion_score"]
    )
    data["dataset_volume_proxy"] = dataset_volume_proxy(data)
    return data


def dataset_volume_proxy(data: pd.DataFrame) -> pd.Series:
    trace_rows = data.get("trace_rows", pd.Series(0.0, index=data.index)).fillna(0.0)
    metric_samples = data.get("metric_samples", pd.Series(0.0, index=data.index)).fillna(0.0)
    trace_bytes = data.get("trace_bytes", pd.Series(0.0, index=data.index)).fillna(0.0)
    metric_bytes = data.get("metric_bytes", pd.Series(0.0, index=data.index)).fillna(0.0)
    rows_scale = max(float((trace_rows + metric_samples).quantile(0.95)), 1.0)
    bytes_scale = max(float((trace_bytes + metric_bytes).quantile(0.95)), 1.0)
    return ((trace_rows + metric_samples) / rows_scale + (trace_bytes + metric_bytes) / bytes_scale).clip(0, 10)


def threshold_mask(data: pd.DataFrame, threshold: float) -> pd.Series:
    return data["combined_suspicion_score"].ge(threshold)


def persistence_mask(raw: pd.Series, data: pd.DataFrame, mode: str) -> pd.Series:
    if mode in {"none", "", None}:
        return raw
    parts: list[pd.Series] = []
    raw_frame = pd.DataFrame({"service": data["service"], "raw": raw.astype(int)})
    for _, group in raw_frame.groupby("service", sort=False):
        if mode == "consec2":
            persisted = group["raw"].rolling(2, min_periods=2).sum().ge(2)
        elif mode == "two_of_3":
            persisted = group["raw"].rolling(3, min_periods=2).sum().ge(2)
        elif mode == "three_of_5":
            persisted = group["raw"].rolling(5, min_periods=3).sum().ge(3)
        else:
            persisted = group["raw"].astype(bool)
        parts.append(pd.Series(persisted.values, index=group.index))
    return pd.concat(parts).sort_index().astype(bool)


def apply_level_window_and_cooldown(
    data: pd.DataFrame,
    start_mask: pd.Series,
    target_services: Iterable[str],
    window_minutes: int,
    cooldown_minutes: int,
    level: int,
    broad_scope: bool = False,
) -> pd.Series:
    out = pd.Series(False, index=data.index)
    selected_services = sorted(set(target_services))
    start_rows = data.loc[start_mask, ["service", "minute"]].sort_values(["service", "minute"])
    if start_rows.empty:
        return out

    if broad_scope:
        event_times = sorted(pd.to_datetime(start_rows["minute"].unique()))
        next_allowed = pd.Timestamp.min
        active_keys: set[int] = set()
        for ts in event_times:
            if ts >= next_allowed:
                for offset in range(window_minutes):
                    active_keys.add(timestamp_key(ts + pd.Timedelta(minutes=offset)))
                next_allowed = ts + pd.Timedelta(minutes=window_minutes + cooldown_minutes)
        out.loc[data["service"].isin(selected_services) & data["minute_key"].isin(active_keys)] = True
        return out

    active_by_service: dict[str, set[int]] = {service: set() for service in selected_services}
    for service, group in start_rows.groupby("service", sort=False):
        next_allowed = pd.Timestamp.min
        for ts in pd.to_datetime(group["minute"].values):
            ts = pd.Timestamp(ts)
            if ts < next_allowed:
                continue
            for offset in range(window_minutes):
                active_by_service.setdefault(service, set()).add(timestamp_key(ts + pd.Timedelta(minutes=offset)))
            next_allowed = ts + pd.Timedelta(minutes=window_minutes + cooldown_minutes)
    for service, keys in active_by_service.items():
        if keys:
            out.loc[data["service"].eq(service) & data["minute_key"].isin(keys)] = True
    return out


def timestamp_key(ts: pd.Timestamp) -> int:
    return int(pd.Timestamp(ts).to_datetime64().astype("datetime64[us]").astype(np.int64))


def assign_levels(data: pd.DataFrame, config: PolicyConfig, target_services: list[str]) -> pd.Series:
    low_raw = threshold_mask(data, config.low_threshold)
    med_raw = threshold_mask(data, config.medium_threshold)
    high_raw = threshold_mask(data, config.high_threshold)

    persistence_mode = "none" if config.no_persistence else config.persistence
    med = persistence_mask(med_raw, data, persistence_mode)
    high = persistence_mask(high_raw, data, persistence_mode)

    cooldown = 0 if config.no_cooldown else config.cooldown_minutes
    l2 = low_raw if not config.no_level2 else pd.Series(False, index=data.index)
    l3_start = med if not config.no_level3 else pd.Series(False, index=data.index)
    l4_start = high

    level = pd.Series(1, index=data.index, dtype="int8")
    if l2.any():
        level.loc[l2] = np.maximum(level.loc[l2], 2)

    if l3_start.any():
        l3 = apply_level_window_and_cooldown(
            data,
            l3_start,
            target_services=target_services,
            window_minutes=1 if config.no_deescalation else 3,
            cooldown_minutes=0 if config.no_deescalation else cooldown,
            level=3,
            broad_scope=False,
        )
        level.loc[l3] = np.maximum(level.loc[l3], 3)

    if l4_start.any():
        l4 = apply_level_window_and_cooldown(
            data,
            l4_start,
            target_services=target_services,
            window_minutes=config.level4_window_minutes,
            cooldown_minutes=0 if config.no_cooldown else cooldown,
            level=4,
            broad_scope=True,
        )
        level.loc[l4] = np.maximum(level.loc[l4], 4)
    return level


def assign_binary_levels(data: pd.DataFrame, config: PolicyConfig, target_services: list[str]) -> pd.Series:
    raw = threshold_mask(data, config.high_threshold)
    high = raw if config.no_persistence else persistence_mask(raw, data, config.persistence)
    l4 = apply_level_window_and_cooldown(
        data,
        high,
        target_services=target_services,
        window_minutes=config.level4_window_minutes,
        cooldown_minutes=0 if config.no_cooldown else config.cooldown_minutes,
        level=4,
        broad_scope=True,
    )
    level = pd.Series(1, index=data.index, dtype="int8")
    level.loc[l4] = 4
    return level


def assign_fault_aware_levels(
    data: pd.DataFrame,
    configs: list[PolicyConfig],
    target_services: list[str],
    binary: bool,
) -> tuple[pd.Series, dict[str, pd.Series]]:
    level = pd.Series(1, index=data.index, dtype="int8")
    by_fault: dict[str, pd.Series] = {}
    for config in configs:
        current = (
            assign_binary_levels(data, config, target_services)
            if binary
            else assign_levels(data, config, target_services)
        )
        by_fault[config.fault] = current
        level = pd.Series(np.maximum(level.values, current.values), index=data.index, dtype="int8")
    return level, by_fault


def summarize_levels(
    data: pd.DataFrame,
    level: pd.Series,
    split_offset: int,
    policy: str,
    policy_family: str,
    weight_name: str,
    weights: dict[int, float],
) -> dict[str, object]:
    clean = ~data["is_any_fault"]
    level_values = level.astype(int)
    row: dict[str, object] = {
        "split_offset": split_offset,
        "policy": policy,
        "policy_family": policy_family,
        "weight_set": weight_name,
        "service_minutes": int(len(data)),
        "clean_service_minutes": int(clean.sum()),
        "fault_service_minutes": int((~clean).sum()),
    }
    for lev in [1, 2, 3, 4]:
        mask = level_values.eq(lev)
        row[f"level{lev}_service_minutes"] = int(mask.sum())
        row[f"level{lev}_fraction"] = float(mask.mean()) if len(mask) else 0.0
        row[f"clean_level{lev}_minutes"] = int((mask & clean).sum())
        row[f"fault_level{lev}_minutes"] = int((mask & ~clean).sum())
    row["weighted_level_cost"] = float(sum(weights[int(v)] for v in level_values))
    row["weighted_excess_cost"] = float(sum(weights[int(v)] - weights[1] for v in level_values))
    multipliers = level_values.map({1: 0.0, 2: 0.5, 3: 2.0, 4: 5.0}).astype(float)
    row["dataset_derived_excess_cost"] = float((multipliers * data["dataset_volume_proxy"]).sum())
    row["clean_weighted_excess_cost"] = float(
        sum(weights[int(v)] - weights[1] for v in level_values.loc[clean])
    )
    row["level4_service_minutes"] = int(level_values.eq(4).sum())
    row["clean_level4_service_minutes"] = int((level_values.eq(4) & clean).sum())
    return row


def event_table(data: pd.DataFrame, level: pd.Series, split_offset: int, policy: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    frame = data[["service", "minute", "is_any_fault"]].copy()
    frame["level"] = level.astype(int).values
    for service, group in frame.groupby("service", sort=True):
        previous = 1
        for row in group.itertuples(index=False):
            current = int(row.level)
            if current > previous:
                rows.append(
                    {
                        "split_offset": split_offset,
                        "policy": policy,
                        "service": service,
                        "minute": row.minute,
                        "event_type": "enter",
                        "from_level": previous,
                        "to_level": current,
                        "is_clean_minute": not bool(row.is_any_fault),
                    }
                )
            elif current < previous:
                rows.append(
                    {
                        "split_offset": split_offset,
                        "policy": policy,
                        "service": service,
                        "minute": row.minute,
                        "event_type": "exit",
                        "from_level": previous,
                        "to_level": current,
                        "is_clean_minute": not bool(row.is_any_fault),
                    }
                )
            previous = current
    return pd.DataFrame(rows)


def evaluate_cases(
    data: pd.DataFrame,
    level: pd.Series,
    cases: pd.DataFrame,
    split_offset: int,
    policy: str,
    policy_family: str,
    early_deadline_minutes: int = PRIMARY_EARLY_DEADLINE,
    fault_specific_levels: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    frame = data[["service", "minute"]].copy()
    frame["level"] = level.astype(int).values
    trigger_times_by_service: dict[str, np.ndarray] = {}
    level4_times_by_service: dict[str, np.ndarray] = {}

    for service, group in frame.groupby("service", sort=False):
        trig = group.loc[group["level"].ge(2), "minute"].values.astype("datetime64[m]")
        l4 = group.loc[group["level"].ge(4), "minute"].values.astype("datetime64[m]")
        trigger_times_by_service[service] = np.array(trig, dtype="datetime64[m]")
        level4_times_by_service[service] = np.array(l4, dtype="datetime64[m]")

    fault_frames: dict[str, dict[str, np.ndarray]] = {}
    if fault_specific_levels:
        for fault, fault_level in fault_specific_levels.items():
            ff = data[["service", "minute"]].copy()
            ff["level"] = fault_level.astype(int).values
            fault_frames[fault] = {
                service: np.array(
                    group.loc[group["level"].ge(2), "minute"].values.astype("datetime64[m]"),
                    dtype="datetime64[m]",
                )
                for service, group in ff.groupby("service", sort=False)
            }

    rows: list[dict[str, object]] = []
    for case in cases.itertuples(index=False):
        if fault_specific_levels and case.fault in fault_frames:
            arr = fault_frames[case.fault].get(case.service, np.array([], dtype="datetime64[m]"))
        else:
            arr = trigger_times_by_service.get(case.service, np.array([], dtype="datetime64[m]"))
        l4_arr = level4_times_by_service.get(case.service, np.array([], dtype="datetime64[m]"))

        first_trigger, hit, early_hit, delay = first_event_for_case(arr, case, early_deadline_minutes)
        first_l4, l4_hit, l4_early_hit, l4_delay = first_event_for_case(
            l4_arr, case, early_deadline_minutes
        )
        rows.append(
            {
                "split_offset": split_offset,
                "policy": policy,
                "policy_family": policy_family,
                "scope": case.scope,
                "fault": case.fault,
                "service": case.service,
                "case_id": case.case_id,
                "start_time": case.start_time,
                "end_time": case.end_time,
                "hit": hit,
                "early_hit": early_hit,
                "first_trigger_time": first_trigger,
                "trigger_delay_minutes": delay,
                "level4_hit": l4_hit,
                "level4_early_hit": l4_early_hit,
                "first_level4_time": first_l4,
                "level4_delay_minutes": l4_delay,
                "early_deadline_minutes": early_deadline_minutes,
            }
        )
    return pd.DataFrame(rows)


def first_event_for_case(
    arr: np.ndarray,
    case: object,
    early_deadline_minutes: int,
) -> tuple[object, int, int, float]:
    if arr.size == 0:
        return pd.NaT, 0, 0, math.nan
    left = np.searchsorted(
        arr,
        np.datetime64(case.start_time - pd.Timedelta(minutes=TRIGGER_LOOKBACK_MINUTES)),
        side="left",
    )
    right = np.searchsorted(arr, np.datetime64(case.end_time), side="right")
    if right <= left:
        return pd.NaT, 0, 0, math.nan
    first = pd.Timestamp(arr[left])
    delay = (first - case.start_time).total_seconds() / 60.0
    early = int(first <= case.start_time + pd.Timedelta(minutes=early_deadline_minutes))
    return first, 1, early, float(delay)


def case_summary(case_results: pd.DataFrame) -> dict[str, object]:
    hit_delays = case_results.loc[case_results["hit"].eq(1), "trigger_delay_minutes"]
    level4_delays = case_results.loc[case_results["level4_hit"].eq(1), "level4_delay_minutes"]
    return {
        "cases": int(len(case_results)),
        "hit_rate": float(case_results["hit"].mean()) if len(case_results) else 0.0,
        "early_hit_rate": float(case_results["early_hit"].mean()) if len(case_results) else 0.0,
        "missed_cases": int(case_results["hit"].eq(0).sum()),
        "median_trigger_delay_minutes": float(hit_delays.median()) if len(hit_delays) else math.nan,
        "level4_hit_rate": float(case_results["level4_hit"].mean()) if len(case_results) else 0.0,
        "level4_early_hit_rate": float(case_results["level4_early_hit"].mean()) if len(case_results) else 0.0,
        "level4_missed_cases": int(case_results["level4_hit"].eq(0).sum()),
        "median_level4_delay_minutes": float(level4_delays.median()) if len(level4_delays) else math.nan,
    }


def clean_escalation_counts(data: pd.DataFrame, level: pd.Series) -> dict[str, int]:
    frame = data[["service", "minute", "is_any_fault"]].copy()
    frame["level"] = level.astype(int).values
    rows: dict[str, int] = {
        "clean_level2_entries": 0,
        "clean_level3_entries": 0,
        "clean_level4_entries": 0,
        "all_level2_entries": 0,
        "all_level3_entries": 0,
        "all_level4_entries": 0,
    }
    for _, group in frame.groupby("service", sort=False):
        prev = group["level"].shift(1).fillna(1).astype(int)
        for lev in [2, 3, 4]:
            entries = group["level"].ge(lev) & prev.lt(lev)
            clean_entries = entries & ~group["is_any_fault"]
            rows[f"clean_level{lev}_entries"] += int(clean_entries.sum())
            rows[f"all_level{lev}_entries"] += int(entries.sum())
    return rows


def summarize_policy(
    data: pd.DataFrame,
    level: pd.Series,
    cases: pd.DataFrame,
    split_offset: int,
    policy: str,
    policy_family: str,
    weight_name: str,
    weights: dict[int, float],
    fault_specific_levels: dict[str, pd.Series] | None = None,
) -> tuple[pd.DataFrame, dict[str, object], dict[str, object]]:
    case_results = evaluate_cases(
        data,
        level,
        cases,
        split_offset,
        policy,
        policy_family,
        PRIMARY_EARLY_DEADLINE,
        fault_specific_levels=fault_specific_levels,
    )
    level_summary = summarize_levels(data, level, split_offset, policy, policy_family, weight_name, weights)
    clean_counts = clean_escalation_counts(data, level)
    summary = {
        **level_summary,
        **case_summary(case_results),
        **clean_counts,
    }
    clean_minutes = max(int(level_summary["clean_service_minutes"]), 1)
    for lev in [2, 3, 4]:
        summary[f"clean_level{lev}_entries_per_10k_clean_minutes"] = (
            clean_counts[f"clean_level{lev}_entries"] / clean_minutes * 10000.0
        )
    return case_results, summary, clean_counts


def candidate_configs(policy: str, policy_family: str, objective: str) -> list[PolicyConfig]:
    configs: list[PolicyConfig] = []
    if policy_family == "binary":
        thresholds = [0.75, 1.25, 2.0, 3.0]
        persistence_modes = ["none", "two_of_3"]
        windows = [3, 5, 10]
        cooldowns = [3]
        for threshold in thresholds:
            for persistence in persistence_modes:
                for window in windows:
                    for cooldown in cooldowns:
                        configs.append(
                            PolicyConfig(
                                policy=policy,
                                policy_family=policy_family,
                                low_threshold=threshold,
                                medium_threshold=threshold,
                                high_threshold=threshold,
                                persistence=persistence,
                                level4_window_minutes=window,
                                cooldown_minutes=cooldown,
                                objective=objective,
                            )
                        )
    else:
        lows = [0.5, 1.0]
        mediums = [1.25, 2.0]
        highs = [2.0, 3.0]
        persistence_modes = ["none", "two_of_3"]
        windows = [3, 5, 10]
        cooldowns = [3]
        for low in lows:
            for medium in mediums:
                for high in highs:
                    if not (low <= medium <= high):
                        continue
                    for persistence in persistence_modes:
                        for window in windows:
                            for cooldown in cooldowns:
                                configs.append(
                                    PolicyConfig(
                                        policy=policy,
                                        policy_family=policy_family,
                                        low_threshold=low,
                                        medium_threshold=medium,
                                        high_threshold=high,
                                        persistence=persistence,
                                        level4_window_minutes=window,
                                        cooldown_minutes=cooldown,
                                        objective=objective,
                                    )
                                )
    return configs


def evaluate_config_for_tuning(
    data: pd.DataFrame,
    cases: pd.DataFrame,
    config: PolicyConfig,
    target_services: list[str],
    binary: bool,
) -> dict[str, object]:
    # Tune candidate selection with a fast proxy, then fully simulate only selected policies.
    low_raw = threshold_mask(data, config.low_threshold)
    med_raw = threshold_mask(data, config.medium_threshold)
    high_raw = threshold_mask(data, config.high_threshold)
    persistence_mode = "none" if config.no_persistence else config.persistence
    med = persistence_mask(med_raw, data, persistence_mode)
    high = persistence_mask(high_raw, data, persistence_mode)
    trigger = high if binary else low_raw
    case_metrics = quick_mask_case_summary(data, trigger, cases)

    clean = ~data["is_any_fault"]
    clean_minutes = int(clean.sum())
    service_count = max(len(target_services), 1)
    high_starts = int(high.sum())
    med_starts = int(med.sum())
    low_starts = int(low_raw.sum())

    if binary:
        level2_est = 0
        level3_est = 0
        level4_est = min(len(data), high_starts * config.level4_window_minutes * service_count)
    else:
        level2_est = min(len(data), low_starts)
        level3_est = min(len(data), med_starts * 3)
        level4_est = min(len(data), high_starts * config.level4_window_minutes * service_count)

    weights = WEIGHT_SETS[MAIN_WEIGHT_SET]
    weighted_excess = (
        level2_est * (weights[2] - weights[1])
        + level3_est * (weights[3] - weights[1])
        + level4_est * (weights[4] - weights[1])
    )
    clean_high = int((high & clean).sum())
    clean_level4_est = min(clean_minutes, clean_high * config.level4_window_minutes * service_count)
    metrics = {
        **case_metrics,
        "split_offset": -1,
        "policy": config.policy,
        "policy_family": config.policy_family,
        "weight_set": MAIN_WEIGHT_SET,
        "service_minutes": int(len(data)),
        "clean_service_minutes": clean_minutes,
        "fault_service_minutes": int((~clean).sum()),
        "level1_service_minutes": int(max(len(data) - level2_est - level3_est - level4_est, 0)),
        "level2_service_minutes": int(level2_est),
        "level3_service_minutes": int(level3_est),
        "level4_service_minutes": int(level4_est),
        "weighted_level_cost": float(len(data) + weighted_excess),
        "weighted_excess_cost": float(weighted_excess),
        "dataset_derived_excess_cost": float(weighted_excess),
        "clean_weighted_excess_cost": float(clean_level4_est * (weights[4] - weights[1])),
        "clean_level2_entries": int((low_raw & clean).sum()) if not binary else 0,
        "clean_level3_entries": int((med & clean).sum()) if not binary else 0,
        "clean_level4_entries": clean_high,
        "all_level2_entries": int(low_raw.sum()) if not binary else 0,
        "all_level3_entries": int(med.sum()) if not binary else 0,
        "all_level4_entries": int(high.sum()),
    }
    metrics.update(config_to_row(config))
    return metrics


def quick_mask_case_summary(data: pd.DataFrame, trigger_mask: pd.Series, cases: pd.DataFrame) -> dict[str, object]:
    triggered = data.loc[trigger_mask, ["service", "minute"]].sort_values(["service", "minute"])
    times = {
        service: np.array(group["minute"].values.astype("datetime64[m]"), dtype="datetime64[m]")
        for service, group in triggered.groupby("service", sort=False)
    }
    hits = []
    early_hits = []
    delays = []
    for case in cases.itertuples(index=False):
        arr = times.get(case.service, np.array([], dtype="datetime64[m]"))
        first, hit, early, delay = first_event_for_case(arr, case, PRIMARY_EARLY_DEADLINE)
        hits.append(hit)
        early_hits.append(early)
        if hit:
            delays.append(delay)
    cases_count = len(cases)
    return {
        "cases": int(cases_count),
        "hit_rate": float(np.mean(hits)) if cases_count else 0.0,
        "early_hit_rate": float(np.mean(early_hits)) if cases_count else 0.0,
        "missed_cases": int(cases_count - sum(hits)),
        "median_trigger_delay_minutes": float(np.median(delays)) if delays else math.nan,
        "level4_hit_rate": float(np.mean(hits)) if cases_count else 0.0,
        "level4_early_hit_rate": float(np.mean(early_hits)) if cases_count else 0.0,
        "level4_missed_cases": int(cases_count - sum(hits)),
        "median_level4_delay_minutes": float(np.median(delays)) if delays else math.nan,
    }


def config_to_row(config: PolicyConfig) -> dict[str, object]:
    return {
        "policy": config.policy,
        "policy_family": config.policy_family,
        "objective": config.objective,
        "fault": config.fault,
        "low_threshold": config.low_threshold,
        "medium_threshold": config.medium_threshold,
        "high_threshold": config.high_threshold,
        "persistence": config.persistence,
        "level4_window_minutes": config.level4_window_minutes,
        "cooldown_minutes": config.cooldown_minutes,
        "no_level2": config.no_level2,
        "no_level3": config.no_level3,
        "no_persistence": config.no_persistence,
        "no_cooldown": config.no_cooldown,
        "no_deescalation": config.no_deescalation,
    }


def select_best_config(tune_rows: pd.DataFrame, objective: str) -> pd.Series:
    rows = tune_rows.copy()
    rows["cost_norm"] = normalize_for_selection(rows["weighted_excess_cost"])
    rows["level4_norm"] = normalize_for_selection(rows["level4_service_minutes"])
    rows["missed_rate"] = rows["missed_cases"] / rows["cases"].clip(lower=1)

    if objective == "sensitivity_first":
        rows["selection_score"] = (
            2.0 * rows["early_hit_rate"]
            + 0.7 * rows["hit_rate"]
            - 0.05 * rows["cost_norm"]
            - 0.05 * rows["level4_norm"]
        )
    elif objective == "cost_aware":
        rows["selection_score"] = (
            1.0 * rows["early_hit_rate"]
            + 0.4 * rows["hit_rate"]
            - 0.8 * rows["cost_norm"]
            - 0.6 * rows["level4_norm"]
            - 0.2 * rows["missed_rate"]
        )
    elif objective == "pareto":
        frontier = pareto_front(rows, maximize=["early_hit_rate", "hit_rate"], minimize=["weighted_excess_cost", "level4_service_minutes", "missed_cases"])
        rows = frontier.copy()
        rows["cost_norm"] = normalize_for_selection(rows["weighted_excess_cost"])
        rows["level4_norm"] = normalize_for_selection(rows["level4_service_minutes"])
        rows["selection_score"] = (
            1.5 * rows["early_hit_rate"]
            + 0.5 * rows["hit_rate"]
            - 0.25 * rows["cost_norm"]
            - 0.25 * rows["level4_norm"]
        )
    else:
        rows["selection_score"] = (
            1.3 * rows["early_hit_rate"]
            + 0.5 * rows["hit_rate"]
            - 0.25 * rows["cost_norm"]
            - 0.2 * rows["level4_norm"]
        )
    return rows.sort_values(
        ["selection_score", "early_hit_rate", "hit_rate", "weighted_excess_cost"],
        ascending=[False, False, False, True],
    ).iloc[0]


def normalize_for_selection(series: pd.Series) -> pd.Series:
    maximum = float(series.max())
    minimum = float(series.min())
    if maximum <= minimum:
        return pd.Series(0.0, index=series.index)
    return (series - minimum) / (maximum - minimum)


def pareto_front(df: pd.DataFrame, maximize: list[str], minimize: list[str]) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    values = df[maximize + minimize].copy()
    for column in maximize:
        values[column] = -values[column]
    non_dominated = np.ones(len(df), dtype=bool)
    arr = values.to_numpy(dtype=float)
    for i in range(len(arr)):
        if not non_dominated[i]:
            continue
        dominated_by_other = np.all(arr <= arr[i], axis=1) & np.any(arr < arr[i], axis=1)
        dominated_by_other[i] = False
        if dominated_by_other.any():
            non_dominated[i] = False
    return df.loc[non_dominated].copy()


def row_to_config(row: pd.Series, policy: str | None = None, fault: str | None = None) -> PolicyConfig:
    return PolicyConfig(
        policy=str(policy or row["policy"]),
        policy_family=str(row["policy_family"]),
        low_threshold=float(row["low_threshold"]),
        medium_threshold=float(row["medium_threshold"]),
        high_threshold=float(row["high_threshold"]),
        persistence=str(row["persistence"]),
        level4_window_minutes=int(row["level4_window_minutes"]),
        cooldown_minutes=int(row["cooldown_minutes"]),
        objective=str(row["objective"]),
        fault=str(fault or row.get("fault", "global")),
        no_level2=bool(row.get("no_level2", False)),
        no_level3=bool(row.get("no_level3", False)),
        no_persistence=bool(row.get("no_persistence", False)),
        no_cooldown=bool(row.get("no_cooldown", False)),
        no_deescalation=bool(row.get("no_deescalation", False)),
    )


def tune_policy(
    data: pd.DataFrame,
    tune_cases: pd.DataFrame,
    policy: str,
    policy_family: str,
    objective: str,
    target_services: list[str],
) -> tuple[PolicyConfig, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    binary = policy_family == "binary"
    for config in candidate_configs(policy, policy_family, objective):
        rows.append(evaluate_config_for_tuning(data, tune_cases, config, target_services, binary))
    tune_rows = pd.DataFrame(rows)
    best = select_best_config(tune_rows, objective)
    return row_to_config(best), tune_rows


def tune_fault_aware_policy(
    data: pd.DataFrame,
    tune_cases: pd.DataFrame,
    policy: str,
    policy_family: str,
    objective: str,
    target_services: list[str],
    global_config: PolicyConfig,
) -> tuple[list[PolicyConfig], pd.DataFrame]:
    rows: list[pd.DataFrame] = []
    configs: list[PolicyConfig] = []
    binary = policy_family == "binary"
    for fault in sorted(tune_cases["fault"].unique()):
        fault_cases = tune_cases[tune_cases["fault"].eq(fault)].copy()
        if len(fault_cases) < 10:
            fallback = PolicyConfig(**{**global_config.__dict__, "policy": policy, "fault": fault})
            configs.append(fallback)
            continue
        fault_rows: list[dict[str, object]] = []
        for config in candidate_configs(policy, policy_family, objective):
            config = PolicyConfig(**{**config.__dict__, "fault": fault})
            metrics = evaluate_config_for_tuning(data, fault_cases, config, target_services, binary)
            metrics["fault"] = fault
            fault_rows.append(metrics)
        fault_df = pd.DataFrame(fault_rows)
        best = select_best_config(fault_df, objective)
        configs.append(row_to_config(best, policy=policy, fault=fault))
        rows.append(fault_df)
    tune_table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return configs, tune_table


def make_ablation_configs(base: PolicyConfig) -> list[PolicyConfig]:
    return [
        PolicyConfig(**{**base.__dict__, "policy": "ablation_no_level_2", "no_level2": True}),
        PolicyConfig(**{**base.__dict__, "policy": "ablation_no_level_3", "no_level3": True}),
        PolicyConfig(**{**base.__dict__, "policy": "ablation_no_persistence", "no_persistence": True, "persistence": "none"}),
        PolicyConfig(**{**base.__dict__, "policy": "ablation_no_cooldown", "no_cooldown": True}),
        PolicyConfig(**{**base.__dict__, "policy": "ablation_no_deescalation", "no_deescalation": True}),
    ]


def level_assignment_export(
    data: pd.DataFrame,
    selected_assignments: list[tuple[int, str, str, pd.Series]],
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    base = data[["service", "minute", "is_any_fault", "trace_rows", "trace_bytes", "metric_samples", "metric_bytes"]].copy()
    for split_offset, policy, policy_family, level in selected_assignments:
        frame = base.copy()
        frame.insert(0, "split_offset", split_offset)
        frame.insert(1, "policy", policy)
        frame.insert(2, "policy_family", policy_family)
        frame["level"] = level.astype(int).values
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def add_level4_avoided(summary: pd.DataFrame) -> pd.DataFrame:
    summary = summary.copy()
    summary["level4_time_avoided_vs_binary_global_pareto"] = np.nan
    for split_offset, group in summary.groupby("split_offset"):
        binary = group[group["policy"].eq("binary_global_pareto")]
        if binary.empty:
            continue
        binary_l4 = float(binary.iloc[0]["level4_service_minutes"])
        mask = summary["split_offset"].eq(split_offset)
        summary.loc[mask, "level4_time_avoided_vs_binary_global_pareto"] = (
            binary_l4 - summary.loc[mask, "level4_service_minutes"]
        )
    return summary


def write_figures(
    policy_summary: pd.DataFrame,
    level_occupancy: pd.DataFrame,
    per_fault: pd.DataFrame,
    split_robustness: pd.DataFrame,
    cost_sensitivity: pd.DataFrame,
    window_sensitivity: pd.DataFrame,
    persistence_sensitivity: pd.DataFrame,
    ablation: pd.DataFrame,
    pareto: pd.DataFrame,
) -> None:
    plt.style.use("default")

    main = policy_summary[policy_summary["split_offset"].eq(0)].copy()
    if not main.empty:
        plt.figure(figsize=(8, 5))
        colors = main["policy_family"].map({"binary": "#4c78a8", "multi_level": "#f58518", "ablation": "#54a24b"}).fillna("#777777")
        plt.scatter(main["weighted_excess_cost"], main["early_hit_rate"], c=colors, s=70)
        for row in main.itertuples(index=False):
            plt.annotate(row.policy.replace("_", "\n"), (row.weighted_excess_cost, row.early_hit_rate), fontsize=7)
        plt.xlabel("Weighted excess cost")
        plt.ylabel("Early-hit rate")
        plt.title("GAIA Step 6C: Binary vs Multi-Level Early Evidence vs Cost")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_binary_vs_multilevel_early_cost.png", dpi=180)
        plt.close()

    occ = level_occupancy[level_occupancy["split_offset"].eq(0)].copy()
    if not occ.empty:
        pivot = occ.pivot_table(index="policy", columns="level", values="service_minutes", aggfunc="sum", fill_value=0)
        pivot = pivot[[col for col in [1, 2, 3, 4] if col in pivot.columns]]
        pivot.plot(kind="bar", stacked=True, figsize=(10, 5), color=["#bab0ac", "#72b7b2", "#f2cf5b", "#e45756"])
        plt.ylabel("Service-minutes")
        plt.title("Level Occupancy by Policy (split 0)")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_level_occupancy_by_policy.png", dpi=180)
        plt.close()

    if "level4_time_avoided_vs_binary_global_pareto" in policy_summary.columns:
        fig_df = policy_summary[policy_summary["split_offset"].eq(0)].sort_values("level4_time_avoided_vs_binary_global_pareto")
        plt.figure(figsize=(10, 5))
        plt.bar(fig_df["policy"], fig_df["level4_time_avoided_vs_binary_global_pareto"], color="#54a24b")
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Level 4 service-minutes avoided")
        plt.title("Level 4 Time Avoided vs Binary Global Pareto")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_level4_time_avoided.png", dpi=180)
        plt.close()

    if not per_fault.empty:
        heat = per_fault[per_fault["split_offset"].eq(0)].pivot_table(
            index="fault", columns="policy", values="early_hit_rate", aggfunc="mean"
        )
        plt.figure(figsize=(10, 4))
        plt.imshow(heat.fillna(0), aspect="auto", cmap="viridis", vmin=0, vmax=1)
        plt.colorbar(label="Early-hit rate")
        plt.xticks(range(len(heat.columns)), heat.columns, rotation=45, ha="right", fontsize=8)
        plt.yticks(range(len(heat.index)), heat.index)
        plt.title("Per-Fault Early-Hit Heatmap (split 0)")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_per_fault_early_cost_heatmap.png", dpi=180)
        plt.close()

    if not split_robustness.empty:
        plt.figure(figsize=(9, 5))
        for policy, group in split_robustness.groupby("policy"):
            if policy in ["binary_global_pareto", "multilevel_pareto", "multilevel_fault_aware_pareto"]:
                plt.plot(group["split_offset"], group["early_hit_rate"], marker="o", label=policy)
        plt.xlabel("Split offset")
        plt.ylabel("Early-hit rate")
        plt.title("Robustness Across Split Rotations")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_robustness_across_splits.png", dpi=180)
        plt.close()

    if not cost_sensitivity.empty:
        fig_df = cost_sensitivity[cost_sensitivity["split_offset"].eq(0)].copy()
        pivot = fig_df.pivot_table(index="policy", columns="weight_set", values="weighted_excess_cost", aggfunc="first")
        pivot.plot(kind="bar", figsize=(10, 5))
        plt.ylabel("Weighted excess cost")
        plt.title("Cost Weight Sensitivity (split 0)")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_cost_weight_sensitivity.png", dpi=180)
        plt.close()

    if not window_sensitivity.empty:
        fig_df = window_sensitivity[window_sensitivity["split_offset"].eq(0)]
        plt.figure(figsize=(8, 5))
        for policy, group in fig_df.groupby("policy"):
            plt.plot(group["level4_window_minutes"], group["level4_service_minutes"], marker="o", label=policy)
        plt.xlabel("Level 4 window minutes")
        plt.ylabel("Level 4 service-minutes")
        plt.title("Level 4 Window Sensitivity")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_window_sensitivity.png", dpi=180)
        plt.close()

    if not persistence_sensitivity.empty:
        fig_df = persistence_sensitivity[persistence_sensitivity["split_offset"].eq(0)]
        plt.figure(figsize=(8, 5))
        for policy, group in fig_df.groupby("policy"):
            plt.plot(group["persistence"], group["early_hit_rate"], marker="o", label=policy)
        plt.xlabel("Persistence")
        plt.ylabel("Early-hit rate")
        plt.title("Persistence Sensitivity")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_persistence_sensitivity.png", dpi=180)
        plt.close()

    if not ablation.empty:
        fig_df = ablation[ablation["split_offset"].eq(0)].copy()
        plt.figure(figsize=(9, 5))
        plt.scatter(fig_df["weighted_excess_cost"], fig_df["early_hit_rate"], s=70, color="#54a24b")
        for row in fig_df.itertuples(index=False):
            plt.annotate(row.policy.replace("ablation_", ""), (row.weighted_excess_cost, row.early_hit_rate), fontsize=8)
        plt.xlabel("Weighted excess cost")
        plt.ylabel("Early-hit rate")
        plt.title("Ablation Comparison")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_ablation_comparison.png", dpi=180)
        plt.close()

    if not pareto.empty:
        plt.figure(figsize=(8, 5))
        plt.scatter(pareto["weighted_excess_cost"], pareto["early_hit_rate"], c="#e45756", s=70)
        for row in pareto.itertuples(index=False):
            plt.annotate(row.policy.replace("_", "\n"), (row.weighted_excess_cost, row.early_hit_rate), fontsize=7)
        plt.xlabel("Weighted excess cost")
        plt.ylabel("Early-hit rate")
        plt.title("Effectiveness-Cost Pareto Frontier")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "fig_pareto_frontier.png", dpi=180)
        plt.close()


def summarize_by_group(case_results: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for keys, group in case_results.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update(case_summary(group))
        rows.append(row)
    return pd.DataFrame(rows)


def level_occupancy_table(data: pd.DataFrame, summaries: list[dict[str, object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for summary in summaries:
        for lev in [1, 2, 3, 4]:
            rows.append(
                {
                    "split_offset": summary["split_offset"],
                    "policy": summary["policy"],
                    "policy_family": summary["policy_family"],
                    "level": lev,
                    "service_minutes": summary[f"level{lev}_service_minutes"],
                    "fraction": summary[f"level{lev}_fraction"],
                    "clean_minutes": summary[f"clean_level{lev}_minutes"],
                    "fault_minutes": summary[f"fault_level{lev}_minutes"],
                }
            )
    return pd.DataFrame(rows)


def create_result_memo(
    manifest: dict[str, object],
    policy_summary: pd.DataFrame,
    binary_vs_multi: pd.DataFrame,
    split_robustness: pd.DataFrame,
    file_move_sensitivity: pd.DataFrame,
) -> str:
    best_binary = (
        policy_summary[policy_summary["policy_family"].eq("binary")]
        .sort_values(["split_offset", "early_hit_rate", "weighted_excess_cost"], ascending=[True, False, True])
        .groupby("split_offset")
        .head(1)
    )
    best_multi = (
        policy_summary[policy_summary["policy_family"].eq("multi_level")]
        .sort_values(["split_offset", "early_hit_rate", "weighted_excess_cost"], ascending=[True, False, True])
        .groupby("split_offset")
        .head(1)
    )
    split0 = policy_summary[policy_summary["split_offset"].eq(0)].copy()
    lines = [
        "# Step 6C: GAIA Multi-Level Adaptive Tracing Results",
        "",
        "Date: 2026-05-27",
        "",
        "## Executive Summary",
        "",
        "Step 6C completed a GAIA-only retrospective multi-level adaptive tracing experiment. It compares binary minimal-to-full escalation with multi-level escalation policies under suspicion-cost tradeoffs.",
        "",
        "The four levels are approximated from existing GAIA service-minute aggregates, not from a deployed four-level controller. Level 1 uses lightweight latency/error service-minute signals; Level 2 uses richer local aggregate context; Level 3 uses targeted suspicious-service diagnostic windows; Level 4 uses bounded broad capture over the selected core service scope.",
        "",
        "## Completion",
        "",
        f"- Experiment completed: {manifest['status']}.",
        f"- Output folder: `{OUTPUT_DIR}`.",
        f"- Split offsets: {manifest['split_offsets']}.",
        f"- Core cases per split: eval={manifest['eval_cases_per_split']}, tune={manifest['tune_cases_per_split']}, train={manifest['train_cases_per_split']}.",
        "",
        "## Level Approximation",
        "",
        "| Level | GAIA approximation | Cost interpretation | Caveat |",
        "|---|---|---|---|",
        "| 1 | `max_latency_ms`, `mean_latency_ms`, `error_rows` service-minute suspicion score | baseline always-on monitoring | trace-derived aggregate proxy, not zero-trace telemetry |",
        "| 2 | low-threshold local suspicious mode using trace/metric aggregate context | low additional local cost | retrospective aggregate context |",
        "| 3 | medium/persistent suspicion on suspicious service with short diagnostic window | targeted service/time cost | no request-path topology claim |",
        "| 4 | high/persistent suspicion triggers bounded broad capture over core services | highest weighted and dataset-volume cost | full capture is an approximation over aggregates |",
        "",
        "## Implemented Policies",
        "",
        "- Binary: `binary_global_pareto`, `binary_sensitivity_first`, `binary_cost_aware`, `binary_fault_aware_pareto`.",
        "- Multi-level: `multilevel_global_threshold`, `multilevel_pareto`, `multilevel_cost_aware`, `multilevel_sensitivity_first`, `multilevel_fault_aware_pareto`.",
        "- Ablations: no Level 2, no Level 3, no persistence, no cooldown, no de-escalation, and binary-only reference through the binary policies.",
        "",
        "## Split-0 Main Results",
        "",
    ]
    if not split0.empty:
        table_cols = [
            "policy",
            "policy_family",
            "early_hit_rate",
            "hit_rate",
            "missed_cases",
            "level4_service_minutes",
            "clean_level4_service_minutes",
            "weighted_excess_cost",
            "level4_time_avoided_vs_binary_global_pareto",
        ]
        lines.append(markdown_table(split0[table_cols].sort_values(["policy_family", "policy"])))
        lines.append("")
    lines.extend(
        [
            "## Best Binary And Multi-Level Policies",
            "",
        ]
    )
    if not best_binary.empty:
        lines.append("Best binary policy by split:")
        lines.append(markdown_table(best_binary[["split_offset", "policy", "early_hit_rate", "hit_rate", "level4_service_minutes", "weighted_excess_cost"]]))
        lines.append("")
    if not best_multi.empty:
        lines.append("Best multi-level policy by split:")
        lines.append(markdown_table(best_multi[["split_offset", "policy", "early_hit_rate", "hit_rate", "level4_service_minutes", "weighted_excess_cost"]]))
        lines.append("")
    lines.extend(
        [
            "## Binary vs Multi-Level Interpretation",
            "",
            "The primary comparison is not raw early-hit alone. Binary policies can win early-hit by jumping directly to Level 4. The paper-facing question is whether multi-level policies preserve early evidence while reducing high-cost Level 4 capture and clean Level 4 escalation.",
            "",
        ]
    )
    if not binary_vs_multi.empty:
        lines.append(markdown_table(binary_vs_multi))
        lines.append("")
    lines.extend(
        [
            "## Robustness",
            "",
            "The experiment uses the same interleaved split-rotation philosophy as the April 30 GAIA controller work: offsets 0, 1, and 2. Results should be read across split rotations rather than as a single lucky split.",
            "",
        ]
    )
    if not split_robustness.empty:
        show = split_robustness[
            split_robustness["policy"].isin(["binary_global_pareto", "multilevel_pareto", "multilevel_fault_aware_pareto"])
        ][["split_offset", "policy", "early_hit_rate", "hit_rate", "missed_cases", "level4_service_minutes", "weighted_excess_cost"]]
        lines.append(markdown_table(show))
        lines.append("")
    lines.extend(
        [
            "## File-Move Sparse Support",
            "",
            "The `file_move` fault remains sparse. Step 6C therefore includes a file-move exclusion sensitivity table. Any fault-aware conclusion should be stated with this caveat.",
            "",
        ]
    )
    if not file_move_sensitivity.empty:
        lines.append(markdown_table(file_move_sensitivity))
        lines.append("")
    lines.extend(
        [
            "## Answers To The Step 6C Questions",
            "",
            "1. The experiment completed and wrote a reproducible manifest plus CSV/figure outputs.",
            "2. It used GAIA trace service-minute, metric service-minute, and run-table inputs with three interleaved split rotations.",
            "3. Levels 1-4 were approximated retrospectively from service-minute signals, bounded windows, and weighted/dataset-volume cost proxies.",
            "4. Binary baselines jump from Level 1 directly to bounded Level 4.",
            "5. Multi-level policies use low/medium/high thresholds, persistence, cooldown, and bounded Level 4 windows.",
            "6. Early-hit preservation must be judged policy-by-policy in `gaia_step6c_policy_summary.csv` and `gaia_step6c_binary_vs_multilevel_summary.csv`.",
            "7. Level 4 time reduction is reported as `level4_time_avoided_vs_binary_global_pareto`.",
            "8. Clean high-cost escalation is reported through clean Level 4 minutes and clean Level 4 entries.",
            "9. The best binary policy is selected per split in `gaia_step6c_policy_summary.csv`.",
            "10. The best multi-level policy is selected per split in the same table.",
            "11. The effectiveness-cost Pareto result is in `gaia_step6c_pareto_frontier.csv`.",
            "12. Split robustness is in `gaia_step6c_split_robustness.csv`.",
            "13. Cost-weight sensitivity is in `gaia_step6c_cost_sensitivity.csv`.",
            "14. Level 4 window sensitivity is in `gaia_step6c_window_sensitivity.csv`.",
            "15. Persistence/de-escalation sensitivity appears in `gaia_step6c_persistence_sensitivity.csv` and `gaia_step6c_ablation_summary.csv`.",
            "16. Ablations show which controller mechanisms matter.",
            "17. File-move sensitivity is explicitly reported.",
            "18. The result strengthens the May 22 reframing if multi-level policies reduce Level 4 capture while preserving useful early evidence.",
            "19. Limitations: retrospective levels, proxy costs, aggregate telemetry rather than raw deployed tracing, sparse file_move support, and possible policy complexity.",
            "20. The paper should center on multi-level adaptive tracing if the effectiveness-cost tables show a defensible tradeoff frontier rather than a purely binary win.",
            "",
            "## Recommendation",
            "",
            "Use this as the first GAIA proof-of-concept for the post-May-22 paper direction. Do not extend to Aiops, host, or AgentTelemetry until these GAIA results are reviewed.",
        ]
    )
    return "\n".join(lines)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    display = df.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
        else:
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else str(value))
    headers = [str(col) for col in display.columns]
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in display.itertuples(index=False):
        rows.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(rows)


def run() -> None:
    ensure_output_dir()
    trace, metric, runs = read_inputs()
    pairs = selected_pairs_frame()
    selected_services = sorted(pairs["service"].unique().tolist())
    data = load_service_minute_data(trace, metric)
    data = add_rolling_features(data, selected_services)
    data = add_scores(data)
    all_windows = parse_fault_windows(runs)
    selected_windows = select_fault_windows(all_windows, pairs)
    data = mark_fault_minutes(data, selected_windows)

    all_splits = []
    for split_offset in SPLIT_OFFSETS:
        all_splits.append(split_cases(selected_windows, split_offset))
    case_metadata = pd.concat(all_splits, ignore_index=True)
    case_metadata.to_csv(OUTPUT_DIR / "gaia_step6c_case_metadata.csv", index=False)

    policy_summary_rows: list[dict[str, object]] = []
    case_result_frames: list[pd.DataFrame] = []
    tuning_rows: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []
    event_frames: list[pd.DataFrame] = []
    selected_level_exports: list[tuple[int, str, str, pd.Series]] = []
    window_rows: list[dict[str, object]] = []
    persistence_rows: list[dict[str, object]] = []
    ablation_rows: list[dict[str, object]] = []
    early_deadline_rows: list[dict[str, object]] = []

    main_policy_assignments: dict[tuple[int, str], tuple[pd.Series, str, dict[str, pd.Series] | None]] = {}

    policy_specs = [
        ("binary_global_pareto", "binary", "pareto"),
        ("binary_sensitivity_first", "binary", "sensitivity_first"),
        ("binary_cost_aware", "binary", "cost_aware"),
        ("multilevel_global_threshold", "multi_level", "balanced"),
        ("multilevel_pareto", "multi_level", "pareto"),
        ("multilevel_cost_aware", "multi_level", "cost_aware"),
        ("multilevel_sensitivity_first", "multi_level", "sensitivity_first"),
    ]

    for split_offset in SPLIT_OFFSETS:
        split_df = case_metadata[case_metadata["split_offset"].eq(split_offset)].copy()
        tune_cases = split_df[split_df["split"].eq("tune")].copy()
        eval_cases = split_df[split_df["split"].eq("eval")].copy()

        selected_configs: dict[str, PolicyConfig] = {}
        for policy, policy_family, objective in policy_specs:
            config, tune_table = tune_policy(data, tune_cases, policy, policy_family, objective, selected_services)
            selected_configs[policy] = config
            tune_table["split_offset"] = split_offset
            tuning_rows.append(tune_table)
            selection_rows.append({"split_offset": split_offset, **config_to_row(config), "selection_scope": "global"})

            level = assign_binary_levels(data, config, selected_services) if policy_family == "binary" else assign_levels(data, config, selected_services)
            main_policy_assignments[(split_offset, policy)] = (level, policy_family, None)
            case_results, summary, _ = summarize_policy(
                data, level, eval_cases, split_offset, policy, policy_family, MAIN_WEIGHT_SET, WEIGHT_SETS[MAIN_WEIGHT_SET]
            )
            policy_summary_rows.append(summary)
            case_result_frames.append(case_results)

            if split_offset == 0 and policy in {
                "binary_global_pareto",
                "binary_sensitivity_first",
                "multilevel_global_threshold",
                "multilevel_pareto",
                "multilevel_cost_aware",
                "multilevel_sensitivity_first",
            }:
                selected_level_exports.append((split_offset, policy, policy_family, level))
                event_frames.append(event_table(data, level, split_offset, policy))

        # Fault-aware variants use tune-only per-fault configs with global fallback.
        for policy, policy_family, objective, global_key in [
            ("binary_fault_aware_pareto", "binary", "pareto", "binary_global_pareto"),
            ("multilevel_fault_aware_pareto", "multi_level", "pareto", "multilevel_pareto"),
        ]:
            configs, fault_tune = tune_fault_aware_policy(
                data,
                tune_cases,
                policy,
                policy_family,
                objective,
                selected_services,
                selected_configs[global_key],
            )
            if not fault_tune.empty:
                fault_tune["split_offset"] = split_offset
                tuning_rows.append(fault_tune)
            for config in configs:
                selection_rows.append({"split_offset": split_offset, **config_to_row(config), "selection_scope": "fault_aware"})
            level, by_fault = assign_fault_aware_levels(data, configs, selected_services, binary=policy_family == "binary")
            main_policy_assignments[(split_offset, policy)] = (level, policy_family, by_fault)
            case_results, summary, _ = summarize_policy(
                data,
                level,
                eval_cases,
                split_offset,
                policy,
                policy_family,
                MAIN_WEIGHT_SET,
                WEIGHT_SETS[MAIN_WEIGHT_SET],
                fault_specific_levels=by_fault,
            )
            policy_summary_rows.append(summary)
            case_result_frames.append(case_results)
            if split_offset == 0:
                selected_level_exports.append((split_offset, policy, policy_family, level))
                event_frames.append(event_table(data, level, split_offset, policy))

        # Ablations around the main multi-level Pareto policy.
        for config in make_ablation_configs(selected_configs["multilevel_pareto"]):
            level = assign_levels(data, config, selected_services)
            case_results, summary, _ = summarize_policy(
                data, level, eval_cases, split_offset, config.policy, "ablation", MAIN_WEIGHT_SET, WEIGHT_SETS[MAIN_WEIGHT_SET]
            )
            policy_summary_rows.append(summary)
            ablation_rows.append(summary)
            case_result_frames.append(case_results)
            if split_offset == 0:
                event_frames.append(event_table(data, level, split_offset, config.policy))

        # Sensitivity: window and persistence over selected multi-level Pareto thresholds.
        base = selected_configs["multilevel_pareto"]
        for window in [1, 3, 5, 10]:
            config = PolicyConfig(**{**base.__dict__, "policy": "sensitivity_window_multilevel_pareto", "level4_window_minutes": window})
            level = assign_levels(data, config, selected_services)
            _, summary, _ = summarize_policy(
                data, level, eval_cases, split_offset, config.policy, "sensitivity", MAIN_WEIGHT_SET, WEIGHT_SETS[MAIN_WEIGHT_SET]
            )
            summary["level4_window_minutes"] = window
            window_rows.append(summary)
        for persistence in ["none", "consec2", "two_of_3", "three_of_5"]:
            config = PolicyConfig(**{**base.__dict__, "policy": "sensitivity_persistence_multilevel_pareto", "persistence": persistence})
            level = assign_levels(data, config, selected_services)
            _, summary, _ = summarize_policy(
                data, level, eval_cases, split_offset, config.policy, "sensitivity", MAIN_WEIGHT_SET, WEIGHT_SETS[MAIN_WEIGHT_SET]
            )
            summary["persistence"] = persistence
            persistence_rows.append(summary)

        for policy in ["binary_global_pareto", "multilevel_pareto", "multilevel_fault_aware_pareto"]:
            level, policy_family, by_fault = main_policy_assignments[(split_offset, policy)]
            for deadline in EARLY_TRIGGER_DEADLINES:
                cases_deadline = evaluate_cases(
                    data,
                    level,
                    eval_cases,
                    split_offset,
                    policy,
                    policy_family,
                    early_deadline_minutes=deadline,
                    fault_specific_levels=by_fault,
                )
                row = {
                    "split_offset": split_offset,
                    "policy": policy,
                    "early_deadline_minutes": deadline,
                    **case_summary(cases_deadline),
                }
                early_deadline_rows.append(row)

    policy_summary = add_level4_avoided(pd.DataFrame(policy_summary_rows))
    case_results_all = pd.concat(case_result_frames, ignore_index=True)
    policy_selection = pd.DataFrame(selection_rows)
    tuning_all = pd.concat(tuning_rows, ignore_index=True) if tuning_rows else pd.DataFrame()
    level_assignments = level_assignment_export(data, selected_level_exports)
    escalation_events = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    level_occupancy = level_occupancy_table(data, policy_summary_rows)

    binary_vs_multi = build_binary_vs_multilevel_summary(policy_summary)
    per_fault = summarize_by_group(case_results_all, ["split_offset", "policy", "policy_family", "fault"])
    per_fault_service = summarize_by_group(case_results_all, ["split_offset", "policy", "policy_family", "fault", "service"])
    split_robustness = policy_summary.copy()
    clean_summary = build_clean_summary(policy_summary)
    cost_sensitivity = build_cost_sensitivity(data, main_policy_assignments, case_metadata, selected_services)
    window_sensitivity = pd.DataFrame(window_rows)
    persistence_sensitivity = pd.DataFrame(persistence_rows)
    ablation_summary = pd.DataFrame(ablation_rows)
    pareto = pareto_front(
        policy_summary,
        maximize=["early_hit_rate", "hit_rate"],
        minimize=["weighted_excess_cost", "level4_service_minutes", "missed_cases"],
    )
    file_move_sensitivity = build_file_move_sensitivity(case_results_all, policy_summary)
    early_deadline_sensitivity = pd.DataFrame(early_deadline_rows)

    case_results_all.to_csv(OUTPUT_DIR / "gaia_step6c_case_results.csv", index=False)
    level_assignments.to_csv(OUTPUT_DIR / "gaia_step6c_level_assignment_table.csv", index=False)
    escalation_events.to_csv(OUTPUT_DIR / "gaia_step6c_escalation_events.csv", index=False)
    policy_selection.to_csv(OUTPUT_DIR / "gaia_step6c_policy_selection.csv", index=False)
    tuning_all.to_csv(OUTPUT_DIR / "gaia_step6c_tuning_candidates.csv", index=False)
    policy_summary.to_csv(OUTPUT_DIR / "gaia_step6c_policy_summary.csv", index=False)
    binary_vs_multi.to_csv(OUTPUT_DIR / "gaia_step6c_binary_vs_multilevel_summary.csv", index=False)
    per_fault.to_csv(OUTPUT_DIR / "gaia_step6c_per_fault_summary.csv", index=False)
    per_fault_service.to_csv(OUTPUT_DIR / "gaia_step6c_per_fault_service_summary.csv", index=False)
    split_robustness.to_csv(OUTPUT_DIR / "gaia_step6c_split_robustness.csv", index=False)
    level_occupancy.to_csv(OUTPUT_DIR / "gaia_step6c_level_occupancy.csv", index=False)
    clean_summary.to_csv(OUTPUT_DIR / "gaia_step6c_clean_escalation_summary.csv", index=False)
    cost_sensitivity.to_csv(OUTPUT_DIR / "gaia_step6c_cost_sensitivity.csv", index=False)
    window_sensitivity.to_csv(OUTPUT_DIR / "gaia_step6c_window_sensitivity.csv", index=False)
    persistence_sensitivity.to_csv(OUTPUT_DIR / "gaia_step6c_persistence_sensitivity.csv", index=False)
    ablation_summary.to_csv(OUTPUT_DIR / "gaia_step6c_ablation_summary.csv", index=False)
    pareto.to_csv(OUTPUT_DIR / "gaia_step6c_pareto_frontier.csv", index=False)
    file_move_sensitivity.to_csv(OUTPUT_DIR / "gaia_step6c_file_move_exclusion_sensitivity.csv", index=False)
    early_deadline_sensitivity.to_csv(OUTPUT_DIR / "gaia_step6c_early_deadline_sensitivity.csv", index=False)

    manifest = {
        "experiment": "GAIA Step 6C multi-level adaptive tracing",
        "status": "completed",
        "created_date": "2026-05-27",
        "workspace": str(WORKSPACE),
        "output_dir": str(OUTPUT_DIR),
        "old_gaia_output_dir_read_only": str(OLD_OUTPUT_DIR),
        "data_sources": {
            "trace_service_minute": str(TRACE_FILE),
            "metric_service_minute": str(METRIC_FILE),
            "run_table": str(RUN_FILE),
        },
        "split_offsets": SPLIT_OFFSETS,
        "rolling_window_minutes": ROLLING_WINDOW,
        "trigger_lookback_minutes": TRIGGER_LOOKBACK_MINUTES,
        "primary_early_deadline_minutes": PRIMARY_EARLY_DEADLINE,
        "signal_columns": SIGNAL_COLUMNS,
        "level_mapping": {
            "level1": "max_latency_ms, mean_latency_ms, error_rows lightweight service-minute suspicion score",
            "level2": "low-threshold local suspicious mode using aggregate trace/metric context",
            "level3": "medium/persistent suspicious-service diagnostic window",
            "level4": "high/persistent bounded broad core-service capture approximation",
        },
        "cost_models": {
            "primary": MAIN_WEIGHT_SET,
            "weight_sets": WEIGHT_SETS,
            "dataset_derived_proxy": "level multiplier times normalized trace_rows, metric_samples, trace_bytes, metric_bytes volume proxy",
        },
        "core_fault_service_pairs": CORE_FAULT_SERVICE_PAIRS,
        "split_caps": SPLIT_CAPS,
        "service_minute_rows": int(len(data)),
        "selected_fault_windows": int(len(selected_windows)),
        "eval_cases_per_split": int(case_metadata[case_metadata["split"].eq("eval")].groupby("split_offset").size().iloc[0]),
        "tune_cases_per_split": int(case_metadata[case_metadata["split"].eq("tune")].groupby("split_offset").size().iloc[0]),
        "train_cases_per_split": int(case_metadata[case_metadata["split"].eq("train")].groupby("split_offset").size().iloc[0]),
        "outputs": sorted(path.name for path in OUTPUT_DIR.iterdir() if path.is_file() and path.name != "manifest.json"),
        "limitations": [
            "Levels 2-4 are retrospective approximations, not deployed controller states.",
            "Level 1 signals are trace-derived service-minute aggregates, not zero-trace telemetry.",
            "Cost is proxy-based.",
            "file_move support is sparse.",
            "Fault-aware policies use retrospective fault-conditioned selection with fallback.",
        ],
    }

    write_figures(
        policy_summary,
        level_occupancy,
        per_fault,
        split_robustness,
        cost_sensitivity,
        window_sensitivity,
        persistence_sensitivity,
        ablation_summary,
        pareto,
    )
    manifest["outputs"] = sorted(path.name for path in OUTPUT_DIR.iterdir() if path.is_file() and path.name != "manifest.json")
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    memo = create_result_memo(manifest, policy_summary, binary_vs_multi, split_robustness, file_move_sensitivity)
    (OUTPUT_DIR / "Step_6C_GAIA_Multi_Level_Results_2026-05-27.md").write_text(memo, encoding="utf-8")


def build_binary_vs_multilevel_summary(policy_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    binary_ref = policy_summary[policy_summary["policy"].eq("binary_global_pareto")]
    for row in policy_summary.itertuples(index=False):
        if row.policy_family != "multi_level":
            continue
        ref = binary_ref[binary_ref["split_offset"].eq(row.split_offset)]
        if ref.empty:
            continue
        ref_row = ref.iloc[0]
        rows.append(
            {
                "split_offset": row.split_offset,
                "binary_reference": "binary_global_pareto",
                "multi_level_policy": row.policy,
                "binary_early_hit_rate": ref_row["early_hit_rate"],
                "multi_early_hit_rate": row.early_hit_rate,
                "early_hit_delta_multi_minus_binary": row.early_hit_rate - ref_row["early_hit_rate"],
                "binary_hit_rate": ref_row["hit_rate"],
                "multi_hit_rate": row.hit_rate,
                "binary_level4_service_minutes": ref_row["level4_service_minutes"],
                "multi_level4_service_minutes": row.level4_service_minutes,
                "level4_service_minutes_avoided": ref_row["level4_service_minutes"] - row.level4_service_minutes,
                "binary_weighted_excess_cost": ref_row["weighted_excess_cost"],
                "multi_weighted_excess_cost": row.weighted_excess_cost,
                "weighted_excess_cost_delta": row.weighted_excess_cost - ref_row["weighted_excess_cost"],
                "binary_clean_level4_minutes": ref_row["clean_level4_service_minutes"],
                "multi_clean_level4_minutes": row.clean_level4_service_minutes,
                "clean_level4_minutes_avoided": ref_row["clean_level4_service_minutes"] - row.clean_level4_service_minutes,
            }
        )
    return pd.DataFrame(rows)


def build_clean_summary(policy_summary: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "split_offset",
        "policy",
        "policy_family",
        "clean_service_minutes",
        "clean_level2_minutes",
        "clean_level3_minutes",
        "clean_level4_minutes",
        "clean_level2_entries",
        "clean_level3_entries",
        "clean_level4_entries",
        "clean_level2_entries_per_10k_clean_minutes",
        "clean_level3_entries_per_10k_clean_minutes",
        "clean_level4_entries_per_10k_clean_minutes",
        "clean_weighted_excess_cost",
    ]
    available = [col for col in columns if col in policy_summary.columns]
    return policy_summary[available].copy()


def build_cost_sensitivity(
    data: pd.DataFrame,
    assignments: dict[tuple[int, str], tuple[pd.Series, str, dict[str, pd.Series] | None]],
    case_metadata: pd.DataFrame,
    selected_services: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (split_offset, policy), (level, policy_family, by_fault) in assignments.items():
        eval_cases = case_metadata[
            case_metadata["split_offset"].eq(split_offset) & case_metadata["split"].eq("eval")
        ]
        for weight_name, weights in WEIGHT_SETS.items():
            case_results, summary, _ = summarize_policy(
                data,
                level,
                eval_cases,
                split_offset,
                policy,
                policy_family,
                weight_name,
                weights,
                fault_specific_levels=by_fault,
            )
            rows.append(summary)
    return pd.DataFrame(rows)


def build_file_move_sensitivity(case_results: pd.DataFrame, policy_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (split_offset, policy, family), group in case_results.groupby(["split_offset", "policy", "policy_family"], sort=True):
        without_file = group[~group["fault"].eq("file_move")]
        with_file_summary = case_summary(group)
        without_summary = case_summary(without_file)
        rows.append(
            {
                "split_offset": split_offset,
                "policy": policy,
                "policy_family": family,
                "with_file_move_cases": with_file_summary["cases"],
                "with_file_move_early_hit_rate": with_file_summary["early_hit_rate"],
                "without_file_move_cases": without_summary["cases"],
                "without_file_move_early_hit_rate": without_summary["early_hit_rate"],
                "early_hit_delta_without_minus_with": without_summary["early_hit_rate"] - with_file_summary["early_hit_rate"],
                "with_file_move_missed_cases": with_file_summary["missed_cases"],
                "without_file_move_missed_cases": without_summary["missed_cases"],
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run()
