# MLAT-Bench Common Schema v0.1.0

## 1. Storage Layers

The benchmark separates four layers:

1. `prepared_private`: complete locally generated rows; never passed directly to policy code;
2. `policy_observation`: level-filtered causal observations;
3. `evaluator_labels`: incidents, windows, clean masks, and splits;
4. `policy_actions`: submitted or generated decisions.

This separation is mandatory. Hiding columns in documentation while handing the full table to a policy is not sufficient.

## 2. Common Prepared-Row Fields

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `track_id` | string | yes | Stable track identifier. |
| `source_version` | string | yes | Upstream commit/archive identifier. |
| `row_id` | string | yes | Deterministic unique row identifier. |
| `entity_id` | string | yes | Service/component identifier. |
| `timestamp_utc` | integer | yes | Unix seconds at decision-unit start. |
| `decision_index` | integer | yes | Zero-based order inside continuity segment. |
| `continuity_segment_id` | string | yes | Segment with no missing decision-unit gaps. |
| `decision_interval_seconds` | integer | yes | 60 for both v1 tracks. |
| `source_day` | string | yes | Upstream source partition/day. |
| `availability_mask` | string | yes | Encoded feature-family availability. |
| `provenance_group_id` | string | yes | Links row to source manifest without absolute paths. |

Constraints:

- unique `(track_id,row_id)`;
- unique `(track_id,entity_id,timestamp_utc)`;
- strictly increasing timestamp within entity/segment;
- no absolute filesystem path;
- no evaluator label in the prepared feature schema.

## 3. Common Policy Observation Fields

| Field | Type | Visibility |
|---|---|---|
| `track_id` | string | always |
| `profile_id` | string | always |
| `split_rotation` | integer | always |
| `entity_id` | string | always |
| `continuity_segment_id` | string | always |
| `decision_index` | integer | always |
| `timestamp_utc` | integer | always |
| `level_before` | integer 1--4 | always |
| `previous_requested_level` | integer/null | always |
| `feature_availability` | object | always |
| L1 fields | track-specific | always |
| L2 fields | track-specific | only if `level_before >= 2` |
| L3 fields | track-specific | only if `level_before >= 3` |
| L4 fields | none in v1 | reserved |

Prohibited policy fields:

- case ID;
- fault type;
- incident onset/end;
- clean/fault mask;
- train/tune/eval label during action generation;
- future row values;
- unfiltered higher-level fields.

## 4. Evaluator-Only Incident Schema

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `track_id` | string | yes | Track. |
| `case_id` | string | yes | Stable canonical identifier. |
| `natural_key_hash` | string | yes | Hash of canonical natural key. |
| `entity_id` | string | yes | Affected entity. |
| `fault_type` | string | yes | Source/normalized fault label. |
| `onset_timestamp_utc` | integer | yes | Benchmark onset. |
| `window_end_timestamp_utc` | integer | yes | Evaluation-policy end. |
| `source_end_semantics` | string | yes | explicit, parsed, or policy_window. |
| `split_rotation` | integer | yes | 0, 1, or 2. |
| `split` | string | yes | train, tune, or eval. |
| `duplicate_source_count` | integer | yes | Number merged during canonicalization. |

Constraints:

- case IDs and natural keys are disjoint across splits within a rotation;
- evaluation labels are not imported by policy modules;
- incident windows may overlap; clean masks use the union of all applicable windows.

## 5. Policy Action Schema

Canonical CSV columns:

```text
track_id,profile_id,split_rotation,entity_id,decision_index,timestamp_utc,requested_level,modality_route,policy_score,reason_code
```

Constraints:

- exactly one action per expected entity/decision row;
- no duplicate action keys;
- timestamps and indexes must match evaluator stream;
- `requested_level` is integer 1--4;
- binary policy manifest permits only 1 or 4;
- strict multi-level increase is at most one level;
- invalid/missing rows fail the run.

## 6. GAIA Feature Fields

### L1: always on

- `max_latency_ms` float >=0;
- `mean_latency_ms` float >=0;
- `error_rows` integer >=0;
- causal historical summaries derived only from prior rows.

### L2: available at L2+

- `trace_rows` integer >=0;
- `cpu` float/null;
- `memory` float/null;
- optional sample-count/missingness fields;
- causal historical summaries.

### L3: available at L3+

No unique L3-only feature family is claimed in v1. L3 represents targeted diagnostic state and continued access to local context/history.

### Evaluation-only cost fields

- `trace_bytes`;
- `metric_samples`;
- `metric_bytes`;
- global broad-scope occupancy.

They are unavailable to a policy unless explicitly declared as an online cost feedback feature in a future benchmark version.

## 7. Aiops Feature Fields

### L1: always on

- `mrt` float;
- `rr` float;
- `sr` float;
- `count` integer >=0;
- missingness indicators;
- permitted causal historical summaries.

### L2: available at L2+

- `log_count` integer >=0;
- `trace_count` integer >=0;
- `trace_error_count` integer >=0;
- route availability indicators;
- optional `abnormal_log_count` only in enriched-L2 sensitivity profile.

### L3: available at L3+

- `trace_duration_mean` float >=0/null;
- `trace_duration_max` float >=0/null.

`operation_span_count` is excluded because it is redundant with `trace_count` in the accepted artifact.

### Evaluation-only cost fields

- selected log metadata volume;
- selected trace metadata volume;
- selected diagnostic trace volume;
- broad multimodal aggregate volume.

## 8. Fitted-Parameter Schema

Any fitted policy or transform must serialize:

- policy ID/version;
- track ID;
- split rotation;
- fit split (`train` only);
- feature list;
- parameter values;
- random seed;
- software version;
- input case-list hash;
- input row-selection hash;
- fitted artifact SHA-256.

## 9. Missingness

- Missing means unavailable, not zero evidence.
- Count fields may be zero only when source coverage is known complete.
- Policies receive availability flags.
- Track preparation must distinguish source absence, parse failure, outside-grid data, and genuine zero.

