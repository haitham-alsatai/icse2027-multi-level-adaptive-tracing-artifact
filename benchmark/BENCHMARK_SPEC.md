# MLAT-Bench Specification v0.3.0-rc3

Status: benchmark-core release scope

## 1. Purpose

MLAT-Bench evaluates policies that choose telemetry escalation depth under early-evidence and cost tradeoffs. It is a reusable benchmark layer over existing telemetry datasets, not a newly collected raw telemetry dataset and not a one-command replay of every historical paper experiment.

It standardizes:

- ordered decision streams;
- telemetry levels;
- causal feature access;
- escalation actions;
- incident and clean-period semantics;
- train/tune/eval rotations;
- effectiveness and cost metrics;
- binary, multi-level, and modality-aware baselines;
- matched comparisons and Pareto analysis.

## 2. Intended Users

- adaptive tracing researchers;
- observability and AIOps researchers;
- researchers designing telemetry controllers;
- practitioners comparing escalation policies under explicit cost profiles.

## 3. Non-Goals

MLAT-Bench does not:

- provide an optimal escalation label for each row;
- claim that reconstructed levels are deployed instrumentation states;
- measure production CPU, network, storage, or operator overhead directly;
- provide blind root-cause localization;
- redistribute third-party raw telemetry in v0.1;
- rank GAIA and Aiops costs as if they were the same physical unit;
- make host KPI or AgentTelemetry core tracks in v1.

## 4. Tracks

### 4.1 `gaia_microservice_v1`

- entity: microservice;
- decision unit: service-minute;
- incident source: parsed GAIA run events;
- primary early deadline: one minute;
- primary incident window: source duration where available, otherwise documented event-specific approximation;
- policy families: binary and multi-level;
- Level 4 scope: bounded broad capture over benchmark service scope.

### 4.2 `aiops_multimodal_v1`

- entity: normalized service/component;
- decision unit: component-minute;
- incident source: Aiops injection timestamp and component/failure label;
- primary early deadline: 60 seconds;
- primary incident window: 300 seconds as an evaluation policy;
- policy families: binary, multi-level, and modality-aware multi-level;
- Level 4 scope: bounded broad multimodal aggregate capture approximation.

## 5. Evaluation Profiles

### 5.1 `strict_causal_v1` (primary)

For each continuity segment and decision unit `t`:

1. The evaluator constructs an observation from data available at Level 1 plus fields unlocked by `level_before_t`.
2. The observation includes no incident label, fault type, fault window, clean flag, future value, or evaluation split outcome.
3. The policy emits one action.
4. A multi-level action may remain, decrease, or increase by one level. A binary action must be Level 1 or Level 4.
5. The action becomes `level_after_t` and applies to decision unit `t+1`.
6. Newly unlocked fields are unavailable until `t+1`.
7. Gaps larger than one decision interval reset policy state to Level 1 unless the track configuration says otherwise.

No multi-level policy may traverse `1 -> 2 -> 3 -> 4` within one row.

### 5.2 `paper_legacy_v1` (optional migration/reference only)

This profile reconstructs earlier paper-level assignments and metrics as closely as possible. It may use same-unit aggregate evidence and legacy split rules. It exists to explain numerical differences during migration.

It is not the official benchmark-core profile and is not a release-acceptance gate. Exact reproduction of historical paper numbers is a separate paper-reproduction concern.

It is excluded from:

- the primary leaderboard;
- causal policy claims;
- strict matched comparisons;
- claims of deployable online behavior.

## 6. Policy Observation Contract

Every observation contains:

- track and profile identifiers;
- split rotation;
- entity ID;
- continuity segment ID;
- decision index and UTC timestamp;
- current active level;
- Level 1 fields;
- fields allowed at the active higher level;
- missingness/availability indicators;
- optional previous action acknowledgement.

The evaluator passes observations through a filtered object. A policy is never handed the full prepared row.

## 7. Action Contract

Required fields:

- `track_id`;
- `profile_id`;
- `split_rotation`;
- `entity_id`;
- `decision_index`;
- `timestamp_utc`;
- `requested_level` in `{1,2,3,4}`;
- `policy_score` or null.

Optional fields:

- `modality_route` in `{none,log,trace,both}`;
- `reason_code` from a documented finite vocabulary;
- `state_token` for debugging, with no evaluator semantics.

Invalid transitions fail validation rather than being silently corrected.

## 8. Incident Canonicalization

### GAIA natural key

`(fault_type, entity_id, onset_timestamp)` after deterministic timestamp parsing.

If duplicate rows share that key:

- retain one canonical incident;
- use the earliest onset;
- use the maximum defensible end timestamp among duplicates;
- record duplicate count and source-row provenance;
- never assign duplicates to different splits.

### Aiops natural key

`(injection_timestamp, normalized_component_id, failure_type)`.

The current 161 service/pod cases are unique under this key; construction must assert this again.

## 9. Split Protocol

Three deterministic rotations are required.

Within each track:

1. canonicalize incidents;
2. construct a stratum from fault type and entity when support is at least three;
3. otherwise fall back to fault type;
4. otherwise use a declared sparse stratum;
5. stable-sort by stratum, onset, entity, and case ID;
6. assign train/tune/eval cyclically with rotation offset 0, 1, or 2;
7. validate disjointness by case ID and natural key.

Labels:

- train labels: visible for model fitting;
- tune labels: visible for policy selection;
- eval labels: evaluator-only for official scoring.

Policies must declare whether they are:

- fixed/no-fit;
- train-fitted;
- train-fitted and tune-selected.

## 10. Feature Fitting Rules

- No transform may fit on eval rows or eval labels.
- No transform may fit on tune rows unless it is explicitly a tune-only selection statistic and not a learned feature transform.
- Causal rolling transforms may use only earlier rows in the same continuity segment.
- All rolling windows must be shifted so the current target value is not used to construct its historical baseline.
- If a policy uses global normalization, parameters must be serialized from train data and frozen.
- The evaluator records hashes of fitted parameters.

Aiops baselines in v1 must replace legacy full-timeline robust statistics and quantiles with train-fitted or causal past-only transforms.

## 11. Level Mappings

### GAIA

- L1: latency/error service-minute summaries (`max_latency_ms`, `mean_latency_ms`, `error_rows`). These are trace-derived lightweight aggregates, not trace-free signals.
- L2: local aggregate context (`trace_rows`, `cpu`, `memory`) and its causal history.
- L3: targeted diagnostic state for the suspicious service; no independent L3-only feature family is claimed in v1.
- L4: bounded broad capture approximation over the configured service scope.

### Aiops

- L1: service metrics (`mrt`, `rr`, `sr`, `count`).
- L2: lightweight log/trace metadata (`log_count`, `trace_count`, `trace_error_count`); `abnormal_log_count` is an optional enriched-L2 sensitivity field.
- L3: targeted trace-duration aggregates (`trace_duration_mean`, `trace_duration_max`).
- L4: bounded broad multimodal aggregate capture approximation.

## 12. Transition Rules

### Binary

- allowed levels: 1 and 4;
- direct `1 <-> 4` transition allowed;
- persistence, bounded capture window, cooldown, and reset are configurable.

### Multi-level

- upward transition limit: one level per decision unit;
- downward transition: at most one level per decision unit unless a configured hard reset follows a continuity gap;
- persistence and minimum-residence settings are explicit configuration;
- a newly entered level cannot expose evidence until the next unit.

### Modality-aware

- uses multi-level transition rules;
- at L2 may request `log`, `trace`, or `both` metadata routes;
- route-specific cost is reported separately;
- unavailable route fields are treated as unavailable, not zero evidence.

## 13. Metrics

The authoritative formulas are in `METRICS_v0.1.0.md`.

Required reports include:

- L>=2, L>=3, and L>=4 hit and early-hit;
- missed cases and delay;
- clean entries and clean occupancy by level;
- Level 4 burden;
- weighted excess cost and clean weighted excess cost;
- track-specific volume cost;
- matched-budget and matched-early-hit comparisons;
- Pareto frontiers;
- split robustness;
- cost-profile sensitivity.

## 14. Policy Selection

- Candidate generation is declared before evaluation.
- Fitted parameters use train only.
- Objective selection uses tune only.
- One selected policy configuration per rotation is frozen before eval.
- Eval results cannot alter thresholds, windows, persistence, routes, or objectives.
- All candidate and selection tables are retained locally for audit.

## 15. Baselines

Core:

- binary sensitivity-first;
- binary cost-aware;
- binary global Pareto;
- stronger entity-aware binary without true fault labels;
- multi-level global threshold;
- multi-level cost-aware;
- multi-level Pareto;
- Aiops modality-aware multi-level;
- no-L2 and no-L3 ablations;
- always-L1 and always-L4 high-capture sanity baselines.

Oracle-only:

- true-fault-aware policies.

## 16. Pareto and Matched Comparisons

Pareto calculations are performed within track, profile, split rotation, and cost profile.

Primary frontier:

- maximize L>=4 early-hit;
- minimize clean weighted excess cost.

Secondary diagnostic frontier:

- maximize L>=2 early-hit;
- minimize Level 4 burden.

Matched-budget comparison:

- for each multi-level policy, choose the binary point with minimum absolute Level 4 burden difference;
- ties prefer smaller clean cost, then higher L>=4 early-hit, then lexical policy ID.

Matched-early comparison:

- choose the binary point with minimum absolute L>=4 early-hit difference;
- ties prefer lower Level 4 burden, then lower clean cost, then lexical policy ID.

All deltas are reported as multi-level minus matched binary.

## 17. Leaderboard Rules

The official leaderboard uses `strict_causal_v1` only.

Required submission disclosure:

- policy family;
- fitting regime;
- external data or pretrained models;
- per-track parameters;
- runtime and hardware;
- random seeds;
- whether one policy or track-specific policies are used.

No single scalar winner is declared by default. The benchmark reports operating points and frontier membership. Optional scalar objectives must be named and fully specified.

## 18. Releasability

MLAT-Bench v0.1 is regenerable:

- source datasets remain external;
- source-derived rows and materialized labels/splits are generated locally;
- benchmark code/configuration/documentation are distributed;
- compact expected summaries are conditional on final clearance.

## 19. Claim Boundaries

Allowed after validation:

> MLAT-Bench provides a reproducible protocol for evaluating binary, multi-level, and modality-aware telemetry-escalation policies over two existing telemetry datasets.

Not allowed:

- newly collected dataset;
- production overhead benchmark;
- deployed four-level controller;
- universal multi-level superiority;
- equivalent physical level meanings across tracks;
- fault-aware online policy without a deployable fault-context predictor.

## 20. Acceptance Gate for the Benchmark Core

The benchmark core cannot be tagged as a release candidate until validation confirms:

- deterministic regeneration;
- zero cross-split incident overlap;
- filtered causal observations;
- next-unit action semantics;
- train-only/causal fitting;
- validated action schemas;
- baseline execution from documented commands;
- expected metric ranges;
- sanitized manifests;
- license-compliant release contents.

`paper_legacy_v1` compatibility is audited and documented, but it is not a blocking gate for the strict benchmark core. If exact paper-result reproduction is required, it should be released as a separate paper-reproduction artifact or repaired before being advertised as such.
