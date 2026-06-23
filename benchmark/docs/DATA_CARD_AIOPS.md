# Data Card: Aiops Multimodal Track v0.1.0

## Summary

Track ID: `aiops_multimodal_v1`

Source: Aiops-Dataset, five source days in May 2022.

Release mode: regenerable. Upstream data and source-derived row-level tables are not redistributed because the source repository has no declared license.

## Intended Task

Evaluate binary, multi-level, and modality-aware telemetry-escalation policies over ordered service/component-minute observations.

## Source and Provenance

- upstream repository: `https://github.com/bbyldebb/Aiops-Dataset`;
- observed commit: `788264b2d312441b450b1562db1f2efe3c41401e`;
- local compressed archive SHA-256: `d15b67f4c9d8837d4b3b55a7499b5d19ee96443f5905994a07203567e42f421f`;
- no upstream license found;
- direct redistribution disabled.

## Population

- 161 normalized service/pod fault cases;
- 10 service/component entities;
- 70,183 component-minute feature rows;
- 15 raw log/trace files scanned to EOF;
- 111,507,073 parsed log/trace rows;
- 67 node-level cases are outside this core track.

## Incident Semantics

- source labels provide injection timestamp, level, component, and failure type;
- explicit incident end times are absent;
- primary evaluation window: 300 seconds after injection;
- primary early deadline: 60 seconds;
- clean component-minutes are inferred outside the union of policy windows;
- natural key: `(timestamp, normalized_component, failure_type)`;
- all 161 current cases are unique under this key.

The 300-second window is an evaluation policy, not a verified incident duration.

## Features and Levels

- L1: `mrt`, `rr`, `sr`, `count`;
- L2: `log_count`, `trace_count`, `trace_error_count`;
- optional enriched L2: `abnormal_log_count`;
- L3: `trace_duration_mean`, `trace_duration_max`;
- L4: bounded broad multimodal aggregate capture approximation.

`operation_span_count` is excluded because it equals `trace_count` throughout the accepted artifact.

## Preparation

The accepted complete extraction:

- reads raw files sequentially in chunks;
- aggregates immediately to component-minute;
- does not use ground truth to determine extraction availability;
- records source coverage and reconciliation;
- took 46.55 minutes on the audited laptop.

## Mandatory v1 Protocol Correction

Legacy paper-development normalization and quantile thresholds use full-timeline distributions excluding only training fault windows. MLAT-Bench v1 prohibits this.

Strict baselines must use either:

- parameters fitted only from declared training rows; or
- causal past-only rolling/expanding statistics.

Tune/eval distributions cannot influence fitted transforms.

## Splits

Three grouped stratified rotations. Fit on train, select on tune, score on evaluator-only eval labels. Case and natural-key overlap is prohibited.

## Known Biases and Limitations

- five source days only;
- clean periods inferred rather than directly labeled;
- no incident end times;
- aggregate rather than raw replay;
- costs are proxies;
- L4 is not literal full capture;
- modality volume differs substantially across rows;
- upstream license is absent;
- service/pod normalization may merge source instances.

## Appropriate Uses

- modality-aware escalation research;
- cost/effectiveness frontier analysis;
- evaluating whether lightweight metadata can gate richer diagnostics;
- comparing global and modality-aware policies without true fault labels.

## Inappropriate Uses

- production overhead claims;
- raw log/trace privacy analysis;
- treating inferred clean windows as source truth;
- host-level or node-level claims;
- literal full-capture claims.

## Validation Requirements

- full source scan reconciliation;
- archive/source hashes;
- train-only/causal fitting test;
- split-overlap test;
- feature-level availability test;
- state-machine transition test;
- metric and baseline range validation.
