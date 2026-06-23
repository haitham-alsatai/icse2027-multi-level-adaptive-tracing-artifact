# Data Card: GAIA Microservice Track v0.1.0

## Summary

Track ID: `gaia_microservice_v1`

Source: GAIA-DataSet / MicroSS, July 2021.

Release mode: regenerable. Raw and row-level prepared data are not redistributed in v0.1.

## Intended Task

Evaluate binary and multi-level telemetry-escalation policies over ordered service-minute observations.

## Source and Provenance

- upstream repository: `https://github.com/CloudWise-OpenSource/GAIA-DataSet`;
- observed upstream commit during artifact preparation: `238a9e24ae0b69e7e05dff112652a3fa62db88fd`;
- license status: upstream `LICENSE` is GPL-2.0 while README says Apache-2.0;
- direct redistribution remains disabled pending clarification.

Local preparation inputs are trace service-minute aggregates, metric service-minute aggregates, and July run records. The preparation pipeline reconstructs these from official source inputs or verifies a permitted local cache by hash.

## Population

- 10 selected services;
- July 2021 decision stream;
- 259,528 service-minute rows in the legacy paper-development scope;
- scoped fault types: `qr_expired`, `memory`, and `file_move`;
- legacy metadata: 882 split records per rotation but 848 unique case IDs in split 0;
- benchmark v1 deduplicates before applying the bounded per-fault case caps;
- the resulting count must be generated and recorded rather than copied from legacy metadata.

## Incident Semantics

- memory/file-move onset and duration parsed from run-message text;
- `qr_expired` uses the parsed event timestamp and a short event approximation;
- benchmark natural key: `(fault_type, service, onset_timestamp)`;
- duplicate natural keys are merged before splitting;
- onset/end rounding to minute resolution is documented in the generated manifest.

## Features and Levels

- L1: `max_latency_ms`, `mean_latency_ms`, `error_rows`;
- L2: `trace_rows`, `cpu`, `memory`;
- L3: targeted diagnostic state; no independent L3-only feature family;
- L4: bounded broad core-service capture approximation.

L1 is lightweight relative telemetry but remains trace-derived. It must not be called trace-free.

## Splits

Three grouped stratified rotations after deduplication. Case and natural-key overlap across splits is prohibited.

The legacy split profile is retained only for reproducing earlier paper outputs.

## Known Biases and Limitations

- `qr_expired` is temporally concentrated early in July;
- file-move support is sparse;
- service/fault scope is selected rather than exhaustive;
- level mappings are retrospective;
- costs are proxies;
- no unique L3 feature family exists;
- earlier fault-aware policies use true fault context and are oracle-only;
- raw traces/logs may contain identifiers or payloads and remain upstream-only.

## Appropriate Uses

- escalation-depth policy comparison;
- cost/effectiveness frontiers;
- matched-budget analysis;
- causal online policy simulation over prepared aggregates.

## Inappropriate Uses

- production overhead measurement;
- blind root-cause localization;
- claims that L1 is trace-free;
- claims that the four levels were deployed in GAIA;
- treating oracle fault-aware results as deployable.

## Validation Requirements

- source hashes and row counts;
- canonical incident deduplication report;
- split-overlap checks;
- causal feature-history checks;
- filtered policy-observation tests;
- baseline ranges under strict and legacy profiles.
