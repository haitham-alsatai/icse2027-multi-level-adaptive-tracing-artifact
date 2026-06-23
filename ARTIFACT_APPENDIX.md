# Artifact Appendix: MLAT-Bench

## Artifact Name

MLAT-Bench: A Benchmark Core for Multi-Level Adaptive Tracing

## Purpose

MLAT-Bench packages the paper's multi-level adaptive tracing evaluation problem as a reusable benchmark core. It supports evaluation of policies that decide how far telemetry should escalate from minimal always-on monitoring to light suspicious mode, targeted diagnostic evidence, or bounded broad capture.

## Artifact Type

Derived benchmark layer and evaluation toolkit over existing telemetry datasets.

MLAT-Bench is not a newly collected raw dataset. It defines reusable schemas, level mappings, split protocols, policy contracts, cost profiles, baselines, metrics, and comparison tools.

## Main Tracks

- `gaia_microservice_v1`: GAIA-derived service-minute decision streams.
- `aiops_multimodal_v1`: Aiops-Dataset-derived service/component-minute decision streams.

## Official Profile

- `strict_causal_v1`

This profile enforces filtered observations, train-only fitting, tune-only selection, next-unit action semantics, and separate Level >=2, Level >=3, and Level >=4 outcomes.

## Legacy Boundary

`paper_legacy_v1` is optional migration/reference material. It is not the official benchmark-core leaderboard profile and is not the benchmark release gate.

## Reproducibility Claim

The artifact supports reusable strict benchmark-core evaluation of telemetry-escalation policies. Exact replay of historical paper-development scripts is treated as a separate paper-reproduction concern.

## Limitations

- Raw third-party telemetry is not redistributed by default.
- Costs are proxy costs, not measured production overhead.
- Telemetry levels are retrospective mappings over available artifacts.
- GAIA and Aiops costs should not be interpreted as one shared physical unit.

