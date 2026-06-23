# MLAT-Bench Release Scope

Version: 0.3.0-rc3

## Release Decision

MLAT-Bench is released as a **benchmark-core artifact** for evaluating
multi-level adaptive tracing policies. The release is not framed as exact
paper-result reproduction.

Official profile:

- `strict_causal_v1`

Optional migration/reference profile:

- `paper_legacy_v1`

## What the Benchmark Supports

MLAT-Bench supports reusable evaluation of policies that choose telemetry
escalation depth over ordered decision streams.

It provides:

- GAIA and Aiops-Dataset derived track definitions;
- common service/component-minute schemas;
- four-level telemetry mappings;
- train/tune/eval split protocol;
- binary, multi-level, modality-aware, ablation, and sanity baselines;
- policy submission validation;
- Level >=2, Level >=3, and Level >=4 effectiveness metrics;
- clean-period burden and proxy cost metrics;
- grouped Pareto-front analysis;
- matched Level-4-budget and matched Level-4-early-hit comparisons;
- source-preparation scripts and data-card documentation.

## What the Benchmark Does Not Claim

MLAT-Bench does not claim to be:

- a newly collected raw dataset;
- a production-overhead measurement benchmark;
- a deployed online tracing controller;
- a root-cause localization benchmark;
- a universal proof that multi-level tracing is better than binary tracing;
- a single physical-cost comparison across GAIA and Aiops;
- an exact reproduction package for every historical paper number.

## Paper-Reproduction Boundary

The paper's historical results were produced through earlier Step 6 and Step 7
analysis scripts. The benchmark core provides a stricter reusable evaluation
interface for new policies. These are related but not identical artifacts.

For review and release, the safe benchmark claim is:

> MLAT-Bench provides a reusable benchmark layer over GAIA and Aiops-Dataset for
> evaluating binary, multi-level, and modality-aware telemetry-escalation
> policies under explicit early-evidence and cost tradeoffs.

The unsafe claim is:

> MLAT-Bench exactly reproduces all historical paper headline values through a
> single legacy command.

## Why This Scope Is Useful

This scope still makes the artifact a benchmark contribution. It gives other
researchers a task, schemas, metrics, baselines, split protocol, policy
contract, and comparison tools for multi-level adaptive tracing. New methods can
be evaluated against the same strict protocol without needing to rebuild the
paper-development history.

