# Paper Reproduction Versus Benchmark-Core Evaluation

## Summary

The ICSE paper and MLAT-Bench are aligned but not identical artifacts.

- The paper reports a sequence of historical analyses developed during the
  research process.
- MLAT-Bench defines a reusable strict benchmark core for future policy
  evaluation.

`paper_legacy_v1` is retained only to help explain migration from the paper
experiments. It is not the official benchmark profile and is not a release gate.

## Official Benchmark Profile

Use `strict_causal_v1` for benchmark-core evaluation.

This profile enforces:

- filtered observations by active telemetry level;
- no future values or evaluator labels in policy inputs;
- train-only fitting and tune-only selection;
- actions applied on the next decision unit;
- separate Level >=2, Level >=3, and Level >=4 outcomes;
- grouped Pareto and matched-comparison reporting.

## Legacy Reference Profile

Use `paper_legacy_v1` only for migration/reference analysis.

This profile may differ from the strict benchmark core because earlier paper
experiments used different artifact assumptions, same-unit evidence reuse, and
paper-specific policy logic.

Known status for the release candidate:

- `paper_legacy_v1` completes execution.
- It does not currently reproduce all stored historical headline values.
- This mismatch is documented rather than hidden.

## Recommended Citation Wording

In the paper, describe the artifact as:

> a reusable benchmark core and evaluation toolkit for multi-level adaptive
> tracing over GAIA and Aiops-derived decision streams.

Avoid:

> an exact replay package for all paper-development experiments.
