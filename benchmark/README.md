# MLAT-Bench

MLAT-Bench is a reusable **benchmark core** for studying multi-level adaptive
tracing under suspicion-cost tradeoffs. It provides a common task layer over
existing telemetry datasets: ordered decision streams, four telemetry levels,
baseline policy families, cost profiles, matched comparisons, Pareto analysis,
submission validation, and release tooling.

Current scope: `0.3.0-rc3` benchmark-core candidate.

## What This Artifact Contributes

MLAT-Bench is not a newly collected raw telemetry dataset. Instead, it is a
derived benchmark layer for the question:

> Given minimal always-on observations, how far should telemetry escalate as
> suspicion increases and expected tracing cost changes?

The artifact contributes:

- a four-level adaptive-tracing task definition;
- prepared-artifact schemas for service/component-minute decision streams;
- deterministic train/tune/eval split rules;
- binary, multi-level, modality-aware, ablation, and sanity policies;
- strict causal evaluation semantics;
- Level >=2, Level >=3, and Level >=4 effectiveness metrics;
- proxy cost profiles and clean-period burden metrics;
- grouped Pareto-front analysis;
- matched Level-4-budget and matched Level-4-early-hit comparisons;
- policy submission validation;
- source-preparation scripts and data-card documentation.

## Tracks

- `gaia_microservice_v1`: ordered service-minute observations from GAIA.
- `aiops_multimodal_v1`: ordered service/component-minute observations from
  Aiops-Dataset.

Both tracks are retrospective benchmark reconstructions over existing telemetry
artifacts. They are not deployed four-level tracing controllers. GAIA Level 1
is trace-derived lightweight aggregation, and Level 4 in both tracks is a
bounded broad-capture approximation rather than literal production full
capture.

## Release Scope

The official benchmark-core profile is:

- `strict_causal_v1`

The legacy profile:

- `paper_legacy_v1`

is retained only as optional migration/reference material. It is **not** the
official leaderboard profile and is **not** a release-acceptance gate for the
benchmark core. Exact reproduction of historical paper numbers is treated as a
separate paper-reproduction artifact, not as the definition of MLAT-Bench.

This scope decision is intentional: the benchmark contribution is the reusable
strict evaluation core for new policies, not a one-command replay of every
historical analysis script used while developing the paper.

## Release Model

This repository does **not** redistribute raw or prepared source rows by
default.

- GAIA has conflicting upstream license statements.
- Aiops-Dataset has no declared upstream license.

Users obtain the sources and run the preparation commands locally. Generated
`prepared_private`, `evaluator_private`, and `private_actions` directories are
ignored by Git. The benchmark repository releases original code, schemas,
configs, tests, aggregate validation summaries, source-preparation scripts, and
non-sensitive manifests.

## Install

```bash
python -m venv .venv
.venv/Scripts/activate
python -m pip install -e ".[test]"
```

On Linux/macOS, activate with `source .venv/bin/activate`.

## Prepare From Official Upstream Layouts

```bash
mlat-source-prepare --track gaia --upstream-root /path/to/GAIA --output gaia_aggregates
mlat-source-prepare --track aiops --upstream-root /path/to/Aiops-Dataset --output aiops_aggregates --mode preflight
mlat-source-prepare --track aiops --upstream-root /path/to/Aiops-Dataset --output aiops_aggregates --mode full
```

The Aiops full command performs the accepted complete sequential chunked scan.

## Prepare Local Benchmark Artifacts

```bash
mlat-prepare \
  --track both \
  --output local_artifacts \
  --gaia-trace /path/to/trace_service_minute.csv \
  --gaia-metric /path/to/metric_service_minute.csv \
  --gaia-runs /path/to/run_table_2021-07.csv \
  --aiops-features /path/to/corrected_component_minute_features.csv \
  --aiops-cases /path/to/aiops_case_splits.csv
```

The preparation pipeline:

1. canonicalizes natural incidents before split assignment;
2. fails on case or natural-key overlap;
3. stably orders entity streams and continuity segments;
4. separates policy features from evaluator labels;
5. records source hashes, schemas, counts, and output hashes.

## Run the Official Benchmark-Core Baselines

```bash
mlat-run --local-artifacts local_artifacts --output benchmark_results \
  --rotations 0,1,2 --quantiles 0.90,0.95,0.99 --persistences 1,2 \
  --profile strict_causal_v1
```

This executes the declared core inventory, selects configurations on tune data
only, evaluates on eval data, and reports all four cost profiles.

Use `--profile paper_legacy_v1` only for migration/reference analysis. Do not
mix strict and legacy outputs in one leaderboard or claim they evaluate the
same protocol.

## Run Construction Baselines

```bash
mlat-smoke --local-artifacts local_artifacts --output smoke_results --rotation 0
```

This command is a construction check, not the final leaderboard run. The
official benchmark-core run must execute all three rotations, threshold grids,
cost profiles, ablations, matched comparisons, and grouped Pareto analysis
under `strict_causal_v1`.

## Primary Protocol

`strict_causal_v1` enforces:

- level-filtered policy observations;
- no evaluator labels or future values;
- train-only pre-onset fitting contexts;
- one-level-at-a-time upward escalation for core multi-level policies;
- actions applied on the next decision unit;
- separate Level >=2, Level >=3, and Level >=4 outcomes.

## Benchmark Outputs

Required policy evaluation includes:

- hit, early-hit, misses, and delay at Levels >=2/3/4;
- clean entries and occupancy;
- Level 4 burden;
- weighted total/excess/clean cost under four proxy profiles;
- matched-Level-4-budget and matched-Level-4-early-hit comparisons;
- Pareto frontiers and three-rotation robustness.

Costs are relative proxies. Raw costs must not be compared across tracks as if
they were the same physical unit.

## Submission Validation and Anonymous Review Release

```bash
mlat-validate-submission --submission submission.json --features local_artifacts/prepared_private/gaia_features.csv
mlat-build-anonymous --output release
```

## Current Status

The strict benchmark core has passed correction, revalidation, packaging, and
release checks. Legacy paper-number reproduction remains separate from the
benchmark-core release scope.

See also:

- `docs/RELEASE_SCOPE.md`
- `docs/PAPER_REPRODUCTION.md`

Safe claim:

> MLAT-Bench provides a reusable benchmark layer for evaluating binary,
> multi-level, and modality-aware telemetry-escalation policies over GAIA and
> Aiops-Dataset derived decision streams.

Not safe claim:

> MLAT-Bench exactly reproduces every historical paper headline number through
> `paper_legacy_v1`.
