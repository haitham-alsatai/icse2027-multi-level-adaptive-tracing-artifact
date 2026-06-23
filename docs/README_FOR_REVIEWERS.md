# MLAT-Bench Reviewer Artifact

This folder contains the MLAT-Bench benchmark-core release candidate for the
ICSE 2027 multi-level adaptive tracing paper.

## What This Artifact Is

MLAT-Bench is a reusable benchmark core for evaluating telemetry-escalation policies under suspicion-cost tradeoffs. It defines a derived benchmark layer over existing GAIA and Aiops-Dataset telemetry artifacts.

It provides:

- four telemetry levels;
- GAIA and Aiops-derived decision-stream schemas;
- strict causal policy-evaluation semantics;
- train/tune/eval split rules;
- binary, multi-level, modality-aware, ablation, and sanity policy families;
- cost profiles;
- Level >=2, Level >=3, and Level >=4 metrics;
- matched Level-4-budget and Level-4-early-hit comparisons;
- grouped Pareto-front analysis;
- policy submission validation.

## What This Artifact Is Not

MLAT-Bench is not:

- a newly collected raw telemetry dataset;
- a production overhead benchmark;
- a deployed online tracing controller;
- a universal proof that multi-level tracing beats binary tracing;
- an exact one-command replay package for every historical paper-development result.

Exact historical paper-result reproduction is documented separately from the strict benchmark-core protocol.

## Main Files

- `mlat-bench-v0.3.0-rc3-anonymous.zip`: anonymous benchmark-core source archive.
- `mlat_bench-0.3.0rc3-py3-none-any.whl`: Python wheel for the benchmark utilities.
- `MLAT_BENCH_README.md`: benchmark README copied from the package.
- `RELEASE_SCOPE.md`: precise benchmark-core scope.
- `PAPER_REPRODUCTION.md`: boundary between paper reproduction and benchmark-core evaluation.
- `DATA_ACCESS_AND_REGENERATION.md`: data access and regeneration policy.
- `RESULTS_SCOPE.md`: included and excluded result files.
- `ARTIFACT_APPENDIX.md`: paper-facing artifact appendix text.
- `artifact_hashes_2026-06-23.csv`: SHA-256 hashes for the archive and wheel.

## Recommended Reviewer Workflow

1. Read `RELEASE_SCOPE.md`.
2. Unzip `mlat-bench-v0.3.0-rc3-anonymous.zip`.
3. Read the packaged `README.md`.
4. Install with:

```bash
python -m venv .venv
.venv/Scripts/activate
python -m pip install -e ".[test]"
python -m pytest -q
```

On Linux/macOS, use `source .venv/bin/activate`.

5. Use `mlat-run --help`, `mlat-prepare --help`, and `mlat-validate-submission --help` to inspect the benchmark commands.

Raw GAIA and Aiops sources are not redistributed by default because of upstream licensing constraints. Source-preparation scripts are included.
