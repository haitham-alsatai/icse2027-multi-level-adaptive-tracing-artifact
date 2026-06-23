# ICSE 2027 Multi-Level Adaptive Tracing Artifact

This repository contains the artifact package for the paper:

**Escalate, But How Far? Multi-Level Adaptive Tracing Under Suspicion-Cost Tradeoffs**

The artifact supports experiments on suspiciousness-triggered adaptive tracing, where telemetry is not treated as a binary minimal/full switch. Instead, policies choose among four escalation depths:

1. minimal always-on telemetry,
2. light suspicious mode,
3. targeted diagnostic tracing,
4. bounded broad/full-capture approximation.

## Repository Layout

```text
.
|-- benchmark/             # MLAT-Bench benchmark-core source package
|-- release/               # Release-candidate zip/wheel and hash/checklist files
|-- docs/                  # Reviewer/reproduction/scope documentation
|-- ARTIFACT_APPENDIX.md   # Artifact appendix text for the paper/submission
|-- REPRODUCIBILITY.md     # Quick artifact-use guide
`-- README.md
```

## Artifact Scope

This repository provides **MLAT-Bench**, a benchmark core for evaluating binary, multi-level, and modality-aware telemetry-escalation policies under explicit early-evidence and cost tradeoffs.

It is a derived benchmark layer over existing telemetry sources. It is **not** a newly collected raw telemetry dataset, and it does not redistribute raw GAIA or Aiops-Dataset rows by default because upstream licensing is not clean enough for unrestricted redistribution.

The artifact contributes:

- four-level adaptive-tracing task definitions;
- deterministic train/tune/evaluation split rules;
- benchmark schemas and source-preparation scripts;
- binary, multi-level, modality-aware, ablation, and sanity policy families;
- strict causal evaluation semantics;
- Level >=2, Level >=3, and Level >=4 effectiveness metrics;
- proxy cost profiles and clean-period burden metrics;
- Pareto-front and matched-comparison analysis support;
- policy-submission validation and tests.

## Main Benchmark Profile

The official benchmark-core profile is:

```text
strict_causal_v1
```

The legacy profile:

```text
paper_legacy_v1
```

is retained only as optional migration/reference material. Exact reproduction of every historical paper-development number is treated as separate paper-reproduction material, not as the definition of the benchmark core.

## Quick Start

From the repository root:

```bash
cd benchmark
python -m pip install -e .
python -m pytest tests
```

The packaged release candidate is also available in `release/`.

## Scripts And Results

The repository includes benchmark scripts, source-preparation references, tests,
manifests, release hashes, and lightweight expected-result summaries. It does
not commit large generated action traces or private prepared telemetry rows.

See:

- `docs/DATA_ACCESS_AND_REGENERATION.md`
- `docs/RESULTS_SCOPE.md`
- `docs/PAPER_REPRODUCTION.md`

## Manuscript Source

The manuscript source and draft PDF are intentionally **not** included in this
repository at this stage because the paper is still under active revision. This
repository is the artifact/benchmark repository. A final paper reference or
camera-ready citation can be added after the manuscript stabilizes.

## Important Limitations

- The benchmark reconstructs telemetry-escalation decision streams retrospectively.
- Level 4 is a bounded broad-capture approximation, not measured production full tracing.
- Costs are proxy costs, not direct runtime overhead measurements.
- GAIA and Aiops use different telemetry artifacts, so cost comparisons are within-setting rather than absolute cross-setting measurements.
- Host KPI, AgentTelemetry, and modern-method analyses are supporting evidence, not the primary benchmark tracks.

## Citation

If using this artifact before publication, cite the paper draft and this repository. After publication, replace this note with the official ICSE citation.
