# Reproducibility Guide

This guide explains how to use the repository as a review artifact.

## 1. Install The Benchmark Core

```bash
cd benchmark
python -m pip install -e .
python -m pytest tests
```

The test suite checks schema availability, metric behavior, splits, policy submission validation, and the causal simulator.

## 2. Inspect Release Candidate Files

The ready release package is in `release/`:

- `mlat-bench-v0.3.0-rc3-anonymous.zip`
- `mlat_bench-0.3.0rc3-py3-none-any.whl`
- `artifact_hashes_2026-06-23.csv`
- `release_checklist_2026-06-23.csv`

Use the hash CSV to verify package integrity.

## 3. Understand Scope

Read these documents before running new experiments:

- `docs/RELEASE_SCOPE.md`
- `docs/PAPER_REPRODUCTION.md`
- `docs/README_FOR_REVIEWERS.md`
- `ARTIFACT_APPENDIX.md`

The benchmark core is designed for reusable policy evaluation. It intentionally does not redistribute raw upstream telemetry rows.

## 4. Paper Figures And Source

The paper source and generated figures are in `paper/`. The figures are included in both PDF and PNG where available.

```text
paper/main.tex
paper/refs.bib
paper/figures/
paper/current_draft.pdf
```

Compile the paper in Overleaf or a local LaTeX environment with IEEE conference support packages.

## 5. What This Artifact Does Not Claim

This repository does not claim:

- deployment of an online production tracing controller;
- measured production overhead;
- redistribution of raw GAIA or Aiops-Dataset telemetry;
- exact one-command replay of every historical paper-development run.

It does provide a reusable benchmark core for testing telemetry-escalation policies under level-aware early-evidence and cost metrics.
