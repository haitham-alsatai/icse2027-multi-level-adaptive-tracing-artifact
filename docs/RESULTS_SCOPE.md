# Results Scope

MLAT-Bench includes lightweight validation results and reference summaries, not
large generated action traces.

## Included

- `benchmark/expected_results/construction_smoke_summary.csv`
- `benchmark/expected_results/construction_smoke_manifest.json`
- `benchmark/expected_results/legacy/paper_legacy_reference.csv`
- `benchmark/manifests/step10c_construction_validation.csv`
- `benchmark/manifests/step10c_construction_validation_manifest.json`
- `release/artifact_hashes_2026-06-23.csv`
- `release/release_checklist_2026-06-23.csv`

These files document construction checks, smoke-test behavior, release hashes,
and the boundary between strict benchmark-core evaluation and historical
paper-development runs.

## Not Included

The repository intentionally does not commit large generated `actions.csv`
outputs or private prepared telemetry rows. Those files are derived outputs and
can be regenerated locally after users obtain the upstream GAIA and
Aiops-Dataset sources.

This keeps the repository small, reviewable, and compatible with upstream
licensing constraints.

## Regeneration Path

Users can regenerate benchmark outputs through the package commands:

```bash
cd benchmark
python -m pip install -e .
mlat-prepare --help
mlat-run --help
mlat-validate-submission --help
```

The exact preparation commands depend on where the user places the upstream
datasets. See:

- `benchmark/docs/DATA_CARD_GAIA.md`
- `benchmark/docs/DATA_CARD_AIOPS.md`
- `benchmark/source_preparation/README.md`
- `docs/PAPER_REPRODUCTION.md`

## Paper-Result Boundary

The paper reports historical analyses over GAIA and Aiops. MLAT-Bench packages
the reusable benchmark core those analyses motivated. Exact replay of every
historical development run is deliberately separated from the official
benchmark-core profile.
