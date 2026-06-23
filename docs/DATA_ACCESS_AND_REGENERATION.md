# Data Access And Regeneration

MLAT-Bench is a derived benchmark layer over existing telemetry datasets. It
does not redistribute raw GAIA or Aiops-Dataset rows.

## Why Raw Data Is Not Included

- GAIA has upstream licensing ambiguity.
- Aiops-Dataset has no explicit upstream license declaration.
- The benchmark should not silently republish third-party telemetry under a new
  license.

For this reason, the repository includes source-preparation scripts, schemas,
manifests, and validation checks, but users must obtain upstream datasets
separately.

## Tracks

### `gaia_microservice_v1`

Derived from GAIA service-minute telemetry artifacts. The benchmark maps
available service-minute evidence into four telemetry levels for retrospective
policy evaluation.

Relevant files:

- `benchmark/configs/gaia.yaml`
- `benchmark/docs/DATA_CARD_GAIA.md`
- `benchmark/source_preparation/gaia/upstream_to_service_minute_reference.py`

### `aiops_multimodal_v1`

Derived from Aiops-Dataset service/component-minute telemetry artifacts. The
benchmark maps metric, log, and trace aggregate availability into four
escalation levels.

Relevant files:

- `benchmark/configs/aiops.yaml`
- `benchmark/docs/DATA_CARD_AIOPS.md`
- `benchmark/source_preparation/aiops/upstream_to_component_minute_reference.py`
- `benchmark/source_preparation/aiops/expected_source_matrix.csv`

## Generated Directories

The following directories are intentionally ignored by Git:

- `prepared_private/`
- `evaluator_private/`
- `private_actions/`
- `local_artifacts/`

These contain local derived rows or generated policy actions after users run
the preparation/evaluation pipeline.

## Reviewer Quick Check

Reviewers can validate the benchmark package without raw upstream data:

```bash
cd benchmark
python -m pip install -e .
python -m pytest tests
```

The full track preparation requires locally available upstream datasets.
