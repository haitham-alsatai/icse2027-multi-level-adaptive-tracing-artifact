# Data Directory

No third-party-derived rows are committed here. Run `mlat-prepare` to create a
local artifact directory outside this repository or under ignored
`local_artifacts/`.

Expected private outputs:

```text
local_artifacts/
|-- prepared_private/
|   |-- gaia_features.csv
|   `-- aiops_features.csv
|-- evaluator_private/
|   |-- gaia_incident_splits.csv
|   `-- aiops_incident_splits.csv
`-- manifests/
    |-- gaia_local_manifest.json
    `-- aiops_local_manifest.json
```

