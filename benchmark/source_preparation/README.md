# Upstream preparation

`mlat-source-prepare` packages the exact extraction logic used to create the
accepted prerequisites. Raw third-party rows are never redistributed.

GAIA expects the official extracted layout under `GAIA_extracted/trace/trace`,
`GAIA_extracted/metric/metric`, and `gaia_run/run`. Aiops expects the official
repository layout containing `data/*/{log,metric,trace}`.

Use `--mode preflight` before the Aiops full scan. The full Aiops scan is a
complete sequential chunked pass (about 25.17 GiB of source files); its output
is reusable and policy evaluation does not rescan the source.
