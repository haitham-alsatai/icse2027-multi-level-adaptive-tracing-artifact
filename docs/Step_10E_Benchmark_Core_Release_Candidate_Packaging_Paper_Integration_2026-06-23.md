# Step 10E: Benchmark-Core Release Candidate Packaging and Paper Integration

Date: 2026-06-23

## Executive Decision

Step 10E completed the benchmark-core packaging and light paper integration for MLAT-Bench.

Final decision:

`BENCHMARK_CORE_RELEASE_CANDIDATE_PACKAGED_AND_PAPER_INTEGRATED`

This step did not run new GAIA, Aiops, host, AgentTelemetry, or modern-method experiments.

## Release Candidate Folder

`D:\Literature_Review_Reseach_progress_next_chat\ICSE_2027_Workstream_B\2026-06-23\Step_10E_Benchmark_Core_Release_Candidate_Packaging_Paper_Integration\artifact_release_candidate`

Included files:

- `mlat-bench-v0.3.0-rc3-anonymous.zip`
- `mlat_bench-0.3.0rc3-py3-none-any.whl`
- `MLAT_BENCH_README.md`
- `RELEASE_SCOPE.md`
- `PAPER_REPRODUCTION.md`
- `README_FOR_REVIEWERS.md`
- `ARTIFACT_APPENDIX.md`
- `artifact_hashes_2026-06-23.csv`
- `release_checklist_2026-06-23.csv`

## Hashes

- `mlat-bench-v0.3.0-rc3-anonymous.zip`
  - SHA-256: `7382110D08D411F11E2D1C89D81B26E89D7C9346DB308B03072CA5C340B9B4AB`
- `mlat_bench-0.3.0rc3-py3-none-any.whl`
  - SHA-256: `03B9C05112E566CBAFB805AA318606B113E3C495EFE6D20C566B425BEDD0EC2B`

## Paper Integration

The paper source was updated here:

`D:\Literature_Review_Reseach_progress_next_chat\ICSE_2027_Workstream_B\2026-06-15\Step_8D_First_Paper_Draft\Compiled\main.tex`

A backup was created here:

`D:\Literature_Review_Reseach_progress_next_chat\ICSE_2027_Workstream_B\2026-06-15\Step_8D_First_Paper_Draft\Compiled_Backup_Before_Step10E_2026-06-23`

All paper additions are blue via `\benchrev{...}`.

Blue paper additions were made in:

- abstract;
- contributions;
- benchmark implications discussion;
- threats to validity;
- conclusion.

## Artifact Claim

Safe claim:

> We release MLAT-Bench, a reusable benchmark core over GAIA and Aiops-derived decision streams for evaluating binary, multi-level, and modality-aware telemetry-escalation policies under explicit early-evidence and cost tradeoffs.

Unsafe claim:

> MLAT-Bench is a newly collected raw dataset or exact one-command replay of every historical paper result.

## Validation Notes

- Step 10D.3 package tests, wheel build, install, CLI checks, and anonymous archive checks were already completed.
- Step 10E copied the validated rc3 archive and wheel into the release-candidate folder.
- Local `pdflatex` was not available, so the modified paper should be compiled in Overleaf.

## Next Step

Next should be a paper/artifact consistency pass:

1. compile the paper in Overleaf;
2. confirm blue additions render correctly;
3. decide whether to keep blue markup for supervisor review or remove color before submission;
4. upload the artifact release candidate to the chosen anonymous review repository;
5. add the final artifact URL once available.

