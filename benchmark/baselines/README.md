# Baseline Policies

The inventory lists core, oracle-only, ablation, and compatibility policies.
Executable benchmark baselines are implemented in `mlat_bench/policies.py`.
`mlat-smoke` runs a bounded validation set, while `mlat-run` supports the full
strict-core evaluation profile. `oracle_true_fault_aware` is never a core
leaderboard entry.
