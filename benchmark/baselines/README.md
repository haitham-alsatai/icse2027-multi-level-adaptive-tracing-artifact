# Baseline Policies

The inventory lists core, oracle-only, ablation, and compatibility policies.
Executable construction baselines are implemented in
`mlat_bench/policies.py`; `mlat-smoke` runs their bounded validation set.

Step 10D will expand this into the complete threshold search, tune-only policy
selection, three rotations, four cost profiles, matched comparisons, and
frontier outputs. `oracle_true_fault_aware` is never a core leaderboard entry.

