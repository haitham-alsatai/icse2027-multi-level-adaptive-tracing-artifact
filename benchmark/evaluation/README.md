# Evaluation

The executable evaluator is organized as a Python package:

- `mlat_bench/metrics.py`: case effectiveness, clean burden, occupancy, cost;
- `mlat_bench/analysis.py`: Pareto frontiers and deterministic matching;
- `mlat_bench/simulator.py`: strict causal policy execution;
- `scripts/evaluate_actions.py`: command-line evaluation.

The separation prevents policy code from importing evaluator labels.

