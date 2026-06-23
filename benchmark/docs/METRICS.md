# MLAT-Bench Metrics v0.1.0

## Notation

- `C_eval`: canonical evaluation cases.
- `o_c`: onset timestamp for case `c`.
- `e_c`: benchmark window end for case `c`.
- `D`: primary early deadline (60 seconds in both v1 tracks).
- `L_t(i)`: active level for entity `i` during decision interval `t`.
- `T_l(c)`: first interval at level `>=l` for the affected entity that overlaps `[o_c,e_c]`.
- `Clean`: entity-decision intervals outside the union of all benchmark fault windows for that entity.

The primary strict-causal profile applies actions on the next decision unit. An interval already active when onset occurs can count as overlap with delay zero.

## Case Effectiveness

For level threshold `l in {2,3,4}`:

### Hit

`hit_l(c)=1` if any active interval with level `>=l` overlaps `[o_c,e_c]`; otherwise 0.

### Early hit

`early_l(c)=1` if `T_l(c)` overlaps onset or begins no later than `o_c + D`; otherwise 0.

### Delay

- overlap at onset: `delay_l(c)=0`;
- later hit: start of `T_l(c)` minus `o_c`;
- miss: null.

### Aggregates

- `hit_rate_l = mean_c hit_l(c)`;
- `early_hit_rate_l = mean_c early_l(c)`;
- `missed_cases_l = sum_c (1-hit_l(c))`;
- `median_delay_l`: median among hit cases;
- report cases and confidence intervals or split variability.

## Clean Burden

### Clean occupancy

`clean_level_l_units`: number of clean entity-units exactly at level `l`.

`clean_non_l1_units`: number of clean entity-units at level `>=2`.

### Clean entries

An entry at threshold `l` occurs when an entity transitions from `<l` to `>=l`.

`clean_entries_l_per_10k = clean_entries_l / clean_entity_units * 10000`.

### Clean-triggered entities/runs

When a track supports independent runs, report the percentage with any clean escalation. The two core v1 tracks primarily use continuous entity streams, so this is secondary.

## Occupancy and Capture Burden

- units exactly at each level;
- units at or above each threshold;
- `level4_burden`: entity-units at L4;
- broad-scope Level 4 units are charged for every entity placed at L4;
- modality-selected row volumes where available.

## Weighted Cost

For cost profile weights `w_1..w_4`:

`weighted_total_cost = sum_(i,t) w_(L_t(i))`.

`weighted_excess_cost = sum_(i,t) [w_(L_t(i))-w_1]`.

`clean_weighted_excess_cost` restricts that sum to clean entity-units.

Primary reporting uses excess cost, because L1 is always on for every policy.

Weights are relative proxies and are never converted to dollars, CPU, storage bytes, or network overhead without measurement.

## Track-Specific Volume Metrics

### GAIA

- trace rows selected;
- metric samples selected;
- trace/metric byte proxy where reconstruction supports it;
- service-minutes at Level 4.

### Aiops

- selected log metadata rows;
- selected trace metadata rows;
- selected diagnostic trace rows;
- selected broad multimodal rows;
- component-minutes at Level 4.

## Split Aggregation

Every metric is first computed separately for each split rotation.

Report:

- arithmetic mean;
- standard deviation;
- minimum and maximum for primary early-hit/cost metrics;
- all three raw split values.

Do not pool case rows across rotations and pretend they are independent repeated observations.

## Pareto Frontiers

A point is dominated if another point is no worse on every objective and strictly better on at least one.

Primary frontier per track/profile/split/cost profile:

- maximize L>=4 early-hit;
- minimize clean weighted excess cost.

Secondary frontier:

- maximize L>=2 early-hit;
- minimize Level 4 burden.

Report all policy candidates, not only selected points.

## Matched Comparisons

### Matched Level 4 budget

For each multi-level point `p`, select binary `q` minimizing:

`abs(level4_burden(p)-level4_burden(q))`.

Tie order:

1. smaller clean weighted cost;
2. higher L>=4 early-hit;
3. lexical policy/configuration ID.

### Matched Level 4 early-hit

Select binary `q` minimizing:

`abs(early_hit_4(p)-early_hit_4(q))`.

Tie order:

1. lower Level 4 burden;
2. lower clean weighted cost;
3. lexical policy/configuration ID.

Report multi-level-minus-binary deltas for all effectiveness and cost metrics. Do not interpret nearest matching as exact equality unless values are equal.

## Robustness and Sensitivity

Required:

- three split rotations;
- primary plus three alternative cost profiles;
- no-L2 and no-L3 ablations;
- persistence and Level 4 window sensitivity for selected policies;
- strict-causal versus legacy-profile comparison, clearly separated.

## Invalid Metric Practices

- comparing GAIA and Aiops raw costs as the same unit;
- calling weighted cost measured overhead;
- using Level>=2 early-hit as if it were Level>=4 early-hit;
- silently pooling levels;
- counting pre-onset inactive actions as early hits;
- excluding missed cases from the early-hit denominator;
- selecting configurations on evaluation labels.

