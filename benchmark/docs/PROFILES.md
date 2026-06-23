# Evaluation profiles

## `strict_causal_v1` (primary)

Incidents are deduplicated before bounded cohort selection, fitting uses only
train pre-onset context, observations omit unavailable fields, and actions take
effect on the next decision unit. The strict GAIA cohort contains 882 unique
incidents.

## `paper_legacy_v1` (optional migration/reference only)

The compatibility simulator applies actions to the current unit and permits the
historical full-timeline fitting mode. It exists only to explain migration from
the paper experiments. The historical GAIA cohort has 848 unique natural keys;
34 strict-profile cases are replacements after deduplication-before-cap.

Results from the two profiles must never be described as evaluations over an
identical cohort or causal protocol.

`paper_legacy_v1` is not an official benchmark-core leaderboard profile and is
not a release-acceptance gate for MLAT-Bench. Exact reproduction of the paper's
historical headline numbers is a separate paper-reproduction artifact decision.
