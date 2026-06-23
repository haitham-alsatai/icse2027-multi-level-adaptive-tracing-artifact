# MLAT-Bench Data Card

MLAT-Bench is a **regenerable evaluation benchmark**, not a newly collected
raw telemetry dataset. It standardizes two existing source settings under a
common policy/evaluator protocol.

## Core Population

| Track | Decision unit | Source | Redistribution |
|---|---|---|---|
| GAIA | service-minute | GAIA MicroSS, July 2021 | blocked pending license clarification |
| Aiops | service/component-minute | Aiops-Dataset, five May 2022 days | blocked because no source license is declared |

Detailed cards are in `docs/DATA_CARD_GAIA.md` and
`docs/DATA_CARD_AIOPS.md`.

## Labels

The evaluator uses canonical fault incidents and inferred clean intervals.
Aiops has injection timestamps but no explicit incident end, so its 300-second
window is an evaluation policy. GAIA event windows are parsed or approximated
from source run messages. Labels never enter policy observations.

## Principal Risks

- retrospective level mappings;
- proxy rather than measured deployment cost;
- GAIA Level 1 remains trace-derived;
- no unique GAIA Level 3 feature family;
- bounded broad capture rather than literal full capture;
- selected services/faults and limited source periods;
- inferred clean periods;
- source licensing prevents prepared-row redistribution.

