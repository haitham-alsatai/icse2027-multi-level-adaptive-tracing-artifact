# MLAT-Bench Versioning Policy

MLAT-Bench uses semantic versioning: `MAJOR.MINOR.PATCH`.

## Major

Increment when a change can alter the meaning or comparability of official scores, including:

- task definition;
- strict causal action timing;
- incident/case universe;
- split membership;
- level mappings;
- primary metric formulas;
- cost semantics;
- required policy inputs/outputs.

Old major versions remain archived and must not share a leaderboard.

## Minor

Increment for backward-compatible additions:

- new optional track;
- new baseline;
- new secondary metric;
- new cost sensitivity profile;
- additional documentation or examples;
- new optional submission metadata.

## Patch

Increment for corrections that do not change accepted outputs:

- documentation typo;
- clearer error message;
- packaging fix;
- test improvement;
- performance optimization proven output-equivalent.

If a bug fix changes any official case, action, or score, it is at least a minor version and may require a major version depending on scope.

## Required Release Contents

Every release records:

- benchmark version;
- schema version;
- track versions;
- source dataset identifiers/hashes;
- preparation-code commit;
- split hashes;
- cost-profile hash;
- baseline-code commit;
- expected-result ranges;
- change log;
- known issues.

## Freeze Rules

- The ICSE review artifact receives an immutable tag.
- Do not silently replace files behind the review URL.
- Corrections create a new tag and change log entry.
- Paper numbers cite the exact benchmark release.
- Post-acceptance development occurs on a later version.

## Deprecation

- `paper_legacy_v1` is optional migration/reference material from the first release.
- It can be removed only in the next major version.
- Legacy outputs must remain archived while cited by a publication, but they do
  not define the official benchmark-core leaderboard.

## Proposed Lifecycle

- `0.1.0-spec`: initial benchmark contract;
- `0.2.0-dev`: constructed development package;
- `0.3.0-rc3`: benchmark-core release-scope candidate;
- `0.9.0-rc1`: future full release candidate if paper reproduction and raw-source regeneration become release gates;
- `1.0.0`: frozen paper benchmark after acceptance audit.
