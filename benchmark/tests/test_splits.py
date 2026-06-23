import pandas as pd
import pytest

from mlat_bench.splits import assert_split_integrity, canonicalize_incidents, grouped_stratified_rotations


def test_canonicalization_happens_before_split() -> None:
    source = pd.DataFrame(
        [
            {"case_id": "a", "fault_type": "f", "entity_id": "s", "onset_timestamp_utc": 60},
            {"case_id": "b", "fault_type": "f", "entity_id": "s", "onset_timestamp_utc": 60},
            {"case_id": "c", "fault_type": "f", "entity_id": "s", "onset_timestamp_utc": 120},
            {"case_id": "d", "fault_type": "f", "entity_id": "s", "onset_timestamp_utc": 180},
        ]
    )
    canonical = canonicalize_incidents(
        source, ["fault_type", "entity_id", "onset_timestamp_utc"], "track"
    )
    assert len(canonical) == 3
    assert canonical["duplicate_source_count"].max() == 2
    splits = grouped_stratified_rotations(canonical, ["fault_type", "entity_id"])
    assert len(splits) == 9
    assert_split_integrity(splits)


def test_overlap_is_rejected() -> None:
    bad = pd.DataFrame(
        [
            {"split_rotation": 0, "split": "train", "case_id": "x", "natural_key_hash": "h"},
            {"split_rotation": 0, "split": "eval", "case_id": "x", "natural_key_hash": "h"},
        ]
    )
    with pytest.raises(ValueError):
        assert_split_integrity(bad)

