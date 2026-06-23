import pandas as pd
import pytest

from mlat_bench.simulator import simulate_strict_causal


class EscalatePolicy:
    policy_id = "escalate"
    family = "multilevel"

    def reset(self, entity_id: str) -> None:
        pass

    def request(self, observation):
        level = observation["level_before"]
        if level == 1:
            assert "trace_rows" not in observation
        if level == 2:
            assert "trace_rows" in observation
        return min(level + 1, 4), 1.0, "both", "test"


def features() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "track_id": "gaia_microservice_v1",
                "source_version": "x",
                "row_id": f"r{i}",
                "entity_id": "s",
                "timestamp_utc": i * 60,
                "decision_index": i,
                "continuity_segment_id": "seg",
                "decision_interval_seconds": 60,
                "source_day": "d",
                "availability_mask": "L1|L2",
                "provenance_group_id": "p",
                "max_latency_ms": 1.0,
                "mean_latency_ms": 1.0,
                "error_rows": 0,
                "trace_rows": 5,
                "cpu": 1.0,
                "memory": 1.0,
            }
            for i in range(4)
        ]
    )


def test_action_applies_on_next_unit_and_reveal_is_progressive() -> None:
    assignments, _ = simulate_strict_causal(features(), "gaia_microservice_v1", EscalatePolicy())
    assert assignments["active_level"].tolist() == [1, 2, 3, 4]


class IllegalJump(EscalatePolicy):
    def request(self, observation):
        return 4, 1.0, "both", "illegal"


def test_multilevel_jump_is_rejected() -> None:
    with pytest.raises(ValueError):
        simulate_strict_causal(features(), "gaia_microservice_v1", IllegalJump())

