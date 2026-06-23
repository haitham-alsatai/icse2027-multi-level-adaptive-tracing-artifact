from __future__ import annotations

import numpy as np
import pandas as pd

from mlat_bench.schema import filtered_observation


def test_missing_gaia_fields_are_not_visible() -> None:
    row = pd.Series({
        "track_id": "gaia_microservice_v1", "entity_id": "s", "cpu": np.nan,
        "memory": 5.0, "trace_rows": 2.0, "max_latency_ms": 1.0,
        "mean_latency_ms": 1.0, "error_rows": 0.0,
    })
    observation = filtered_observation(row, "gaia_microservice_v1", 2)
    assert "cpu" not in observation
    assert observation["feature_availability"][2]["cpu"] is False
    assert observation["feature_availability"][2]["memory"] is True
