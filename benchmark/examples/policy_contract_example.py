class ExamplePolicy:
    """Minimal illustration of the MLAT-Bench policy contract."""

    policy_id = "example"
    family = "multilevel"

    def reset(self, entity_id: str) -> None:
        pass

    def request(self, observation):
        # Only fields enabled by observation["level_before"] are present.
        level = observation["level_before"]
        suspicious = observation.get("error_rows", 0) > 0
        requested = min(level + 1, 4) if suspicious else 1
        return requested, float(suspicious), "none", "example_rule"

