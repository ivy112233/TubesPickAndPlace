"""Provenance for usable pre-release insertion references."""

OPERATOR_SEATING = "operator_confirmed_seated_before_release"
DETECTOR_SEATING = "goal_reached_without_obstruction_alert"


def detector_accepts_endpoint(trial: dict) -> bool:
    signal = trial.get("insertion_signal_test", {})
    ready = signal.get("ready_counts", {})
    final_ready = signal.get("ready_at_end", {})
    return (trial.get("record_end_reason") == "goal_reached"
            and all(ready.get(channel, 0) > 0 and final_ready.get(channel) is True
                    for channel in ("j2", "gripper"))
            and not signal.get("first_alerts"))
