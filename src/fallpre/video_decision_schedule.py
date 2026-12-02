"""Source-time scheduling for local video Agent runs."""

from typing import Any

VIDEO_WINDOW_STEP_S = 2.4


def video_window_schedule(
    evidence: dict[str, Any],
    reminder_level: int,
    previous: dict[str, Any] | None,
    previous_reminder_level: int = 0,
    *,
    step_s: float = VIDEO_WINDOW_STEP_S,
) -> str:
    """Schedule qualified rolling windows and give new fall evidence priority."""
    event_levels = {"suspected": 1, "confirmed": 2}
    identity_fields = ("action_epoch", "generation", "fall_target_epoch")
    same_target = previous is not None and all(evidence[key] == previous[key] for key in identity_fields)
    event_level = event_levels.get(evidence["event_state"], 0)
    prior_event_level = event_levels.get(previous["event_state"], 0) if same_target else 0
    new_event = event_level > 0 and (
        event_level > prior_event_level or (same_target and evidence["event_key"] != previous["event_key"])
    )
    new_reminder = type(reminder_level) is int and reminder_level in {1, 2} and (
        not same_target or type(previous_reminder_level) is not int or reminder_level > previous_reminder_level
    )
    if new_event or new_reminder:
        return "CRITICAL_EVENT_TRANSITION"

    if not same_target:
        return "SCHEDULED"
    window = evidence["source_window"]
    prior_window = previous["source_window"]
    if window == prior_window:
        return "VIDEO_WINDOW_DUPLICATE"
    if window["end_s"] - prior_window["end_s"] < step_s - 1e-9:
        return "VIDEO_WAITING_FOR_ROLLING_WINDOW"
    return "SCHEDULED"
