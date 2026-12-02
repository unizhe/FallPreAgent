"""Shared freshness rules for queued work, current results, and offline replay."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


_STABLE_EVENT_STATES = {"normal", "suspected", "confirmed", "recovered"}
_STABLE_RECOVERY_STATES = {"not_established", "recovering", "confirmed"}


def explanatory_context_changes(previous: Mapping[str, Any], current: Mapping[str, Any] | None) -> list[str]:
    """Describe why an old result may now be historical, including temporary gaps.

    These codes are for attribution. They are deliberately broader than the
    cancellation predicate and must never by themselves discard queued work.
    """
    if current is None:
        return ["LATEST_OBSERVATION_HAS_NO_EVIDENCE"]
    changes: list[str] = []
    for field, reason in (
        ("generation", "GENERATION_CHANGED"),
        ("action_epoch", "ACTION_EPOCH_CHANGED"),
        ("fall_target_epoch", "FALL_TARGET_EPOCH_CHANGED"),
    ):
        old, new = previous.get(field), current.get(field)
        if old is not None and new is not None and old != new:
            changes.append(reason)
    old_link, new_link = _value(previous.get("identity_link")), _value(current.get("identity_link"))
    if old_link != new_link and "different_target" in {old_link, new_link}:
        changes.append("IDENTITY_LINK_CHANGED")
    old_key, new_key = previous.get("event_key"), current.get("event_key")
    if old_key != new_key and (old_key is not None or new_key is not None):
        changes.append("EVENT_KEY_CHANGED")
    old_state, new_state = _value(previous.get("event_state")), _value(current.get("event_state"))
    if new_state == "unobservable" or current.get("event_decidable") is False:
        changes.append("CURRENT_EVENT_TEMPORARILY_UNOBSERVABLE")
    elif old_state != new_state and (old_state is not None or new_state is not None):
        changes.append("EVENT_STATE_CHANGED")
    old_recovery, new_recovery = _value(previous.get("recovery_status")), _value(current.get("recovery_status"))
    if old_recovery != new_recovery and (old_recovery is not None or new_recovery is not None):
        changes.append("RECOVERY_STATE_CHANGED")
    missing = current.get("missing_reason_codes") or []
    if missing or current.get("eligible") is False:
        changes.append("CURRENT_EVIDENCE_INELIGIBLE")
    return list(dict.fromkeys(changes))


def proves_task_superseded(previous: Mapping[str, Any], current: Mapping[str, Any] | None) -> bool:
    """Whether registered evidence proves that a not-yet-started task is obsolete.

    Unknown fields, missing evidence, and an unobservable sample alone are not
    proof. Identity or a stable event/recovery transition is.
    """
    if current is None:
        return False
    for field in ("run_id", "session_id", "stream_id", "generation", "action_epoch", "fall_target_epoch",
                  "identity_link"):
        old, new = previous.get(field), current.get(field)
        if old is not None and new is not None and old != new:
            return True

    old_key, new_key = previous.get("event_key"), current.get("event_key")
    old_state, new_state = _value(previous.get("event_state")), _value(current.get("event_state"))
    if old_key is not None and new_key is not None and old_key != new_key:
        return True
    old_link, new_link = _value(previous.get("identity_link")), _value(current.get("identity_link"))
    if old_link != new_link and "different_target" in {old_link, new_link}:
        return True
    if old_key is not None and new_key is None and new_state in _STABLE_EVENT_STATES:
        return True
    if old_key is None and new_key is not None and new_state in {"suspected", "confirmed"}:
        return True
    if old_state in _STABLE_EVENT_STATES and new_state in _STABLE_EVENT_STATES and old_state != new_state:
        return True

    old_recovery = _value(previous.get("recovery_status"))
    new_recovery = _value(current.get("recovery_status"))
    return (old_recovery in _STABLE_RECOVERY_STATES
            and new_recovery in _STABLE_RECOVERY_STATES
            and old_recovery != new_recovery)


def result_currentness_reasons(
    task_evidence: Mapping[str, Any],
    current_evidence: Mapping[str, Any] | None,
    *,
    source_window_end_s: float,
    current_source_time_s: float | None,
    result_completed_at: float,
    now: float,
    max_source_age_s: float,
    max_wall_age_s: float,
) -> list[str]:
    """Return production current-applicability failures in stable reason order.

    Source freshness is measured from the source window *end*, while wall
    freshness is measured from result commit. The same function is used by the
    offline replay so its labels cannot drift from production checks.
    """
    if current_evidence is None:
        return ["NO_CURRENT_OBSERVATION"]
    reasons: list[str] = []
    identity_fields = ("run_id", "session_id", "stream_id", "generation", "action_epoch", "fall_target_epoch")
    if any(task_evidence.get(field) != current_evidence.get(field) for field in identity_fields):
        reasons.append("RESULT_IDENTITY_OR_GENERATION_MISMATCH")
    old_link = _value(task_evidence.get("identity_link"))
    new_link = _value(current_evidence.get("identity_link"))
    if old_link != new_link and "different_target" in {old_link, new_link}:
        reasons.append("RESULT_IDENTITY_OR_GENERATION_MISMATCH")
    event_fields = ("event_key", "event_state", "recovery_status")
    if any(_value(task_evidence.get(field)) != _value(current_evidence.get(field)) for field in event_fields):
        reasons.append("UPSTREAM_EVENT_TRANSITION_AFTER_RESULT")
    if current_source_time_s is None:
        reasons.append("NO_CURRENT_OBSERVATION")
    elif source_window_end_s > current_source_time_s:
        reasons.append("RESULT_FROM_FUTURE_SOURCE_WINDOW")
    else:
        source_age = current_source_time_s - source_window_end_s
        if source_age > max_source_age_s:
            reasons.append("RESULT_SOURCE_AGE_EXCEEDED")
    wall_age = now - result_completed_at
    if wall_age < 0 or wall_age > max_wall_age_s:
        reasons.append("RESULT_WALL_AGE_EXCEEDED")
    if _value(current_evidence.get("recovery_status")) == "confirmed":
        reasons.append("UPSTREAM_RECOVERY_CONFIRMED")
    return list(dict.fromkeys(reasons))


def _value(value: Any) -> Any:
    return getattr(value, "value", value)
