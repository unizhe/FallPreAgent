"""Explicit opt-in policies for pending local Agent work."""
from __future__ import annotations

BASELINE_PENDING_QUEUE_POLICY = "baseline"
CANDIDATE_PENDING_QUEUE_POLICY = "candidate"
PENDING_QUEUE_POLICIES = frozenset({
    BASELINE_PENDING_QUEUE_POLICY,
    CANDIDATE_PENDING_QUEUE_POLICY,
})


def validate_pending_queue_policy(value: str) -> str:
    if value not in PENDING_QUEUE_POLICIES:
        allowed = ", ".join(sorted(PENDING_QUEUE_POLICIES))
        raise ValueError(f"pending_queue_policy must be one of: {allowed}")
    return value
