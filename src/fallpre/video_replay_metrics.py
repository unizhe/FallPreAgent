"""Reconcile source-video 1x candidate and Agent window accounting."""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from typing import Any


def _union(intervals: list[tuple[float, float]], duration_s: float) -> tuple[float, float]:
    clipped = sorted((max(0.0, a), min(duration_s, b)) for a, b in intervals if b > a)
    merged: list[list[float]] = []
    for start, end in clipped:
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    covered = sum(end - start for start, end in merged)
    cursor, longest = 0.0, 0.0
    for start, end in merged:
        longest = max(longest, start - cursor)
        cursor = max(cursor, end)
    return covered, max(longest, duration_s - cursor)


def candidate_accounting(experiment: dict[str, Any]) -> dict[str, Any]:
    """Compute terminal candidate counts from raw candidate rows and playback events."""
    points = experiment.get("candidate_points") or []
    end = (experiment.get("playback_ended") or {}).get("performance_ms")
    counts = Counter(row.get("status", "missing_status") for row in points)
    before = after = missing_register_time = 0
    for row in points:
        if row.get("status") != "registered":
            continue
        registered_at = row.get("registered_performance_ms")
        if registered_at is None or end is None:
            missing_register_time += 1
        elif registered_at <= end:
            before += 1
        else:
            after += 1
    skipped = counts["skipped"]
    unknown = len(points) - before - after - skipped
    return {
        "candidate_count": len(points),
        "registered_before_playback_end": before,
        "registered_after_playback_end": after,
        "skipped_count": skipped,
        "failed_or_nonterminal_count": unknown,
        "missing_register_time_count": missing_register_time,
        "candidate_status_counts": dict(counts),
        "candidate_balance": len(points) == before + after + skipped,
    }


def run_windows(db: sqlite3.Connection, run_id: str, duration_s: float) -> dict[str, Any]:
    """Calculate window unions only from that run's task and accepted-result rows.

    A present run with zero tasks is a measured zero. Missing tables, rows whose
    source window cannot be recovered, or unmatched accepted results are None.
    """
    try:
        tasks = db.execute(
            "SELECT decision_id,evidence_json FROM decision_tasks WHERE run_id=? ORDER BY source_time",
            (run_id,),
        ).fetchall()
        results = db.execute(
            "SELECT decision_id,accepted,result_json FROM decision_results WHERE decision_id IN "
            "(SELECT decision_id FROM decision_tasks WHERE run_id=?) AND accepted=1",
            (run_id,),
        ).fetchall()
    except sqlite3.Error:
        return {"task_count": None, "accepted_result_count": None,
                "scheduled_window_union_s": None, "scheduled_longest_uncovered_s": None,
                "accepted_window_union_s": None, "accepted_longest_uncovered_s": None,
                "window_rows_missing": None}

    intervals: dict[str, tuple[float, float]] = {}
    missing = 0
    for row in tasks:
        try:
            evidence = json.loads(row[1])
            window = evidence.get("source_window") or {}
            start, end = float(window["start_s"]), float(window["end_s"])
            if end <= start:
                raise ValueError("empty window")
            intervals[row[0]] = (start, end)
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            missing += 1

    accepted_ids = {row[0] for row in results}
    unmatched = accepted_ids - intervals.keys()
    if missing or unmatched:
        scheduled_union = scheduled_gap = None
        accepted_union = accepted_gap = None
    else:
        scheduled_union, scheduled_gap = _union(list(intervals.values()), duration_s)
        accepted_union, accepted_gap = _union(
            [intervals[key] for key in accepted_ids], duration_s)
    return {
        "task_count": len(tasks),
        "accepted_result_count": len(accepted_ids),
        "scheduled_window_union_s": scheduled_union,
        "scheduled_longest_uncovered_s": scheduled_gap,
        "accepted_window_union_s": accepted_union,
        "accepted_longest_uncovered_s": accepted_gap,
        "window_rows_missing": missing + len(unmatched),
    }
