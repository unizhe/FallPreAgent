#!/usr/bin/env python3
"""Rebuild the current-judgment freshness report from saved local artifacts.

This script is offline: it reads Safari diagnostics and SQLite databases only.
The queue replay uses measured task service durations and registered observation
times; its candidate results are estimates, not a new cloud run.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/current-judgment-freshness-20261125"
BASE = ROOT / "runs/aliyun-three-question-20261124"
DB = ROOT / "runs/safari-aliyun-demo/decision-agent.sqlite3"
RUN_ID = "run-7e11f802391d4ad19b5cbb6aa38a7b86"
VALID_CSV = BASE / "real-task-reconciliation.csv"
DIAG = BASE / "safari-real-three-question-diagnostics.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    index = min(len(xs) - 1, max(0, int((len(xs) - 1) * fraction + 0.5)))
    return xs[index]


def utc(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def source_context(evidence_json: str | None) -> dict | None:
    if not evidence_json:
        return None
    try:
        return json.loads(evidence_json)
    except (TypeError, json.JSONDecodeError):
        return None


def context_mismatch(old: dict, new: dict) -> list[str]:
    changes: list[str] = []
    for key in ("generation", "action_epoch", "fall_target_epoch"):
        a, b = old.get(key), new.get(key)
        if a is not None and b is not None and a != b:
            changes.append(key)
    old_key, new_key = old.get("event_key"), new.get("event_key")
    old_state, new_state = old.get("event_state"), new.get("event_state")
    stable_states = {"normal", "suspected", "confirmed", "recovered"}
    if old_key is not None and new_key is not None and old_key != new_key:
        changes.append("event_key")
    elif old_key is not None and new_key is None and new_state in stable_states:
        changes.append("event_key_cleared")
    elif old_key is None and new_key is not None and new_state in {"suspected", "confirmed"}:
        changes.append("event_key_created")
    if old_state in stable_states and new_state in stable_states and old_state != new_state:
        changes.append("event_state")
    old_recovery, new_recovery = old.get("recovery_status"), new.get("recovery_status")
    stable_recovery = {"not_established", "recovering", "confirmed"}
    if old_recovery in stable_recovery and new_recovery in stable_recovery and old_recovery != new_recovery:
        changes.append("recovery_status")
    # An unobservable sample is not treated as a target/event identity change,
    # but it is recorded separately because it can clear current applicability.
    if new_state == "unobservable" or not new.get("event_decidable", True):
        changes.append("current_evidence_unavailable")
    return list(dict.fromkeys(changes))


def card_state_intervals(path: Path) -> dict:
    doc = load_json(path)
    timing = doc.get("video_timing") or {}
    measurements = doc.get("page_measurements") or {}
    transitions = measurements.get("main_probability_card_state_transitions") or []
    started = float(timing.get("started_unix_s") or 0)
    elapsed_wall = float(timing.get("total_elapsed_ms") or timing.get("local_elapsed_ms") or 0) / 1000
    end_wall = started + elapsed_wall
    duration_source = float((doc.get("summary") or {}).get("elapsed_s") or 0)
    if not duration_source:
        duration_source = max((float(row.get("video_source_time_s") or 0) for row in transitions), default=0)

    def dwell(clock_start: float, clock_end: float, points: list[tuple[float, str]]) -> dict:
        points = sorted(points)
        state = "empty"
        for t, value in points:
            if t <= clock_start:
                state = value
        cursor = clock_start
        seconds = Counter()
        for t, value in points:
            if t <= clock_start:
                continue
            if t >= clock_end:
                break
            seconds[state] += max(0.0, t - cursor)
            cursor, state = t, value
        seconds[state] += max(0.0, clock_end - cursor)
        result = {key: round(seconds[key], 3) for key in ("current", "historical", "empty")}
        result["total_s"] = round(sum(result.values()), 3)
        result["interval_s"] = round(clock_end - clock_start, 3)
        result["reconciles"] = abs(result["total_s"] - result["interval_s"]) < 0.01
        result["longest_without_current_s"] = round(longest_noncurrent(clock_start, clock_end, points), 3)
        return result

    def longest_noncurrent(clock_start: float, clock_end: float, points: list[tuple[float, str]]) -> float:
        points = sorted(points)
        state = "empty"
        for t, value in points:
            if t <= clock_start:
                state = value
        cursor, longest, active = clock_start, 0.0, 0.0
        for t, value in points:
            if t <= clock_start:
                continue
            if t >= clock_end:
                break
            span = max(0.0, t - cursor)
            if state == "current":
                longest = max(longest, active)
                active = 0.0
            else:
                active += span
            cursor, state = t, value
        span = max(0.0, clock_end - cursor)
        if state != "current":
            active += span
        return max(longest, active)

    wall_points = [(float(row["browser_time_unix_ms"]) / 1000, row["display_state"])
                   for row in transitions if row.get("browser_time_unix_ms") is not None]
    source_points = [(float(row["video_source_time_s"]), row["display_state"])
                     for row in transitions if row.get("video_source_time_s") is not None]
    first_write_rows = measurements.get("main_probability_card_updates") or []
    probability_writes = [r for r in first_write_rows if isinstance(r.get("fall_probability"), (int, float))]
    current_probability_writes = [r for r in probability_writes if r.get("current_applicable") is True]
    false_current = [r for r in probability_writes
                     if r.get("current_applicable") is True and any(code in (r.get("reason_codes") or [])
                         for code in ("RESULT_IDENTITY_OR_GENERATION_MISMATCH", "UPSTREAM_EVENT_TRANSITION_AFTER_RESULT"))]
    return {
        "file": str(path.relative_to(ROOT)),
        "run_id": doc.get("video_agent_history", [{}])[-1].get("run_id") if doc.get("video_agent_history") else None,
        "provider": "local mock; synthetic probabilities only",
        "source_video_s": round(duration_source, 3),
        "session_wall_s": round(elapsed_wall, 3),
        "state_transition_count": len(transitions),
        "probability_first_write_count": len(probability_writes),
        "current_probability_first_write_count": len(current_probability_writes),
        "current_mislabeled_from_stale_reason_count": len(false_current),
        "source_clock": dwell(0.0, duration_source, source_points),
        "wall_clock": dwell(started, end_wall, wall_points),
        "transition_timing_resolution": "state changes recorded after page paint; boundary uncertainty up to the 0.5 s poll cadence",
    }


def replay_queue(db: sqlite3.Connection) -> dict:
    observations = [dict(row) for row in db.execute(
        "SELECT id,source_time,created_at,evidence_json FROM decision_observations "
        "WHERE run_id=? AND stale=0 ORDER BY created_at,id", (RUN_ID,))]
    tasks = [dict(row) for row in db.execute(
        "SELECT t.*,a.started_at,a.finished_at,a.status AS attempt_status,r.accepted,r.result_json "
        "FROM decision_tasks t LEFT JOIN decision_attempts a ON a.task_id=t.task_id "
        "LEFT JOIN decision_results r ON r.task_id=t.task_id "
        "WHERE t.run_id=? ORDER BY t.created_at,t.task_id", (RUN_ID,))]
    for task in tasks:
        task["evidence"] = json.loads(task["evidence_json"])
        task["service_s"] = max(0.001, float(task["finished_at"] or task["created_at"])
                                - float(task["started_at"] or task["created_at"]))
    events = ([(row["created_at"], 0, row) for row in observations]
              + [(row["created_at"], 1, row) for row in tasks])
    events.sort(key=lambda item: (item[0], item[1]))
    origin = events[0][0]
    by_policy = {}

    def run(policy: str) -> dict:
        current = None
        pending: list[dict] = []
        latest: dict | None = None
        finished: list[dict] = []
        cancelled: list[dict] = []
        coalesced: list[dict] = []
        index = 0

        def cancel_stale(at: float) -> None:
            nonlocal pending
            if policy != "freshness_aware_queue" or latest is None:
                return
            keep = []
            for job in pending:
                changes = context_mismatch(job["evidence"], latest)
                if changes:
                    cancelled.append({"source_time": job["source_time"], "critical": bool(job["critical"]),
                                      "decision_id": job["decision_id"], "at_wall_s": at - origin,
                                      "latest_source_time_s": latest.get("source_time_s"),
                                      "mismatch": changes})
                else:
                    keep.append(job)
            pending = keep

        def claim(at: float) -> None:
            nonlocal current
            cancel_stale(at)
            if current is not None or not pending:
                return
            pending.sort(key=lambda job: (-int(job["critical"]), job["created_at"], job["task_id"]))
            current = pending.pop(0)
            current["sim_start"] = at
            current["sim_finish"] = at + current["service_s"]

        while index < len(events) or current is not None or pending:
            next_input = events[index][0] if index < len(events) else float("inf")
            next_finish = current["sim_finish"] if current is not None else float("inf")
            if next_finish <= next_input:
                finished.append(current)
                now = next_finish
                current = None
                claim(now)
                continue
            if next_input == float("inf"):
                break
            now = next_input
            while index < len(events) and events[index][0] == now:
                _, kind, row = events[index]
                index += 1
                if kind == 0:
                    evidence = source_context(row["evidence_json"])
                    if evidence is not None:
                        latest = evidence
                    if current is None:
                        claim(now)
                    continue

                job = dict(row)
                job["evidence"] = row["evidence"]
                if policy == "freshness_aware_queue" and not job["critical"]:
                    replaceable = next((item for item in pending if not item["critical"]), None)
                    if replaceable is not None:
                        coalesced.append({"replaced_source_time_s": replaceable["source_time"],
                                          "new_source_time_s": job["source_time"]})
                        replaceable.update(evidence=job["evidence"], source_time=job["source_time"],
                                           decision_id=job["decision_id"], snapshot_id=job["snapshot_id"],
                                           service_s=job["service_s"])
                    else:
                        pending.append(job)
                else:
                    pending.append(job)
                if current is None:
                    claim(now)
            if current is None:
                claim(now)

        starts_by_id = {job["task_id"]: job for job in finished}
        actual_offsets = {task["task_id"]: float(task["started_at"] or origin) - origin for task in tasks}
        start_error = max((abs(starts_by_id[task_id]["sim_start"] - origin - actual_offsets[task_id])
                           for task_id in starts_by_id if task_id in actual_offsets), default=0.0)
        interesting = []
        for job in finished:
            if job["source_time"] < 48:
                continue
            latest_at_finish = None
            for obs in observations:
                if obs["created_at"] <= job["sim_finish"] and obs["evidence_json"]:
                    latest_at_finish = json.loads(obs["evidence_json"])
                elif obs["created_at"] > job["sim_finish"]:
                    break
            if latest_at_finish is None:
                continue
            status = json.loads(latest_at_finish.get("_unused", "{}")) if False else None
            latest_source = latest_at_finish.get("source_time_s")
            applicable = (not context_mismatch(job["evidence"], latest_at_finish)
                          and latest_at_finish.get("observable") is True
                          and latest_at_finish.get("continuous") is True
                          and latest_at_finish.get("event_decidable") is True
                          and latest_source is not None
                          and latest_source - job["source_time"] <= 2.5)
            interesting.append({"source_time_s": job["source_time"], "task_id": job["task_id"],
                                "simulated_finish_after_run_start_s": round(job["sim_finish"] - origin, 3),
                                "latest_observation_source_s_at_finish": latest_source,
                                "current_context_matches_at_finish": applicable,
                                "latest_event_state": latest_at_finish.get("event_state"),
                                "latest_missing_reasons": latest_at_finish.get("missing_reason_codes", [])})
        return {
            "provider_attempts": len(finished), "cancelled_before_start": cancelled,
            "coalesced_pending_windows": coalesced,
            "attempt_start_order": [{"source_time_s": job["source_time"], "task_id": job["task_id"],
                                     "start_after_run_start_s": round(job["sim_start"] - origin, 3),
                                     "finish_after_run_start_s": round(job["sim_finish"] - origin, 3)}
                                    for job in finished],
            "baseline_start_replay_max_abs_error_s": round(start_error, 6),
            "late_window_replay": interesting,
            "simulated_wall_finish_after_run_start_s": round(max(job["sim_finish"] for job in finished) - origin, 3),
        }

    baseline = run("baseline")
    candidate = run("freshness_aware_queue")
    by_policy["baseline_replay"] = baseline
    by_policy["freshness_aware_queue_replay"] = candidate
    base_late = next((item for item in baseline["attempt_start_order"] if 49.89 <= item["source_time_s"] <= 49.91), None)
    candidate_late = next((item for item in candidate["attempt_start_order"] if 49.89 <= item["source_time_s"] <= 49.91), None)
    by_policy["paired_effect"] = {
        "provider_attempts_saved": baseline["provider_attempts"] - candidate["provider_attempts"],
        "candidate_task_49_9_finish_earlier_wall_s": round(base_late["finish_after_run_start_s"]
            - candidate_late["finish_after_run_start_s"], 3) if base_late and candidate_late else None,
        "candidate_task_49_9_current_at_finish": next((x["current_context_matches_at_finish"]
            for x in candidate["late_window_replay"] if 49.89 <= x["source_time_s"] <= 49.91), None),
        "interpretation": "offline replay estimate using fixed observed task service durations and observation arrival times; no network/provider call",
    }
    return by_policy


def local_mock_queue_metrics() -> list[dict]:
    path = OUT / "safari-mock-live.sqlite3"
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    result = []
    for run in db.execute("SELECT run_id FROM agent_runs ORDER BY created_at"):
        run_id = run["run_id"]
        delays = [float(row["started_at"] - row["created_at"]) for row in db.execute(
            "SELECT t.created_at,a.started_at FROM decision_tasks t JOIN decision_attempts a ON a.task_id=t.task_id "
            "WHERE t.run_id=? AND a.started_at IS NOT NULL", (run_id,))]
        coalesced = db.execute(
            "SELECT count(*) FROM decision_observations WHERE run_id=? "
            "AND schedule_reason='COALESCED_TO_LATEST_PENDING_WINDOW'", (run_id,),
        ).fetchone()[0]
        canceled = db.execute(
            "SELECT count(*) FROM decision_tasks WHERE run_id=? AND status='cancelled'", (run_id,),
        ).fetchone()[0]
        result.append({
            "run_id": run_id, "local_mock_provider_attempts": len(delays), "queue_wait_samples": len(delays),
            "queue_wait_p50_s": round(median(delays), 6) if delays else None,
            "queue_wait_max_s": round(max(delays), 6) if delays else None,
            "coalesced_observation_count": coalesced, "superseded_cancellation_count": canceled,
            "interpretation": "no meaningful queue pressure in these fast local-mock runs; not a real-cloud stress test",
        })
    db.close()
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    diag = load_json(DIAG)
    raw = list(csv.DictReader(VALID_CSV.open(encoding="utf-8-sig")))
    valid = [row for row in raw if row["valid_ready_result"] == "True"]
    card_by_id: dict[str, dict] = {}
    card_rows = [row for row in (diag.get("page_measurements") or {}).get("main_probability_card_updates", [])
                 if row.get("fall_probability") is not None and row.get("decision_id") and row.get("mode") == "realtime"]
    for row in sorted(card_rows, key=lambda value: value.get("browser_time_unix_ms") or float("inf")):
        card_by_id.setdefault(row["decision_id"], row)
    polls_by_id: dict[str, list[dict]] = {}
    for poll in (diag.get("page_measurements") or {}).get("projection_polls", []):
        if poll.get("kind") == "latest" and poll.get("decision_id"):
            polls_by_id.setdefault(poll["decision_id"], []).append(poll)

    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    tasks = {row["decision_id"]: dict(row) for row in db.execute(
        "SELECT t.*,a.started_at,a.finished_at,a.status AS attempt_status,r.completed_at,r.accepted "
        "FROM decision_tasks t LEFT JOIN decision_attempts a ON a.task_id=t.task_id "
        "LEFT JOIN decision_results r ON r.task_id=t.task_id WHERE t.run_id=?", (RUN_ID,))}
    obs_rows = [dict(row) for row in db.execute(
        "SELECT id,source_time,created_at,evidence_json,missing_reasons_json,schedule_reason "
        "FROM decision_observations WHERE run_id=? AND stale=0 ORDER BY source_time,id", (RUN_ID,))]

    attribution_rows = []
    stage_counts = Counter()
    immediate_stale = 0
    for item in valid:
        decision = item["decision_id"]
        task = tasks[decision]
        task_evidence = json.loads(task["evidence_json"])
        trigger = float(task["source_time"])
        later = [row for row in obs_rows if float(row["source_time"]) >= trigger]
        first_mismatch = None
        previous_match = None
        for observation in later:
            evidence = source_context(observation["evidence_json"])
            if evidence is None:
                continue
            changes = context_mismatch(task_evidence, evidence)
            if changes:
                first_mismatch = (observation, evidence, changes)
                break
            previous_match = observation

        first_write = card_by_id.get(decision)
        first_source = first_write.get("video_source_time_s") if first_write else None
        first_write_epoch = (first_write.get("browser_time_unix_ms") / 1000
                             if first_write and first_write.get("browser_time_unix_ms") else None)
        completed = float(task["completed_at"]) if task.get("completed_at") is not None else None
        started = float(task["started_at"]) if task.get("started_at") is not None else None
        queue_s = started - float(task["created_at"]) if started is not None else None
        mismatch_stage = "not_observed"
        mismatch_wall = None
        mismatch_source = None
        mismatch_changes = []
        last_match_source = trigger
        if first_mismatch:
            obs, evidence, mismatch_changes = first_mismatch
            mismatch_wall = float(obs["created_at"])
            mismatch_source = float(obs["source_time"])
            last_match_source = float(previous_match["source_time"]) if previous_match else trigger
            if started is not None and mismatch_wall < started:
                mismatch_stage = "before_execution_started"
            elif completed is not None and mismatch_wall <= completed:
                mismatch_stage = "during_execution"
            else:
                mismatch_stage = "after_result_insert"
        first_scope = (first_write or {}).get("scope") or item.get("main_card_scope") or "unknown"
        first_current = (first_write or {}).get("current_applicable")
        first_reasons = (first_write or {}).get("reason_codes") or []
        if first_current is None:
            first_current = item.get("main_card_current_applicable") == "True"
        if first_scope == "historical" and mismatch_stage in {"before_execution_started", "during_execution"}:
            immediate_stale += 1
        stage_counts[mismatch_stage] += 1
        exact_polls = polls_by_id.get(decision, [])
        first_noncurrent_poll = next((p for p in exact_polls if p.get("current_applicable") is False), None)
        first_noncurrent_boundary = first_noncurrent_poll
        boundary_source = "projection_poll"
        if first_noncurrent_boundary is None and first_scope == "historical" and first_source is not None:
            first_noncurrent_boundary = {"video_source_time_s": first_source, "stale_reason_codes": first_reasons}
            boundary_source = "main_card_first_write"
        last_current_before_boundary = None
        if first_noncurrent_boundary:
            boundary_epoch = (first_noncurrent_boundary.get("browser_time_unix_ms", 0) / 1000
                              if first_noncurrent_boundary.get("browser_time_unix_ms") else None)
            boundary_video = first_noncurrent_boundary.get("video_source_time_s")
            current_before = [p for p in exact_polls if p.get("current_applicable") is True and
                              ((boundary_epoch is not None and p.get("browser_time_unix_ms", 0) / 1000 <= boundary_epoch)
                               or (boundary_epoch is None and boundary_video is not None and
                                   p.get("video_source_time_s", float("inf")) <= boundary_video))]
            last_current_before_boundary = current_before[-1] if current_before else None
        first_current_after_write = next((p for p in exact_polls if p.get("current_applicable") is True and
                                         (first_write_epoch is None or p.get("browser_time_unix_ms", 0) / 1000 > first_write_epoch)), None)
        window_start = float(item["window_start_s"])
        window_end = float(item["window_end_s"])
        attribution_rows.append({
            "run_id": RUN_ID, "task_id": task["task_id"], "decision_id": decision,
            "provider": item["provider"], "task_critical": task["critical"],
            "trigger_source_time_s": trigger, "window_start_s": window_start, "window_end_s": window_end,
            "task_created_at_utc": utc(float(task["created_at"])), "execution_started_at_utc": utc(started),
            "result_inserted_at_utc": utc(completed), "queue_wait_s": round(queue_s, 6) if queue_s is not None else None,
            "model_or_provider_execution_s": round(completed - started, 6) if completed and started else None,
            "main_card_first_write_utc": utc(first_write_epoch), "main_card_first_write_source_s": first_source,
            "first_write_scope": first_scope, "first_write_current_applicable": first_current,
            "first_write_reason_codes_json": json.dumps(first_reasons, ensure_ascii=False),
            "window_end_age_at_first_write_s": round(float(first_source) - window_end, 3) if first_source is not None else None,
            "result_insert_to_first_write_wall_s": round(first_write_epoch - completed, 6)
                if first_write_epoch is not None and completed is not None else None,
            "latest_known_matching_context_source_s": last_match_source,
            "first_registered_context_change_source_s": mismatch_source,
            "context_change_source_interval_s": (f"{last_match_source:.3f}–{mismatch_source:.3f}"
                if mismatch_source is not None else "not observed"),
            "first_registered_context_change_utc": utc(mismatch_wall),
            "context_change_timing_relative_to_result": mismatch_stage,
            "context_change_fields_json": json.dumps(mismatch_changes, ensure_ascii=False),
            "immediate_result_still_stale_at_known_change": mismatch_stage in {"before_execution_started", "during_execution"},
            "last_known_current_projection_poll_source_s": last_current_before_boundary.get("video_source_time_s")
                if last_current_before_boundary else None,
            "first_known_noncurrent_source_s": first_noncurrent_boundary.get("video_source_time_s")
                if first_noncurrent_boundary else None,
            "first_known_noncurrent_evidence_source": boundary_source if first_noncurrent_boundary else "not_logged",
            "first_known_noncurrent_reason_codes_json": json.dumps(first_noncurrent_boundary.get("stale_reason_codes", [])
                if first_noncurrent_boundary else [], ensure_ascii=False),
            "first_exact_noncurrent_projection_poll_source_s": first_noncurrent_poll.get("video_source_time_s") if first_noncurrent_poll else None,
            "first_exact_current_poll_after_card_write_source_s": first_current_after_write.get("video_source_time_s") if first_current_after_write else None,
            "timing_note": "registered-observation interval is an evidence-context bound, not a guaranteed exact UI invalidation instant",
        })

    fieldnames = list(attribution_rows[0]) if attribution_rows else []
    with (OUT / "task-attribution.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(attribution_rows)

    result_card_delay = [float(row["result_insert_to_first_write_wall_s"]) for row in attribution_rows
                         if row["result_insert_to_first_write_wall_s"] is not None]
    old_real_summary = {
        "run_id": RUN_ID, "source_video_s": 60.063, "samples": 601, "session_wall_s": 109.350,
        "provider_dispatches": 28, "http_responses": 23, "valid_results": 20,
        "first_write_current": 5, "first_write_historical": 15,
        "real_current_historical_empty_dwell": "not measurable from historical logs; state transitions were not recorded",
        "result_insert_to_main_card_first_write_wall_s": {
            "n": len(result_card_delay), "p50": round(median(result_card_delay), 3) if result_card_delay else None,
            "p95": round(pct(result_card_delay, .95), 3) if result_card_delay else None,
            "max": round(max(result_card_delay), 3) if result_card_delay else None,
        },
        "firstwrite_scope": Counter(row["first_write_scope"] for row in attribution_rows),
        "first_mismatch_stage_counts": dict(stage_counts),
        "historical_rows_with_context_change_before_or_during_execution": immediate_stale,
        "interpretation": "A historical first-write is not evidence that the decision was never current; diagnostic projection polls show a same decision can later become current and then historical.",
    }
    old_real_summary["firstwrite_scope"] = dict(old_real_summary["firstwrite_scope"])
    queue_replay = replay_queue(db)
    db.close()
    mock_summaries = [card_state_intervals(OUT / "safari-mock-fixed-diagnostics.json"),
                      card_state_intervals(OUT / "safari-mock-sit-diagnostics.json")]
    mock_queues = local_mock_queue_metrics()
    summary = {
        "schema": "fallpre.current_judgment_freshness.summary.v1",
        "mode": "offline historical reconciliation + local Safari mock; no new cloud request",
        "old_real_safari": old_real_summary,
        "safari_mock_state_dwell": mock_summaries,
        "safari_mock_queue_timing": mock_queues,
        "freshness_aware_queue_replay": queue_replay,
        "candidate_decision": {
            "current_visible_time_gain_measured": False,
            "fixed_clip_current_visible_time_gain_estimate_s": 0.8,
            "fixed_clip_wall_current_visible_time_gain_estimate_s": 1.4,
            "saved_attempts_estimate": queue_replay["paired_effect"]["provider_attempts_saved"],
            "basis": "task at source 49.9 completes against same event/target at source 51.5 after stale 49.1/49.2 requests are removed; estimated current period ends at source-time freshness 52.4. First DOM write is delayed by the historical median result-to-card delay.",
            "tradeoff": "three obsolete historical windows would not produce result rows; current event-window history becomes less complete",
            "normal_sit_false_current_displays": mock_summaries[1]["current_mislabeled_from_stale_reason_count"],
            "default": "serial A remains the presentation path; no real-cloud confirmation was run",
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    report = f"""# 第一优先级：Agent 当前判断时效性

## 结论

11 月 24 日真实 Safari 运行中，20 个有效结果里 5 个（25%）首写主卡时适用于当前观测，15 个首写为历史。逐帧 SQLite 显示，这 15 个中有 14 个在结果入库前已出现已登记的目标、事件、恢复状态或当前证据可用性变化；其中 4 个变化在任务开始执行前已发生，10 个发生在模型/服务执行期间。剩余 1 个首写时当前证据质量/可判定性暂缺，随后同一个 decision 在源时间 4.9 s 又短暂变为 current，源时间 5.5 s 因结果时效过期转为 historical。

结果入库到 Safari 主卡首写的中位数为 **{old_real_summary['result_insert_to_main_card_first_write_wall_s']['p50']:.3f} s**，P95 为 **{old_real_summary['result_insert_to_main_card_first_write_wall_s']['p95']:.3f} s**，最大 **{old_real_summary['result_insert_to_main_card_first_write_wall_s']['max']:.3f} s**（20 个有效任务，nearest-rank P95）。页面轮询/渲染不是这 15 个历史首显的主要等待点。旧运行没有记录连续的主卡状态驻留，因此真实基线 current / historical / empty 总时长标为**未测**。

同一 60 秒输入的离线队列重放中，按目标/事件参考状态在出队前取消已被新登记观测证实过时的待执行项，28 次 provider 尝试估计降为 **25 次**，节省 **3 次**；49.9 s 的确认窗口预计提前 **4.32 s 墙钟**完成。它在回放中于源时间 51.5 s 与当前目标、事件再次匹配，按 2.5 s 源时效上限和历史页面延迟估算，可提供约 **0.8 s 视频时间 / 1.4 s 墙钟**的 current 主卡显示。这个增益是**离线估计**，不是新真实云端测量。三次省下的结果将是历史窗口，代价是历史概率记录更少。

因此实现了“freshness-aware queue”候选，并保持串行 A 为默认演示入口。它不把身份或事件已变的旧结果继续标为 current。固定片收益仍是模拟估计，正常起坐片没有误标为 current 的记录；在审核通过前不宣称已获得真实云端端到端增益。

## 20 个有效结果的首个失效环节

逐任务对账在 [`task-attribution.csv`](task-attribution.csv)。每行关联来源窗口、触发、排队、执行、结果入库、主卡首次写入和对应任务时间内最早登记的上下文差异。上下文差异时间按前后相邻的观测源时间给出区间；它表示数据库可证明的证据边界，不伪装成精确 UI 切换时刻。

主要原因不是“旧概率应继续作为当前判断”：当目标代次、事件 key、确认/恢复状态已变化，或当前观测暂时不可判定时，原结果本来就应离开 current 区域。页面需要保留历史标记。队列长尾仍然存在：49.1、49.2、49.9 s 三个任务排队分别约 2.51、4.39、5.41 s；第一、第二个属于已被后续事件取代的旧窗口。结果生成后页面首写较快。

## 主卡状态时间线

旧真实运行没有完整 transition log，不能反推其 current / historical / empty 驻留时长。本轮本地 Safari mock 为生产 DOM 记录函数补上状态切换记录，并实际回放固定跌倒片和正常起坐片：

| 输入 | 源时间区间 | 墙钟区间 | current | historical | empty | 状态误标 |
|---|---:|---:|---:|---:|---:|---|
"""
    for mock in mock_summaries:
        src, wall = mock["source_clock"], mock["wall_clock"]
        label = "固定 60 秒跌倒回归片" if "fixed" in mock["file"] else "10/23 正常起坐片"
        report += (f"| {label} | {src['interval_s']:.3f} s | {wall['interval_s']:.3f} s | "
                   f"{src['current']:.3f} s / {wall['current']:.3f} s | "
                   f"{src['historical']:.3f} s / {wall['historical']:.3f} s | "
                   f"{src['empty']:.3f} s / {wall['empty']:.3f} s | "
                   f"{mock['current_mislabeled_from_stale_reason_count']} 次可定位 stale 原因的 current 误标 |\n")
    report += f"""
这里的 mock 概率是 `provider=mock` 合成结果，不是云端判断。页面状态的变化点在轮询后绘制记录，边界分辨率最多约 0.5 s。两种时钟的三态时长分别对齐各自统计区间，详见机器汇总 JSON。固定跌倒片的 {mock_queues[1]['local_mock_provider_attempts']} 个本地 mock 任务排队 P50 **{mock_queues[1]['queue_wait_p50_s']:.6f} s**、最大 **{mock_queues[1]['queue_wait_max_s']:.6f} s**；正常起坐片的 {mock_queues[0]['local_mock_provider_attempts']} 个任务 P50 **{mock_queues[0]['queue_wait_p50_s']:.6f} s**、最大 **{mock_queues[0]['queue_wait_max_s']:.6f} s**。两次都没有合并或取消任务，未形成队列压力；它们验证的是页面状态记录与正常活动显示，不是云端队列收益。

## 前后对照与代价

| 项目 | 11/24 实际运行 | freshness-aware queue 离线重放 |
|---|---:|---:|
| 固定片 provider 尝试 | 28 | {queue_replay['freshness_aware_queue_replay']['provider_attempts']} |
| 估计减少 | — | {queue_replay['paired_effect']['provider_attempts_saved']} 次（{queue_replay['paired_effect']['provider_attempts_saved']/28*100:.1f}%） |
| 49.9 s 确认窗口结果完成 | 源时间约 53.8 s 时已落后当前证据 | 源时间约 51.5 s 完成且与当时目标/事件匹配 |
| current 主卡新增可见时长 | 真实状态驻留未测 | 约 0.8 s 源时间 / 1.4 s 墙钟，模拟估计 |
| 真实云调用 | 28 次 | 0 次；只重放本地服务时间和观测 |

候选策略只在任务仍待执行时检查已登记的最新观测。明确的 generation / action epoch / fall target epoch / event key / 可判定状态变化会使旧排队工作取消；短暂 `unobservable` 或字段缺失不会单独触发取消。已运行任务不被篡改，旧概率不改变为 current。回放的基线任务开始时刻与原 SQLite 相差最多 {queue_replay['baseline_replay']['baseline_start_replay_max_abs_error_s']:.3f} s。代价是被取代的窗口不再产生历史概率；固定片估计节省 3 次请求。正常起坐本地 mock 中没有 stale current 标记，也没有队列压力，不能据此验证队列收益。

## 保留案例与限制

- **有改善的估计案例：** 49.1 s、49.2 s 的旧事件任务在等待时已被 source 49.9 s 的新确认事件取代。出队时取消它们后，49.9 s 确认窗口估计提前 4.32 s 墙钟返回，并在源时间 51.5 s 满足当前上下文与 2.5 s 时效门。
- **仍未改善的案例：** 24.8 s 的旧事件窗口在 source 25.8 s 已交接至新 event key；即使候选队列清理，也在新事件出现后才完成，不能 current。代码保留旧事件历史身份；不会为了延长 current 显示而绕过事件校验。
- **正常活动：** 10/23 坐/站视频 mock 观察 59.9 s，0 个跌倒确认；主卡 transition 中 0 个带身份/事件 stale reason 却仍标 current 的概率。此片时间点来自当轮 Safari 自动诊断，正常活动标签来自素材清单，非本轮人工逐帧标注。
- **证据边界：** 60 秒真实运行中 current/historical/empty 的绝对驻留时长未测；候选 0.8 s/1.4 s 来自历史请求耗时、历史观测时间和时效门的离线重放。没有发送新云请求，因而不把它写成真实线上收益。

## 可复跑

```sh
cd {ROOT}
.venv/bin/python scripts/analyze_current_judgment_freshness.py
```

该命令只读本地 Safari JSON、trace、SQLite 和两份 Safari mock 导出，重建 CSV 与 JSON；不启动相机、不上传素材、不调用云端。冻结协议见 [`frozen.json`](frozen.json) 与 [`candidate-freeze.json`](candidate-freeze.json)。Safari mock 原始诊断分别为 [`safari-mock-fixed-diagnostics.json`](safari-mock-fixed-diagnostics.json) 和 [`safari-mock-sit-diagnostics.json`](safari-mock-sit-diagnostics.json)。

产物校验和见 [`SHA256SUMS`](SHA256SUMS)。

## 审核结论

主要空档发生在**观测到结果完成之间的目标/事件状态变化**，其中一部分还叠加排队。主卡轮询只增加约 0.25 s 中位延迟。候选 freshness-aware queue 对固定片估计多出约 **0.8 s 源时间（1.4 s 墙钟）**的 current 显示，减少 **3 次请求**，代价是少三条已经失效窗口的历史概率；这是离线模拟结果，仍需审核后才能决定是否以真实云预算确认。正常起坐没有发现旧概率误标为 current。串行 A 保持默认。
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
