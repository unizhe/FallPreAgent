#!/usr/bin/env python3
"""Recompute R1-R3 freshness and queue comparisons from preserved local data.

No provider, network, camera, or model inference is used. The candidate replay
uses the same task arrivals, registered observations and measured service
durations as the original run; the normal-sitting stress case replaces every
service duration with one frozen 8 s local delay.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from fallpre.decision_contracts import DecisionEvidence
from fallpre.decision_freshness import explanatory_context_changes, proves_task_superseded, result_currentness_reasons

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/current-judgment-freshness-revision-20261125"
REAL_DB = ROOT / "runs/safari-aliyun-demo/decision-agent.sqlite3"
MOCK_DB = ROOT / "runs/current-judgment-freshness-20261125/safari-mock-live.sqlite3"
REAL_RUN = "run-7e11f802391d4ad19b5cbb6aa38a7b86"
FIXED_RUN = "run-8bfa7c91a3be4516bb61c9e6857b7c33"
SIT_RUN = "run-0fa33afb1df34c8bb4319c831dcd8c91"
REAL_DIAG = ROOT / "runs/aliyun-three-question-20261124/safari-real-three-question-diagnostics.json"
FIXED_DIAG = ROOT / "runs/current-judgment-freshness-20261125/safari-mock-fixed-diagnostics.json"
SIT_DIAG = ROOT / "runs/current-judgment-freshness-20261125/safari-mock-sit-diagnostics.json"
STATE_MOCK = ROOT / "runs/current-judgment-freshness-20261125/card-transition-mock.json"
SOURCE_AGE_S = 2.5
WALL_AGE_S = 5.0
PAGE_POLL_S = 0.5
SIT_DELAY_S = 8.0


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evidence_json(raw: str | None) -> dict[str, Any] | None:
    return json.loads(raw) if raw else None


def evidence_ready(raw: dict[str, Any] | None) -> bool:
    if raw is None:
        return False
    parsed = DecisionEvidence.model_validate(raw)
    return parsed.eligible and not parsed.conflict_reason_codes


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def load_case(db: sqlite3.Connection, run_id: str, diag_path: Path, name: str,
              injected_service_s: float | None = None) -> dict[str, Any]:
    diag = read_json(diag_path)
    source = diag.get("source") or {}
    timing = diag.get("video_timing") or {}
    duration = float(source.get("duration_s") or (diag.get("summary") or {}).get("elapsed_s") or 0)
    origin = float(timing.get("started_unix_s") or db.execute(
        "SELECT min(created_at) FROM decision_observations WHERE run_id=?", (run_id,)).fetchone()[0])
    actual_wall_duration = float(timing.get("total_elapsed_ms") or timing.get("local_elapsed_ms") or 0) / 1000
    observations = [dict(row) for row in db.execute(
        "SELECT id,source_time,created_at,evidence_json,missing_reasons_json,stale,schedule_reason "
        "FROM decision_observations WHERE run_id=? ORDER BY created_at,id", (run_id,))]
    for obs in observations:
        obs["relative_at"] = float(obs["created_at"]) - origin
        obs["evidence"] = evidence_json(obs.pop("evidence_json"))
    tasks = [dict(row) for row in db.execute(
        "SELECT t.*,a.started_at,a.finished_at,a.status AS attempt_status,r.accepted,r.result_json,r.window_end,"
        "r.completed_at AS result_inserted_at "
        "FROM decision_tasks t LEFT JOIN decision_attempts a ON a.task_id=t.task_id "
        "LEFT JOIN decision_results r ON r.task_id=t.task_id AND r.accepted=1 "
        "WHERE t.run_id=? ORDER BY t.created_at,t.task_id", (run_id,))]
    for task in tasks:
        task["evidence"] = json.loads(task.pop("evidence_json"))
        task["result"] = json.loads(task.pop("result_json")) if task.get("result_json") else None
        task["relative_at"] = float(task["created_at"]) - origin
        task["measured_service_s"] = (max(0.001, float(task["finished_at"]) - float(task["started_at"]))
                                      if task.get("finished_at") is not None and task.get("started_at") is not None
                                      else 0.001)
        task["service_s"] = injected_service_s if injected_service_s is not None else task["measured_service_s"]
        task["window_end_s"] = float((task["result"] or {}).get("source_window", {}).get("end_s")
                                     or (task["evidence"].get("source_window") or {}).get("end_s")
                                     or task["source_time"])
        task["accepted"] = bool(task.get("accepted") and task["result"]
                                 and task["result"].get("status") == "ready")
    return {
        "run_id": run_id,
        "video_name": source.get("name") or name,
        "duration_s": duration,
        "origin": origin,
        "actual_wall_duration_s": actual_wall_duration,
        "observations": observations,
        "tasks": tasks,
        "injected_service_s": injected_service_s,
        "source_type": source.get("type"),
    }


def simulate(case: dict[str, Any], policy: str) -> dict[str, Any]:
    """Replay actual arrivals and one worker; candidate applies pending replacement/cancellation."""
    origin = case["origin"]
    obs_rows = case["observations"]
    task_rows = case["tasks"]
    events = [(o["relative_at"], 0, o) for o in obs_rows]
    events += [(t["relative_at"], 1, t) for t in task_rows]
    events.sort(key=lambda item: (item[0], item[1]))  # observation evidence precedes same-time task arrival
    pending: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    latest_evidence: dict[str, Any] | None = None
    latest_observation: dict[str, Any] | None = None
    completed: list[dict[str, Any]] = []
    outcomes: dict[str, dict[str, Any]] = {
        t["task_id"]: {"action": "queued", "baseline_terminal_status": t["status"], "replaced_by": None}
        for t in task_rows
    }
    cancellations: list[dict[str, Any]] = []
    coalesced: list[dict[str, Any]] = []
    index = 0

    def claim(at: float) -> None:
        nonlocal current, pending
        if policy == "candidate" and latest_evidence is not None:
            kept: list[dict[str, Any]] = []
            for job in pending:
                if proves_task_superseded(job["evidence"], latest_evidence):
                    outcomes[job["task_id"]].update(action="cancelled_superseded", candidate_terminal_status="cancelled",
                                                     cancel_reason="SUPERSEDED_BEFORE_PROVIDER_START")
                    cancellations.append({
                        "run_id": case["run_id"], "video_name": case["video_name"],
                        "task_id": job["task_id"], "decision_id": job["decision_id"],
                        "source_time_s": job["source_time"], "critical": bool(job["critical"]),
                        "cancel_at_wall_s": round(at, 6), "original_terminal_status": job["baseline_terminal_status"],
                        "original_valid_result": job["accepted"],
                        "context_change_codes": json.dumps(explanatory_context_changes(job["evidence"], latest_evidence)),
                    })
                else:
                    kept.append(job)
            pending = kept
        if current is not None or not pending:
            return
        pending.sort(key=lambda job: (-int(job["critical"]), job["created_at"], job["task_id"]))
        current = pending.pop(0)
        current["sim_start_s"] = at
        current["sim_finish_s"] = at + current["service_s"]
        outcomes[current["task_id"]].update(action="dispatched", candidate_status="running",
                                             dispatch_start_wall_s=round(at, 6))

    while index < len(events) or current is not None or pending:
        next_input = events[index][0] if index < len(events) else float("inf")
        next_finish = current["sim_finish_s"] if current is not None else float("inf")
        if next_finish <= next_input:
            job = current
            assert job is not None
            job["candidate_terminal_status"] = "completed"
            job["candidate_accepted_result"] = job["accepted"]
            completed.append(job)
            outcomes[job["task_id"]].update(action="completed", candidate_status="completed",
                                             simulated_start_wall_s=round(job["sim_start_s"], 6),
                                             simulated_finish_wall_s=round(job["sim_finish_s"], 6),
                                             candidate_result_accepted=job["accepted"])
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
                latest_observation = row
                latest_evidence = row["evidence"]
                if current is None:
                    claim(now)
                continue
            job = dict(row)
            job["baseline_terminal_status"] = row["status"]
            if policy == "candidate" and not job["critical"]:
                replace = next((p for p in pending if not p["critical"]), None)
                if replace is not None:
                    outcomes[replace["task_id"]].update(action="coalesced_pending", candidate_status="coalesced",
                                                         replaced_by=job["task_id"],
                                                         cancel_reason="COALESCED_TO_LATEST_PENDING_WINDOW")
                    coalesced.append({"run_id": case["run_id"], "video_name": case["video_name"],
                                      "task_id": replace["task_id"], "replaced_by_task_id": job["task_id"],
                                      "original_terminal_status": replace["baseline_terminal_status"],
                                      "original_valid_result": replace["accepted"]})
                    pending.remove(replace)
            pending.append(job)
            if current is None:
                claim(now)
        if current is None:
            claim(now)

    # The replay's server-side applicability uses the same production predicate.
    by_time = sorted(obs_rows, key=lambda o: (o["relative_at"], o["id"]))
    for job in completed:
        obs = next((o for o in reversed(by_time) if o["relative_at"] <= job["sim_finish_s"]), None)
        current_ev = obs["evidence"] if obs else None
        server_reasons = []
        if current_ev is None or not evidence_ready(current_ev):
            server_reasons.append("CURRENT_EVIDENCE_INELIGIBLE_OR_MISSING")
        else:
            server_reasons = result_currentness_reasons(
                job["evidence"], current_ev, source_window_end_s=job["window_end_s"],
                current_source_time_s=float(obs["source_time"]) if obs else None,
                result_completed_at=job["sim_finish_s"], now=job["sim_finish_s"],
                max_source_age_s=SOURCE_AGE_S, max_wall_age_s=WALL_AGE_S)
        outcomes[job["task_id"]]["server_applicable_at_completion"] = not server_reasons and job["accepted"]
        outcomes[job["task_id"]]["server_reason_codes_at_completion"] = server_reasons
    return {"policy": policy, "completed": completed, "outcomes": outcomes,
            "cancellations": cancellations, "coalesced": coalesced,
            "simulated_finish_wall_s": max((j["sim_finish_s"] for j in completed), default=0.0),
            "baseline_start_replay_max_abs_error_s": (None if case["injected_service_s"] is not None
                                                       else start_replay_error(task_rows, completed, origin, policy))}


def start_replay_error(tasks: list[dict[str, Any]], completed: list[dict[str, Any]], origin: float,
                       policy: str) -> float | None:
    if policy != "baseline":
        return None
    starts = {j["task_id"]: j["sim_start_s"] for j in completed}
    errors = [abs(starts[t["task_id"]] - (float(t["started_at"]) - origin))
              for t in tasks if t.get("started_at") is not None and t["task_id"] in starts]
    return max(errors, default=0.0)


def interpolate_source(case: dict[str, Any], wall_s: float) -> float:
    points = [(o["relative_at"], float(o["source_time"])) for o in case["observations"]]
    if not points:
        return 0.0
    if wall_s <= points[0][0]:
        return max(0.0, points[0][1])
    for (t0, s0), (t1, s1) in zip(points, points[1:]):
        if t0 <= wall_s <= t1:
            if t1 <= t0:
                return s1
            ratio = (wall_s - t0) / (t1 - t0)
            return max(s0, s0 + ratio * (s1 - s0))
    return case["duration_s"]


def page_timeline(case: dict[str, Any], replay: dict[str, Any], common_wall_end_s: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n = int(common_wall_end_s / PAGE_POLL_S)
    ticks = [round(i * PAGE_POLL_S, 9) for i in range(n + 1)]
    if not ticks or ticks[-1] < common_wall_end_s:
        ticks.append(common_wall_end_s)
    else:
        ticks[-1] = common_wall_end_s
    observations = case["observations"]
    completed = [j for j in replay["completed"] if j["accepted"]]
    samples: list[dict[str, Any]] = []
    for poll_t in ticks:
        obs = next((o for o in reversed(observations) if o["relative_at"] <= poll_t), None)
        current_ev = obs["evidence"] if obs else None
        completed_now = [j for j in completed if j["sim_finish_s"] <= poll_t]
        latest_result = max(completed_now, key=lambda j: (float(j["source_time"]), j["task_id"])) if completed_now else None
        state = "empty"
        reason_codes: list[str] = []
        if latest_result is not None:
            if not evidence_ready(current_ev):
                reason_codes = ["CURRENT_EVIDENCE_INELIGIBLE_OR_MISSING"]
            else:
                reason_codes = result_currentness_reasons(
                    latest_result["evidence"], current_ev,
                    source_window_end_s=latest_result["window_end_s"],
                    current_source_time_s=float(obs["source_time"]) if obs else None,
                    result_completed_at=latest_result["sim_finish_s"], now=poll_t,
                    max_source_age_s=SOURCE_AGE_S, max_wall_age_s=WALL_AGE_S)
            if not reason_codes:
                state = "current"
            else:
                state = "historical"
        samples.append({"poll_wall_s": poll_t, "state": state,
                        "decision_id": latest_result["decision_id"] if latest_result else None,
                        "task_id": latest_result["task_id"] if latest_result else None,
                        "latest_source_s": float(obs["source_time"]) if obs else 0.0,
                        "reason_codes": reason_codes})
    timeline: list[dict[str, Any]] = []
    for index, row in enumerate(samples[:-1]):
        left, right = row["poll_wall_s"], samples[index + 1]["poll_wall_s"]
        if right <= left:
            continue
        timeline.append({"run_id": case["run_id"], "video_name": case["video_name"],
                         "policy": replay["policy"], "wall_start_s": round(left, 6),
                         "wall_end_s": round(right, 6), "wall_duration_s": round(right - left, 6),
                         "source_start_s": round(interpolate_source(case, left), 6),
                         "source_end_s": round(interpolate_source(case, right), 6),
                         "state": row["state"], "task_id": row["task_id"],
                         "decision_id": row["decision_id"],
                         "reason_codes_json": json.dumps(row["reason_codes"], ensure_ascii=False)})
    # A task is page-visible at the first simulated poll where it is the main result.
    first_visible: dict[str, float] = {}
    for row in samples:
        if row["decision_id"] and row["decision_id"] not in first_visible:
            first_visible[row["decision_id"]] = row["poll_wall_s"]
    for task in case["tasks"]:
        outcome = replay["outcomes"][task["task_id"]]
        finish = outcome.get("simulated_finish_wall_s")
        visible = first_visible.get(task["decision_id"])
        if finish is not None:
            outcome["simulated_page_first_visible_wall_s"] = visible
            outcome["simulated_page_visibility_lag_s"] = round(visible - finish, 6) if visible is not None else None
    wall_dwell = defaultdict(float)
    source_dwell = defaultdict(float)
    for row in timeline:
        wall_dwell[row["state"]] += row["wall_duration_s"]
        source_dwell[row["state"]] += max(0.0, row["source_end_s"] - row["source_start_s"])
    def longest_noncurrent(axis_start: str, axis_end: str, dur_field: str) -> float:
        longest = active = 0.0
        for row in timeline:
            span = row[dur_field]
            if row["state"] == "current":
                longest = max(longest, active)
                active = 0.0
            else:
                active += span
        return max(longest, active)
    summary = {
        "source_clock_s": {s: round(source_dwell[s], 6) for s in ("current", "historical", "empty")},
        "wall_clock_s": {s: round(wall_dwell[s], 6) for s in ("current", "historical", "empty")},
        "source_clock_total_s": round(sum(source_dwell.values()), 6),
        "wall_clock_total_s": round(sum(wall_dwell.values()), 6),
        "source_duration_s": case["duration_s"], "common_wall_duration_s": round(common_wall_end_s, 6),
        "source_reconciles": abs(sum(source_dwell.values()) - case["duration_s"]) < 0.02,
        "wall_reconciles": abs(sum(wall_dwell.values()) - common_wall_end_s) < 0.01,
        "longest_without_current_source_s": 0.0,
        "longest_without_current_wall_s": round(longest_noncurrent("wall_start_s", "wall_end_s", "wall_duration_s"), 6),
        "page_poll_s": PAGE_POLL_S,
        "basis": "simulated page projection at 0.5 s poll cadence; separate from server eligibility at result completion",
    }
    # Source-clock longest gap is evaluated over monotonic source spans rather than wall spans.
    active = longest = 0.0
    for row in timeline:
        span = max(0.0, row["source_end_s"] - row["source_start_s"])
        if row["state"] == "current":
            longest = max(longest, active)
            active = 0.0
        else:
            active += span
    summary["longest_without_current_source_s"] = round(max(longest, active), 6)
    return timeline, summary


def p95(values: list[float]) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    return round(xs[min(len(xs) - 1, int((len(xs) - 1) * .95 + .5))], 6)


def by_policy_delta(rows: list[dict[str, Any]], pair_id: str, metric: str) -> float:
    base = next(row[metric] for row in rows if row["pair_id"] == pair_id and row["policy"] == "baseline")
    candidate = next(row[metric] for row in rows if row["pair_id"] == pair_id and row["policy"] == "candidate")
    return round(float(candidate) - float(base), 6)


def context_diagnostics(case: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    states: dict[str, int] = defaultdict(int)
    recoveries = identity_changes = 0
    observations = case["observations"]
    for row in observations:
        state = (row["evidence"] or {}).get("event_state") or "no_evidence"
        states[state] += 1
    identity_fields = ("generation", "action_epoch", "fall_target_epoch", "identity_link")
    for previous, current in zip(observations, observations[1:]):
        old, new = previous["evidence"] or {}, current["evidence"] or {}
        if any(old.get(key) is not None and new.get(key) is not None and old.get(key) != new.get(key)
               for key in identity_fields):
            identity_changes += 1
        if (old.get("event_state") == "unobservable" and new.get("event_state") not in {None, "unobservable"}
                and all(old.get(key) == new.get(key) for key in identity_fields)
                and old.get("event_key") == new.get("event_key")):
            recoveries += 1
    return {
        "observation_state_counts": dict(states),
        "adjacent_same_context_unobservable_recoveries": recoveries,
        "adjacent_identity_change_count": identity_changes,
        "critical_input_task_count": sum(bool(t["critical"]) for t in case["tasks"]),
        "candidate_superseded_cancellation_count": len(candidate["cancellations"]),
        "candidate_pending_coalescence_count": len(candidate["coalesced"]),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    real_db = connect(REAL_DB)
    mock_db = connect(MOCK_DB)
    cases = [
        load_case(real_db, REAL_RUN, REAL_DIAG, "fixed 60 s fall regression; actual local file name from diagnostics"),
        load_case(mock_db, SIT_RUN, SIT_DIAG, "normal chair/bed sit-stand clip", injected_service_s=SIT_DELAY_S),
    ]
    paired: dict[str, dict[str, Any]] = {}
    timeline_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    cancellation_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for case in cases:
        base = simulate(case, "baseline")
        cand = simulate(case, "candidate")
        pair_id = "fixed-real-replay" if case["run_id"] == REAL_RUN else "normal-sit-8s-delay-injection"
        paired[pair_id] = {"case": case, "baseline": base, "candidate": cand}
        common_end = max(case["actual_wall_duration_s"], base["simulated_finish_wall_s"], cand["simulated_finish_wall_s"])
        for replay in (base, cand):
            timeline, dwell = page_timeline(case, replay, common_end)
            timeline_rows.extend(timeline)
            summaries.append({"pair_id": pair_id, "run_id": case["run_id"], "video_name": case["video_name"],
                              "scenario": "historical_measured_service" if case["injected_service_s"] is None else "local_8s_delay_injection",
                              "policy": replay["policy"], "task_count_input": len(case["tasks"]),
                              "dispatched_task_count": sum(1 for x in replay["outcomes"].values() if x["action"] == "completed"),
                              "cancelled_count": len(replay["cancellations"]), "coalesced_count": len(replay["coalesced"]),
                              "accepted_result_count": sum(1 for x in replay["outcomes"].values() if x.get("candidate_result_accepted")),
                              "valid_history_probability_lost_vs_baseline": (
                                  sum(1 for t in case["tasks"] if t["accepted"])
                                  - sum(1 for x in replay["outcomes"].values() if x.get("candidate_result_accepted"))
                                  if replay["policy"] == "candidate" else 0),
                              "baseline_start_replay_max_abs_error_s": replay["baseline_start_replay_max_abs_error_s"],
                              "simulated_queue_finish_wall_s": round(replay["simulated_finish_wall_s"], 6),
                              "page_dwell": dwell})
            for task in case["tasks"]:
                outcome = replay["outcomes"][task["task_id"]]
                if replay["policy"] == "baseline":
                    continue
                candidate_fields = {
                    "candidate_action": outcome["action"],
                    "candidate_terminal_status": outcome.get("candidate_status") or outcome.get("candidate_terminal_status"),
                    "candidate_cancel_reason": outcome.get("cancel_reason"),
                    "candidate_replaced_by_task_id": outcome.get("replaced_by"),
                    "candidate_dispatch_start_wall_s": outcome.get("dispatch_start_wall_s"),
                    "candidate_finish_wall_s": outcome.get("simulated_finish_wall_s"),
                    "candidate_result_accepted": outcome.get("candidate_result_accepted"),
                    "candidate_server_applicable_at_completion": outcome.get("server_applicable_at_completion"),
                    "candidate_server_reason_codes_at_completion": json.dumps(outcome.get("server_reason_codes_at_completion", []), ensure_ascii=False),
                    "candidate_page_first_visible_wall_s": outcome.get("simulated_page_first_visible_wall_s"),
                    "candidate_page_visibility_lag_s": outcome.get("simulated_page_visibility_lag_s"),
                    "candidate_critical_trigger_to_completion_s": (
                        round(float(outcome["simulated_finish_wall_s"]) - task["relative_at"], 6)
                        if task["critical"] and outcome.get("simulated_finish_wall_s") is not None else None),
                    "candidate_critical_completion_to_visible_s": (
                        outcome.get("simulated_page_visibility_lag_s") if task["critical"] else None),
                }
                baseline_outcome = base["outcomes"][task["task_id"]]
                result = task.get("result") or {}
                task_rows.append({
                    "pair_id": pair_id, "run_id": case["run_id"], "video_name": case["video_name"],
                    "task_id": task["task_id"], "decision_id": task["decision_id"],
                    "source_time_s": task["source_time"], "window_start_s": (task["evidence"].get("source_window") or {}).get("start_s"),
                    "window_end_s": task["window_end_s"], "critical": bool(task["critical"]),
                    "baseline_original_terminal_status": task["status"], "baseline_original_valid_result": task["accepted"],
                    "baseline_simulated_start_wall_s": baseline_outcome.get("simulated_start_wall_s"),
                    "baseline_simulated_finish_wall_s": baseline_outcome.get("simulated_finish_wall_s"),
                    "baseline_server_applicable_at_completion": baseline_outcome.get("server_applicable_at_completion"),
                    "baseline_page_first_visible_wall_s": baseline_outcome.get("simulated_page_first_visible_wall_s"),
                    "baseline_page_visibility_lag_s": baseline_outcome.get("simulated_page_visibility_lag_s"),
                    "baseline_critical_trigger_to_completion_s": (
                        round(float(baseline_outcome["simulated_finish_wall_s"]) - task["relative_at"], 6)
                        if task["critical"] and baseline_outcome.get("simulated_finish_wall_s") is not None else None),
                    "baseline_critical_completion_to_visible_s": (
                        baseline_outcome.get("simulated_page_visibility_lag_s") if task["critical"] else None),
                    "service_duration_s": task["service_s"],
                    "delay_basis": "measured attempt duration" if case["injected_service_s"] is None else f"fixed local delay {SIT_DELAY_S:.1f}s per dispatched request",
                    **candidate_fields,
                })
        # Candidate coalescing is also a terminal disposition for the original task.
        cancellation_rows.extend({**row, "policy": "candidate", "disposition": "coalesced_pending"}
                                 for row in cand["coalesced"])
        cancellation_rows.extend({**row, "policy": "candidate", "disposition": "cancelled_superseded"}
                                 for row in cand["cancellations"])

    write_csv(OUT / "task-reconciliation.csv", task_rows)
    write_csv(OUT / "state-timeline.csv", timeline_rows)
    write_csv(OUT / "cancelled-and-coalesced-tasks.csv", cancellation_rows)

    metrics = []
    for summary in summaries:
        pd = summary["page_dwell"]
        metrics.append({**{k: v for k, v in summary.items() if k != "page_dwell"},
                        "current_source_s": pd["source_clock_s"]["current"],
                        "historical_source_s": pd["source_clock_s"]["historical"],
                        "empty_source_s": pd["source_clock_s"]["empty"],
                        "current_wall_s": pd["wall_clock_s"]["current"],
                        "historical_wall_s": pd["wall_clock_s"]["historical"],
                        "empty_wall_s": pd["wall_clock_s"]["empty"],
                        "longest_no_current_source_s": pd["longest_without_current_source_s"],
                        "longest_no_current_wall_s": pd["longest_without_current_wall_s"],
                        "source_reconciles": pd["source_reconciles"], "wall_reconciles": pd["wall_reconciles"]})
    write_csv(OUT / "paired-state-summary.csv", metrics)
    state_mock = read_json(STATE_MOCK)
    same_decision_rows = [
        {"run_id": row.get("run_id"), "decision_id": row.get("decision_id"), "task_id": row.get("task_id"),
         "video_source_time_s": row.get("video_source_time_s"), "browser_time_unix_ms": row.get("browser_time_unix_ms"),
         "mode": row.get("mode"), "display_state": row.get("display_state"),
         "current_applicable": row.get("current_applicable"),
         "reason_codes_json": json.dumps(row.get("reason_codes") or [], ensure_ascii=False),
         "source_kind": "pre-existing deterministic Safari DOM mock; synthetic result"}
        for row in state_mock.get("timeline", [])
    ]
    write_csv(OUT / "same-decision-current-recovery-mock.csv", same_decision_rows)

    # Existing 20 real results: last known applicable and first registered context/evidence boundary.
    valid_tasks = [t for t in cases[0]["tasks"] if t["accepted"]]
    attribution = []
    for task in valid_tasks:
        completed_epoch = float(task.get("result_inserted_at") or task.get("finished_at") or task["created_at"])
        completed_rel = completed_epoch - cases[0]["origin"]
        obs = [o for o in cases[0]["observations"] if o["relative_at"] >= task["relative_at"]]
        last_applicable = None
        first_not = None
        changes = []
        for sample in obs:
            ev = sample["evidence"]
            if ev is None or not evidence_ready(ev):
                if first_not is None:
                    first_not = sample
                    changes = ["CURRENT_EVIDENCE_MISSING_OR_INELIGIBLE"]
                continue
            age = float(sample["source_time"]) - task["window_end_s"]
            context_reasons = result_currentness_reasons(
                task["evidence"], ev, source_window_end_s=task["window_end_s"],
                current_source_time_s=float(sample["source_time"]), result_completed_at=completed_epoch,
                now=max(completed_epoch, cases[0]["origin"] + sample["relative_at"]),
                max_source_age_s=SOURCE_AGE_S, max_wall_age_s=WALL_AGE_S)
            if not context_reasons and age >= 0:
                last_applicable = sample
            elif first_not is None:
                first_not = sample
                changes = context_reasons or ["NOT_CURRENT_BY_SHARED_RULE"]
        first_poll = actual_projection_first(REAL_DIAG, task["decision_id"])
        first_write = actual_card_first(REAL_DIAG, task["decision_id"])
        polls = actual_projection_rows(REAL_DIAG, task["decision_id"])
        current_polls = [p for p in polls if p.get("current_applicable") is True]
        last_current_poll = current_polls[-1] if current_polls else None
        last_current_epoch = (float(last_current_poll["browser_time_unix_ms"]) / 1000
                              if last_current_poll and last_current_poll.get("browser_time_unix_ms") else None)
        first_noncurrent_after_current = next((p for p in polls
                                               if p.get("current_applicable") is False
                                               and last_current_epoch is not None
                                               and float(p.get("browser_time_unix_ms") or 0) / 1000 > last_current_epoch), None)
        at_return = next((o for o in reversed(cases[0]["observations"])
                          if o["relative_at"] <= completed_rel), None)
        return_ev = at_return["evidence"] if at_return else None
        if return_ev is None or not evidence_ready(return_ev):
            return_reasons = ["CURRENT_EVIDENCE_MISSING_OR_INELIGIBLE"]
        else:
            return_reasons = result_currentness_reasons(
                task["evidence"], return_ev, source_window_end_s=task["window_end_s"],
                current_source_time_s=float(at_return["source_time"]), result_completed_at=completed_epoch,
                now=completed_epoch, max_source_age_s=SOURCE_AGE_S, max_wall_age_s=WALL_AGE_S)
        first_not_stage = None
        if first_not is not None:
            first_not_stage = ("before_provider_start" if task.get("started_at") is not None
                               and cases[0]["origin"] + first_not["relative_at"] < float(task["started_at"])
                               else "during_provider_execution" if completed_epoch is not None
                               and cases[0]["origin"] + first_not["relative_at"] <= completed_epoch
                               else "after_result_insert")
        attribution.append({
            "run_id": cases[0]["run_id"], "video_name": cases[0]["video_name"],
            "task_id": task["task_id"], "decision_id": task["decision_id"],
            "source_window_start_s": (task["evidence"].get("source_window") or {}).get("start_s"),
            "source_window_end_s": task["window_end_s"], "trigger_source_time_s": task["source_time"],
            "task_enqueue_wall_s": round(task["relative_at"], 6),
            "provider_start_wall_s": round(float(task["started_at"]) - cases[0]["origin"], 6) if task.get("started_at") else None,
            "provider_result_wall_s": round(completed_epoch - cases[0]["origin"], 6) if task.get("finished_at") else None,
            "queue_wait_s": round(float(task["started_at"]) - float(task["created_at"]), 6)
                if task.get("started_at") is not None else None,
            "provider_execution_s": round(float(task["finished_at"]) - float(task["started_at"]), 6)
                if task.get("finished_at") is not None and task.get("started_at") is not None else None,
            "latest_observation_at_result_return_source_s": float(at_return["source_time"]) if at_return else None,
            "server_applicable_at_result_return": not return_reasons,
            "server_reason_codes_at_result_return": json.dumps(return_reasons, ensure_ascii=False),
            "page_first_write_actual_scope": actual_page_first_scope(REAL_DIAG, task["decision_id"]),
            "page_first_write_actual_current": actual_page_first_current(REAL_DIAG, task["decision_id"]),
            "first_projection_poll_epoch_s": (float(first_poll["browser_time_unix_ms"]) / 1000
                                               if first_poll and first_poll.get("browser_time_unix_ms") else None),
            "first_projection_poll_source_s": first_poll.get("video_source_time_s") if first_poll else None,
            "first_projection_poll_current": first_poll.get("current_applicable") if first_poll else None,
            "first_projection_poll_reason_codes": json.dumps(first_poll.get("stale_reason_codes") or [], ensure_ascii=False) if first_poll else None,
            "last_actual_current_projection_source_s": last_current_poll.get("video_source_time_s") if last_current_poll else None,
            "last_actual_current_projection_epoch_s": last_current_epoch,
            "first_actual_noncurrent_projection_after_current_source_s": first_noncurrent_after_current.get("video_source_time_s") if first_noncurrent_after_current else None,
            "first_actual_noncurrent_projection_after_current_epoch_s": (float(first_noncurrent_after_current["browser_time_unix_ms"]) / 1000
                if first_noncurrent_after_current and first_noncurrent_after_current.get("browser_time_unix_ms") else None),
            "actual_main_card_first_write_epoch_s": (float(first_write["browser_time_unix_ms"]) / 1000
                                                       if first_write and first_write.get("browser_time_unix_ms") else None),
            "actual_main_card_first_write_source_s": first_write.get("video_source_time_s") if first_write else None,
            "actual_main_card_first_write_mode": first_write.get("mode") if first_write else None,
            "actual_main_card_first_write_scope": first_write.get("scope") if first_write else None,
            "actual_main_card_first_write_current": first_write.get("current_applicable") if first_write else None,
            "last_known_applicable_observation_source_s": float(last_applicable["source_time"]) if last_applicable else None,
            "first_registered_context_noncurrent_after_enqueue_source_s": float(first_not["source_time"]) if first_not else None,
            "first_registered_context_noncurrent_after_enqueue_wall_s": round(first_not["relative_at"], 6) if first_not else None,
            "first_registered_context_noncurrent_stage": first_not_stage,
            "first_registered_context_noncurrent_reason_codes": json.dumps(changes, ensure_ascii=False),
            "explanatory_context_changes": json.dumps(explanatory_context_changes(task["evidence"], first_not["evidence"] if first_not else None), ensure_ascii=False),
            "timing_bound": "registered observation point; exact transition lies after previous registered point and no later than this point",
        })
    write_csv(OUT / "real-result-attribution.csv", attribution)
    return_reason_counts = Counter()
    for row in attribution:
        return_reason_counts.update(json.loads(row["server_reason_codes_at_result_return"]))
    attribution_summary = {
        "ready_result_count": len(attribution),
        "server_applicable_at_result_return_count": sum(row["server_applicable_at_result_return"] for row in attribution),
        "server_inapplicable_at_result_return_count": sum(not row["server_applicable_at_result_return"] for row in attribution),
        "server_return_reason_codes_nonexclusive": dict(return_reason_counts),
        "first_registered_noncurrent_stage_counts": dict(Counter(row["first_registered_context_noncurrent_stage"] for row in attribution)),
        "actual_first_write_current_count": sum(row["actual_main_card_first_write_current"] is True for row in attribution),
        "actual_first_write_historical_count": sum(row["actual_main_card_first_write_current"] is False for row in attribution),
        "result_current_at_return_but_historical_at_first_write_count": sum(
            row["server_applicable_at_result_return"] and row["actual_main_card_first_write_current"] is False
            for row in attribution),
        "with_actual_projection_poll_count": sum(row["first_projection_poll_epoch_s"] is not None for row in attribution),
        "with_actual_current_to_noncurrent_poll_pair_count": sum(
            row["first_actual_noncurrent_projection_after_current_epoch_s"] is not None for row in attribution),
    }

    test_log_path = OUT / "tests-test_decision_loop.txt"
    test_log = test_log_path.read_text(encoding="utf-8") if test_log_path.exists() else ""
    test_match = re.search(r"(\d+) passed", test_log)
    summary_json = {
        "schema": "fallpre.current_judgment_freshness.r1-r3.revision.v1",
        "mode": "offline historical replay and deterministic local-delay injection; no cloud requests",
        "shared_currentness_rule": {
            "source_age_origin": "source_window.end_s",
            "source_age_limit_s": SOURCE_AGE_S, "wall_age_origin": "result completed_at",
            "wall_age_limit_s": WALL_AGE_S,
            "identity_fields": ["generation", "action_epoch", "fall_target_epoch"],
            "event_fields": ["event_key", "event_state", "recovery_status"],
            "cancellation_rule": "non-null identity change or stable event/recovery transition; missing evidence and unobservable alone are explanatory only",
        },
        "page_simulation": {"poll_period_s": PAGE_POLL_S,
                            "note": "projection sampled every 0.5 s; server result applicability at completion is reported separately"},
        "normal_sit_delay_injection_s_per_request": SIT_DELAY_S,
        "case_summaries": metrics,
        "same_decision_mock_regression": {
            "source": str(STATE_MOCK.relative_to(ROOT)),
            "decision_id": same_decision_rows[0]["decision_id"] if same_decision_rows else None,
            "display_states": [r["display_state"] for r in same_decision_rows],
            "video_source_times_s": [r["video_source_time_s"] for r in same_decision_rows],
            "provider": "synthetic local mock; not a video result",
        },
        "paired_effects": {
            pair_id: {
                "requests_saved": len(group["baseline"]["completed"]) - len(group["candidate"]["completed"]),
                "valid_history_results_lost": (
                    sum(1 for t in group["case"]["tasks"] if t["accepted"])
                    - sum(1 for x in group["candidate"]["outcomes"].values() if x.get("candidate_result_accepted"))),
                "current_source_seconds_delta": by_policy_delta(metrics, pair_id, "current_source_s"),
                "current_wall_seconds_delta": by_policy_delta(metrics, pair_id, "current_wall_s"),
                "longest_no_current_source_seconds_delta": by_policy_delta(metrics, pair_id, "longest_no_current_source_s"),
                "longest_no_current_wall_seconds_delta": by_policy_delta(metrics, pair_id, "longest_no_current_wall_s"),
            } for pair_id, group in paired.items()
        },
        "input_context_diagnostics": {
            pair_id: context_diagnostics(group["case"], group["candidate"])
            for pair_id, group in paired.items()
        },
        "real_result_attribution": attribution_summary,
        "real_baseline_first_write_scope_counts": dict(Counter(r["page_first_write_actual_scope"] for r in attribution)),
        "real_baseline_first_write_current_counts": dict(Counter(str(r["page_first_write_actual_current"]).lower() for r in attribution)),
        "old_real_logged_state_dwell": "unmeasured; historical run did not persist continuous main-card state transitions",
        "queue_entrypoints": {
            "implementation": "DecisionStore.record_observation coalesces eligible non-critical pending tasks; DecisionStore.claim_next applies conservative supersession and restores QUEUE_FULL observations. All DecisionLoop clients sharing this store enter the same policy.",
            "runtime_scope": "video and live webcam service paths using DecisionLoop; offline agent replay through DecisionLoop. The experiment replay is offline only.",
            "independent_baseline_switch": False,
            "default": "serial A demo entry remains unchanged; no separate runtime feature flag for the pending-queue policy exists.",
        },
        "tests": {"command": ".venv/bin/pytest -v tests/test_decision_loop.py",
                  "result": f"{test_match.group(1)} passed" if test_match else "see tests-test_decision_loop.txt"},
    }
    (OUT / "summary.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_report(summary_json, metrics, paired, attribution)
    make_freeze()
    real_db.close()
    mock_db.close()


def actual_page_first_scope(path: Path, decision_id: str) -> str:
    row = actual_card_first(path, decision_id)
    return (row.get("scope") or "unknown") if row else "no_realtime_first_write"


def actual_page_first_current(path: Path, decision_id: str) -> bool | None:
    row = actual_card_first(path, decision_id)
    return row.get("current_applicable") if row else None


def actual_card_first(path: Path, decision_id: str) -> dict[str, Any] | None:
    rows = read_json(path).get("page_measurements", {}).get("main_probability_card_updates", [])
    return next((row for row in sorted(rows, key=lambda r: r.get("browser_time_unix_ms") or float("inf"))
                 if row.get("decision_id") == decision_id and row.get("fall_probability") is not None
                 and row.get("mode") == "realtime"), None)


def actual_projection_first(path: Path, decision_id: str) -> dict[str, Any] | None:
    rows = actual_projection_rows(path, decision_id)
    return rows[0] if rows else None


def actual_projection_rows(path: Path, decision_id: str) -> list[dict[str, Any]]:
    rows = read_json(path).get("page_measurements", {}).get("projection_polls", [])
    return [row for row in sorted(rows, key=lambda r: r.get("browser_time_unix_ms") or float("inf"))
            if row.get("kind") == "latest" and row.get("decision_id") == decision_id
            and row.get("mode") == "realtime"]


def make_freeze() -> None:
    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    source_files = [ROOT / p for p in ["src/fallpre/decision_freshness.py", "src/fallpre/decision_loop.py",
                                       "src/fallpre/decision_store.py", "tests/test_decision_loop.py",
                                       "scripts/revise_current_judgment_freshness_r1_r3.py"]]
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        worktree_status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
        tracked_diff = subprocess.check_output(["git", "diff", "--binary"], cwd=ROOT)
    except (OSError, subprocess.CalledProcessError):
        git_head, worktree_status, tracked_diff = None, [], b""
    freeze = {
        "schema": "fallpre.current-judgment-freshness-r1-r3-freeze.v1",
        "protocol_parameters": "fixed in script constants before generating this revision; outputs are counterfactual offline estimates",
        "created_utc": "2026-11-25",
        "baseline_run_id": REAL_RUN,
        "normal_sit_run_id": SIT_RUN,
        "media_names_from_run_diagnostics": [read_json(REAL_DIAG)["source"]["name"], read_json(SIT_DIAG)["source"]["name"]],
        "candidate": "same one-worker queue with at most one replaceable non-critical pending task; cancel pending only on proven stable identity/event supersession; restore deferred critical tasks after capacity release in same claim transaction",
        "source_freshness_s": SOURCE_AGE_S, "wall_freshness_s": WALL_AGE_S,
        "page_poll_simulation_s": PAGE_POLL_S, "normal_sit_service_delay_injection_s": SIT_DELAY_S,
        "cloud_calls": 0, "camera": False, "default": "serial A",
        "git_head": git_head, "worktree_status": worktree_status,
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "implementation_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_files},
        "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [REAL_DB, REAL_DIAG, MOCK_DB, FIXED_DIAG, SIT_DIAG, STATE_MOCK]},
        "script_sha256": sha(Path(__file__)),
    }
    (OUT / "frozen.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_report(summary: dict[str, Any], metrics: list[dict[str, Any]], paired: dict[str, dict[str, Any]],
                attribution: list[dict[str, Any]]) -> None:
    by_pair = defaultdict(dict)
    for row in metrics:
        by_pair[row["pair_id"]][row["policy"]] = row
    fixed = by_pair["fixed-real-replay"]
    sit = by_pair["normal-sit-8s-delay-injection"]
    real_base = fixed["baseline"]
    real_cand = fixed["candidate"]
    sit_base = sit["baseline"]
    sit_cand = sit["candidate"]
    lost_fixed = real_base["dispatched_task_count"] - real_cand["dispatched_task_count"]
    lost_sit = sit_base["dispatched_task_count"] - sit_cand["dispatched_task_count"]
    effects = summary["paired_effects"]
    fixed_effect = effects["fixed-real-replay"]
    sit_effect = effects["normal-sit-8s-delay-injection"]
    context_fixed = summary["input_context_diagnostics"]["fixed-real-replay"]
    context_sit = summary["input_context_diagnostics"]["normal-sit-8s-delay-injection"]
    scope_counts = summary["real_baseline_first_write_current_counts"]
    real_attr = summary["real_result_attribution"]
    stage_counts = real_attr["first_registered_noncurrent_stage_counts"]
    return_reason_counts = real_attr["server_return_reason_codes_nonexclusive"]
    def critical_delay_summary(group: dict[str, Any], policy: str) -> dict[str, Any]:
        case = group["case"]
        replay = group[policy]
        latency, visible = [], []
        for task in case["tasks"]:
            if not task["critical"]:
                continue
            outcome = replay["outcomes"][task["task_id"]]
            finish = outcome.get("simulated_finish_wall_s")
            if finish is not None and task["accepted"]:
                latency.append(finish - task["relative_at"])
                lag = outcome.get("simulated_page_visibility_lag_s")
                if lag is not None:
                    visible.append(lag)
        return {"n": len(latency), "completion_p50_s": round(__import__("statistics").median(latency), 3) if latency else None,
                "completion_p95_s": p95(latency), "visible_lag_n": len(visible),
                "visible_lag_p50_s": round(__import__("statistics").median(visible), 3) if visible else None,
                "visible_lag_p95_s": p95(visible)}
    critical_fixed = {p: critical_delay_summary(paired["fixed-real-replay"], p) for p in ("baseline", "candidate")}
    critical_sit = {p: critical_delay_summary(paired["normal-sit-8s-delay-injection"], p) for p in ("baseline", "candidate")}
    test_result = summary["tests"]["result"]
    def fmt_critical(stats: dict[str, Any]) -> str:
        if not stats["n"]:
            return "n=0（无关键任务）"
        return (f"n={stats['n']}，创建到完成 P50/P95={stats['completion_p50_s']}/{stats['completion_p95_s']} s，"
                f"完成到页面首显 P50/P95={stats['visible_lag_p50_s']}/{stats['visible_lag_p95_s']} s"
                f"（页面首显 n={stats['visible_lag_n']}）")
    report = [
        "# 当前判断时效性：R1–R3 离线修订",
        "",
        "## 结论",
        "",
        f"固定 60 秒视频的相同输入重放中，队列候选把模拟派发从 {real_base['dispatched_task_count']} 个降到 {real_cand['dispatched_task_count']} 个（减少 {lost_fixed} 个），current 源时间变化 {fixed_effect['current_source_seconds_delta']:+.3f} 秒、墙钟变化 {fixed_effect['current_wall_seconds_delta']:+.3f} 秒；最长无 current 空档变化 {fixed_effect['longest_no_current_source_seconds_delta']:+.3f} 源秒 / {fixed_effect['longest_no_current_wall_seconds_delta']:+.3f} 墙秒。正常起坐片在每个请求固定注入 8 秒延迟时，从 {sit_base['dispatched_task_count']} 个降到 {sit_cand['dispatched_task_count']} 个（减少 {lost_sit} 个），current 源秒变化 {sit_effect['current_source_seconds_delta']:+.3f}、墙秒变化 {sit_effect['current_wall_seconds_delta']:+.3f}。这些驻留由 0.5 秒模拟页面轮询计算；服务端适用性另在任务表记录。",
        "",
        "这不是新云端结果。固定视频服务耗时来自原 11/24 SQLite 尝试时长，正常起坐使用相同任务和观测到达点、每个派发 8 秒的确定性本地延迟。原真实运行的连续主卡驻留日志不存在，不能据此宣称真实端到端 current 秒数已增加。旧报告中手填的 0.8 秒视频增益和 1.4 秒墙钟增益已删除。",
        f"固定片虽多出 {fixed_effect['current_source_seconds_delta']:.3f} 个模拟 current 源秒，却没有缩短最长无 current 空档，并少保留 {fixed['candidate']['valid_history_probability_lost_vs_baseline']} 个可用历史概率。正常起坐片多出的 {sit_effect['current_wall_seconds_delta']:.3f} 个 current 墙秒全部发生在视频源时间已到末帧后的等待尾段（current 源秒变化 {sit_effect['current_source_seconds_delta']:.3f}）；同时少保留 {sit['candidate']['valid_history_probability_lost_vs_baseline']} 个有效历史概率。因此本地延迟注入证明队列能更早排空，但没有证明播放期间更及时。",
        "",
        "## R1：有界队列同轮恢复",
        "",
        "领取顺序现为：在事务内识别并取消已有新观测明确取代的待执行任务；重算活动队列容量；按 critical 优先恢复 QUEUE_FULL 延期观测；随后立即领取任务。max_queue=1 测试覆盖旧疑似任务取消、新确认事件在同一次 run_one 被处理、只有一次 attempt、无 pending 和无 QUEUE_FULL 滞留。",
        "",
        "## R2：统一判定边界",
        "",
        "生产 `DecisionLoop.latest()` 与离线回放共用 `decision_freshness.result_currentness_reasons()`：按来源窗口末端而非触发时刻计算源时效；另按结果完成时刻计算墙钟时效；检查运行/流、generation/action_epoch/fall_target_epoch、明确的 different_target 身份变化，以及 event_key/event_state/recovery_status。当前观测本身还必须通过已有 DecisionEvidence 质量门。",
        "",
        "待执行任务取消采用更窄的 `proves_task_superseded()`。缺证据或短暂 unobservable 只作为解释原因，不足以取消。当前运行日志证明：短暂无观测后恢复可继续使用同事件结果；最新观测缺证据会清空 current，但保留待处理任务；generation 切换会取消旧任务；队列满时确认任务在旧任务取消后同轮恢复。逐项见测试输出。",
        "",
        "## R3：配对重放结果",
        "",
        "所有对照使用同一 run_id 内的任务创建时间、观测登记时间和服务时长；候选额外模拟生产中的普通待执行项合并，以及领取前基于共用取消规则的淘汰。逐项原终态、候选状态、来源窗口、首次模拟页面可见和服务端适用性在 [`task-reconciliation.csv`](task-reconciliation.csv)；候选取消/合并和原终态另见 [`cancelled-and-coalesced-tasks.csv`](cancelled-and-coalesced-tasks.csv)。",
        "",
        "| 输入与方式 | 策略 | 输入任务 | 派发完成 | 取消 | 合并 | 历史合格概率损失 | current 源秒 | historical 源秒 | empty 源秒 | current 墙秒 | historical 墙秒 | empty 墙秒 | 最长无 current 源秒 / 墙秒 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair_id, group in [("fixed-real-replay", fixed), ("normal-sit-8s-delay-injection", sit)]:
        label = "固定 60 秒跌倒片；历史实测耗时重放" if pair_id.startswith("fixed") else "10/23 正常起坐片；8 秒本地延迟注入"
        for policy in ("baseline", "candidate"):
            row = group[policy]
            report.append(f"| {label} | {policy} | {row['task_count_input']} | {row['dispatched_task_count']} | {row['cancelled_count']} | {row['coalesced_count']} | {row['valid_history_probability_lost_vs_baseline']} | {row['current_source_s']:.3f} | {row['historical_source_s']:.3f} | {row['empty_source_s']:.3f} | {row['current_wall_s']:.3f} | {row['historical_wall_s']:.3f} | {row['empty_wall_s']:.3f} | {row['longest_no_current_source_s']:.3f} / {row['longest_no_current_wall_s']:.3f} |")
    report += [
        "",
        f"固定片 baseline 的任务开始重放最大误差为 {real_base['baseline_start_replay_max_abs_error_s']} 秒；正常起坐延迟实验以 8.0 秒常量服务时长替代历史 mock 的毫秒级服务时长，故其任务开始点是模拟量。两个状态时间线都按固定共同墙钟区间汇总；各行 current+historical+empty 与源时长/墙钟区间校验见 CSV。",
        "",
        f"输入状态检查：正常起坐片有 {context_sit['observation_state_counts'].get('unobservable', 0)} 个 unobservable 观测、{context_sit['observation_state_counts'].get('no_evidence', 0)} 个无证据观测；相邻同身份的暂时不可观测→恢复共 {context_sit['adjacent_same_context_unobservable_recoveries']} 次。它未出现 critical 任务（{context_sit['critical_input_task_count']}），所以不能单靠这片验证关键升级；延迟候选没有因这些证据空档取消任务，合并了 {context_sit['candidate_pending_coalescence_count']} 个待执行普通窗口。固定片有 {context_fixed['critical_input_task_count']} 个关键任务；候选因明确事件/身份变化取消 {context_fixed['candidate_superseded_cancellation_count']} 个过时待执行任务。短暂不可观测、恢复、目标代次切换和 max_queue=1 确认恢复另外由 4 个定向单测覆盖。",
        "",
        "正常起坐片名称由 run_id 关联的 Safari 诊断 `source.name` 自动取得。它的服务延迟是本地确定性注入，不是推理测量。报告只统计任务/概率显示状态，没有把本轮的辅助历史概率冒充用户实时 current。",
        "",
        "## 实际页面与服务端判定的边界",
        "",
        f"历史真实运行有 28 个决策任务，其中 {len(attribution)} 个结果状态为 ready；首次写入仍适用的结果数为 {scope_counts.get('true', 0)}，不适用为 {scope_counts.get('false', 0)}。历史页日志只有首次写入，没有连续主卡状态变更；因此旧真实运行的 current/historical/empty 整段驻留仍为未测。新时间线是离线模拟轮询，不与真实历史首显混成同一指标。结果完成时的 server applicability 在逐任务 CSV 独立列出；页面可见时延按下一次 0.5 秒 poll 取值。",
        f"按 SQLite 结果入库时刻用同一质量门和适用性规则复核，{real_attr['server_applicable_at_result_return_count']}/{real_attr['ready_result_count']} 个 ready 结果当时仍适用，{real_attr['server_inapplicable_at_result_return_count']} 个已不适用；非互斥原因码计数为 {return_reason_counts}。从入队后的第一处已登记不适用证据看，发生在 provider 开始前 {stage_counts.get('before_provider_start', 0)} 项、执行中 {stage_counts.get('during_provider_execution', 0)} 项、结果入库后 {stage_counts.get('after_result_insert', 0)} 项。只有 {real_attr['with_actual_projection_poll_count']}/{real_attr['ready_result_count']} 项有对应实时 projection poll；其中 {real_attr['result_current_at_return_but_historical_at_first_write_count']} 项入库时适用、首写时已历史，提示结果返回后到页面写入之间也可能变旧，但单点日志无法定位其间具体页面时刻。",
        "",
        "此前保存的本地 DOM mock 单独覆盖了同一 decision 的状态回转：synthetic `decision-mock-window-1` 在视频 4.6 s 为 historical、4.9 s 为 current、5.5 s 因来源时效变 historical、5.8 s 因没有可用结果变 empty。逐项记录在 [`same-decision-current-recovery-mock.csv`](same-decision-current-recovery-mock.csv)。它验证渲染状态机，不被当成真实视频或真实概率结果。",
        "",
        f"关键任务延迟（任务创建到模拟完成；完成到模拟页面首显）固定片 baseline/candidate：{fmt_critical(critical_fixed['baseline'])} / {fmt_critical(critical_fixed['candidate'])}；正常起坐 8 秒注入 baseline/candidate：{fmt_critical(critical_sit['baseline'])} / {fmt_critical(critical_sit['candidate'])}。各关键 task 的逐次值在 task CSV。",
        "",
        "## 生效入口与回退",
        "",
        "待执行项合并位于 `DecisionStore.record_observation()`，过时取消和队列恢复位于 `DecisionStore.claim_next()`，所有复用该 DecisionStore 的 DecisionLoop 入口都会执行；包括视频 Agent 和摄像头服务的共享调度路径。它目前没有独立运行时开关。串行 A 的演示入口和默认配置保持不变；要独立回到旧队列语义需要代码回退，不是页面配置切换。离线 replay 是报告代码，不会修改生产配置。",
        "",
        "## 测试与复跑",
        "",
        f"完整相关测试结果保存在 [`tests-test_decision_loop.txt`](tests-test_decision_loop.txt)：{test_result}。可从仓库根目录复跑：",
        "",
        "```sh",
        "PYTHONPATH=src python scripts/revise_current_judgment_freshness_r1_r3.py",
        ".venv/bin/pytest -v tests/test_decision_loop.py",
        "```",
        "",
        "本目录为新增修订产物；`runs/current-judgment-freshness-20261125/` 原始报告、诊断、SQLite 和 trace 未覆盖。无云调用、无摄像头、未启动跌倒提醒或报警任务。",
    ]
    (OUT / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
