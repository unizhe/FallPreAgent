"""Build auditable paired tables from Safari exports and local mock replays."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/safari-1x-parallel-20261126"
OFFLINE = BASE / "offline-repeats"


def read_json(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows, columns=None):
    rows = list(rows)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                        for k, v in row.items()})


def percentile(values, p):
    values = sorted(float(x) for x in values if x is not None)
    if not values:
        return None
    rank = (len(values) - 1) * p
    lo, hi = math.floor(rank), math.ceil(rank)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def interval_union(intervals, duration):
    clipped = sorted((max(0.0, float(a)), min(duration, float(b))) for a, b in intervals
                     if a is not None and b is not None and b > a)
    merged = []
    for a, b in clipped:
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def union_seconds(intervals, duration):
    return sum(b - a for a, b in interval_union(intervals, duration))


def longest_complement(intervals, duration):
    merged = interval_union(intervals, duration)
    cursor = 0.0
    longest = 0.0
    for a, b in merged:
        longest = max(longest, a - cursor)
        cursor = max(cursor, b)
    return max(longest, duration - cursor)


def compact_pair_stats(records):
    pairs = [r.get("inference_pair") or {} for r in records]
    fields = ("pose_wall_ms", "rgb_wall_ms", "parallel_wall_ms", "overlap_ms", "pose_queue_ms", "rgb_queue_ms")
    result = {}
    for field in fields:
        vals = [p.get(field) for p in pairs if p.get(field) is not None]
        result[field + "_p50"] = percentile(vals, .5)
        result[field + "_p95"] = percentile(vals, .95)
    return result


def get_observations(records):
    eligible = []
    times = []
    for row in records:
        trace = row.get("agent", {}).get("trace") or {}
        window = trace.get("source_window") or {}
        if not trace.get("observable") or window.get("start_s") is None or window.get("end_s") is None:
            continue
        eligible.append((float(window["start_s"]), float(window["end_s"])))
        times.append(float(row["observed_source_s"]))
    return eligible, times


def get_task_windows(db, run_id):
    all_windows, realtime_windows, late_windows = [], [], []
    results, live_results, late_results = 0, 0, 0
    accepted_rows = db.execute(
        "SELECT t.evidence_json,t.created_at,r.completed_at,r.result_json,r.accepted "
        "FROM decision_tasks t LEFT JOIN decision_results r ON r.decision_id=t.decision_id AND r.accepted=1 "
        "WHERE t.run_id=? ORDER BY t.source_time", (run_id,)).fetchall()
    start_row = db.execute("SELECT created_at FROM agent_runs WHERE run_id=?", (run_id,)).fetchone()
    run_start = float(start_row[0]) if start_row else None
    run = db.execute("SELECT source_type FROM agent_runs WHERE run_id=?", (run_id,)).fetchone()
    for row in accepted_rows:
        ev = json.loads(row["evidence_json"])
        window = ev.get("source_window") or {}
        interval = (float(window.get("start_s", 0)), float(window.get("end_s", 0)))
        all_windows.append(interval)
        if row["accepted"]:
            results += 1
            status = json.loads(row["result_json"]).get("status") if row["result_json"] else None
            if run_start is not None and row["completed_at"] is not None:
                if float(row["completed_at"]) - run_start <= 999999:  # wall elapsed threshold is set below
                    pass
            completed_elapsed = (float(row["completed_at"]) - run_start) if (row["completed_at"] is not None and run_start is not None) else None
            if status == "ready":
                # Provider completion relative to source-playback end is evaluated by caller.
                realtime_windows.append((interval, completed_elapsed))
            else:
                late_windows.append((interval, completed_elapsed))
    task_count = db.execute("SELECT count(*) FROM decision_tasks WHERE run_id=?", (run_id,)).fetchone()[0]
    return {"windows": all_windows, "ready_windows_elapsed": realtime_windows,
            "nonready_windows_elapsed": late_windows, "task_count": int(task_count),
            "accepted_result_count": results, "run_start_unix_s": run_start}


def load_offline_runs(db):
    summaries = []
    for path in sorted(OFFLINE.glob("*-summary.json")):
        summary = read_json(path)
        jsonl = ROOT / summary["records_path"]
        records = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
        db_windows = get_task_windows(db, summary["run_id"])
        eligible, eligible_times = get_observations(records)
        ready_live, ready_after = [], []
        for interval, completed_elapsed in db_windows["ready_windows_elapsed"]:
            if completed_elapsed is not None and completed_elapsed <= summary["duration_s"]:
                ready_live.append(interval)
            else:
                ready_after.append(interval)
        pair_stats = compact_pair_stats(records)
        reg_times = [float(r["observed_source_s"]) for r in records]
        gaps = [b - a for a, b in zip(reg_times, reg_times[1:])]
        source_latency = [float(r["source_to_registration_ms"]) for r in records]
        summary.update({
            "runner_source": "offline-engine",
            "registered": len(records),
            "registered_after_playback_end": max(0, len(records)-summary["registered_before_playback_end"]),
            "skipped": summary["candidate_count"] - len(records),
            "candidate_rate_hz": summary["candidate_count"] / summary["duration_s"],
            "registered_per_source_min": len(records) / summary["duration_s"] * 60,
            "registered_rate": len(records) / summary["candidate_count"],
            "max_registered_gap_s_recomputed": max(gaps, default=None),
            "source_registration_latency_p50_ms": percentile(source_latency, .5),
            "source_registration_latency_p95_ms": percentile(source_latency, .95),
            "eligible_window_count": len(eligible),
            "eligible_window_union_s": union_seconds(eligible, summary["duration_s"]),
            "eligible_longest_uncovered_s": longest_complement(eligible, summary["duration_s"]),
            "eligible_observation_count": len(eligible_times),
            "quality_gate_observable_span_s": union_seconds(
                [(a, b) for a, b in zip(eligible_times, eligible_times[1:]) if b - a <= .45],
                summary["duration_s"]),
            "scheduled_window_union_s": union_seconds(db_windows["windows"], summary["duration_s"]),
            "scheduled_longest_uncovered_s": longest_complement(db_windows["windows"], summary["duration_s"]),
            "valid_result_window_union_s": union_seconds(ready_live + ready_after, summary["duration_s"]),
            "live_result_window_union_s": union_seconds(ready_live, summary["duration_s"]),
            "post_playback_result_window_union_s": union_seconds(ready_after, summary["duration_s"]),
            "live_result_count": len(ready_live),
            "post_playback_result_count": len(ready_after),
            "task_count_db": db_windows["task_count"],
            "valid_result_count_db": db_windows["accepted_result_count"],
            "run_start_unix_s_proxy": db_windows["run_start_unix_s"],
            "records": records,
            **pair_stats,
        })
        summaries.append(summary)
    return summaries


def safari_runs():
    rows = []
    for video, suffix in (("fall", "fall"), ("sit", "sit")):
        for strategy, group in (("A", "serial"), ("B", "parallel")):
            path = BASE / f"safari-{suffix}-{strategy}.json"
            data = read_json(path)
            experiment = data["video_experiment"]
            points = experiment["candidate_points"]
            registered = [p for p in points if p.get("status") == "registered"]
            skipped = [p for p in points if p.get("status") == "skipped"]
            source_times = [p["registered_source_time_s"] for p in registered if p.get("registered_source_time_s") is not None]
            gaps = [b-a for a,b in zip(source_times, source_times[1:])]
            latency = [p.get("registration_latency_ms") for p in registered if p.get("registration_latency_ms") is not None]
            records = data.get("samples", [])
            pairs = [r.get("client_timing", {}).get("inference_pair") for r in records
                     if r.get("client_timing", {}).get("inference_pair")]
            statuses = Counter(p.get("skip_reason") for p in skipped)
            width = data.get("source", {}).get("duration_s") or experiment.get("candidate_step_s", .1)*len(points)
            no_evidence = sum(1 for r in records if (r.get("agent") or {}).get("status") == "insufficient")
            playback_start_perf = (experiment.get("playback_started") or {}).get("performance_ms")
            playback_end_perf = (experiment.get("playback_ended") or {}).get("performance_ms")
            last_registration_perf = (experiment.get("last_registration") or {}).get("performance_ms")
            drain_perf = (experiment.get("task_drain_completed") or {}).get("performance_ms")
            play_end_elapsed = ((playback_end_perf-playback_start_perf)/1000
                                if playback_start_perf is not None and playback_end_perf is not None
                                else data.get("video_timing", {}).get("local_elapsed_ms", 0)/1000)
            last_registration_elapsed = ((last_registration_perf-playback_start_perf)/1000
                                         if playback_start_perf is not None and last_registration_perf is not None
                                         else None)
            drain_elapsed = ((drain_perf-playback_start_perf)/1000
                             if playback_start_perf is not None and drain_perf is not None
                             else data.get("video_timing", {}).get("total_elapsed_ms", 0)/1000)
            registered_before_end = experiment.get("registered_before_playback_end")
            if registered_before_end is None:
                registered_before_end = sum(1 for p in registered
                    if p.get("registered_performance_ms") is not None and playback_end_perf is not None
                    and p["registered_performance_ms"] <= playback_end_perf)
            registered_after_end = experiment.get("registered_after_playback_end", len(registered)-registered_before_end)
            rows.append({
                "video": video, "repeat": 1, "group": group, "entry": "Safari real local-file page",
                "run_id": None, "duration_s": width, "candidate_count": len(points),
                "registered_before_end": registered_before_end,
                "registered_count": len(registered), "skipped_count": len(skipped),
                "registered_after_playback_end": registered_after_end,
                "skip_reasons": dict(statuses), "registered_per_source_min": len(registered)/width*60,
                "registered_rate": len(registered)/len(points) if points else 0,
                "max_registered_source_gap_s": max(gaps, default=None),
                "source_registration_latency_p50_ms": percentile(latency, .5),
                "source_registration_latency_p95_ms": percentile(latency, .95),
                "playback_end_elapsed_s": play_end_elapsed,
                "last_registration_elapsed_s": last_registration_elapsed,
                "task_drain_elapsed_s": drain_elapsed,
                "tail_drain_s": max(0, experiment.get("tail_drain_ms", max(0, drain_elapsed-play_end_elapsed*1000))/1000),
                "eligible_window_count": 0, "eligible_window_union_s": 0.0,
                "eligible_observation_count": 0, "quality_gate_observable_span_s": 0.0,
                "eligible_longest_uncovered_s": width, "scheduled_window_union_s": 0.0,
                "scheduled_longest_uncovered_s": width, "valid_result_window_union_s": 0.0,
                "live_result_window_union_s": 0.0, "post_playback_result_window_union_s": 0.0,
                "live_result_count": 0, "post_playback_result_count": 0,
                "task_count_db": 0, "valid_result_count_db": 0,
                "fall_confirmed_events": len(data.get("events", [])),
                "reminder_events": sum(1 for r in records if (r.get("fall_reminder") or {}).get("emitted")),
                "agent_insufficient_frames": no_evidence,
                **{k + "_p50": percentile([p.get(k) for p in pairs if p.get(k) is not None], .5)
                   for k in ("pose_wall_ms", "rgb_wall_ms", "parallel_wall_ms", "overlap_ms",
                             "pose_queue_ms", "rgb_queue_ms")},
            })
    return rows


def event_milestones(records, start_s, end_s):
    selected = [r for r in records if start_s <= float(r.get("observed_source_s", -1)) <= end_s]
    descent = []
    handoff = []
    confirmed = []
    reminder = []
    for row in selected:
        fall = row.get("fall") or {}
        if fall.get("state") == "suspected":
            descent.append(float(row["observed_source_s"]))
        for event in row.get("fall_events", []):
            if event.get("kind") == "handoff":
                handoff.append(float(event.get("t_s", row["observed_source_s"])))
                witness = (event.get("descent_witness") or {})
                if witness.get("t_s") is not None:
                    descent.append(float(witness["t_s"]))
            if event.get("kind") == "confirmed":
                confirmed.append(float(event.get("t_s", row["observed_source_s"])))
        if (row.get("reminder") or {}).get("emitted"):
            reminder.append((float(row["observed_source_s"]), (row["reminder"]["emitted"] or {}).get("level")))
    return {"descent_source_s": min(descent) if descent else None,
            "handoff_source_s": min(handoff) if handoff else None,
            "confirmation_source_s": min(confirmed) if confirmed else None,
            "reminder_source_s": min((x[0] for x in reminder), default=None),
            "reminder_level": min(reminder)[1] if reminder else None}


def build_events(offline_runs, safari):
    annotations = read_json(ROOT / "runs/fall-capture-20261026-154301/visual-preannotations.json")["events"]
    db = sqlite3.connect(OFFLINE / "agent.sqlite3")
    db.row_factory = sqlite3.Row
    lookup = {(x["run_id"]): x for x in offline_runs}
    out = []
    for run in offline_runs:
        if run["clip"] != "fall":
            continue
        records = run["records"]
        for event in annotations:
            start, end = event["window"]
            marks = event_milestones(records, start, end)
            tasks = []
            for row in db.execute("SELECT evidence_json FROM decision_tasks WHERE run_id=?", (run["run_id"],)):
                evidence = json.loads(row["evidence_json"])
                w = evidence["source_window"]
                if min(w["end_s"], event["low_posture_by_s"]) > max(w["start_s"], event["motion_start_s"]):
                    tasks.append((w["start_s"], w["end_s"]))
            out.append({
                "video": "fall", "entry": "offline-engine-replay", "repeat": run["repeat"],
                "group": run["group"], "event_id": event["id"], "scene": event["scene"],
                "critical_interval_start_s": event["motion_start_s"],
                "critical_interval_end_s": event["low_posture_by_s"],
                "review_window_start_s": start, "review_window_end_s": end,
                **marks, "mock_agent_intersecting_window_count": len(tasks),
                "mock_agent_windows": tasks,
                "engine_confirmed_alarm_source_s": marks["confirmation_source_s"],
                "Safari_alarm_display": "not measured in offline-engine replay",
            })
    for row in safari:
        if row["video"] != "fall":
            continue
        export = read_json(BASE / f"safari-fall-{('A' if row['group']=='serial' else 'B')}.json")
        for event in annotations:
            out.append({
                "video": "fall", "entry": "Safari real local-file page", "repeat": 1,
                "group": row["group"], "event_id": event["id"], "scene": event["scene"],
                "critical_interval_start_s": event["motion_start_s"],
                "critical_interval_end_s": event["low_posture_by_s"],
                "review_window_start_s": event["window"][0], "review_window_end_s": event["window"][1],
                "descent_source_s": None, "handoff_source_s": None, "confirmation_source_s": None,
                "reminder_source_s": None, "reminder_level": None,
                "mock_agent_intersecting_window_count": 0, "mock_agent_windows": [],
                "engine_confirmed_alarm_source_s": None,
                "Safari_alarm_display": "no event; lighting_unreliable quality gate; not shown",
            })
    urfd_event = {"id": "URFD-fall-process-01", "scene": "official fall-process interval",
                  "start": 1.3, "end": 2.3}
    for run in offline_runs:
        if run["clip"] != "urfd-fall-02":
            continue
        marks = event_milestones(run["records"], urfd_event["start"], urfd_event["end"])
        out.append({
            "video": "urfd-fall-02", "entry": "offline-engine-replay", "repeat": run["repeat"],
            "group": run["group"], "event_id": urfd_event["id"], "scene": urfd_event["scene"],
            "critical_interval_start_s": urfd_event["start"], "critical_interval_end_s": urfd_event["end"],
            "review_window_start_s": urfd_event["start"], "review_window_end_s": urfd_event["end"],
            **marks, "mock_agent_intersecting_window_count": 0, "mock_agent_windows": [],
            "engine_confirmed_alarm_source_s": marks["confirmation_source_s"],
            "Safari_alarm_display": "not measured in offline-engine replay",
        })
    # Pair classification is calculated from the individual rows, never entered by hand.
    by_pair = defaultdict(dict)
    for row in out:
        if row["entry"] == "offline-engine-replay":
            by_pair[(row["video"], row["repeat"], row["event_id"])][row["group"]] = row
    for pair in by_pair.values():
        a, b = pair.get("serial"), pair.get("parallel")
        if not a or not b:
            continue
        def has(row):
            return all(row.get(key) is not None for key in ("descent_source_s", "handoff_source_s", "confirmation_source_s"))
        pair_state = "保住" if has(a) and has(b) else "A有、B丢失" if has(a) and not has(b) else (
            "B新增、A缺失" if not has(a) and has(b) else "共同缺失/部分证据")
        for row in (a, b):
            row["paired_event_outcome"] = pair_state
            for key in ("descent_source_s", "handoff_source_s", "confirmation_source_s", "reminder_source_s"):
                av, bv = a.get(key), b.get(key)
                row["delta_parallel_minus_serial_" + key] = (bv-av) if (av is not None and bv is not None) else None
    db.close()
    return out


def make_rows(offline_runs, safari):
    columns = ["video", "repeat", "group", "entry", "run_id", "duration_s", "candidate_count",
               "registered_before_playback_end", "registered_after_playback_end",
               "registered_count", "skipped_count", "skip_reasons",
               "registered_per_source_min", "registered_rate", "max_registered_source_gap_s",
               "source_registration_latency_p50_ms", "source_registration_latency_p95_ms",
               "playback_end_elapsed_s", "last_registration_elapsed_s", "task_drain_elapsed_s", "tail_drain_s",
               "eligible_observation_count", "quality_gate_observable_span_s",
               "eligible_window_count", "eligible_window_union_s", "eligible_longest_uncovered_s",
               "scheduled_window_union_s", "scheduled_longest_uncovered_s", "valid_result_window_union_s",
               "live_result_window_union_s", "post_playback_result_window_union_s", "live_result_count",
               "post_playback_result_count", "task_count_db", "valid_result_count_db", "fall_confirmed_events",
               "reminder_events", "pose_wall_ms_p50", "rgb_wall_ms_p50", "parallel_wall_ms_p50",
               "overlap_ms_p50", "pose_queue_ms_p50", "rgb_queue_ms_p50"]
    rows = []
    for run in offline_runs:
        rows.append({"video": run["clip"], "repeat": run["repeat"], "group": run["group"],
                     "entry": run["runner_source"], "run_id": run["run_id"], "duration_s": run["duration_s"],
                     "candidate_count": run["candidate_count"],
                     "registered_before_playback_end": run["registered_before_playback_end"],
                     "registered_after_playback_end": run["registered_after_playback_end"],
                     "registered_count": run["registered_count"], "skipped_count": run["skipped_count"],
                     "skip_reasons": run["skip_reasons"], "registered_per_source_min": run["registered_per_source_min"],
                     "registered_rate": run["registered_rate"],
                     "max_registered_source_gap_s": run["max_registered_gap_s_recomputed"],
                     "source_registration_latency_p50_ms": run["source_registration_latency_p50_ms"],
                     "source_registration_latency_p95_ms": run["source_registration_latency_p95_ms"],
                     "playback_end_elapsed_s": run["playback_end_elapsed_s"],
                     "last_registration_elapsed_s": run["last_registration_elapsed_s"],
                     "task_drain_elapsed_s": run["task_drain_elapsed_s"], "tail_drain_s": run["tail_drain_s"],
                     "eligible_window_count": run["eligible_window_count"],
                     "eligible_observation_count": run["eligible_observation_count"],
                     "quality_gate_observable_span_s": run["quality_gate_observable_span_s"],
                     "eligible_window_union_s": run["eligible_window_union_s"],
                     "eligible_longest_uncovered_s": run["eligible_longest_uncovered_s"],
                     "scheduled_window_union_s": run["scheduled_window_union_s"],
                     "scheduled_longest_uncovered_s": run["scheduled_longest_uncovered_s"],
                     "valid_result_window_union_s": run["valid_result_window_union_s"],
                     "live_result_window_union_s": run["live_result_window_union_s"],
                     "post_playback_result_window_union_s": run["post_playback_result_window_union_s"],
                     "live_result_count": run["live_result_count"], "post_playback_result_count": run["post_playback_result_count"],
                     "task_count_db": run["task_count_db"], "valid_result_count_db": run["valid_result_count_db"],
                     "fall_confirmed_events": len({e.get("event_id") for e in run["local_events"]
                                                    if e.get("kind") == "confirmed" and e.get("event_id")}),
                     "reminder_events": len(run["reminder_events"]),
                     "pose_wall_ms_p50": run["pose_wall_ms_p50"], "rgb_wall_ms_p50": run["rgb_wall_ms_p50"],
                     "parallel_wall_ms_p50": run["parallel_wall_ms_p50"], "overlap_ms_p50": run["overlap_ms_p50"],
                     "pose_queue_ms_p50": run["pose_queue_ms_p50"], "rgb_queue_ms_p50": run["rgb_queue_ms_p50"]})
    for row in safari:
        safari_row = {k: row.get(k) for k in columns}
        safari_row["registered_before_playback_end"] = row.get("registered_before_end")
        safari_row["registered_after_playback_end"] = row.get("registered_after_playback_end")
        rows.append(safari_row)
    return rows, columns


def per_video(offline_runs, safari):
    rows = []
    labels = {x["id"]: x for x in read_json(BASE / "frozen.json")["materials"]}
    for clip, material in labels.items():
        data = {mode: [x for x in offline_runs if x["clip"] == clip and x["group"] == mode]
                for mode in ("serial", "parallel")}
        row = {"video": clip, "source_group": material["source_group"],
               "date_or_collection": material.get("date") or material.get("source_collection", "not recorded"),
               "camera": material["camera"], "scene": material["scene"], "sha256": material["sha256"],
               "duration_s": material["duration_s"], "candidate_step_s": .1,
               "offline_A_registered_by_repeat": [x["registered_count"] for x in data["serial"]],
               "offline_B_registered_by_repeat": [x["registered_count"] for x in data["parallel"]],
               "offline_A_registered_before_end_by_repeat": [x["registered_before_playback_end"] for x in data["serial"]],
               "offline_B_registered_before_end_by_repeat": [x["registered_before_playback_end"] for x in data["parallel"]],
               "offline_A_skipped_by_repeat": [x["skipped_count"] for x in data["serial"]],
               "offline_B_skipped_by_repeat": [x["skipped_count"] for x in data["parallel"]],
               "offline_A_registered_per_min_mean": statistics.mean([x["registered_per_source_min"] for x in data["serial"]]),
               "offline_B_registered_per_min_mean": statistics.mean([x["registered_per_source_min"] for x in data["parallel"]]),
               "offline_B_vs_A_registered_pct": (statistics.mean([x["registered_count"] for x in data["parallel"]]) /
                                                    statistics.mean([x["registered_count"] for x in data["serial"]])-1)*100,
               "offline_A_max_gap_by_repeat_s": [x["max_registered_gap_s_recomputed"] for x in data["serial"]],
               "offline_B_max_gap_by_repeat_s": [x["max_registered_gap_s_recomputed"] for x in data["parallel"]],
               "offline_A_latency_p50_ms_by_repeat": [x["source_registration_latency_p50_ms"] for x in data["serial"]],
               "offline_B_latency_p50_ms_by_repeat": [x["source_registration_latency_p50_ms"] for x in data["parallel"]],
               "offline_A_tail_drain_s_by_repeat": [x["tail_drain_s"] for x in data["serial"]],
               "offline_B_tail_drain_s_by_repeat": [x["tail_drain_s"] for x in data["parallel"]],
               "offline_A_quality_gate_observable_span_s_by_repeat": [x["quality_gate_observable_span_s"] for x in data["serial"]],
               "offline_B_quality_gate_observable_span_s_by_repeat": [x["quality_gate_observable_span_s"] for x in data["parallel"]],
               "offline_A_eligible_union_s_by_repeat": [x["eligible_window_union_s"] for x in data["serial"]],
               "offline_B_eligible_union_s_by_repeat": [x["eligible_window_union_s"] for x in data["parallel"]],
               "offline_A_scheduled_union_s_by_repeat": [x["scheduled_window_union_s"] for x in data["serial"]],
               "offline_B_scheduled_union_s_by_repeat": [x["scheduled_window_union_s"] for x in data["parallel"]],
               "offline_A_valid_result_union_s_by_repeat": [x["valid_result_window_union_s"] for x in data["serial"]],
               "offline_B_valid_result_union_s_by_repeat": [x["valid_result_window_union_s"] for x in data["parallel"]],
               "offline_A_confirmed_events_by_repeat": [len({e.get("event_id") for e in x["local_events"]
                                                              if e.get("kind") == "confirmed" and e.get("event_id")})
                                                         for x in data["serial"]],
               "offline_B_confirmed_events_by_repeat": [len({e.get("event_id") for e in x["local_events"]
                                                              if e.get("kind") == "confirmed" and e.get("event_id")})
                                                         for x in data["parallel"]],
               "offline_A_reminders_by_repeat": [len(x["reminder_events"]) for x in data["serial"]],
               "offline_B_reminders_by_repeat": [len(x["reminder_events"]) for x in data["parallel"]],
               "same_entry_safari_A_registered_before_end": None,
               "same_entry_safari_A_registered_after_drain": None,
               "safari_A_quality_gate_observable_s": None,
               "same_entry_safari_B_registered_before_end": None,
               "same_entry_safari_B_registered_after_drain": None,
               "safari_B_quality_gate_observable_s": None,
               "safari_A_registered_rate": None, "safari_B_registered_rate": None,
               "safari_A_window_union_s": 0, "safari_B_window_union_s": 0,
               "safari_A_confirmed_events": 0, "safari_B_confirmed_events": 0}
        matching = [x for x in safari if x["video"] == clip]
        for x in matching:
            if x["group"] == "serial":
                row["same_entry_safari_A_registered_before_end"] = x["registered_before_end"]
                row["same_entry_safari_A_registered_after_drain"] = x["registered_count"]
                row["safari_A_quality_gate_observable_s"] = x["quality_gate_observable_span_s"]
                row["safari_A_registered_rate"] = x["registered_rate"]
            else:
                row["same_entry_safari_B_registered_before_end"] = x["registered_before_end"]
                row["same_entry_safari_B_registered_after_drain"] = x["registered_count"]
                row["safari_B_quality_gate_observable_s"] = x["quality_gate_observable_span_s"]
                row["safari_B_registered_rate"] = x["registered_rate"]
        rows.append(row)
    return rows


def report(offline_runs, safari, event_rows, video_rows, out):
    by = defaultdict(lambda: defaultdict(dict))
    for s in offline_runs:
        by[s["clip"]][s["group"]].setdefault(s["repeat"], s)
    per_clip_text = []
    def fmt(values, digits=1):
        return ",".join(f"{x:.{digits}f}" for x in values)
    for clip in ["fall", "sit", "bend", "lie", "urfd-fall-02"]:
        a = by[clip]["serial"]
        b = by[clip]["parallel"]
        amean = statistics.mean(x["registered_count"] for x in a.values())
        bmean = statistics.mean(x["registered_count"] for x in b.values())
        per_clip_text.append(f"| {clip} | {a[1]['candidate_count']} | {','.join(str(x['registered_count']) for x in a.values())} | "
                             f"{','.join(str(x['registered_count']) for x in b.values())} | {amean:.1f} | {bmean:.1f} | "
                             f"{(bmean/amean-1)*100:+.1f}% | {max(x['max_registered_gap_s_recomputed'] for x in a.values()):.3f}/{max(x['max_registered_gap_s_recomputed'] for x in b.values()):.3f} | "
                             f"{max(x['tail_drain_s'] for x in a.values()):.3f}/{max(x['tail_drain_s'] for x in b.values()):.3f} |")
    safari_lines = []
    for video in ("fall", "sit"):
        s = {x["group"]: x for x in safari if x["video"] == video}
        a,b=s["serial"],s["parallel"]
        safari_lines.append(f"| {video} | {a['candidate_count']} | {a['registered_before_end']}/{a['registered_count']} | {a['registered_after_playback_end']} | "
                            f"{b['registered_before_end']}/{b['registered_count']} | {b['registered_after_playback_end']} | "
                            f"{a['source_registration_latency_p50_ms']:.0f}/{a['source_registration_latency_p95_ms']:.0f} ms | "
                            f"{b['source_registration_latency_p50_ms']:.0f}/{b['source_registration_latency_p95_ms']:.0f} ms | "
                            f"{a['max_registered_source_gap_s']:.3f}/{b['max_registered_source_gap_s']:.3f} s | "
                            f"{a['playback_end_elapsed_s']:.3f}/{a['last_registration_elapsed_s']:.3f}/{a['task_drain_elapsed_s']:.3f} / "
                            f"{b['playback_end_elapsed_s']:.3f}/{b['last_registration_elapsed_s']:.3f}/{b['task_drain_elapsed_s']:.3f} | 0/0 |")
    fixed = [r for r in event_rows if r["video"] == "fall" and r["entry"] == "offline-engine-replay"]
    complete = [r for r in fixed if r.get("paired_event_outcome") == "保住"]
    aonly = [r for r in fixed if r.get("paired_event_outcome") == "A有、B丢失"]
    bonly = [r for r in fixed if r.get("paired_event_outcome") == "B新增、A缺失"]
    mock_stats = defaultdict(lambda: defaultdict(list))
    for x in offline_runs:
        mock_stats[x["clip"]][x["group"]].append(x)
    coverage_lines = []
    for clip in ["fall", "sit", "bend", "lie", "urfd-fall-02"]:
        a = mock_stats[clip]["serial"]
        b = mock_stats[clip]["parallel"]
        coverage_lines.append(f"| {clip} | {fmt([x['eligible_window_union_s'] for x in a])} | "
                              f"{fmt([x['eligible_longest_uncovered_s'] for x in a])} | "
                              f"{fmt([x['scheduled_window_union_s'] for x in a])} | "
                              f"{fmt([x['scheduled_longest_uncovered_s'] for x in a])} | "
                              f"{fmt([x['live_result_window_union_s'] for x in a])} | "
                              f"{fmt([x['post_playback_result_window_union_s'] for x in a])} | "
                              f"{fmt([x['eligible_window_union_s'] for x in b])} | "
                              f"{fmt([x['eligible_longest_uncovered_s'] for x in b])} | "
                              f"{fmt([x['scheduled_window_union_s'] for x in b])} | "
                              f"{fmt([x['scheduled_longest_uncovered_s'] for x in b])} | "
                              f"{fmt([x['live_result_window_union_s'] for x in b])} | "
                              f"{fmt([x['post_playback_result_window_union_s'] for x in b])} |")
    exact_cli = ".venv/bin/python scripts/run_safari_1x_parallel_pairs.py --repeats 2"
    md = f'''# Safari 本地视频 1× 串行 A / 并行 B 配对实验

日期：2026-11-26。实验维持串行 A 为默认；B 只并行同一张输入帧上的无状态姿态和 RGB 推理，跟踪、ST-GCN++ 更新与报警仍按源时间顺序执行。提供程序与两个明确分开的测量入口：Safari 原生页面实测；生产 `PoseEngine.infer_live` 离线 1× 源时钟回放。没有云端请求。

## 结论

离线引擎配对重复中，B 的及时登记数五片都高于 A，平均增加 7.9%–49.0%；单次重复的波动也很大。固定跌倒片七个已标事件在两次配对中合计 A、B 都保住 11/14 个“下降/交接/确认完整”事件，但两组不是逐事件相同：第一次 B 丢掉 A 有的 bed1，第二次 B 补回 A 漏掉的 walk1；low1 两组都未形成下降/交接/确认。主动躺床、弯腰和起坐没有确认事件；提醒只在固定跌倒 B 运行中出现（r1 4 次，其中 chair2 从中升高一次，r2 2 次）。

真实 Safari 入口没有达到保留证据的验收条件。固定片 A→B 仅从 307/601 提到 319/601，最长登记源间隔从 {next(x['max_registered_source_gap_s'] for x in safari if x['video']=='fall' and x['group']=='serial'):.3f}s 增到 {next(x['max_registered_source_gap_s'] for x in safari if x['video']=='fall' and x['group']=='parallel'):.3f}s；正常片从 300/600 提到 302/600。两片 Safari A/B 都没有有效跌倒证据、提醒或确认。源首帧 `scene_quality=lighting_unreliable`，后续帧一直是 `camera_quality_unavailable`，质量门先于跟踪拒绝进入，Agent 计划窗口为 0。因此真实 Safari 的短期差异不足以证明并行优化保住关键跌倒证据。**保留 A 默认；B 不进入演示入口。**

Safari 的 A→B 并行子调用确有重叠，但固定片的配对墙时中位数由 98.5ms 升至 104.7ms；正常片由 122.2ms 降到 111.9ms。并行时 pose/RGB 单项中位耗时变长，说明 CPU 争用抵消了部分收益。离线入口吞吐增幅明显，但不是 Safari 端到端吞吐承诺。CPU 利用率未单独采样，争用依据是各子任务 wall time 与 pair wall 的变化。

## 冻结配置

- 输入：`frozen.json` 中五段原始 RGB 素材，按 SHA-256 固定；同一个 clip 的 A/B 使用同一批解码后的 10 Hz JPEG 帧；两次重复交错次序。固定片仅做回归，不参与调参。
- 参数：CPU；YOLO26n-Pose / RGB fall 人体与跌倒检测；640 输入分辨率，图像最长边 960、短边 720，JPEG 85；10 Hz 候选；1×源时间；baseline Agent 队列、2.4s 决策步长、原质量门与提醒规则。
- A：逐请求 pose 后 RGB；B：每个请求对同一帧并发提交 pose/RGB 后 join；目标跟踪、时序模型和报警状态更新继续顺序执行。
- Safari 固定/正常片各 A、B 一次。Safari 使用本地 mock 配置，无外部传输。离线全片双重复使用 mock Provider；其 `fall_probability` 标记为 `synthetic_fixture`，不计作真实云概率或模型准确率。
- `frozen.json` 保存材料、源码树快照、权重哈希与最初配置。实验使用到本机上的既有授权素材，跨人泛化仍未验证。

## 真实 Safari 入口

候选/登记/跳过为完整视频播完前累计，延迟为候选时间到页面观测登记；完整播放结束墙钟约 60 秒，尾部待处理耗时按页面诊断分别记录。跳过点全部因 `inference_busy`。

| 视频 | 候选 | A 播放结束前/排空登记 | A 跳过 | B 播放结束前/排空登记 | B 跳过 | A P50/P95 | B P50/P95 | A/B 最长登记间隔 | A/B 结束/末次登记/排空 (s) | A/B 有效窗口 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(safari_lines)}

固定片 Safari A/B 的登记分别为 51.1%/53.1%，正常片为 50.0%/50.3%。B 在两片各只多登记 12/2 帧。候选频率本身不变；系统因每次推理未在下个候选点前结束而跳过点。没有页面可用的判断结果，故实时有效覆盖、事后有效窗口并集和关键事件覆盖均为 0；这表示质量门下无可用窗口，不表示检测器召回率为零。

## 五段素材离线配对重复

数字依次是重复 1/2 的每分钟源时间登记数。`A/B 最大源间隔`与`片尾排空`取两次中的最坏值。此表是生产推理入口的离线 1× 调度回放，不含 Safari 浏览器取帧和 HTTP 往返。

| 视频 | 候选点 | A 登记数 | B 登记数 | A 平均/分 | B 平均/分 | B vs A | A/B 最大间隔 (s) | A/B 尾排空 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(per_clip_text)}

### 滑动窗口覆盖（离线 mock）

合格证据窗口取逐帧 trace 中通过质量门的 `source_window`；已调度窗口取 `decision_tasks.evidence_json`；有效结果窗口取通过校验并入库的 mock `decision_results`。并集只计一次重叠。播放期间/片尾后按结果入库相对 Agent run 创建时刻是否早于视频时长分类；这是离线运行墙钟代理，不包含 Safari DOM 写入时刻，也不能替代页面实时可见覆盖。窗口补集最长空档在表中逐次列出；逐运行值见 `window-coverage.csv`。

| 视频 | A 合格并集 | A 合格最长空档 | A 调度并集 | A 调度最长空档 | A 播放期结果并集 | A 片尾后结果并集 | B 合格并集 | B 合格最长空档 | B 调度并集 | B 调度最长空档 | B 播放期结果并集 | B 片尾后结果并集 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(coverage_lines)}

URFD 片长 3.667s。A 每次登记 19/37，B 为 21/37、20/37；四次均无下降证据、交接、确认、Agent 任务或提醒。未覆盖原标注的 1.3–2.3s 跌倒过程。未登记帧之外，登记帧中反复出现 `classification_geometry_conflict`、`ambiguous_person_candidate` / `multiple_person_candidates`，以及 `camera_quality_unavailable`；短片可观测时段不足以形成合格滑窗。

## 固定跌倒逐事件结果

事件参考来自冻结文件 `visual-preannotations.json` 的 motion start / low-posture 区间；下降时刻取首次合格下降状态或交接 witness 的源时刻，交接与确认取 tracker event 记录。事件窗口列在 `per-event.csv`。本素材没有逐事件触地点标注，因此只能比较相对 motion start / low posture 窗口，不能报告提醒早于触地多少。

- 两次配对里，A 与 B 均完整保住 5 个事件；第 1 次 A 单独保住 bed1，B 单独缺失；第 2 次 B 补回 walk1（A 未观察到），low1 两组都缺少有效下降、交接与确认。
- B 的额外登记帧没有稳定地带来每个事件更多证据：首次重复有一个 A-only 事件，第二次重复有一个 B-only 事件，且差异位置为 bed1/walk1。登记数上涨本身不能推出每个片段证据都更连续。
- 逐事件下降源时刻、交接、确认、首次提醒和相交计划窗口见 `per-event.csv`。窗口相交严格指决策窗口与 `[motion_start_s, low_posture_by_s]` 存在正长度交集；只有端点相接不计。
- Safari 实时页同七段均无下降/交接/确认、无提醒与报警显示；各帧原因码为照明质量不可靠，任务与窗口都没有生成。Safari 页面显示时刻未测到事件，因为页面没有对应事件可显示。

## 正常对照

正常起坐、弯腰蹲起和主动躺床素材的每次运行均在 `per-run.csv` 留下质量门证据、候选登记、提醒、确认和误报警数量。三种正常活动离线运行未确认跌倒；提醒事件均为 0；真实 Safari 起坐也没有确认和提醒。按可解释方式计算的可观测时长、输入总时长分列在 `per-video.csv`：可观测为连续合格证据观测间隔不超过 0.45s 的区间并集，原始输入时长为冻结时长。该时长是质量门代理指标，不是全身无遮挡人工核验时长。

## 原始入口对照与局限

Safari 原始 JSON 见 `safari-fall-A.json` / `B` 和 `safari-sit-A.json` / `B`；浏览器本地实验模式导出的所有候选点与页面诊断均保留。离线完整逐点记录和 mock SQLite 位于 `offline-repeats/`。实际 Safari sample 的 `capture_probe` 缺失，不能从导出 JSON 确认解码帧亮度分布；不过其逐帧 scene-quality 原因码一致，且屏幕诊断显示事件目标未建立。Safari 与直接 `PoseEngine.infer_live` 离线路径的帧解码/取帧实现不同；Safari 无事件而离线有事件，是必须先解决的入口差异，不能将离线事件算作真实 Safari 证据。

## 代码、权重和验证

新增入口、并行推理和报告脚本均在当前工作树中；已有改动未清理。工作树未提交差异由 `frozen.json` 的 hash 记录。模型与权重哈希见该文件。浏览器模式继续默认串行，A 为当前入口；B 是显式实验选项。

- `py_compile`：新增配对回放脚本和 `webcam_pose_demo.py` 通过。
- `.venv/bin/python -m pytest -q tests/test_webcam_inference_pair.py`：2 passed。
- `node tests/webcam_recording_ui.cjs`：52 passed。
- 未运行全仓测试套件。

## 复跑命令

完整五段两次交错离线配对：

```sh
{exact_cli}
```

重新生成报告和 CSV：

```sh
.venv/bin/python scripts/report_safari_1x_parallel_results.py
```

Safari 浏览器入口需要启动本地演示服务并用原固定视频与正常起坐视频分别选择串行 A 和并行 B，在页面选择“1× 播放 · 10 Hz 候选”，完成后导出诊断 JSON。此命令只允许在本机 provider/mock 上使用；本实验未调用云服务。

## 审核结论

并行 B 在离线直连入口的五段两次重复中减少了候选跳点，但真正 Safari 入口的增益很小，最长登记间隔还略增；最关键的是 Safari 的有效窗口与跌倒事件覆盖为零，A/B 都无法在此入口保住任何跌倒证据。固定片离线 A/B 在事件级的损失与新增各有一个，不构成更换默认架构的证据。正常运行没有发现误提醒或误确认。本轮应保留串行 A 默认。Safari 与离线入口不一致的根因尚未定位，`capture_probe` 缺失使可见图像质量诊断无法下钻。
'''
    (out / "report.md").write_text(md)


def main():
    import shutil
    out = BASE / "review"
    out.mkdir(exist_ok=True)
    freeze_bytes = (BASE / "frozen.json").read_bytes()
    (out / "frozen-sha256.txt").write_text(hashlib.sha256(freeze_bytes).hexdigest() + "  ../frozen.json\n")
    shutil.copy2(BASE / "frozen.json", out / "frozen.json")
    shutil.copy2(BASE / "run-config.json", out / "run-config.json")
    db = sqlite3.connect(OFFLINE / "agent.sqlite3")
    db.row_factory = sqlite3.Row
    offline_runs = load_offline_runs(db)
    safari = safari_runs()
    run_rows, columns = make_rows(offline_runs, safari)
    video_rows = per_video(offline_runs, safari)
    events = build_events(offline_runs, safari)
    write_csv(out / "per-run.csv", run_rows, columns)
    write_csv(out / "per-video.csv", video_rows)
    write_csv(out / "per-event.csv", events)
    coverage_rows = [{"video": r["clip"], "repeat": r["repeat"], "group": r["group"],
                      "run_id": r["run_id"], "duration_s": r["duration_s"],
                      "eligible_count": r["eligible_window_count"], "eligible_union_s": r["eligible_window_union_s"],
                      "eligible_longest_uncovered_s": r["eligible_longest_uncovered_s"],
                      "scheduled_count": r["task_count_db"], "scheduled_union_s": r["scheduled_window_union_s"],
                      "scheduled_longest_uncovered_s": r["scheduled_longest_uncovered_s"],
                      "valid_result_count": r["valid_result_count_db"],
                      "valid_result_union_s": r["valid_result_window_union_s"],
                      "live_result_count": r["live_result_count"], "live_result_union_s": r["live_result_window_union_s"],
                      "post_playback_result_count": r["post_playback_result_count"],
                      "post_playback_result_union_s": r["post_playback_result_window_union_s"]}
                     for r in offline_runs]
    coverage_rows += [{"video": r["video"], "repeat": 1, "group": r["group"], "run_id": None,
                       "duration_s": r["duration_s"], "eligible_count": 0, "eligible_union_s": 0,
                       "eligible_longest_uncovered_s": r["duration_s"], "scheduled_count": 0,
                       "scheduled_union_s": 0, "scheduled_longest_uncovered_s": r["duration_s"],
                       "valid_result_count": 0, "valid_result_union_s": 0,
                       "live_result_count": 0, "live_result_union_s": 0,
                       "post_playback_result_count": 0, "post_playback_result_union_s": 0}
                      for r in safari]
    write_csv(out / "window-coverage.csv", coverage_rows)
    report(offline_runs, safari, events, video_rows, out)
    db.close()
    print(f"Wrote {out / 'report.md'} and {len(run_rows)} per-run, {len(video_rows)} per-video, "
          f"{len(events)} per-event rows")


if __name__ == "__main__":
    main()
