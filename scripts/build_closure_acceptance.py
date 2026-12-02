#!/usr/bin/env python3
"""Build fifth-round closure tables from frozen local logs and Safari history.

This is a read-only analysis of existing inference/Agent runs. It makes no
model calls, HTTP requests, or edits to the source experiment artifacts.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "runs/closure-acceptance-20261124"
SOURCE = ROOT / "runs/rgb-reference-experiment-20261124"
REVISION = ROOT / "runs/rgb-reference-report-revision-20261124"
ALIYUN_DB = ROOT / "runs/video-rolling-validation/aliyun-final.sqlite3"
ALIYUN_DIAGNOSTICS = ROOT / "runs/video-rolling-validation/safari-diagnostics.json"
LOCAL_ZONE = ZoneInfo("Asia/Shanghai")
EPS = 1e-6


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def number(value):
    if value in (None, ""):
        return None
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def json_value(value, default):
    if value in (None, ""):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def parse_times(value):
    raw = json_value(value, [])
    return [float(x) for x in raw if number(x) is not None]


def clock(value):
    if value is None:
        return ""
    total = max(0, float(value))
    minutes = int(total // 60)
    seconds = total - minutes * 60
    return f"{minutes:02d}:{seconds:04.1f}"


def local_iso(epoch):
    if epoch is None:
        return ""
    return datetime.fromtimestamp(float(epoch), timezone.utc).astimezone(LOCAL_ZONE).isoformat(timespec="milliseconds")


def nearest_evidence(rows, source_time, target=None, tolerance=0.051):
    if source_time is None:
        return None
    candidates = [row for row in rows if abs(float(row["source_time_s"]) - float(source_time)) <= tolerance]
    if target is not None:
        same_target = [row for row in candidates if row.get("target_epoch") == target]
        if same_target:
            candidates = same_target
    if not candidates:
        return None
    return min(candidates, key=lambda row: abs(float(row["source_time_s"]) - float(source_time)))


def reminder_row(rows, start, end):
    matches = [row for row in rows
               if row.get("reminder_emitted") and start - EPS <= float(row["source_time_s"]) <= end + EPS]
    return min(matches, key=lambda row: float(row["source_time_s"])) if matches else None


def event_evidence_summary(row):
    if not row:
        return {}
    reminder = row.get("reminder_emitted") or {}
    return {
        "t": row.get("source_time_s"),
        "target": row.get("target_epoch"),
        "state": row.get("fall_state"),
        "reason": row.get("fall_reason_code"),
        "observed": row.get("fall_observed"),
        "descent_since": row.get("measured_descent_s"),
        "reminder_level": row.get("reminder_level"),
        "reminder_emitted": bool(reminder),
        "support_accepted": row.get("support_accepted"),
        "support_kind": row.get("support_kind"),
        "schedule_reason": row.get("agent_schedule_reason"),
    }


def summarize_evidence_input(evidence):
    keys = ("event_state", "fall_process_label", "fall_target_epoch", "identity_link",
            "geometry_transition", "geometry_status", "geometry_conflict_reason_codes",
            "head_status", "head_variant", "observed_frames", "person_count",
            "pose_valid_fraction", "missing_reason_codes", "event_key", "source_window")
    return {key: evidence.get(key) for key in keys if key in evidence}


def load_db(path: Path):
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def latest_result(connection, task_id):
    row = connection.execute(
        "SELECT r.*, a.started_at, a.finished_at, a.status AS attempt_status, "
        "a.client_latency_ms, a.http_status, a.request_id "
        "FROM decision_results r LEFT JOIN decision_attempts a "
        "ON a.task_id=r.task_id AND a.attempt_no=r.attempt_no "
        "WHERE r.task_id=? ORDER BY r.attempt_no DESC LIMIT 1", (task_id,)
    ).fetchone()
    if not row:
        return None
    data = dict(row)
    data["result"] = json_value(data.get("result_json"), {})
    return data


def task_detail(connection, task_id, run_meta, event, local_rows):
    task_row = connection.execute("SELECT * FROM decision_tasks WHERE task_id=?", (task_id,)).fetchone()
    if not task_row:
        return {"task_id": task_id, "db_status": "not_found", "result_status": "not_found"}
    task = dict(task_row)
    evidence = json_value(task.get("evidence_json"), {})
    result_row = latest_result(connection, task_id)
    result = result_row["result"] if result_row else {}
    window = result.get("source_window") or evidence.get("source_window") or {}
    wstart, wend = number(window.get("start_s")), number(window.get("end_s"))
    event_start, event_end = float(event["label_start_s"]), float(event["label_end_s"])
    overlap = max(0.0, min(wend, event_end) - max(wstart, event_start)) if wstart is not None and wend is not None else 0.0
    touches = (wstart is not None and wend is not None
               and wend >= event_start - EPS and wstart <= event_end + EPS)
    key_times = []
    for name, times in (("descent", [number(event.get("first_descent_s"))]),
                        ("handoff", parse_times(event.get("handoff_times_s"))),
                        ("confirmation", parse_times(event.get("confirmation_times_s"))),
                        ("reminder", [number(event.get("first_text_reminder_s"))])):
        for t in times:
            if t is not None and wstart is not None and wend is not None and wstart - EPS <= t <= wend + EPS:
                key_times.append({"kind": name, "source_time_s": t})
    if touches and overlap <= EPS and not key_times:
        relation = "endpoint_touch_only"
    elif key_times:
        relation = "contains_key_observation"
    elif overlap > EPS:
        relation = "overlaps_event_no_key_observation"
    else:
        relation = "does_not_overlap"

    accepted = result_row and result_row.get("accepted") == 1
    probability = number(result.get("fall_probability"))
    usable = bool(accepted and result.get("status") == "ready" and probability is not None
                  and result.get("probability_kind"))
    start_epoch = run_meta.get("start_unix_s")
    task_created = number(task.get("created_at"))
    returned = number(result_row.get("completed_at")) if result_row else None
    attempt_started = number(result_row.get("started_at")) if result_row else None
    evidence_summary = summarize_evidence_input(evidence)

    def point_registration(t, target=None):
        row = nearest_evidence(local_rows, t, target)
        if not row:
            return ""
        return row.get("agent_registered_elapsed_s") or row.get("adopted_elapsed_s") or ""

    return {
        "task_id": task_id,
        "db_status": task.get("status"),
        "result_status": result.get("status") or "missing",
        "result_accepted": int(bool(accepted)),
        "result_usable": int(usable),
        "provider": result.get("provider") or task.get("provider"),
        "model": result.get("model") or task.get("model"),
        "probability": probability if probability is not None else "",
        "probability_kind": result.get("probability_kind") or "",
        "probability_target": result.get("probability_target") or "",
        "source_window_start_s": wstart if wstart is not None else "",
        "source_window_end_s": wend if wend is not None else "",
        "window_event_relation": relation,
        "key_observations_inside_window": compact(key_times),
        "event_interval_overlap_s": round(overlap, 6),
        "task_created_at_local": local_iso(task_created),
        "task_created_elapsed_s": round(task_created - start_epoch, 6) if task_created is not None and start_epoch is not None else "",
        "request_started_at_local": local_iso(attempt_started),
        "result_returned_at_local": local_iso(returned),
        "result_return_elapsed_s": round(returned - start_epoch, 6) if returned is not None and start_epoch is not None else "",
        "task_queue_s": round(attempt_started - task_created, 6) if attempt_started is not None and task_created is not None else "",
        "provider_execution_s": round(returned - attempt_started, 6) if returned is not None and attempt_started is not None else "",
        "decision_evidence_input": compact(evidence_summary),
        "page_first_visible_at": "未记录",
        "page_visible_time_semantics": "前四轮 SQLite 不含浏览器首次渲染时刻",
        "event_descent_registered_elapsed_s": point_registration(number(event.get("first_descent_s"))),
        "event_handoff_registered_elapsed_s": point_registration((parse_times(event.get("handoff_times_s")) or [None])[0]),
        "event_confirmation_registered_elapsed_s": point_registration((parse_times(event.get("confirmation_times_s")) or [None])[0]),
        "event_reminder_registered_elapsed_s": point_registration(number(event.get("first_text_reminder_s"))),
    }


def build_event_tables(out: Path):
    source_rows = [row for row in read_csv(REVISION / "per-event-run-comparison.csv")
                   if row["video_id"] == "fall" and row["strategy"] in ("A", "D")]
    evidence_rows = read_jsonl(SOURCE / "rgb-evidence.jsonl")
    evidence_by_run = defaultdict(list)
    for row in evidence_rows:
        evidence_by_run[row["run_id"]].append(row)
    run_meta = {}
    for path in SOURCE.glob("*-run.json"):
        meta = read_json(path)
        run_meta[meta["local_run_id"]] = meta

    db = load_db(SOURCE / "agent.sqlite3")
    closure_rows, task_rows = [], []
    by_pair = {(row["event_id"], row["strategy"], row["repeat"]): row for row in source_rows}
    for event in source_rows:
        local_id = event["run_id"]
        meta = run_meta.get(local_id, {})
        evidence = evidence_by_run.get(local_id, [])
        start = number(event.get("first_descent_s"))
        handoffs = parse_times(event.get("handoff_times_s"))
        confirmations = parse_times(event.get("confirmation_times_s"))
        reminder = reminder_row(evidence, float(event["label_start_s"]), float(event["label_end_s"]))
        reminder_time = number(reminder.get("source_time_s")) if reminder else number(event.get("first_text_reminder_s"))
        reminder_target = reminder.get("target_epoch") if reminder else ""
        intersections = json_value(event.get("agent_window_intersections"), [])
        task_ids = [item.get("task_id") for item in intersections if item.get("task_id")]
        detail_list = []
        for task_id in task_ids:
            detail = task_detail(db, task_id, meta, event, evidence)
            detail.update({"video_id": "fall", "event_id": event["event_id"], "repeat": event["repeat"],
                           "strategy": event["strategy"], "run_id": local_id,
                           "label_start_s": event["label_start_s"], "label_end_s": event["label_end_s"]})
            task_rows.append(detail)
            detail_list.append(detail)
        descent_registered = nearest_evidence(evidence, start)
        handoff_reg = nearest_evidence(evidence, handoffs[0]) if handoffs else None
        confirmation_reg = nearest_evidence(evidence, confirmations[0]) if confirmations else None
        reminder_reg = nearest_evidence(evidence, reminder_time, reminder_target) if reminder_time is not None else None
        usable_count = sum(int(row.get("result_usable", 0)) for row in detail_list)
        endpoint_count = sum(row.get("window_event_relation") == "endpoint_touch_only" for row in detail_list)
        key_count = sum(row.get("window_event_relation") == "contains_key_observation" for row in detail_list)
        closure_rows.append({
            "video_id": "fall", "event_id": event["event_id"], "repeat": event["repeat"],
            "strategy": event["strategy"], "local_run_id": local_id,
            "label_start_s": event["label_start_s"], "label_end_s": event["label_end_s"],
            "first_descent_source_s": event.get("first_descent_s", ""),
            "first_descent_target_epochs": event.get("descent_target_epochs", ""),
            "first_descent_observation_registered_elapsed_s": (descent_registered or {}).get("agent_registered_elapsed_s", ""),
            "handoff_source_times_s": event.get("handoff_times_s", "[]"),
            "handoff_target_epochs": event.get("handoff_target_epochs", ""),
            "first_handoff_registered_elapsed_s": (handoff_reg or {}).get("agent_registered_elapsed_s", ""),
            "confirmation_source_times_s": event.get("confirmation_times_s", "[]"),
            "first_confirmation_registered_elapsed_s": (confirmation_reg or {}).get("agent_registered_elapsed_s", ""),
            "first_reminder_source_s": reminder_time if reminder_time is not None else "",
            "first_reminder_level": (reminder or {}).get("reminder_level", event.get("first_text_reminder_level", "")) if reminder else event.get("first_text_reminder_level", ""),
            "first_reminder_target": reminder_target,
            "reminder_observation_registered_elapsed_s": (reminder_reg or {}).get("agent_registered_elapsed_s", ""),
            "agent_plan_task_count": len(detail_list),
            "agent_windows_endpoint_only_count": endpoint_count,
            "agent_windows_contain_key_observation_count": key_count,
            "agent_tasks_producing_accepted_mock_result": usable_count,
            "agent_task_detail_ids": compact(task_ids),
            "agent_task_summary": compact([{
                "task_id": row["task_id"], "window": [row["source_window_start_s"], row["source_window_end_s"]],
                "relation": row["window_event_relation"], "task": row["db_status"], "result": row["result_status"],
                "probability": row["probability"], "probability_kind": row["probability_kind"],
                "returned_elapsed_s": row["result_return_elapsed_s"],
            } for row in detail_list]),
            "page_first_visible": "未记录（SQLite 不含前端渲染时刻）",
            "agent_source_semantics": "第四轮离线 Agent / provider=mock；synthetic_fixture 概率不是云端模型结果",
        })
    write_csv(out / "fixed-clip-event-closure.csv", closure_rows)
    write_csv(out / "agent-input-window-details.csv", task_rows)

    comparisons = []
    event_ids = sorted({row["event_id"] for row in source_rows})
    repeats = sorted({row["repeat"] for row in source_rows}, key=int)
    for event_id in event_ids:
        for repeat in repeats:
            a = by_pair.get((event_id, "A", repeat))
            d = by_pair.get((event_id, "D", repeat))
            if not a or not d:
                continue
            a_rows = evidence_by_run.get(a["run_id"], [])
            d_rows = evidence_by_run.get(d["run_id"], [])
            start, end = float(a["label_start_s"]), float(a["label_end_s"])
            a_rem = reminder_row(a_rows, start, end)
            d_rem = reminder_row(d_rows, start, end)
            a_t = number(a_rem.get("source_time_s")) if a_rem else None
            a_target = a_rem.get("target_epoch") if a_rem else None
            d_near = nearest_evidence(d_rows, a_t, a_target, tolerance=0.36) if a_t is not None else None
            if d_near is None and a_t is not None:
                candidates = [r for r in d_rows if start - EPS <= float(r["source_time_s"]) <= end + EPS
                             and abs(float(r["source_time_s"]) - a_t) <= 0.36]
                d_near = min(candidates, key=lambda r: abs(float(r["source_time_s"]) - a_t)) if candidates else None
            a_at = event_evidence_summary(a_rem)
            d_at = event_evidence_summary(d_near)
            differences = []
            for key in ("fall_state", "fall_reason_code", "fall_observed", "measured_descent_s",
                        "support_accepted", "support_kind"):
                av, dv = a_at.get({"target_epoch": "target", "fall_state": "state", "fall_reason_code": "reason",
                                   "fall_observed": "observed", "measured_descent_s": "descent_since",
                                   "support_accepted": "support_accepted", "support_kind": "support_kind"}[key]), d_at.get(
                    {"target_epoch": "target", "fall_state": "state", "fall_reason_code": "reason",
                     "fall_observed": "observed", "measured_descent_s": "descent_since",
                     "support_accepted": "support_accepted", "support_kind": "support_kind"}[key])
                if av != dv:
                    differences.append({"field": key, "A": av, "D_nearest": dv})
            outcome = "A_only" if a_rem and not d_rem else "D_only" if d_rem and not a_rem else "both" if a_rem and d_rem else "neither"
            comparisons.append({
                "event_id": event_id, "repeat": repeat, "label_start_s": a["label_start_s"], "label_end_s": a["label_end_s"],
                "reminder_comparison": outcome,
                "A_reminder_source_s": a_t if a_t is not None else "",
                "A_reminder_level": (a_rem or {}).get("reminder_level", ""),
                "A_target": a_target or "",
                "D_reminder_source_s": number(d_rem.get("source_time_s")) if d_rem else "",
                "D_reminder_level": (d_rem or {}).get("reminder_level", ""),
                "D_target": (d_rem or {}).get("target_epoch", ""),
                "D_nearest_at_A_reminder_source_s": (d_near or {}).get("source_time_s", ""),
                "D_nearest_target_epoch_at_A_reminder_time": (d_near or {}).get("target_epoch", ""),
                "cross_run_target_id_comparison": "run-local RGB epoch strings are not comparable; aligned by same frozen clip, annotation event, repeat and source-time neighborhood",
                "A_rule_visible_inputs": compact(a_at),
                "D_rule_visible_inputs_near_A_time": compact(d_at),
                "first_logged_input_differences": compact(differences),
                "first_rule_condition_verdict": "cannot isolate: moving_down, supported, posture_abnormal and camera_stable inputs are not persisted in fourth-round evidence rows",
                "timing_inference": ("source-time evidence differs, but moving_down/supported/posture_abnormal/camera_stable inputs are absent; cannot identify the first internal rule condition"
                                     if outcome == "A_only" else "same-target local rule inputs are not logged at the granularity needed to isolate the first condition"),
            })
    write_csv(out / "reminder-condition-comparison.csv", comparisons)

    # Normal sit: preserve only scalar evidence and the exact front-end rule.
    sit_rows = []
    for row in evidence_rows:
        if row.get("video_id") != "sit" or row.get("strategy") not in ("A", "D") or row.get("measured_descent_s") is None:
            continue
        sit_rows.append({key: row.get(key, "") for key in (
            "run_id", "video_id", "strategy", "repeat", "source_time_s", "target_epoch", "fall_state",
            "fall_reason_code", "fall_observed", "measured_descent_s", "reminder_level", "reminder_emitted",
            "support_accepted", "support_kind", "agent_task_id", "agent_schedule_reason")})
        sit_rows[-1]["page_render_rule"] = "renderFallReminder hides the text node when reminder is null; suspected state remains in the fall status card"
        sit_rows[-1]["ui_validation"] = "inferred from source + scalar log; no Safari playback of sit clip in this pass"
    write_csv(out / "normal-sit-descent-display.csv", sit_rows)
    db.close()


def build_historical_aliyun(out: Path):
    diagnostics = read_json(ALIYUN_DIAGNOSTICS)
    run_id = next((item.get("run_id") for item in diagnostics.get("video_agent_history", []) if item.get("run_id")), "")
    if not run_id:
        raise RuntimeError("Safari diagnostics contains no Agent run_id")
    local_start = datetime.fromisoformat(diagnostics["started_at"].replace("Z", "+00:00"))
    local_end = datetime.fromisoformat(diagnostics["ended_at"].replace("Z", "+00:00"))
    request_by_t = {round(float(r["source_time_s"]), 6): r for r in diagnostics.get("requests", [])}
    db = load_db(ALIYUN_DB)
    run = db.execute("SELECT * FROM agent_runs WHERE run_id=?", (run_id,)).fetchone()
    start_epoch = float(run["created_at"])
    rows = []
    query = ("SELECT t.*,r.completed_at,r.accepted,r.result_json,a.started_at,a.finished_at,a.status AS attempt_status,"
             "a.client_latency_ms,a.http_status,a.request_id,a.error_code "
             "FROM decision_tasks t LEFT JOIN decision_results r ON r.task_id=t.task_id "
             "LEFT JOIN decision_attempts a ON a.task_id=t.task_id AND a.attempt_no=r.attempt_no "
             "WHERE t.run_id=? ORDER BY t.source_time")
    for raw in db.execute(query, (run_id,)):
        task = dict(raw)
        result = json_value(task.get("result_json"), {})
        t = float(task["source_time"])
        request = request_by_t.get(round(t, 6), {})
        win = result.get("source_window") or {}
        result_status = result.get("status") or "missing"
        prob = number(result.get("fall_probability"))
        usable = bool(task.get("accepted") == 1 and result_status == "ready" and prob is not None
                      and result.get("probability_kind"))
        returned = number(task.get("completed_at"))
        attempt_started = number(task.get("started_at"))
        rows.append({
            "run_id": run_id, "task_id": task.get("task_id"), "provider": task.get("provider"), "source_time_s": t,
            "local_frame_captured_at": request.get("captured_at", ""),
            "local_inference_latency_ms": request.get("latency_ms", ""),
            "local_observation_status": request.get("status", "not_found"),
            "local_capture_wall_elapsed_s": round((datetime.fromisoformat(request["captured_at"].replace("Z", "+00:00")) - local_start).total_seconds(), 6) if request.get("captured_at") else "",
            "window_start_s": win.get("start_s", ""), "window_end_s": win.get("end_s", ""),
            "task_status": task.get("status"), "result_status": result_status, "result_accepted": task.get("accepted"),
            "result_usable": int(usable), "probability": prob if prob is not None else "",
            "probability_kind": result.get("probability_kind") or "", "probability_source": result.get("provider"),
            "task_created_at_local": local_iso(task.get("created_at")),
            "task_queue_started_at_local": local_iso(attempt_started),
            "result_returned_at_local": local_iso(returned),
            "result_return_wall_elapsed_s": round(returned - start_epoch, 6) if returned is not None else "",
            "task_queue_s": round(attempt_started - float(task["created_at"]), 6) if attempt_started is not None else "",
            "provider_execution_s": round(returned - attempt_started, 6) if returned is not None and attempt_started is not None else "",
            "http_status": task.get("http_status", ""), "request_id": task.get("request_id", ""),
            "reason_codes": compact(result.get("reason_codes", [])),
            "exact_page_first_visible_at": "未记录",
            "historical_review_at_49_2": int(float(win.get("start_s", 1e9)) <= 49.2 <= float(win.get("end_s", -1e9))),
            "review_semantics": "只证明事後拖动回看时已显示；不等价于实时播放时已显示",
        })
    db.close()
    write_csv(out / "historical-aliyun-safari-timeline.csv", rows)

    sample = next(s for s in diagnostics["samples"] if abs(float(s["t"]) - 49.2) <= EPS)
    request = request_by_t[49.2]
    # The captured wall timestamp plus measured inference latency estimates the local response registration.
    local_return_dt = datetime.fromisoformat(request["captured_at"].replace("Z", "+00:00"))
    local_return_dt = local_return_dt.fromtimestamp(local_return_dt.timestamp() + float(request["latency_ms"]) / 1000, timezone.utc)
    source_499 = next(row for row in rows if abs(float(row["source_time_s"]) - 49.9) <= EPS)
    summary = {
        "data_source": "runs/video-rolling-validation/safari-diagnostics.json + aliyun-final.sqlite3 + Safari screenshot observed in this session",
        "classification": "historical actual Aliyun run; no new online request in fifth round",
        "run_id": run_id,
        "provider": "aliyun",
        "duration_s": diagnostics["source"]["duration_s"],
        "local_samples": diagnostics["summary"]["total_frames"],
        "local_returned_samples": sum(r.get("status") == "returned" for r in diagnostics["requests"]),
        "actual_elapsed_s": diagnostics["video_timing"]["local_elapsed_ms"] / 1000,
        "start_local": local_start.astimezone(LOCAL_ZONE).isoformat(timespec="milliseconds"),
        "end_local": local_end.astimezone(LOCAL_ZONE).isoformat(timespec="milliseconds"),
        "49_2_local_source_captured_at": request["captured_at"],
        "49_2_local_inference_registered_at": local_return_dt.astimezone(LOCAL_ZONE).isoformat(timespec="milliseconds"),
        "49_2_local_inference_latency_ms": request["latency_ms"],
        "49_2_source_sample_fall_state": sample.get("fall", {}).get("state"),
        "49_2_source_sample_reminder": sample.get("fall_reminder", {}).get("emitted"),
        "49_2_rgb_target_epoch": sample.get("fall", {}).get("target_epoch"),
        "49_2_event_target_epoch": sample.get("fall", {}).get("event_target_epoch"),
        "49_2_pose_fall_state": sample.get("pose_fall", {}).get("state"),
        "49_9_trigger_task_id": next(row["task_id"] for row in rows if abs(float(row["source_time_s"]) - 49.9) <= EPS),
        "49_9_window": [source_499["window_start_s"], source_499["window_end_s"]],
        "49_9_result_status": source_499["result_status"],
        "49_9_probability": source_499["probability"],
        "49_9_probability_kind": source_499["probability_kind"],
        "49_9_trigger_at": source_499["task_created_at_local"],
        "49_9_result_return_at": source_499["result_returned_at_local"],
        "49_9_return_after_49_2_capture_s": round((datetime.fromisoformat(source_499["result_returned_at_local"]).timestamp() - datetime.fromisoformat(request["captured_at"].replace("Z", "+00:00")).timestamp()), 6),
        "49_9_result_was_visible_on_safari_postrun_seek": True,
        "49_9_exact_first_browser_display_time": "not persisted; not inferred from post-run review screenshot",
        "agent_tasks": len(rows),
        "accepted_ready_results": sum(int(row["result_usable"]) for row in rows),
        "unavailable_or_invalid": sum(row["result_status"] != "ready" for row in rows),
        "real_http_attempts": db_http_attempt_count(ALIYUN_DB, run_id),
    }
    (out / "historical-safari-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def db_http_attempt_count(path: Path, run_id: str) -> int:
    db = load_db(path)
    count = db.execute("SELECT COUNT(*) FROM decision_attempts a JOIN decision_tasks t ON t.task_id=a.task_id WHERE t.run_id=?", (run_id,)).fetchone()[0]
    db.close()
    return count


def build_mock_summary(out: Path):
    db_path = out / "safari-mock.sqlite3"
    if not db_path.exists():
        return {"status": "not_found"}
    db = load_db(db_path)
    runs = []
    for row in db.execute("SELECT * FROM agent_runs ORDER BY created_at"):
        run = dict(row)
        receipt = json_value(run.get("receipt_json"), {})
        counts = {r[0]: r[1] for r in db.execute("SELECT status,COUNT(*) FROM decision_tasks WHERE run_id=? GROUP BY status", (run["run_id"],))}
        latest = db.execute("SELECT MAX(source_time),COUNT(*) FROM decision_tasks WHERE run_id=?", (run["run_id"],)).fetchone()
        rows = db.execute("SELECT r.completed_at,r.result_json FROM decision_results r JOIN decision_tasks t ON t.task_id=r.task_id WHERE t.run_id=? ORDER BY r.completed_at", (run["run_id"],)).fetchall()
        results = [json_value(r["result_json"], {}) for r in rows]
        runs.append({
            "run_id": run["run_id"], "status": run["status"], "source_type": run["source_type"],
            "started_at_local": local_iso(run["created_at"]), "provider": receipt.get("provider_status", {}).get("provider"),
            "network_enabled": receipt.get("provider_status", {}).get("network_enabled"),
            "mock_synthetic_results": len([r for r in results if r.get("probability_kind") == "synthetic_fixture"]),
            "probability_kind": sorted({r.get("probability_kind") for r in results if r.get("probability_kind")}),
            "decision_task_count": int(latest[1]), "latest_source_time_s": latest[0], "task_status_counts": counts,
            "page_first_display_exact": "not persisted in this database",
        })
    db.close()
    output = {"database": str(db_path.relative_to(ROOT)), "network_enabled": False, "runs": runs,
              "ui_runtime_observation": "Safari local-file mock playback reached 00:57.7/96% by the +20 s poll, then showed analysis ended; source time 00:60.0 and mock window 00:54.0–00:56.5 were visible in the completion screen. Exact first render time was not exported.",
              "source_vs_wall_speed": "This is accelerated local-file processing, not a measured 1x live-camera session."}
    (out / "safari-mock-run-summary.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_event_tables(out)
    historical = build_historical_aliyun(out)
    mock = build_mock_summary(out)

    image_note = {
        "success_capture": {"view": "Safari historical Aliyun post-run review at source 00:49.2", "window": "00:47.2–00:49.7", "provider": "historical aliyun", "probability": 0.99, "file": "safari-success-historical-aliyun.jpeg", "capture_status": "saved from the Safari CUA screenshot cache; source view verified"},
        "gap_capture": {"view": "Safari historical Aliyun post-run review at source 00:07.8", "frame_status": "local evidence waiting confirmation", "agent_status": "此处暂无决策", "probability": None, "file": "safari-gap-historical-aliyun.jpeg", "capture_status": "saved from the Safari CUA screenshot cache; source view verified"},
        "additional_mock_capture": {"view": "Safari local-file mock completion at source 01:00.0", "window": "00:54.0–00:56.5", "probability": 0.86, "probability_kind": "synthetic_fixture", "file": "safari-mock-completion.png", "capture_status": "saved through native macOS screen capture; supplementary UI evidence only"},
        "notes": "The screenshots show post-run review and do not establish live first-display latency. The historical success result is actual Aliyun; the supplementary completion screenshot is synthetic mock only.",
    }
    (out / "safari-screenshot-capture-status.json").write_text(json.dumps(image_note, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    reminder_rows = read_csv(out / "reminder-condition-comparison.csv")
    reminder_counts = defaultdict(int)
    for row in reminder_rows:
        reminder_counts[row["reminder_comparison"]] += 1
    closure = read_csv(out / "fixed-clip-event-closure.csv")
    total = {"rows": len(closure), "events": len({r['event_id'] for r in closure}), "per_strategy_repeat_rows": len(closure) // 2}
    report = f"""# 第五轮闭环验收：视频观测 → Agent → Safari

## 执行边界与数据标记

本轮没有发起新的阿里云请求。固定片七段的 A/D 逐次表来自第四轮冻结的本地 RGB 证据、tracker 事件、Agent SQLite 和第四轮修订表；其中 D/A Agent 决策为 `provider=mock`，`synthetic_fixture` 概率只验证窗口、任务和页面链路，不能当作模型判断。实际云结果仅引用既有的 Safari/阿里云 run `{historical['run_id']}`。本轮另外在 Safari 本地视频入口执行了隔离 `mock` 回放，没有摄像头权限调用，也没有外网。

| 区域 | 已有证据 | 本轮观察 |
|---|---|---|
| A/D 固定片 | 第四轮三次重复；本地 mock Agent SQLite | {total['rows']} 行，{total['events']} 个事件 × A/D × 3 次重复；任务输入、窗口、状态、概率来源和返回时间逐条展开 |
| 历史 Aliyun | `video-rolling-validation/aliyun-final.sqlite3` + `safari-diagnostics.json` | {historical['agent_tasks']} 个真实任务，{historical['accepted_ready_results']} 个通过校验的可用结果，{historical['real_http_attempts']} 次 HTTP attempt |
| 本轮 Safari mock | 新建 `safari-mock.sqlite3`、隔离端口 8789 | {len(mock.get('runs', []))} 次本机 mock 文件运行；非 1 倍速实时摄像头验收 |

时间定义：事件源时间是视频 `t`；A/D 本地登记耗时来自第四轮 `agent_registered_elapsed_s`；Agent 入队/开始/返回时刻来自 SQLite wall clock；历史阿里云本地帧采集与本地推理完成时刻来自 Safari 诊断 `requests`。浏览器“首次将结果绘制到页面”的精确时间未由原数据库记录。本轮补入的 JS 钩子会将首个 DOM 展示时间放进页面内存态，但没有取得对应 JSON 导出，因此不填造具体时间。Safari 手动拖动后的回看可见时间与播放当时首次可见时间分开处理。

## 固定片逐事件闭环

详表见 [`fixed-clip-event-closure.csv`](fixed-clip-event-closure.csv) 和 [`agent-input-window-details.csv`](agent-input-window-details.csv)。交接时刻依据第四轮修订后的 `tracker-events.jsonl kind=handoff` 主记录；下降与提醒取 `rgb-evidence.jsonl`；确认按 tracker 确认时间。Agent 窗口只有同时列出来源区间、实际状态与结果；窗口端点碰到标签区间、窗口包住关键观测、任务产出可用结果三项不互相替代。

重复提醒对照统计：{dict(reminder_counts)}。A 有提醒而 D 没有的对照与同目标相邻观测见 [`reminder-condition-comparison.csv`](reminder-condition-comparison.csv)。原始日志保存了目标、跌倒状态、`fall_observed`、`measured_descent_s`、RGB 支撑结果和提醒结果，却没有保存提醒函数的四个直接布尔输入 `camera_stable / moving_down / supported / posture_abnormal`。因此可报告首个**已记录**不同字段和采样间隔，但不能把它冒充成首个规则布尔条件。

可核对的例子：

- `chair2 / A-r1` 在源时刻 49.1 首次提示（同目标下降计时从 48.9 开始）；D-r1 的首条下降/交接记录在 49.2。D 对齐到 49.1 的最近观测为 49.2，记为 `fall_state=confirmed`、`measured_descent_s=49.2`、`support_accepted=false`。不同运行的 `rgb-N` 是运行内 epoch，字符串不同不能单独视为换人。日志没保存 `camera_stable / moving_down / supported / posture_abnormal` 四个规则布尔量，所以能指出首个**已记录**差异和 0.1 秒源时差，不能断言内部首个规则条件。
- `bed2 / D-r1` 有 2 个与标注区间相交的 mock 计划窗口，但第四轮本地记录没有下降、交接、确认或提醒。两窗口实际输入均为 `event_state=normal`、`fall_target_epoch=null`、`geometry_transition=unknown`、`geometry_status=head_status=ready`、`identity_link=same_target`；分别有 26 帧（姿态有效率 0.941）和 25 帧（1.0）。都通过 mock schema 返回 synthetic fixture 0.86，但没有事件关键观测，不能把它们说成跌倒证据。
- 成功对照可看 `chair2 / A-r1`：源 48.9 下降与交接，49.1 提醒，49.9 确认；窗口任务带相应事件上下文且产生 accepted mock fixture。失败对照可看 `bed2 / D-r1`：虽有计划并返回 mock 结果，本地证据链没有下降/交接/确认/提醒。

正常起坐素材 `sit` 的 D-r1 和 D-r3 在 37.4 秒各记录一次局部下降、状态为 `suspected`，均无文字提醒；A 没有相同记录。前端代码只在 `reminder` 非空且跌倒未确认时显示文本，所以该情形的规则文字保持隐藏，跌倒状态卡仍可显示疑似状态。见 [`normal-sit-descent-display.csv`](normal-sit-descent-display.csv)。此处来自第四轮标量日志和前端显示规则；没有在本轮 Safari 中重新播放正常起坐片，不能把它描述成直接看到的 Safari 结果。

## Safari 本地文件与历史回看

Safari 本机隔离 mock 页面选入同一固定视频后串行处理。20 秒检查点显示源时间到 00:57.7（96%），稍后页面显示完成、601/601 采样，末端 mock 结果窗口为 00:54.0–00:56.5、`synthetic_fixture=0.86`。这次是本地文件加速处理，不能代表按 1 倍速释放的摄像头路径；确切首个 DOM 展示时间因页面导出未取回而标为未测。mock 数据见 [`safari-mock-run-summary.json`](safari-mock-run-summary.json)。

历史真实云记录中，源 49.2 的本地帧在 `{historical['49_2_local_source_captured_at']}` 采集；本地推理耗时 {historical['49_2_local_inference_latency_ms']} ms，响应在 `{historical['49_2_local_inference_registered_at']}` 登记。该帧的本地提醒为“请注意跌倒。”（level 2）；状态为 suspected，RGB 目标 `{historical['49_2_rgb_target_epoch']}`，事件归属目标 `{historical['49_2_event_target_epoch']}`。Agent 在源 49.9 触发窗口 47.2–49.7，任务 `{historical['49_9_trigger_task_id']}` 于 `{historical['49_9_result_return_at']}` 返回，结果 `ready`，未校准估计 0.99。它比 49.2 的本地观测响应晚约 {historical['49_9_return_after_49_2_capture_s']:.3f} 秒；该时刻后的本地视频采样已推进到约 54.0 秒。Safari 结束后拖回 49.2，页面能显示该历史窗口和概率。这是**事后回看**成功，不能计作用户在 49.2 当时已看到云结果。真实窗口逐条数据见 [`historical-aliyun-safari-timeline.csv`](historical-aliyun-safari-timeline.csv)。

## 截图证据

本轮通过 Safari 截取并检查了两张页面，文件已保存到本目录：

1. 成功：[历史阿里云回看截图](safari-success-historical-aliyun.jpeg)：位置 49.2，窗口 47.2–49.7，显示 99.0% 未校准估计。
2. 缺口：[历史回看空档截图](safari-gap-historical-aliyun.jpeg)：位置 7.8，画面已有“跌倒证据待确认”，Agent 显示“此处暂无决策”；最近一个结果窗口截至 5.1 秒，不适用于 7.8 秒。

另有一张 [Safari mock 完成页截图](safari-mock-completion.png)，只证明合成 mock 结果可在页面呈现，不代表真实模型判断。三张图都属于事后回看或完成态，不能证明用户在实时播放时已看到结果。

## 闭环结论

对关键样例 `chair2`，本地观测和文字提醒在 49.2 前已经出现；源 49.9 的云窗口直到 49.9 触发、约 8.96 秒后才返回，完成时本地画面已经推进到约 54 秒。事后回看能呈现这一结果，但实时首显精确时间未记录。对于这条历史真实云路径，连续演示的主要缺口发生在**任务调度/返回等待**，不是本地观测；对 `bed2 / D` 则先缺本地下降与交接证据。Safari 页面能在完成后的回看中展示有效结果，但页面首显时间仍未测，不能排除显示层的额外延迟。

## 复跑与审核点

```sh
.venv/bin/python scripts/build_closure_acceptance.py
```

该命令只读第四轮报告与 SQLite、既有 Safari 诊断和历史云数据库，生成本目录派生 CSV/JSON/Markdown；不推理、不发 HTTP、不修改旧实验产物。当前默认仍为串行 A。审核前仍需补齐：本轮 Safari `exportDiagnostics()` JSON（带页面首次展示钩子）和正常起坐片的 Safari 页面回放核验。没有新增云请求；如要在线复验，预算授权需在另一窗口单独处理。
"""
    (out / "report.md").write_text(report, encoding="utf-8")

    manifest = {
        "title": "Fifth-round closed-loop acceptance",
        "created_at": datetime.now(timezone.utc).astimezone(LOCAL_ZONE).isoformat(timespec="seconds"),
        "source_artifacts": [str(SOURCE.relative_to(ROOT)), str(REVISION.relative_to(ROOT)),
                             str(ALIYUN_DB.relative_to(ROOT)), str(ALIYUN_DIAGNOSTICS.relative_to(ROOT))],
        "new_cloud_requests": 0,
        "fixed_clip_closure_rows": total,
        "reminder_comparison_counts": dict(reminder_counts),
        "historical_aliyun_summary": historical,
        "mock_safari_summary": mock,
        "screenshot_files_saved": True,
        "exact_page_first_visible_times": "not measured; client in-memory fields were not exported",
        "default_strategy": "A serial; unchanged",
    }
    (out / "artifact-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    (out / "rerun-command.txt").write_text(".venv/bin/python scripts/build_closure_acceptance.py\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "event_rows": total, "agent_task_detail_rows": len(read_csv(out / "agent-input-window-details.csv")),
                      "reminder_comparisons": dict(reminder_counts), "historical_tasks": historical["agent_tasks"],
                      "historical_ready": historical["accepted_ready_results"], "mock_runs": len(mock.get("runs", []))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
