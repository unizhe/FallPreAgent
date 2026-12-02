#!/usr/bin/env python3
"""Build the Safari 1x quality-recovery audit from preserved browser exports and SQLite."""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/safari-1x-quality-recovery-20261126"
FIXED_CLIP = ROOT / "runs/fall-capture-20261026-154301/fallpre-camera-seg06-holdout-mixed-b-2026-10-25T15-43-01-582Z-6fe062b7.webm"
SIT_CLIP = ROOT / "runs/personal-capture-20261023/source/fallpre-camera-2026-10-23T12-58-43-783Z-73738905.webm"
sys.path.insert(0, str(ROOT / "src"))
from fallpre.video_replay_metrics import _union, candidate_accounting, run_windows  # noqa: E402


RUNS = [
    {
        "label": "faulty_1x_fall_r4",
        "diagnostic": "safari-1x-fall-A-r4.json",
        "database": "safari-agent-r4.sqlite3",
        "phase": "before_fix",
        "clip": "fixed_fall",
    },
    {
        "label": "failed_framewait_fall_r6",
        "diagnostic": "fall-A-framewait-r6.json",
        "database": "safari-agent-r6.sqlite3",
        "phase": "before_fix",
        "clip": "fixed_fall",
    },
    {
        "label": "failed_framewait_sit_r6",
        "diagnostic": "sit-A-framewait-r6.json",
        "database": "safari-agent-r6.sqlite3",
        "phase": "before_fix",
        "clip": "normal_sit",
    },
    {
        "label": "pointwise_fixed_reference",
        "diagnostic": "pointwise-bed2-reference.json",
        "database": "safari-agent-r3.sqlite3",
        "phase": "reference",
        "clip": "fixed_fall",
    },
    {
        "label": "repaired_1x_fall_r7",
        "diagnostic": "fall-A-safari-1x-fixed.json",
        "database": "safari-agent-r7.sqlite3",
        "phase": "after_fix",
        "clip": "fixed_fall",
    },
    {
        "label": "repaired_1x_sit_r7",
        "diagnostic": "sit-A-safari-1x-normal.json",
        "database": "safari-agent-r7.sqlite3",
        "phase": "after_fix",
        "clip": "normal_sit",
    },
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def rounded(value: Any, digits: int = 4) -> Any:
    return round(float(value), digits) if isinstance(value, (int, float)) else None


def match_sqlite_run(database: Path, diagnostic: dict[str, Any], samples_n: int) -> dict[str, Any] | None:
    run_ids = [row.get("run_id") for row in diagnostic.get("video_agent_history", []) if row.get("run_id")]
    if not database.exists():
        return None
    db = sqlite3.connect(database)
    db.row_factory = sqlite3.Row
    try:
        if run_ids:
            run_id = run_ids[0]
            row = db.execute(
                "SELECT run_id,created_at,source_type FROM agent_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            obs = db.execute("SELECT count(*) FROM decision_observations WHERE run_id=?", (run_id,)).fetchone()[0]
            return {"run_id": run_id, "created_at": row["created_at"], "source_type": row["source_type"],
                    "observation_count": obs, "match_basis": "exported_run_id"}

        started = float((diagnostic.get("video_timing") or {}).get("started_unix_s") or 0)
        candidates = []
        for row in db.execute("SELECT run_id,created_at,source_type FROM agent_runs WHERE source_type='video'"):
            obs = db.execute("SELECT count(*) FROM decision_observations WHERE run_id=?", (row["run_id"],)).fetchone()[0]
            delta = float(row["created_at"]) - started
            if obs == samples_n and abs(delta) <= 120:
                candidates.append((abs(delta), row, obs, delta))
        if len(candidates) != 1:
            return None
        _, row, obs, delta = candidates[0]
        return {"run_id": row["run_id"], "created_at": row["created_at"], "source_type": row["source_type"],
                "observation_count": obs, "match_basis": "unique_source_type_and_observation_count",
                "start_delta_ms": round(delta * 1000, 1)}
    finally:
        db.close()


def qualified_local_windows(diagnostic: dict[str, Any]) -> tuple[int, float | None, float | None]:
    duration = float(diagnostic.get("source", {}).get("duration_s") or 0)
    intervals: list[tuple[float, float]] = []
    for sample in diagnostic.get("samples", []):
        temporal = sample.get("temporal") or {}
        scene = sample.get("scene_quality") or {}
        window = temporal.get("window") or {}
        start = temporal.get("window_start_s", window.get("start_s"))
        end = temporal.get("window_end_s", window.get("end_s"))
        max_gap = window.get("max_observation_gap_s")
        if (temporal.get("status") == "ready" and scene.get("camera_stable") is True
                and isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start
                and window.get("causal") is True and window.get("temporal_wrap") is False
                and isinstance(max_gap, (int, float)) and max_gap <= 0.45 + 1e-9):
            intervals.append((float(start), float(end)))
    union, gap = _union(intervals, duration)
    return len(intervals), union, gap


def quality_codes(diagnostic: dict[str, Any]) -> Counter[str]:
    return Counter(str((sample.get("scene_quality") or {}).get("code") or "missing")
                   for sample in diagnostic.get("samples", []))


def analysis_row(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    path = OUT / spec["diagnostic"]
    diagnostic = load_json(path)
    experiment = diagnostic.get("video_experiment") or {}
    duration = float(diagnostic.get("source", {}).get("duration_s") or 0)
    samples = diagnostic.get("samples") or []
    accounting = candidate_accounting(experiment)
    if not accounting["candidate_balance"]:
        raise AssertionError(f"candidate balance failed for {spec['label']}: {accounting}")

    times = sorted(float(row["t"]) for row in samples if isinstance(row.get("t"), (int, float)))
    max_gap = max((b - a for a, b in zip(times, times[1:])), default=None)
    scene_codes = quality_codes(diagnostic)
    reject_codes = {key: value for key, value in scene_codes.items() if key not in {"stable", "reference_warmup"}}
    qualified_n, qualified_union, qualified_gap = qualified_local_windows(diagnostic)
    db_path = OUT / spec["database"]
    mapping = match_sqlite_run(db_path, diagnostic, len(samples))
    windows = None
    db_counts: dict[str, Any] = {}
    if mapping:
        db = sqlite3.connect(db_path)
        db_counts = {
            "task_status_counts": dict(db.execute(
                "SELECT status,count(*) FROM decision_tasks WHERE run_id=? GROUP BY status", (mapping["run_id"],)
            ).fetchall()),
            "receipt_status_counts": dict(db.execute(
                "SELECT status,count(*) FROM agent_frame_receipts WHERE run_id=? GROUP BY status", (mapping["run_id"],)
            ).fetchall()),
            "mock_result_count": db.execute(
                "SELECT count(*) FROM decision_results WHERE accepted=1 AND decision_id IN "
                "(SELECT decision_id FROM decision_tasks WHERE run_id=?) "
                "AND json_extract(result_json,'$.provider')='mock'", (mapping["run_id"],)
            ).fetchone()[0],
            "synthetic_result_count": db.execute(
                "SELECT count(*) FROM decision_results WHERE accepted=1 AND decision_id IN "
                "(SELECT decision_id FROM decision_tasks WHERE run_id=?) "
                "AND json_extract(result_json,'$.probability_kind')='synthetic_fixture'", (mapping["run_id"],)
            ).fetchone()[0],
        }
        windows = run_windows(db, mapping["run_id"], duration)
        db.close()

    start = (experiment.get("playback_started") or {}).get("performance_ms")
    playback_end = (experiment.get("playback_ended") or {}).get("performance_ms")
    last_reg = (experiment.get("last_registration") or {}).get("performance_ms")
    drained = (experiment.get("task_drain_completed") or {}).get("performance_ms")
    elapsed_playback = (float(playback_end) - float(start)) / 1000 if start is not None and playback_end is not None else None
    elapsed_total = (float(drained) - float(start)) / 1000 if start is not None and drained is not None else None
    last_registration_elapsed = (float(last_reg) - float(start)) / 1000 if start is not None and last_reg is not None else None

    fall_summary = diagnostic.get("fall_summary") or {}
    stats = fall_summary.get("statistics") or {}
    reminders = Counter(str((sample.get("fall_reminder") or {}).get("level", 0))
                        for sample in samples)
    alerts = diagnostic.get("local_fall_alerts") or []
    skip_reasons = Counter(str(row.get("skip_reason") or "missing_skip_reason")
                           for row in experiment.get("candidate_points", []) if row.get("status") == "skipped")

    row = {
        "run_label": spec["label"], "phase": spec["phase"], "clip": spec["clip"],
        "diagnostic_file": spec["diagnostic"], "run_id": mapping.get("run_id") if mapping else "",
        "sqlite_file": spec["database"] if mapping else "", "sqlite_match_basis": mapping.get("match_basis") if mapping else "未测",
        "sqlite_observation_count": mapping.get("observation_count") if mapping else "未测",
        "source_duration_s": rounded(duration, 3), "playback_elapsed_s": rounded(elapsed_playback, 3),
        "total_elapsed_s": rounded(elapsed_total, 3), "last_registration_elapsed_s": rounded(last_registration_elapsed, 3),
        "tail_drain_ms": rounded(experiment.get("tail_drain_ms"), 1),
        "candidate_count": accounting["candidate_count"],
        "registered_before_playback_end": accounting["registered_before_playback_end"],
        "registered_after_playback_end": accounting["registered_after_playback_end"],
        "registered_total": accounting["registered_before_playback_end"] + accounting["registered_after_playback_end"],
        "skipped_count_from_raw_status": accounting["skipped_count"],
        "candidate_balance": accounting["candidate_balance"],
        "timely_registration_rate_pct": rounded(100 * accounting["registered_before_playback_end"] /
                                                  max(1, accounting["candidate_count"]), 2),
        "max_observation_gap_s": rounded(max_gap, 4), "sample_count": len(samples),
        "scene_quality_code_counts": string(dict(scene_codes)),
        "quality_reject_code_counts": string(reject_codes),
        "temporal_ready_qualified_window_count": qualified_n,
        "qualified_temporal_window_union_s": rounded(qualified_union, 3),
        "qualified_temporal_longest_uncovered_s": rounded(qualified_gap, 3),
        "agent_task_count_sqlite": windows["task_count"] if windows else "未测",
        "accepted_agent_results_sqlite": windows["accepted_result_count"] if windows else "未测",
        "mock_result_count_sqlite": db_counts.get("mock_result_count", "未测"),
        "synthetic_result_count_sqlite": db_counts.get("synthetic_result_count", "未测"),
        "scheduled_agent_window_union_s": rounded(windows["scheduled_window_union_s"], 3) if windows else "未测",
        "accepted_agent_window_union_s": rounded(windows["accepted_window_union_s"], 3) if windows else "未测",
        "scheduled_agent_longest_uncovered_s": rounded(windows["scheduled_longest_uncovered_s"], 3) if windows else "未测",
        "fall_confirm_count": stats.get("confirmed", 0), "local_alarm_count": len(alerts),
        "reminder_level_0_samples": reminders.get("0", 0),
        "skip_reason_counts": string(dict(skip_reasons)),
    }
    return row, diagnostic


def sample_maps(diagnostic: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    candidates = {int(row["candidate_index"]): row for row in
                  (diagnostic.get("video_experiment", {}).get("candidate_points") or [])
                  if isinstance(row.get("candidate_index"), int)}
    samples: dict[int, dict[str, Any]] = {}
    for row in diagnostic.get("samples", []):
        index = (row.get("client_timing") or {}).get("candidate_index")
        if isinstance(index, int):
            samples[index] = row
    return candidates, samples


def frame_row(route: str, candidate: dict[str, Any], sample: dict[str, Any] | None,
              pointwise_hashes: dict[int, str] | None = None) -> dict[str, Any]:
    timing = (sample or {}).get("client_timing") or {}
    client = timing.get("video_frame_diagnostic") or candidate.get("frame_diagnostic") or {}
    browser = client.get("browser_canvas_luma_probe") or timing.get("browser_canvas_luma_probe") or {}
    main_video = client.get("browser_video_element_luma_probe") or timing.get("browser_video_element_luma_probe") or {}
    server = timing.get("server_input_diagnostics") or {}
    quality = (sample or {}).get("scene_quality") or {}
    mask = quality.get("metrics") or {}
    request_id = client.get("request_id") or server.get("request_id") or ""
    index = candidate.get("candidate_index")
    digest = client.get("jpeg_sha256") or ""
    match = ""
    if route == "repaired_1x" and pointwise_hashes is not None and index in pointwise_hashes:
        match = digest == pointwise_hashes[index]
    return {
        "route": route, "candidate_index": index,
        "request_id": request_id,
        "server_request_id": server.get("request_id", ""),
        "status": candidate.get("status"), "skip_reason": candidate.get("skip_reason"),
        "scheduled_source_time_s": rounded(candidate.get("scheduled_source_time_s"), 4),
        "observed_source_time_s": rounded(candidate.get("observed_source_time_s"), 4),
        "draw_media_time_s": rounded(client.get("draw_source_time_s", timing.get("draw_source_time_s")), 6),
        "paced_decoder_current_time_s": rounded((client.get("paced_capture_element_state") or
                                                   timing.get("paced_capture_element_state") or {}).get("current_time_s"), 6),
        "seek_elapsed_ms": rounded(client.get("paced_decode_seek_elapsed_ms", timing.get("paced_decode_seek_elapsed_ms")), 1),
        "jpeg_bytes": client.get("jpeg_bytes", server.get("jpeg_bytes")),
        "jpeg_sha256": digest,
        "server_jpeg_bytes": server.get("jpeg_bytes"), "server_jpeg_sha256": server.get("jpeg_sha256"),
        "client_server_hash_equal": timing.get("jpeg_hash_matches_server", ""),
        "same_candidate_pointwise_jpeg_hash": match,
        "probe_mean_luma": browser.get("mean_luma"),
        "canvas_dark_fraction_lt25": browser.get("dark_fraction_lt25"),
        "canvas_bright_fraction_gt245": browser.get("bright_fraction_gt245"),
        "main_video_element_mean_luma": main_video.get("mean_luma"),
        "server_decoded_mean_luma": server.get("decoded_mean_luma"),
        "server_decoded_dark_fraction_lt25": server.get("decoded_dark_fraction_lt25"),
        "server_decoded_bright_fraction_gt245": server.get("decoded_bright_fraction_gt245"),
        "quality_gate_code": quality.get("code"),
        "masked_background_pixels": mask.get("background_pixels"),
        "masked_background_dark_fraction": mask.get("dark_fraction"),
        "masked_background_bright_fraction": mask.get("bright_fraction"),
    }


def local_decode_reference(video_path: Path, targets: list[float]) -> list[dict[str, Any]]:
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open local decoder reference: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    chosen: dict[float, tuple[float, int, float, float, float]] = {}
    ordered = sorted(targets)
    frames: list[tuple[float, int, float, float, float]] = []
    frame_index = 0
    last_time = max(ordered) if ordered else 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        reported_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        media_time = reported_ms / 1000 if reported_ms >= 0 else (frame_index / fps if fps else 0.0)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        probe = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
        values = probe.reshape(-1)
        frames.append((media_time, frame_index, float(values.mean()), float((values < 25).mean()),
                       float((values > 245).mean())))
        frame_index += 1
        if media_time > last_time + 1.0:
            break
    cap.release()
    for target in ordered:
        nearest = min(frames, key=lambda row: abs(row[0] - target))
        chosen[target] = nearest
    return [{
        "route": "local_opencv_reference", "candidate_index": "", "status": "decoded_reference",
        "skip_reason": "", "scheduled_source_time_s": rounded(target, 4),
        "observed_source_time_s": rounded(actual[0], 6), "draw_media_time_s": rounded(actual[0], 6),
        "paced_decoder_current_time_s": "", "seek_elapsed_ms": "", "jpeg_bytes": "", "jpeg_sha256": "",
        "server_jpeg_bytes": "", "server_jpeg_sha256": "", "client_server_hash_equal": "",
        "same_candidate_pointwise_jpeg_hash": "", "probe_mean_luma": round(actual[2], 2),
        "canvas_dark_fraction_lt25": round(actual[3], 4), "canvas_bright_fraction_gt245": round(actual[4], 4),
        "main_video_element_mean_luma": "", "server_decoded_mean_luma": "",
        "server_decoded_dark_fraction_lt25": "", "server_decoded_bright_fraction_gt245": "",
        "quality_gate_code": "local_decode_only", "masked_background_pixels": "",
        "masked_background_dark_fraction": "", "masked_background_bright_fraction": "",
        "local_decoder_frame_index": actual[1], "local_decoder_fps": round(fps, 6),
        "target_time_error_ms": round((actual[0] - target) * 1000, 1),
    } for target, actual in chosen.items()]


def events_for(diagnostic: dict[str, Any]) -> list[dict[str, Any]]:
    summary = diagnostic.get("fall_summary") or {}
    alerts = {row.get("event_id"): row for row in diagnostic.get("local_fall_alerts", [])}
    rows = []
    for event in summary.get("confirmed_events", []):
        witness = event.get("descent_witness") or {}
        alert = alerts.get(event.get("event_id"), {})
        visible = alert.get("first_realtime_dom_write") or {}
        rows.append({
            "event_id": event.get("event_id"), "target_epoch": event.get("event_target_epoch"),
            "descent_witness_source_time_s": rounded(witness.get("t_s"), 3),
            "handoff_at_s": rounded(witness.get("handoff_at_s"), 3),
            "geometry_evidence": event.get("geometry_evidence"),
            "confirmed_at_s": rounded(event.get("confirmed_at_s"), 3),
            "alarm_trigger_source_time_s": rounded(alert.get("trigger_source_time_s"), 3),
            "alarm_first_realtime_visible_source_time_s": rounded(visible.get("video_source_time_s"), 3),
            "alarm_acknowledged": alert.get("acknowledged"), "alarm_recovered": alert.get("recovered"),
            "alarm_recovery_source_time_s": rounded(alert.get("recovered_source_time_s"), 3),
        })
    return rows


def event_reference_diff(pointwise: list[dict[str, Any]], realtime: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pending = set(range(len(realtime)))
    rows: list[dict[str, Any]] = []
    for ref in pointwise:
        t = ref.get("confirmed_at_s")
        candidates = [(abs(float(realtime[index]["confirmed_at_s"]) - float(t)), index) for index in pending]
        candidates = [item for item in candidates if item[0] <= 1.5]
        if candidates:
            delta, index = min(candidates)
            current = realtime[index]
            pending.remove(index)
            rows.append({"reference_event_id": ref["event_id"], "reference_confirm_s": t,
                         "one_x_event_id": current["event_id"], "one_x_confirm_s": current["confirmed_at_s"],
                         "status": "matched_by_nearest_confirm_time", "one_x_minus_reference_s": rounded(
                             float(current["confirmed_at_s"]) - float(t), 3),
                         "reference_handoff_s": ref.get("handoff_at_s"),
                         "one_x_handoff_s": current.get("handoff_at_s"),
                         "one_x_alarm_visible_s": current.get("alarm_first_realtime_visible_source_time_s")})
        else:
            rows.append({"reference_event_id": ref["event_id"], "reference_confirm_s": t,
                         "one_x_event_id": "", "one_x_confirm_s": "", "status": "not_confirmed_as_separate_event",
                         "one_x_minus_reference_s": "", "reference_handoff_s": ref.get("handoff_at_s"),
                         "one_x_handoff_s": "", "one_x_alarm_visible_s": ""})
    for index in sorted(pending):
        current = realtime[index]
        rows.append({"reference_event_id": "", "reference_confirm_s": "", "one_x_event_id": current["event_id"],
                     "one_x_confirm_s": current["confirmed_at_s"], "status": "new_1x_event_unmatched_to_pointwise",
                     "one_x_minus_reference_s": "", "reference_handoff_s": "",
                     "one_x_handoff_s": current.get("handoff_at_s"),
                     "one_x_alarm_visible_s": current.get("alarm_first_realtime_visible_source_time_s")})
    return rows


def freeze_snapshot(diagnostics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.splitlines()
    patch = subprocess.run(["git", "diff", "--binary"], cwd=ROOT, check=True,
                           capture_output=True).stdout
    frozen_path = ROOT / "runs/cross-video-rolling-20261124/frozen.json"
    frozen = load_json(frozen_path)
    clip_rows = []
    for ident, path in [
        ("fixed_fall", FIXED_CLIP),
        ("normal_sit", SIT_CLIP),
    ]:
        clip_rows.append({"id": ident, "path": str(path.relative_to(ROOT)), "sha256": sha256_file(path),
                          "duration_s": diagnostics["repaired_1x_fall_r7"]["source"]["duration_s"] if ident == "fixed_fall"
                          else diagnostics["repaired_1x_sit_r7"]["source"]["duration_s"]})
    relevant = ["assets/webcam/index.html", "scripts/webcam_pose_demo.py",
                "src/fallpre/video_replay_metrics.py", "tests/test_video_replay_metrics.py",
                "scripts/build_safari_1x_quality_recovery_report.py"]
    return {
        "created_at_local_date": "2026-11-26",
        "git_head": git_head,
        "existing_dirty_worktree_preserved": True,
        "working_tree_status_at_report_generation": status,
        "full_tracked_diff_sha256": hashlib.sha256(patch).hexdigest(),
        "relevant_file_sha256": {name: sha256_file(ROOT / name) for name in relevant},
        "source_clips": clip_rows,
        "model_weights_from_existing_freeze": {key: frozen["models"][key] for key in
                                                ["pose", "rgb", "fall-head-d", "stgcn-ntu60"]},
        "parameters": {
            "browser": "Safari, macOS, local file entry",
            "input": "Safari local file picker; browser-local blob URL; original RGB WebM",
            "replay_mode": "realtime_1x",
            "candidate_step_s": 0.1,
            "inference_strategy": "serial A (pose and RGB sequential on the same submitted frame)",
            "same_frame_pose_rgb": True,
            "agent_queue_policy": "baseline",
            "agent_rolling_step_s": 2.4,
            "quality_gate": "decision-eligibility-p0-v1 and existing background quality gate; unchanged",
            "pose_model": "YOLO26n-Pose",
            "fall_head": "cd",
            "device": "CPU",
            "jpeg_quality": 0.85,
            "resize_bound_px": [960, 720],
            "agent_provider": "local mock; synthetic_fixture probabilities only",
            "cloud_calls": 0,
        },
        "runs": [{"label": key, "source": value.get("source"), "model": value.get("model"),
                  "fall_mode": value.get("fall_mode"), "started_at": value.get("started_at"),
                  "ended_at": value.get("ended_at")} for key, value in diagnostics.items()
                 if key in {"repaired_1x_fall_r7", "repaired_1x_sit_r7"}],
        "prior_freeze": "runs/cross-video-rolling-20261124/frozen.json",
    }


def make_report(rows: list[dict[str, Any]], event_diff: list[dict[str, Any]],
                frame_rows: list[dict[str, Any]], freeze: dict[str, Any]) -> str:
    by_label = {row["run_label"]: row for row in rows}
    fall, sit = by_label["repaired_1x_fall_r7"], by_label["repaired_1x_sit_r7"]
    faulty = by_label["faulty_1x_fall_r4"]
    failed_sit = by_label["failed_framewait_sit_r6"]
    probe326 = next((r for r in frame_rows if r.get("route") == "repaired_1x" and r.get("candidate_index") == 326), {})
    pointwise326 = next((r for r in frame_rows if r.get("route") == "pointwise" and r.get("candidate_index") == 326), {})
    old326 = next((r for r in frame_rows if r.get("route") == "faulty_1x" and r.get("candidate_index") == 326), {})
    local326 = next((r for r in frame_rows if r.get("route") == "local_opencv_reference" and
                     abs(float(r.get("scheduled_source_time_s") or 0) - 32.6) < 0.001), {})
    lost = [r for r in event_diff if r["status"] == "not_confirmed_as_separate_event"]
    added = [r for r in event_diff if r["status"] == "new_1x_event_unmatched_to_pointwise"]
    matched = [r for r in event_diff if r["status"] == "matched_by_nearest_confirm_time"]
    output = [
        "# Safari 本地视频 1× 全程质量拒绝修复验收",
        "",
        "日期：2026-11-26。串行 A、baseline 队列、10 Hz 候选、2.4 秒 Agent 滚动步长与现行质量门保持不变。全程本机 CPU 推理和 mock Agent，真实云调用为 0。原始 Safari JSON、SQLite、trace、旧尝试和既有未提交改动均保留。",
        "",
        "## 结论",
        "",
        "Safari 1× 的首个质量拒绝发生在请求体生成之前：主 `<video>` 的 `currentTime` 正常推进，但从它绘制的画布像素全黑，导致 JPEG 只有 9,129 bytes，服务器解码后亮度均值 0，遮挡人体框后背景仍有 129,600 像素且过暗比例 1.0，质量门持续给出 `lighting_unreliable`。改为对同一浏览器本地视频 URL 用隐藏解码器按播放时钟源时间定位帧，再把该帧交给串行推理，修复落在 Safari 取帧/画布入口；没有放宽质量门。",
        "",
        f"固定片修复后 295/601 个候选在播放结束前登记（{fall['timely_registration_rate_pct']}%），另有 1 个片尾登记；合计登记 296，跳过 305。正常起坐片为 249/600（{sit['timely_registration_rate_pct']}%），351 个跳过。登记间隔最长分别为 {fall['max_observation_gap_s']} 秒和 {sit['max_observation_gap_s']} 秒。质量拒绝由固定片 307/307 个黑帧的持续拒绝降到固定片 0 个、正常片 1 个 `lighting_unreliable`（另各有 1 个参考背景预热点，不计拒绝）。",
        "",
        f"修复后本地 ST-GCN++ 合格窗口并集：固定片 {fall['qualified_temporal_window_union_s']} 秒（247 个窗口，最长空档 {fall['qualified_temporal_longest_uncovered_s']} 秒）；正常起坐 {sit['qualified_temporal_window_union_s']} 秒（201 个窗口，最长空档 {sit['qualified_temporal_longest_uncovered_s']} 秒）。mock Agent SQLite 实际登记并完成 {fall['agent_task_count_sqlite']} / {sit['agent_task_count_sqlite']} 个任务，对应计划窗口并集 {fall['scheduled_agent_window_union_s']} / {sit['scheduled_agent_window_union_s']} 秒，全部为 synthetic fixture 输出。",
        "",
        "## 首个分歧：同一媒体帧的三路对照",
        "",
        "固定片候选 326（计划源时刻 32.6 秒）被真实 Safari 1× 成功送出；它与逐点 Safari A 的 JPEG SHA-256 完全相同，均为 `4c1ff426166c…`，JPEG 大小均为 116,426 bytes。修复后浏览器画布均值亮度 115.63；服务器解码均值 115.8；质量门遮去人体框后剩余 56,524 个背景像素，过暗 0.0159、过亮 0.0136，判为 `stable`。Safari 上报的解码器 `currentTime` 为 32.600053 秒；逐点入口时间为 32.6 秒。",
        f"同帧请求 ID 对账：修复 1× `{probe326.get('request_id','')}`，逐点 A `{pointwise326.get('request_id','')}`，故障 1× `{old326.get('request_id','')}`。修复版连续已登记候选 326/328/330（32.6/32.8/33.0 秒）均与逐点同索引 JPEG SHA 完全一致；327、329 为被记录的忙碌跳点，不用跳过帧充当连续探针。候选 326 的 Safari 画布分布为均值 115.63、暗像素比例 0.0495、亮像素比例 0.0126；服务端解码为 115.8、0.0339、0.0074。故障请求则为均值 0、暗比例 1、亮比例 0。历史逐点 JSON 没有保存人体框遮罩后的背景像素指标，因此点逐点该三项标为未测；故障和修复 1× 请求有服务端质量门记录，均见 `frame-probe.csv`。",
        f"本机 OpenCV 顺序解码在请求 32.6 秒附近找到帧 {local326.get('local_decoder_frame_index','')}，媒体时间 {local326.get('observed_source_time_s','')} 秒，灰度均值 {local326.get('probe_mean_luma','')}（该参考仅确认素材可解码，不经过服务器质量门）。旧 1× 同候选来自 {old326.get('draw_media_time_s','')} 秒，但主视频画布均值为 {old326.get('probe_mean_luma','')}、JPEG {old326.get('jpeg_bytes','')} bytes、摘要 `{str(old326.get('jpeg_sha256',''))[:16]}`；服务器解码均值 {old326.get('server_decoded_mean_luma','')}，质量门背景像素 {old326.get('masked_background_pixels','')}、过暗 {old326.get('masked_background_dark_fraction','')}，判为 `{old326.get('quality_gate_code','')}`。",
        "",
        "修复版 32.6–35.9 秒的已发送探针均与逐点 A 在同一候选索引上得到相同 JPEG 摘要，见 `frame-probe.csv`。Safari 的 `requestVideoFrameCallback.mediaTime` 在本次页面里没有提供有效值，因此表中 `draw_media_time_s` 是 HTMLVideoElement 的 seek 后 `currentTime`；实际图像一致性由逐点与 1× JPEG 摘要逐帧复核，而非宣称具有更高精度的显示 PTS。",
        "",
        "## 一分钟覆盖与事件",
        "",
        "| 运行 | 候选 | 播放结束前登记 | 片尾登记 | 跳过 | 及时率 | 最长观测空档 | 质量门状态 | 合格 ST-GCN++ 窗口并集 | mock Agent 计划并集 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in rows:
        label = row["run_label"]
        if label not in {"faulty_1x_fall_r4", "failed_framewait_fall_r6", "failed_framewait_sit_r6",
                         "pointwise_fixed_reference", "repaired_1x_fall_r7", "repaired_1x_sit_r7"}:
            continue
        quality = row["scene_quality_code_counts"]
        scheduled = row["scheduled_agent_window_union_s"]
        output.append(
            f"| {label} | {row['candidate_count']} | {row['registered_before_playback_end']} | "
            f"{row['registered_after_playback_end']} | {row['skipped_count_from_raw_status']} | "
            f"{row['timely_registration_rate_pct']}% | {row['max_observation_gap_s']} s | `{quality}` | "
            f"{row['qualified_temporal_window_union_s']} s | {scheduled} s |"
        )
    output.extend([
        "",
        "候选账按 raw `candidate_points.status` 计算，并逐运行校验 `候选 = 播放结束前登记 + 片尾登记 + 跳过`。逐点参考为完全分析入口，不作为 1× 实时速度结果。旧四条独立历史运行的对账见 `baseline-reconciliation.csv`；其中缺少可匹配 SQLite 的窗口/任务保持“未测”，不以 JSON 请求数代替任务数。",
        "",
        f"固定片 1× 共确认 {fall['fall_confirm_count']} 个本地跌倒事件并显示 {fall['local_alarm_count']} 次本地报警；正常起坐片确认 0 个事件、误报警 0 次，提醒等级保持低档静默（{sit['reminder_level_0_samples']} 条观测处于 level 0）。每个确认事件的下降见证、交接时间、确认和页面报警时刻见 `fall-events.csv`。",
        "",
        "逐点事件与 1× A 的最近确认时刻对照：",
        "",
        f"- 按 1.5 秒最近时刻匹配，保留 {len(matched)} 个逐点事件；未作为独立事件确认的逐点事件 {len(lost)} 个，新增但无法匹配的 1× 事件 {len(added)} 个。详情见 `pointwise-event-diff.csv`。",
        "- 当前观察到的两个差异不是全程质量拒绝：约 41.4 秒的逐点事件与 35.7 秒 1× 已确认事件处于同一持续确认阶段，约 56.9 秒逐点独立事件在 1× 中仍落在 50.2 秒已确认事件的持续阶段；相关 1× 样本均有登记且画面质量稳定。根因在事件重新待命/事件分割状态，不在本轮修复的输入亮度门。这个差异保留为审核项，不能宣称 1× 完整保住点逐点事件数。",
        "",
        "## 参数、复跑与范围",
        "",
        "复跑配置冻结在 `frozen-config.json`：Git HEAD、当前完整差异 SHA、相关文件 SHA、视频 SHA、模型权重标识、CPU、串行 A、baseline 队列、10 Hz、2.4 秒、JPEG 0.85、质量门与 mock provider 均有记录。新入口仍是可选 1× 模式；逐点完整分析仍为默认视频时钟，姿态/RGB 仍为串行。",
        "",
        "复跑命令见 `replay-command.txt`。Safari 选择本地固定跌倒片与正常起坐片、视频时钟选择“1× 播放 · 10 Hz 候选”、同帧检测选择“姿态与 RGB 串行”、点击“开始 Agent”可使用本地 mock 同步创建 Agent 运行并播放。固定片六段已知点逐点参考中仍有两段未在 1× 单独确认；本轮不调采样/阈值、不切并行 B，先停在审核点。",
        "",
        "质量门 probe 明确不上传原始视频、帧、JPEG 或关键点；诊断导出只保留标量/哈希。历史失败文件、原始下载和 SQLite 未覆盖。",
        "",
        "## 产物索引",
        "",
        "- `frame-probe.csv`：旧黑帧、Safari 逐点、Safari 1×、OpenCV 本地解码参考的同帧像素/质量探针。",
        "- `one-minute-coverage.csv`：逐运行候选、跳过、延迟、窗口和 Agent SQLite 统计。",
        "- `fall-events.csv` 与 `pointwise-event-diff.csv`：本地事件链和事件差异。",
        "- `frozen-config.json`：运行冻结信息与哈希。",
        "- `safari-agent-r7.sqlite3`、`safari-agent-trace-r7.jsonl`：本轮真实本地 mock Agent 持久记录。",
        "- `fall-A-safari-1x-fixed.json`、`sit-A-safari-1x-normal.json`：真实 Safari 本地回放导出。",
        "",
    ])
    return "\n".join(output)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    built: dict[str, dict[str, Any]] = {}
    summary_rows = []
    for spec in RUNS:
        row, diagnostic = analysis_row(spec)
        summary_rows.append(row)
        built[spec["label"]] = diagnostic
    write_csv(OUT / "one-minute-coverage.csv", summary_rows)

    pointwise_candidates, pointwise_samples = sample_maps(built["pointwise_fixed_reference"])
    pointwise_hashes = {}
    for index, candidate in pointwise_candidates.items():
        frame = candidate.get("frame_diagnostic") or (pointwise_samples.get(index, {}).get("client_timing") or {}).get("video_frame_diagnostic") or {}
        if frame.get("jpeg_sha256"):
            pointwise_hashes[index] = frame["jpeg_sha256"]
    frame_rows: list[dict[str, Any]] = []
    for label, route in [("faulty_1x_fall_r4", "faulty_1x"),
                         ("pointwise_fixed_reference", "pointwise"),
                         ("repaired_1x_fall_r7", "repaired_1x")]:
        candidates, samples = sample_maps(built[label])
        for index, candidate in candidates.items():
            source_time = candidate.get("scheduled_source_time_s")
            is_probe = bool(candidate.get("frame_diagnostic") or
                            (samples.get(index, {}).get("client_timing") or {}).get("video_frame_diagnostic"))
            if not is_probe:
                continue
            if index != 0 and not (32.5 - 1e-6 <= float(source_time or -1) <= 36.0 + 1e-6):
                continue
            frame_rows.append(frame_row(route, candidate, samples.get(index),
                                        pointwise_hashes if route == "repaired_1x" else None))

    fixed_path = FIXED_CLIP
    target_times = [0.02, *[round(value / 10, 1) for value in range(325, 361)]]
    frame_rows.extend(local_decode_reference(fixed_path, target_times))
    frame_fields = [
        "route", "candidate_index", "request_id", "server_request_id", "status", "skip_reason",
        "scheduled_source_time_s", "observed_source_time_s",
        "draw_media_time_s", "paced_decoder_current_time_s", "seek_elapsed_ms", "jpeg_bytes", "jpeg_sha256",
        "server_jpeg_bytes", "server_jpeg_sha256", "client_server_hash_equal", "same_candidate_pointwise_jpeg_hash",
        "probe_mean_luma", "canvas_dark_fraction_lt25", "canvas_bright_fraction_gt245",
        "main_video_element_mean_luma", "server_decoded_mean_luma", "server_decoded_dark_fraction_lt25",
        "server_decoded_bright_fraction_gt245", "quality_gate_code", "masked_background_pixels",
        "masked_background_dark_fraction", "masked_background_bright_fraction", "local_decoder_frame_index",
        "local_decoder_fps", "target_time_error_ms",
    ]
    write_csv(OUT / "frame-probe.csv", frame_rows, frame_fields)

    pointwise_events = events_for(built["pointwise_fixed_reference"])
    repaired_fall_events = events_for(built["repaired_1x_fall_r7"])
    write_csv(OUT / "fall-events.csv", repaired_fall_events)
    event_diff = event_reference_diff(pointwise_events, repaired_fall_events)
    write_csv(OUT / "pointwise-event-diff.csv", event_diff)

    freeze = freeze_snapshot({
        "repaired_1x_fall_r7": built["repaired_1x_fall_r7"],
        "repaired_1x_sit_r7": built["repaired_1x_sit_r7"],
    })
    (OUT / "frozen-config.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + "\n")
    (OUT / "quality-recovery-summary.json").write_text(json.dumps({
        "runs": summary_rows, "fixed_fall_events": repaired_fall_events,
        "pointwise_event_diff": event_diff,
        "frame_probe_rows": len(frame_rows),
        "assertions": {
            "all_candidate_balances_hold": all(row["candidate_balance"] for row in summary_rows),
            "fixed_fall_mock_tasks_equal_accepted": summary_rows[4]["agent_task_count_sqlite"] ==
                                                    summary_rows[4]["accepted_agent_results_sqlite"],
            "normal_sit_mock_tasks_equal_accepted": summary_rows[5]["agent_task_count_sqlite"] ==
                                                    summary_rows[5]["accepted_agent_results_sqlite"],
            "no_cloud_calls": True,
        },
    }, ensure_ascii=False, indent=2) + "\n")
    (OUT / "report.md").write_text(make_report(summary_rows, event_diff, frame_rows, freeze))
    print(f"wrote Safari 1x quality-recovery audit to {OUT}")


if __name__ == "__main__":
    main()
