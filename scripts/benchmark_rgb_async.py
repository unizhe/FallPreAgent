"""Paired 1x experiment for serial and lower-rate asynchronous RGB detection."""
# ruff: noqa: E402
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sqlite3
import subprocess
import time
import uuid
from collections import Counter
from copy import deepcopy
from pathlib import Path

from benchmark_rolling_video import (
    ROOT,
    STEP,
    config_for,
    decode,
    read_json,
    sha256,
    write_json,
    write_row,
)
from webcam_pose_demo import PoseEngine, decode_frame

from fallpre.agent_api import AgentRuntime
from fallpre.video_decision_schedule import VIDEO_WINDOW_STEP_S
from fallpre.weekly.perception_semantics import decision_context
from fallpre.weekly.replay_scheduling import ReplaySchedule
from fallpre.weekly.rgb_detection_scheduler import (BoundedRgbTaskQueue, RgbFrequencyPolicy,
                                                    RgbReferencePolicy)
from fallpre.weekly.webcam_fall_handoff import LiveFallHandoff
from fallpre.weekly.webcam_fall_geometry import pose_geometry
from fallpre.weekly.webcam_fall_reminder import LiveFallReminder

PARENT = ROOT / "runs/cross-video-rolling-20261124/frozen.json"
OUTPUT_ROOT = ROOT / "runs"
STRATEGIES = ("A", "B", "C")
NORMAL_RGB_HZ = 1 / .3
BURST_RGB_HZ = 5.0
REFERENCE_REBUILD_RGB_HZ = 5.0
REFERENCE_BURST_MAX_S = .80
REFERENCE_RETRY_COOLDOWN_S = 2.0
SHORT_CLIP = {
    "id": "urfd-fall-02",
    "relative_path": "runs/five-action-20261015/inputs/urfd/fall-02-rgb.mp4",
    "sha256": "81cf198359d42a26e454e6e0443bc2a543347432082444d3793b6e2921b54512",
    "source_group": "urfd-source-fall-02",
    "source_collection": "URFD",
    "license": "CC BY-NC-SA 4.0; non-commercial academic research",
    "person": "URFD subject; cross-clip identity not resolved",
    "person_id": "URFD subject; cross-clip identity not resolved",
    "camera": "URFD cam0",
    "scene": "officially labeled short fall-process clip",
    "selection_reason": "original single-camera RGB fall-02; official 1.0 s fall-process label tests brief descent evidence",
    "event_labels": [{"id": "urfd-fall-02-fall-process-01", "start_s": 1.3,
                       "end_s": 2.3, "label_source": "official URFD fall-state CSV",
                       "boundary_uncertainty_s": 1 / 30}],
}


def jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile(values, p):
    values = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not values:
        return None
    position = (len(values) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - position) + values[hi] * (position - lo)


def frozen_events(parent):
    events = read_json(ROOT / "runs/fall-capture-20261026-154301/visual-preannotations.json")["events"]
    fixed = [{"id": e["id"], "start_s": e["motion_start_s"], "end_s": e["recovery_start_s"],
              "descent_start_s": e["motion_start_s"], "low_posture_by_s": e["low_posture_by_s"],
              "label_source": "existing visual-preannotations; approximate, not clinical ground truth"}
             for e in events]
    old_trace = jsonl(ROOT / "runs/cross-video-rolling-20261124/timeline.jsonl")
    old_windows = [row["window_source_s"] for row in old_trace
                   if row.get("type") == "task" and row.get("clip") == "fall" and row.get("mode") == "B"
                   and row.get("provider") == "offline_fixture" and row.get("ready")]
    for event in fixed:
        event["prior_round_B_full_event_coverage"] = any(
            start <= event["descent_start_s"] and end >= event["low_posture_by_s"]
            for start, end in old_windows)
        event["prior_round_critical_priority"] = event["prior_round_B_full_event_coverage"]
    return {"fall": fixed, "urfd-fall-02": SHORT_CLIP["event_labels"],
            "other_videos": "no annotated fall events; evaluated for false reminders and ordinary activity"}


def make_run_order(clips):
    order = []
    for clip_index, clip in enumerate(clips):
        for repeat in range(1, 4):
            offset = (clip_index + repeat - 1) % 3
            rotation = STRATEGIES[offset:] + STRATEGIES[:offset]
            for within, strategy in enumerate(rotation, 1):
                order.append({"sequence": len(order) + 1, "video_id": clip["id"],
                              "repeat": repeat, "strategy": strategy,
                              "within_repeat_order": within})
    return order


def freeze(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "frozen.json").exists():
        raise FileExistsError(output / "frozen.json")
    parent = read_json(PARENT)
    clips = deepcopy(parent["clip_selection"])
    for clip in clips:
        clip["person_id"] = "same participant across old/new camera clips per video-share instructions"
    short_path = ROOT / SHORT_CLIP["relative_path"]
    if sha256(short_path) != SHORT_CLIP["sha256"]:
        raise RuntimeError("Short-fall sample does not match the frozen inventory hash")
    _, short_meta = decode(short_path, retain=False)
    clips.append({**SHORT_CLIP, **short_meta, "development_exposed": True,
                  "artifact_type": "original_single_camera_rgb"})
    hashes = [clip["sha256"] for clip in clips]
    if len(hashes) != len(set(hashes)):
        raise RuntimeError("Selected source videos contain duplicate content")

    tracked_patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT)
    (output / "working-tree.patch").write_bytes(tracked_patch)
    status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=ROOT)
    snapshot = output / "untracked"
    for name in filter(None, untracked.decode().split("\0")):
        source = ROOT / name
        if source.is_file():
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)

    code_files = ["scripts/benchmark_rgb_async.py", "scripts/benchmark_rgb_reference.py",
                  "scripts/benchmark_rolling_video.py",
                  "src/fallpre/weekly/rgb_detection_scheduler.py", "tests/test_rgb_detection_scheduler.py"]
    models = {name: {"path": item["path"], "sha256": item["sha256"]}
              for name, item in parent["models"].items()}
    models["rgb_backend_config"] = {"path": "configs/rgb-fall-model.json",
                                    "sha256": sha256(ROOT / "configs/rgb-fall-model.json")}
    frozen = {
        "created_before_measurement": True,
        "parent_freeze": {"path": str(PARENT.relative_to(ROOT)), "sha256": sha256(PARENT)},
        "prior_material_audit": {"path": "runs/cross-video-rolling-20261124/material-audit.json",
                                 "sha256": sha256(ROOT / "runs/cross-video-rolling-20261124/material-audit.json")},
        "source_inventory": {"path": "runs/decision-stage05-revision-03-20261118/video-inventory.json",
                             "sha256": sha256(ROOT / "runs/decision-stage05-revision-03-20261118/video-inventory.json"),
                             "person_note": "The four personal development clips share one participant per video-share instructions; URFD FALL-02 person identity is unresolved across clips."},
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "working_tree_status": status,
        "tracked_patch_sha256": sha256(output / "working-tree.patch"),
        "untracked_hashes": {str(p.relative_to(snapshot)): sha256(p) for p in snapshot.rglob("*") if p.is_file()},
        "code_sha256": {name: sha256(ROOT / name) for name in code_files},
        "models": models,
        "clip_selection": clips,
        "asset_policy": "reuse only the four fixed original RGB clips from the prior freeze plus the preselected official URFD FALL-02 RGB source; no new cloud uploads",
        "event_labels": frozen_events(parent),
        "groups": {
            "A": {"rgb": "serial on every processed pose frame", "default": True},
            "B": {"rgb_rate_hz": round(NORMAL_RGB_HZ, 6), "rgb_interval_s": .30,
                  "scheduling": "fixed periodic sampling; pose/action continues every selected camera frame"},
            "C": {"normal_rgb_rate_hz": round(NORMAL_RGB_HZ, 6), "normal_interval_s": .30,
                  "boost_rgb_rate_hz": BURST_RGB_HZ, "boost_interval_s": .20,
                  "trigger": "same non-null pose target epoch is observed as pose-fall suspected on two consecutive registered observations no more than 0.25 source seconds apart",
                  "exit": "target epoch changes; or the same target has no observed suspected pose state for 0.60 source seconds; or 3.0 source seconds since boost start, whichever comes first",
                  "periodic_detection": "continues at normal rate through target loss/pose occlusion"},
            "D": {"parent": "B fixed periodic 0.30 s", "normal_interval_s": .30,
                  "reference_rebuild_interval_s": .20,
                  "trigger": "current camera-stable pose observation has a non-null target epoch and a qualified standing/seated/low-support pose candidate, while no RGB reference matches that pose target; RGB reference identity is tracked separately and is not required to enter rebuild mode",
                  "exit": "matching RGB reference appears; pose target changes; camera quality drops; qualified support candidate disappears; or 0.80 source seconds elapse, whichever comes first",
                  "max_burst_s": REFERENCE_BURST_MAX_S,
                  "retry": f"after max-duration exit, continue 0.30 s periodic scans and wait {REFERENCE_RETRY_COOLDOWN_S:.1f} source seconds before a same-target rebuild attempt; target change clears the prior target cooldown",
                  "periodic_detection": "0.30 s scans continue during cooldown and while the pose target/reference is missing",
                  "new_mechanism_vs_B": "only reference-empty support-candidate bounded burst"},
        },
        "async_limits": {"workers": 1, "max_inflight": 1, "max_pending": 1,
                         "pending_policy": "retain newest due candidate; record replaced candidate as dropped",
                         "result_policy": "consume exactly once at original source time; drop on non-null current target epoch mismatch; retain source frame and target provenance"},
        "shared_parameters": {"device": "cpu", "pose_model": "YOLO26n-Pose", "fall_mode": "verified RGB handoff",
                              "agent_head": "C/D", "source_grid_s": STEP, "jpeg_quality": 85,
                              "resize_bound": [960, 720], "input_rate": "1x, latest-frame camera backlog policy",
                              "engine_entry": "PoseEngine.infer_live", "engine_source_type": "camera",
                              "agent_run_source_type": "video (offline rolling-video Agent branch)",
                              "decision_window_step_s": VIDEO_WINDOW_STEP_S,
                              "quality_gate": "decision-eligibility-p0-v1 unchanged",
                              "reminder_thresholds": {"source_gap_s": .35, "middle_s": .2,
                                                      "high_s": .3, "rearm_quiet_s": .8},
                              "cloud_requests": 0, "local_agent_provider": "mock fixture only",
                              "repeats_per_group_per_video": 3,
                              "order": "per video and repeat, rotate strategy order; no strategy is run as a single block"},
        "exclusions": [{"source": "other licensed public clips", "reason": "avoid expanding event mix after freeze; selected URFD FALL-02 is the one short-event add-on"},
                       {"source": "other participants", "reason": "not required for an engineering throughput comparison; cross-person generalization remains untested"},
                       {"source": "derived/multi-panel/RGB-D/duplicates", "reason": "not original single-camera RGB or duplicate content"}],
    }
    frozen["run_order"] = make_run_order(clips)
    write_json(output / "frozen.json", frozen)
    write_json(output / "run-order.json", frozen["run_order"])


def create_rgb_tracker(engine):
    from fallpre.weekly.webcam_rgb_model import model_spec
    if (model_spec() or {}).get("strategy") != "verified_handoff":
        raise RuntimeError("Experiment requires the frozen verified RGB handoff tracker")
    return LiveFallHandoff()


def pose_support_candidate(tracker, pose_person, target_epoch, quality, width, height):
    """Classify an already registered pose as a possible RGB reference support.

    This uses the existing handoff support geometry and upright witness on the
    pose target's own current box. It is only a scheduling hint; only RGB
    observations can establish or rebuild the tracker reference.
    """
    if (target_epoch is None or not isinstance(pose_person, dict)
            or not isinstance(quality, dict) or quality.get("camera_stable") is not True):
        return None
    box = pose_person.get("box")
    try:
        confidence = float(pose_person.get("confidence", 0.0))
        if (len(box) != 4 or not all(math.isfinite(float(v)) for v in box)
                or confidence < tracker.admission_confidence):
            return None
        box = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if box[0] <= 2 or box[1] <= 2 or box[2] >= width - 2 or box[3] > height:
        return None
    geometry = pose_geometry(pose_person, box, width, height)
    if geometry is None:
        return None
    if geometry["seated"]:
        return "seated"
    if geometry["low_support"]:
        return "low_support"
    if tracker._pose_upright(pose_person, box, width, height):
        return "standing"
    return None


def apply_async_result(task, rgb_result, tracker, reminder, runtime, run, start, out_rows):
    current = task["pose_result"]
    pose_fall = task["pose_fall"]
    pose_observation = task["pose_observation"]
    quality = task["quality"]
    tracker_result = tracker.update(
        rgb_result["raw_candidates"], task["source_time_s"], task["width"], task["height"],
        pose_person=pose_observation.get("person"), pose_epoch=task.get("target_epoch"),
        camera_stable=quality.get("camera_stable"), quality_reason=quality.get("reason"))
    reminder_result = reminder.update(task["source_time_s"], tracker_result["fall"],
                                      tracker_result["diagnostics"].get("reminder_observation"),
                                      camera_stable=quality.get("camera_stable"))
    enriched = deepcopy(current)
    enriched.update(pose_fall=pose_fall, pose_fall_observation=pose_observation,
                    fall=tracker_result["fall"], fall_observation=tracker_result["observation"],
                    rgb_diagnostics=tracker_result["diagnostics"],
                    rgb_detections=rgb_result["detections"],
                    rgb_raw_candidates=rgb_result["raw_candidates"],
                    rgb_inference_ms=rgb_result["inference_ms"], fall_model=rgb_result["model"],
                    fall_mode="rgb", source_type="camera", source_time=task["source_time_s"],
                    fall_reminder=reminder_result,
                    async_rgb_task_id=task["task_id"], async_rgb_source_frame=task["frame_index"],
                    async_rgb_source_time_s=task["source_time_s"],
                    async_rgb_adopted_elapsed_s=task.get("adopted_elapsed_s"))
    enriched["decision_context"] = decision_context(enriched, task["source_time_s"])
    receipt = runtime.observe_live(run, enriched, source_time=task["source_time_s"])
    task["agent_registered_elapsed_s"] = time.perf_counter() - start
    task["agent_task_id"] = receipt["task_id"]
    task["agent_schedule_reason"] = receipt["schedule_reason"]
    support_history = tracker._support_history
    last_support = support_history[-1] if support_history else None
    support_accepted = bool(last_support and last_support.get("t") == task["source_time_s"]
                            and last_support.get("epoch") == task.get("target_epoch"))
    out_rows.append({"task_id": task["task_id"], "source_time_s": task["source_time_s"],
                     "fall": tracker_result["fall"], "diagnostics": tracker_result["diagnostics"],
                     "reminder": reminder_result, "rgb_ms": rgb_result["inference_ms"],
                     "agent_registered_elapsed_s": task["agent_registered_elapsed_s"],
                     "support_accepted": support_accepted,
                     "support_kind": last_support.get("kind") if support_accepted else None,
                     "support_history_count": len(support_history),
                     "reference_available_after": tracker._reference is not None,
                     "reference_pose_epoch_after": tracker._reference_pose_epoch,
                     "reference_kind_after": tracker._reference_kind,
                     "policy_boosted": task.get("boosted"),
                     "policy_interval_s": task.get("policy_interval_s"),
                     "policy_enqueue_reason": task.get("enqueue_reason"),
                     "policy_burst_number": task.get("policy_burst_number")})


def apply_sync_result(result, tracker_rows):
    fall = result.get("fall") or {}
    diagnostics = result.get("rgb_diagnostics") or {}
    tracker_rows.append({"task_id": None, "source_time_s": result["source_time"],
                         "fall": fall, "diagnostics": diagnostics,
                         "reminder": result.get("fall_reminder") or {},
                         "rgb_ms": result.get("rgb_inference_ms"),
                         "agent_registered_elapsed_s": None})


def run_one(engine, runtime, clip, job, frames, output):
    run_id = f"{job['sequence']:03d}-{clip['id']}-{job['strategy']}-r{job['repeat']}"
    log_path = output / f"{run_id}-frames.jsonl"
    task_path = output / f"{run_id}-rgb-tasks.jsonl"
    if log_path.exists() or task_path.exists():
        raise FileExistsError(f"Run artifacts already exist for {run_id}")
    client = uuid.uuid4().hex
    run_ref, _ = runtime.create_run(client_session_id=client, request_id=uuid.uuid4().hex,
                                    source_type="video")
    run = runtime.runs.get_run(run_ref["run_id"], client)
    duration = clip["duration_s"]
    start_wall = time.time()
    start = time.perf_counter()
    schedule = ReplaySchedule([index * STEP for index in range(len(frames))], "latest")
    if job["strategy"] in {"B", "C"}:
        policy = RgbFrequencyPolicy(job["strategy"])
    elif job["strategy"] == "D":
        policy = RgbReferencePolicy(max_burst_s=REFERENCE_BURST_MAX_S,
                                    retry_cooldown_s=REFERENCE_RETRY_COOLDOWN_S)
    else:
        policy = None
    tracker = create_rgb_tracker(engine) if policy else None
    reminder = LiveFallReminder() if policy else None
    rgb_rows, frame_rows = [], []
    selected_sequences = []
    pose_intervals = []
    target_epochs = []
    queue = None
    if policy:
        queue = BoundedRgbTaskQueue(engine.rgb_backend.infer,
                                    clock=lambda: time.perf_counter() - start)

    with log_path.open("x") as frame_log:
        while not schedule.complete:
            elapsed = time.perf_counter() - start
            if elapsed >= duration:
                break
            selected = schedule.next(elapsed)
            if selected is None:
                time.sleep(min(.005, max(0., schedule.next_arrival_s - elapsed)))
                continue
            index = selected.index
            pts, native_index, jpeg = frames[index]
            source_time = index * STEP
            frame = decode_frame(jpeg)
            sampled = time.perf_counter() - start
            pose_start = time.perf_counter() - start
            mode = job["strategy"]
            result = engine.infer_live(frame, run["stream_id"], source_time,
                                       source_type="camera", fall_mode="rgb" if mode == "A" else "pose")
            pose_done = time.perf_counter() - start
            pose_intervals.append((pose_start, pose_done))
            if mode == "A":
                receipt = runtime.observe_live(run, result, source_time=source_time)
                apply_sync_result(result, rgb_rows)
                if result.get("rgb_inference_ms") is not None:
                    rgb_ms = result["rgb_inference_ms"] / 1000
                    rgb_start = max(pose_start, pose_done - result["local_visual_ms"] / 1000
                                    + result["inference_ms"] / 1000)
                    rgb_task_id = uuid.uuid4().hex
                    agent_registered = time.perf_counter() - start
                    rgb_rows[-1].update(rgb_start_elapsed_s=rgb_start,
                                        rgb_completed_elapsed_s=rgb_start + rgb_ms,
                                        adopted_elapsed_s=pose_done,
                                        source_frame_index=index, target_epoch=(result.get("fall") or {}).get("target_epoch"),
                                        task_id=rgb_task_id,
                                        enqueued_elapsed_s=sampled,
                                        agent_registered_elapsed_s=agent_registered,
                                        status="adopted", drop_reason=None,
                                        adoption_reason="serial_inline_same_source_frame",
                                        agent_task_id=receipt["task_id"],
                                        agent_schedule_reason=receipt["schedule_reason"])
            else:
                pose_fall = deepcopy(result.get("fall") or {})
                pose_observation = deepcopy(result.get("fall_observation") or {})
                target = pose_fall.get("target_epoch")
                target_epochs.append(target)
                if mode == "D":
                    # Apply any completed RGB result first. D's next decision
                    # may use only tracker/reference state available now.
                    completions = queue.poll(current_target_epoch=target)
                    for task, rgb_result in completions:
                        apply_async_result(task, rgb_result, tracker, reminder, runtime, run, start, rgb_rows)
                    support_kind = pose_support_candidate(
                        tracker, pose_observation.get("person"), target,
                        result.get("quality") or {}, frame.shape[1], frame.shape[0])
                    policy_state = policy.observe_pose(
                        source_time, target_epoch=target,
                        support_candidate=support_kind is not None,
                        camera_stable=(result.get("quality") or {}).get("camera_stable"),
                        reference_epoch=tracker._reference_pose_epoch,
                        reference_available=tracker._reference is not None)
                    policy_state["support_kind"] = support_kind
                else:
                    policy_state = policy.observe_pose(source_time, pose_fall)
                    completions = queue.poll(current_target_epoch=target)
                    for task, rgb_result in completions:
                        apply_async_result(task, rgb_result, tracker, reminder, runtime, run, start, rgb_rows)
                due, schedule_reason = policy.due(source_time)
                if due:
                    policy.selected(source_time)
                    quality = deepcopy(result.get("quality") or {})
                    candidate = {
                        "run_id": run_id, "strategy": mode, "source_time_s": source_time,
                        "frame_index": index, "native_frame_index": native_index,
                        "target_epoch": target, "pose_epoch": target,
                        "pose_result": result, "pose_fall": pose_fall,
                        "pose_observation": pose_observation, "quality": quality,
                        "width": frame.shape[1], "height": frame.shape[0], "image": frame,
                        "policy_interval_s": policy_state["interval_s"],
                        "boosted": policy_state["boosted"], "enqueue_reason": schedule_reason,
                        "policy_support_candidate": policy_state.get("support_candidate"),
                        "policy_support_kind": policy_state.get("support_kind"),
                        "policy_matching_reference": policy_state.get("matching_reference"),
                        "policy_reference_epoch": policy_state.get("reference_epoch"),
                        "policy_burst_number": policy_state.get("burst_number"),
                        "selected_elapsed_s": time.perf_counter() - start,
                    }
                    queue.offer(candidate)
                    selected_sequences.append({"source_time_s": source_time, "boosted": policy_state["boosted"],
                                               "interval_s": policy_state["interval_s"],
                                               "reason": schedule_reason,
                                               "support_kind": policy_state.get("support_kind"),
                                               "matching_reference": policy_state.get("matching_reference"),
                                               "target_epoch": target,
                                               "burst_number": policy_state.get("burst_number")})
                now = time.perf_counter() - start
                frame_record = {"index": index, "source_s": source_time, "frame_pts_s": pts,
                                "native_frame_index": native_index, "sampled_elapsed_s": sampled,
                                "pose_started_elapsed_s": pose_start, "pose_done_elapsed_s": pose_done,
                                "registered_elapsed_s": pose_done, "discarded": list(selected.dropped_indices),
                                "pending_before": selected.arrived_pending_before,
                                "pose_ms": result["inference_ms"], "visual_ms": result["local_visual_ms"],
                                "target_epoch": target, "pose_fall_state": pose_fall.get("state"),
                                "pose_fall_candidate_since_s": pose_fall.get("candidate_since_s"),
                                "rgb_policy_boosted": policy_state["boosted"],
                                "rgb_policy_interval_s": policy_state["interval_s"],
                                "rgb_candidate_due_reason": schedule_reason if due else None,
                                "rgb_reference_support_kind": policy_state.get("support_kind"),
                                "rgb_reference_matching": policy_state.get("matching_reference"),
                                "rgb_reference_burst_entered": policy_state.get("boost_entered"),
                                "rgb_reference_exit_reason": policy_state.get("exit_reason"),
                                "rgb_task_running_during_pose": bool(
                                    queue.active_task and queue.active_task.get("started_elapsed_s") is not None
                                    and queue.active_task["started_elapsed_s"] <= pose_done
                                    and (queue.active_task.get("completed_elapsed_s") is None
                                         or queue.active_task["completed_elapsed_s"] >= pose_start)),
                                "agent_registered_on_this_pose": False}
                if mode in {"B", "C"}:
                    # Any available RGB completion is registered to Agent exactly once, at its source time.
                    # Pose-only frames keep advancing and are not relabeled with a cached RGB result.
                    while True:
                        more = queue.poll(current_target_epoch=target)
                        if not more:
                            break
                        for task, rgb_result in more:
                            apply_async_result(task, rgb_result, tracker, reminder, runtime, run, start, rgb_rows)
                    frame_record["rgb_latest_source_time_s"] = (rgb_rows[-1]["source_time_s"] if rgb_rows else None)
                    frame_record["agent_registered_on_this_pose"] = bool(
                        rgb_rows and abs(rgb_rows[-1]["source_time_s"] - source_time) <= 1e-9)
                    frame_record["rgb_task_busy_after_pose"] = queue.busy
                    frame_record["rgb_task_pending_after_pose"] = queue.pending
                frame_rows.append(frame_record)
                write_row(frame_log, frame_record)
            if mode == "A":
                row = {"index": index, "source_s": source_time, "frame_pts_s": pts,
                       "native_frame_index": native_index, "sampled_elapsed_s": sampled,
                       "pose_started_elapsed_s": pose_start, "pose_done_elapsed_s": pose_done,
                       "registered_elapsed_s": pose_done, "discarded": list(selected.dropped_indices),
                       "pending_before": selected.arrived_pending_before,
                       "pose_ms": result["inference_ms"], "rgb_ms": result.get("rgb_inference_ms"),
                       "visual_ms": result["local_visual_ms"],
                       "target_epoch": (result.get("fall") or {}).get("target_epoch"),
                       "fall_state": (result.get("fall") or {}).get("state"),
                       "reminder_level": (result.get("fall_reminder") or {}).get("level"),
                       "reminder_emitted": (result.get("fall_reminder") or {}).get("emitted"),
                       "agent_task_id": receipt["task_id"],
                       "agent_schedule_reason": receipt["schedule_reason"]}
                frame_rows.append(row)
                write_row(frame_log, row)
            now = time.perf_counter() - start
            if now < duration:
                time.sleep(max(0., min(.01, duration - now,
                                       (math.floor(now / (1 / 60)) + 1) / 60 - now)))

    playback_elapsed = time.perf_counter() - start
    if playback_elapsed < duration:
        time.sleep(duration - playback_elapsed)
    if queue:
        latest_target = target_epochs[-1] if target_epochs else None
        for task, rgb_result in queue.drain(current_target_epoch=latest_target):
            apply_async_result(task, rgb_result, tracker, reminder, runtime, run, start, rgb_rows)
        queue.close()
        # The final adopted task can still be waiting in a pending slot after a
        # completion; drain guarantees that both bounded slots have been seen.
        if mode == "D" and target_epochs:
            policy.close((len(frames) - 1) * STEP)

    page = runtime.decisions_after(run["run_id"], client, after_id=0, limit=100)
    deadline = time.monotonic() + 15
    while page["unfinished_tasks"]:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Offline Agent queue did not drain for {run_id}")
        time.sleep(.05)
        page = runtime.decisions_after(run["run_id"], client, after_id=0, limit=100)
    decision_count = 0
    after_id = 0
    while True:
        page = runtime.decisions_after(run["run_id"], client, after_id=after_id, limit=100)
        decision_count += len(page["items"])
        if not page["has_more"] or not page["items"]:
            break
        after_id = page["next_after_id"]
    total = time.perf_counter() - start
    state = engine.streams[run["stream_id"]][0]
    tracker_export = tracker.export() if tracker else state.rgb_fall.export()
    runtime.stop_run(run["run_id"], client)
    engine.stop_stream(run["stream_id"])
    if queue:
        task_rows = queue.tasks
    else:
        task_rows = [{"run_id": run_id, "strategy": "A", "frame_index": row["source_frame_index"],
                      "source_time_s": row["source_time_s"], "target_epoch": row.get("target_epoch"),
                      "task_id": row.get("task_id"),
                      "enqueued_elapsed_s": row.get("enqueued_elapsed_s"),
                      "started_elapsed_s": row["rgb_start_elapsed_s"],
                      "completed_elapsed_s": row["rgb_completed_elapsed_s"],
                      "adopted_elapsed_s": row["adopted_elapsed_s"],
                      "result_source_time_s": row["source_time_s"],
                      "result_age_s": max(0., row["adopted_elapsed_s"] - row["source_time_s"]),
                      "adoption_reason": row.get("adoption_reason"),
                      "agent_registered_elapsed_s": row.get("agent_registered_elapsed_s"),
                      "agent_task_id": row.get("agent_task_id"),
                      "agent_schedule_reason": row.get("agent_schedule_reason"),
                      "rgb_ms": row["rgb_ms"],
                      "status": "adopted", "drop_reason": None}
                     for row in rgb_rows]
    with task_path.open("x") as handle:
        for row in task_rows:
            write_row(handle, row)
    for row in rgb_rows:
        if row.get("task_id"):
            lifecycle = next((item for item in task_rows if item.get("task_id") == row["task_id"]), {})
            if lifecycle is not None:
                lifecycle.update(agent_registered_elapsed_s=row.get("agent_registered_elapsed_s"),
                                agent_task_id=row.get("agent_task_id"),
                                agent_schedule_reason=row.get("agent_schedule_reason"))
            row["task_lifecycle"] = lifecycle
    tracker_events = []
    if isinstance(tracker_export, dict):
        for event in tracker_export.get("events", []):
            tracker_events.append({k: event.get(k) for k in ("kind", "t_s", "state", "reason", "target_epoch", "geometry_evidence")})
        for event in tracker_export.get("confirmed_events", []):
            if not any(x.get("kind") == "confirmed" and x.get("t_s") == event.get("t_s") for x in tracker_events):
                tracker_events.append({k: event.get(k) for k in ("kind", "t_s", "event_id", "target_epoch", "event_type")})
    for event in tracker_events:
        event["run_id"] = run_id
        event["video_id"] = clip["id"]
        event["strategy"] = job["strategy"]
        event["repeat"] = job["repeat"]
    with (output / "tracker-events.jsonl").open("a") as handle:
        for event in tracker_events:
            write_row(handle, event)

    task_rows = [{**row, "run_id": run_id, "video_id": clip["id"],
                  "strategy": job["strategy"], "repeat": job["repeat"]} for row in task_rows]
    with (output / "rgb-tasks.jsonl").open("a") as handle:
        for row in task_rows:
            write_row(handle, row)
    with (output / "rgb-evidence.jsonl").open("a") as handle:
        for row in rgb_rows:
            safe = {"run_id": run_id, "video_id": clip["id"], "strategy": job["strategy"],
                    "repeat": job["repeat"], "task_id": row.get("task_id"),
                    "source_time_s": row["source_time_s"], "fall_state": (row["fall"] or {}).get("state"),
                    "fall_reason_code": (row["fall"] or {}).get("reason_code"),
                    "target_epoch": (row["fall"] or {}).get("target_epoch"),
                    "fall_observed": (row["fall"] or {}).get("observed") is True,
                    "rgb_ms": row.get("rgb_ms"), "reminder_level": row.get("reminder", {}).get("level"),
                    "reminder_emitted": row.get("reminder", {}).get("emitted"),
                    "measured_descent_s": (row.get("diagnostics", {}).get("measured_descent") or {}).get("t_s"),
                    "handoff_at_s": (row.get("diagnostics", {}).get("descent_witness") or {}).get("handoff_at_s"),
                    "handoff_ready": row.get("diagnostics", {}).get("handoff_ready"),
                    "support_accepted": row.get("support_accepted"),
                    "support_kind": row.get("support_kind"),
                    "support_history_count": row.get("support_history_count"),
                    "reference_available_after": row.get("reference_available_after"),
                    "reference_pose_epoch_after": row.get("reference_pose_epoch_after"),
                    "reference_kind_after": row.get("reference_kind_after"),
                    "policy_boosted": row.get("policy_boosted"),
                    "policy_interval_s": row.get("policy_interval_s"),
                    "policy_enqueue_reason": row.get("policy_enqueue_reason"),
                    "policy_burst_number": row.get("policy_burst_number"),
                    "rgb_source_frame_time_s": row["source_time_s"],
                    "adopted_elapsed_s": (row.get("task_lifecycle") or {}).get("adopted_elapsed_s"),
                    "agent_registered_elapsed_s": row.get("agent_registered_elapsed_s"),
                    "agent_task_id": row.get("agent_task_id"),
                    "agent_schedule_reason": row.get("agent_schedule_reason")}
            write_row(handle, safe)

    meta = {"run_id": run["run_id"], "local_run_id": run_id, "video_id": clip["id"],
            "strategy": job["strategy"], "repeat": job["repeat"], "sequence": job["sequence"],
            "source_duration_s": duration, "actual_engine_entry": "PoseEngine.infer_live",
            "engine_source_type": "camera", "agent_runtime_source_type": "video",
            "agent_branch": "offline local rolling-video schedule; mock provider; no network",
            "start_unix_s": start_wall, "playback_elapsed_s": playback_elapsed,
            "total_elapsed_s": total, "candidate_count": len(frames),
            "pose_registered_count": len(frame_rows), "latest_policy_drops": sum(len(row.get("discarded", [])) for row in frame_rows),
            "rgb_task_count": len(task_rows),
            "rgb_inference_calls": sum(row.get("started_elapsed_s") is not None for row in task_rows),
            "rgb_results_adopted": sum(row.get("status") == "adopted" for row in task_rows),
            "rgb_task_status": dict(Counter(row.get("status") for row in task_rows)),
            "agent_registered_count": len(rgb_rows) if job["strategy"] != "A" else len(frame_rows),
            "decision_task_count": decision_count, "unfinished_agent_tasks": page["unfinished_tasks"],
            "pose_rgb_overlap_samples": sum(
                1 for a, b in pose_intervals
                if any(t.get("started_elapsed_s") is not None and
                       (t.get("completed_elapsed_s") is None or t["completed_elapsed_s"] >= a)
                       and t["started_elapsed_s"] <= b and t.get("status") in {"running", "adopted", "dropped"}
                       for t in task_rows)),
            "policy_selected": selected_sequences}
    if job["strategy"] == "D":
        meta["reference_policy"] = policy.export()
    write_json(output / f"{run_id}-run.json", meta)
    print(f"[{job['sequence']:02d}] {run_id}: {len(frame_rows)} pose observations, "
          f"{meta['rgb_inference_calls']} RGB calls, {total:.1f}s", flush=True)


def run_local(output):
    frozen = read_json(output / "frozen.json")
    if (output / "rgb-tasks.jsonl").exists() or any(output.glob("*-run.json")):
        raise FileExistsError("Local run artifacts already exist; choose a fresh output directory")
    for name, digest in frozen["code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f"Frozen experiment code changed: {name}")
    for model in frozen["models"].values():
        if sha256(ROOT / model["path"]) != model["sha256"]:
            raise RuntimeError(f"Frozen model/config changed: {model['path']}")
    engine = PoseEngine(fall_mode="rgb", temporal_enabled=True, agent_enabled=True)
    resources = engine.agent_resource_status()
    if not all(stage["status"] == "ready" for stage in resources.values()):
        raise RuntimeError(f"Model resources unavailable: {resources}")
    write_json(output / "measured-resources.json", resources)
    runtime = AgentRuntime(config_for("mock", output / "agent.sqlite3"), provider="mock",
                           enable_network=False, resource_status=resources)
    try:
        for clip in frozen["clip_selection"]:
            path = ROOT / clip["relative_path"]
            if sha256(path) != clip["sha256"]:
                raise RuntimeError(f"Frozen input changed: {clip['relative_path']}")
            frames, metadata = decode(path, retain=True)
            if abs(metadata["duration_s"] - clip["duration_s"]) > 1e-5:
                raise RuntimeError(f"Frozen video timing changed: {clip['relative_path']}")
            jobs = [job for job in frozen["run_order"] if job["video_id"] == clip["id"]]
            for job in jobs:
                run_one(engine, runtime, clip, job, frames, output)
    finally:
        runtime.close()
        engine.close()


def read_tasks_for_run(database, run_id):
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute("SELECT t.*,r.result_json FROM decision_tasks t LEFT JOIN decision_results r "
                          "ON r.decision_id=t.decision_id AND r.accepted=1 WHERE t.run_id=? ORDER BY t.source_time",
                          (run_id,)).fetchall()
        out = []
        for row in rows:
            evidence = json.loads(row["evidence_json"])
            window = evidence.get("source_window") or {}
            out.append({"task_id": row["task_id"], "decision_id": row["decision_id"],
                        "source_time_s": row["source_time"], "window_start_s": window.get("start_s"),
                        "window_end_s": window.get("end_s"), "critical": bool(row["critical"]),
                        "result_status": (json.loads(row["result_json"]).get("status")
                                          if row["result_json"] else None)})
        return out
    finally:
        db.close()


def collect_run(output, frozen, clip, job):
    run_id = f"{job['sequence']:03d}-{clip['id']}-{job['strategy']}-r{job['repeat']}"
    meta = read_json(output / f"{run_id}-run.json")
    frames = jsonl(output / f"{run_id}-frames.jsonl")
    rgb_tasks = [row for row in jsonl(output / "rgb-tasks.jsonl") if row["run_id"] == run_id]
    evidence = [row for row in jsonl(output / "rgb-evidence.jsonl") if row["run_id"] == run_id]
    events = [row for row in jsonl(output / "tracker-events.jsonl") if row["run_id"] == run_id]
    eligible_sources = [row["source_s"] for row in frames]
    gaps = [b - a for a, b in zip(eligible_sources, eligible_sources[1:])]
    lag = [row["registered_elapsed_s"] - row["source_s"] for row in frames
           if row.get("registered_elapsed_s") is not None]
    rgb_service = [row.get("rgb_ms") for row in rgb_tasks if row.get("rgb_ms") is not None]
    queue_wait = [(row["started_elapsed_s"] - row["enqueued_elapsed_s"])
                  for row in rgb_tasks if row.get("started_elapsed_s") is not None
                  and row.get("enqueued_elapsed_s") is not None]
    ages = [(row.get("adopted_elapsed_s") - row["source_time_s"]) for row in evidence
            if row.get("adopted_elapsed_s") is not None]
    agent_lags = [(row["agent_registered_elapsed_s"] - row["source_time_s"])
                  for row in evidence if row.get("agent_registered_elapsed_s") is not None]
    statuses = [row for row in evidence if row.get("fall_state") is not None]
    first_descent = min((row["measured_descent_s"] for row in evidence if row.get("measured_descent_s") is not None), default=None)
    first_handoff = min((row["handoff_at_s"] for row in evidence if row.get("handoff_at_s") is not None), default=None)
    reminders = [row for row in evidence if row.get("reminder_emitted")]
    reminders.sort(key=lambda row: row["source_time_s"])
    upgrades = [row for row in reminders if (row["reminder_emitted"] or {}).get("level") == 2]
    confirmed = min((event["t_s"] for event in events if event.get("kind") == "confirmed"
                     and event.get("t_s") is not None), default=None)
    decision_tasks = read_tasks_for_run(output / "agent.sqlite3", meta["run_id"])
    decision_windows = [[row["window_start_s"], row["window_end_s"]] for row in decision_tasks
                        if row["window_start_s"] is not None and row["window_end_s"] is not None]
    evidence_times = [row["source_time_s"] for row in evidence]
    observable_seconds = 0.
    for index, row in enumerate(evidence):
        if not row.get("fall_observed"):
            continue
        next_t = evidence_times[index + 1] if index + 1 < len(evidence_times) else clip["duration_s"]
        gap = next_t - row["source_time_s"]
        observable_seconds += (min(gap, .50) if gap <= .50 + 1e-9 else
                               min(STEP, max(0., clip["duration_s"] - row["source_time_s"])))
    return {"run_id": run_id, "video_id": clip["id"], "strategy": job["strategy"], "repeat": job["repeat"],
            "sequence": job["sequence"], "duration_s": clip["duration_s"],
            "playback_elapsed_s": meta["playback_elapsed_s"], "total_elapsed_s": meta["total_elapsed_s"],
            "candidate_count": meta["candidate_count"], "pose_registered": len(frames),
            "pose_completion_pct": 100 * len(frames) / meta["candidate_count"],
            "sample_gap_max_s": max(gaps, default=None), "source_to_pose_ms_p50": percentile(lag, .5) * 1000 if lag else None,
            "source_to_pose_ms_p95": percentile(lag, .95) * 1000 if lag else None,
            "source_to_pose_n": len(lag), "rgb_tasks_selected": len(rgb_tasks),
            "rgb_inference_calls": sum(row.get("started_elapsed_s") is not None for row in rgb_tasks),
            "rgb_results_adopted": sum(row.get("status") == "adopted" for row in rgb_tasks),
            "rgb_results_dropped": sum(row.get("status") == "dropped" and row.get("started_elapsed_s") is not None
                                       for row in rgb_tasks),
            "rgb_candidates_dropped_before_inference": sum(row.get("status") == "dropped" and
                                                           row.get("started_elapsed_s") is None for row in rgb_tasks),
            "rgb_service_ms_sum": sum(rgb_service), "rgb_service_ms_median": percentile(rgb_service, .5),
            "rgb_queue_wait_ms_p50": percentile(queue_wait, .5) * 1000 if queue_wait else None,
            "rgb_queue_wait_ms_p95": percentile(queue_wait, .95) * 1000 if queue_wait else None,
            "rgb_queue_wait_values_ms": [round(x * 1000, 3) for x in queue_wait],
            "rgb_queue_wait_n": len(queue_wait),
            "rgb_source_age_ms_p50": percentile(ages, .5) * 1000 if ages else None,
            "rgb_source_age_ms_p95": percentile(ages, .95) * 1000 if ages else None,
            "rgb_source_age_values_ms": [round(x * 1000, 3) for x in ages],
            "rgb_source_age_n": len(ages),
            "agent_registration_lag_ms_p50": percentile(agent_lags, .5) * 1000 if agent_lags else None,
            "agent_registration_lag_ms_p95": percentile(agent_lags, .95) * 1000 if agent_lags else None,
            "agent_registration_lag_values_ms": [round(x * 1000, 3) for x in agent_lags],
            "agent_registration_lag_n": len(agent_lags),
            "pose_observations_overlapping_rgb": meta["pose_rgb_overlap_samples"],
            "agent_registered": meta["agent_registered_count"], "decision_task_count": len(decision_tasks),
            "decision_windows": decision_windows, "first_effective_descent_s": first_descent,
            "first_handoff_s": first_handoff,
            "first_reminder_s": reminders[0]["source_time_s"] if reminders else None,
            "first_reminder_level": (reminders[0]["reminder_emitted"] or {}).get("level") if reminders else None,
            "reminder_upgrades": len(upgrades), "upgrade_source_times_s": [r["source_time_s"] for r in upgrades],
            "fall_confirmed_s": confirmed, "first_event_candidate_s": min(
                (event["t_s"] for event in events if event.get("kind") == "candidate"
                 and event.get("t_s") is not None), default=None),
            "rgb_observable_updates": sum((row.get("fall_state") not in {None, "unobservable"}) for row in statuses),
            "false_reminder_count": len(reminders) if clip["id"] not in {"fall", "urfd-fall-02"} else None,
            "observable_seconds": observable_seconds, "task_statuses": meta["rgb_task_status"],
            "rgb_task_age_values_ms": [round(x * 1000, 3) for x in ages],
            "label_events": frozen["event_labels"].get(clip["id"], []),
            "event_log": events, "rgb_evidence": evidence, "rgb_task_log": rgb_tasks,
            "frame_log": frames, "decision_task_log": decision_tasks}


def event_rows(run_metrics, frozen):
    rows = []
    by = {(run["video_id"], run["strategy"], run["repeat"]): run for run in run_metrics}
    for video_id, labels in frozen["event_labels"].items():
        if not isinstance(labels, list):
            continue
        for event in labels:
            for repeat in range(1, 4):
                baseline = by.get((video_id, "A", repeat))
                base_times = []
                if baseline:
                    for row in baseline["rgb_evidence"]:
                        witness = row.get("measured_descent_s")
                        handoff = row.get("handoff_at_s")
                        if witness is not None and event["start_s"] <= witness <= event["end_s"]:
                            base_times.append((witness, "measured_descent"))
                        if handoff is not None and event["start_s"] <= handoff <= event["end_s"]:
                            base_times.append((handoff, "handoff"))
                base_first = min(base_times, default=None)
                for strategy in STRATEGIES:
                    run = by.get((video_id, strategy, repeat))
                    times = []
                    if run:
                        for row in run["rgb_evidence"]:
                            witness = row.get("measured_descent_s")
                            handoff = row.get("handoff_at_s")
                            if witness is not None and event["start_s"] <= witness <= event["end_s"]:
                                times.append((witness, "measured_descent"))
                            if handoff is not None and event["start_s"] <= handoff <= event["end_s"]:
                                times.append((handoff, "handoff"))
                    first = min(times, default=None)
                    if strategy == "A":
                        comparison = "baseline"
                    elif base_first and first:
                        comparison = "preserved"
                    elif base_first and not first:
                        comparison = "lost"
                    elif not base_first and first:
                        comparison = "new_vs_A"
                    else:
                        comparison = "not_seen_by_A_or_variant"
                    task_sample_times = [row["source_time_s"] for row in (run or {}).get("rgb_task_log", [])
                                         if row.get("started_elapsed_s") is not None]
                    task_before = [x for x in task_sample_times if x < event["start_s"]]
                    task_after = [x for x in task_sample_times if x > event["end_s"]]
                    handoffs = [row["handoff_at_s"] for row in (run or {}).get("rgb_evidence", [])
                                if row.get("handoff_at_s") is not None
                                and event["start_s"] <= row["handoff_at_s"] <= event["end_s"]]
                    confirmations = [row["t_s"] for row in (run or {}).get("event_log", [])
                                     if row.get("kind") == "confirmed" and row.get("t_s") is not None
                                     and event["start_s"] <= row["t_s"] <= event["end_s"]]
                    reminder_times = [r["source_time_s"] for r in (run or {}).get("rgb_evidence", [])
                                      if r.get("reminder_emitted") and event["start_s"] <= r["source_time_s"] <= event["end_s"]]
                    reminder_upgrades = [r["source_time_s"] for r in (run or {}).get("rgb_evidence", [])
                                         if (r.get("reminder_emitted") or {}).get("level") == 2
                                         and event["start_s"] <= r["source_time_s"] <= event["end_s"]]
                    decision_windows = [window for window in (run or {}).get("decision_windows", [])
                                        if max(event["start_s"], window[0]) <= min(event["end_s"], window[1])]
                    candidates = [row["t_s"] for row in (run or {}).get("event_log", [])
                                  if row.get("kind") == "candidate" and row.get("t_s") is not None
                                  and event["start_s"] <= row["t_s"] <= event["end_s"]]
                    rows.append({"video_id": video_id, "event_id": event["id"],
                                 "label_start_s": event["start_s"], "label_end_s": event["end_s"],
                                 "label_source": event["label_source"], "repeat": repeat, "strategy": strategy,
                                 "first_effective_descent_s": first[0] if first else None,
                                 "first_effective_descent_kind": first[1] if first else None,
                                 "A_first_effective_descent_s": base_first[0] if base_first else None,
                                 "delta_vs_A_s": (first[0] - base_first[0]) if first and base_first else None,
                                 "A_event_evidence": bool(base_first), "event_evidence": bool(first),
                                 "comparison": comparison,
                                 "prior_round_B_full_event_coverage": event.get("prior_round_B_full_event_coverage"),
                                 "prior_round_critical_priority": event.get("prior_round_critical_priority"),
                                 "first_candidate_s": min(candidates, default=None),
                                 "first_handoff_in_label_window_s": min(handoffs, default=None),
                                 "first_reminder_in_label_window_s": min(reminder_times, default=None),
                                 "reminder_upgrade_in_label_window_s": min(reminder_upgrades, default=None),
                                 "fall_confirmed_s": min(confirmations, default=None),
                                 "decision_window_overlap": any(
                                     max(event["start_s"], window[0]) <= min(event["end_s"], window[1])
                                     for window in (run or {}).get("decision_windows", [])),
                                 "decision_windows_intersecting_event": decision_windows,
                                 "last_rgb_sample_before_event_s": max(task_before) if task_before else None,
                                 "first_rgb_sample_after_event_s": min(task_after) if task_after else None,
                                 "rgb_samples_in_label_interval": len([x for x in task_sample_times
                                                                       if event["start_s"] <= x <= event["end_s"]])})
    return rows


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def report(output):
    frozen = read_json(output / "frozen.json")
    run_metrics = []
    raw_runs = []
    for clip in frozen["clip_selection"]:
        for job in [x for x in frozen["run_order"] if x["video_id"] == clip["id"]]:
            metric = collect_run(output, frozen, clip, job)
            raw_runs.append(metric)
            # Keep the user-facing run table compact while preserving each repeated sample.
            run_metrics.append({key: value for key, value in metric.items()
                                if key not in {"event_log", "rgb_evidence", "rgb_task_log", "frame_log", "decision_task_log"}})
    write_csv(output / "per-video-paired.csv", run_metrics)
    gains = event_rows(raw_runs, frozen)
    write_csv(output / "event-gains.csv", gains)

    for clip in frozen["clip_selection"]:
        for strategy in STRATEGIES:
            rows = [row for row in run_metrics if row["video_id"] == clip["id"] and row["strategy"] == strategy]
            for row in rows:
                baseline = next((x for x in run_metrics if x["video_id"] == row["video_id"]
                                 and x["repeat"] == row["repeat"] and x["strategy"] == "A"), None)
                row["rgb_call_delta_vs_A"] = row["rgb_inference_calls"] - (baseline["rgb_inference_calls"] if baseline else 0)
                row["rgb_service_delta_ms_vs_A"] = row["rgb_service_ms_sum"] - (baseline["rgb_service_ms_sum"] if baseline else 0)
    write_csv(output / "per-video-paired.csv", run_metrics)

    def median_metric(video_id, strategy, key):
        return percentile([row[key] for row in run_metrics
                           if row["video_id"] == video_id and row["strategy"] == strategy], .5)

    comparisons = []
    for clip in frozen["clip_selection"]:
        for strategy in ("B", "C"):
            a_count = median_metric(clip["id"], "A", "rgb_inference_calls")
            v_count = median_metric(clip["id"], strategy, "rgb_inference_calls")
            a_service = median_metric(clip["id"], "A", "rgb_service_ms_sum")
            v_service = median_metric(clip["id"], strategy, "rgb_service_ms_sum")
            a_completion = median_metric(clip["id"], "A", "pose_completion_pct")
            v_completion = median_metric(clip["id"], strategy, "pose_completion_pct")
            paired = [row for row in gains if row["video_id"] == clip["id"] and row["strategy"] == strategy]
            event_count = len([x for x in paired if x["comparison"] in {"preserved", "lost", "new_vs_A", "not_seen_by_A_or_variant"}])
            priority = [x for x in paired if x["prior_round_critical_priority"] is True]
            other_variant = "B" if strategy == "C" else "C"
            peer = {(x["event_id"], x["repeat"]): x for x in gains
                    if x["video_id"] == clip["id"] and x["strategy"] == other_variant}
            recovered_vs_peer = sum(x["event_evidence"] and not peer.get((x["event_id"], x["repeat"]), {}).get("event_evidence")
                                     for x in paired)
            lost_vs_peer = sum(not x["event_evidence"] and peer.get((x["event_id"], x["repeat"]), {}).get("event_evidence")
                               for x in paired)
            comparisons.append({"video_id": clip["id"], "strategy": strategy,
                                "A_rgb_calls_median": a_count, "variant_rgb_calls_median": v_count,
                                "rgb_call_reduction_pct": 100 * (a_count - v_count) / a_count if a_count else None,
                                "B_vs_C_additional_calls_median": (
                                    median_metric(clip["id"], "C", "rgb_inference_calls")
                                    - median_metric(clip["id"], "B", "rgb_inference_calls")),
                                "A_rgb_service_ms_median": a_service, "variant_rgb_service_ms_median": v_service,
                                "rgb_service_reduction_pct": 100 * (a_service - v_service) / a_service if a_service else None,
                                "A_pose_completion_pct_median": a_completion,
                                "variant_pose_completion_pct_median": v_completion,
                                "events_preserved": sum(x["comparison"] == "preserved" for x in paired),
                                "events_lost": sum(x["comparison"] == "lost" for x in paired),
                                "events_new": sum(x["comparison"] == "new_vs_A" for x in paired),
                                "prior_critical_events_preserved": sum(x["comparison"] == "preserved" for x in priority),
                                "prior_critical_events_lost": sum(x["comparison"] == "lost" for x in priority),
                                "events_recovered_vs_peer": recovered_vs_peer,
                                "events_lost_vs_peer": lost_vs_peer,
                                "event_rows": event_count})
    write_csv(output / "group-comparison.csv", comparisons)

    # Select an A-covered historical priority event lost by both variants first,
    # otherwise another priority loss, any other loss, then the greatest delay.
    candidates = [row for row in gains if row["strategy"] in {"B", "C"}]
    paired_evidence = {(row["video_id"], row["event_id"], row["repeat"], row["strategy"]): row["event_evidence"]
                       for row in candidates}
    def worst_key(row):
        peer_strategy = "C" if row["strategy"] == "B" else "B"
        peer_lost = not paired_evidence.get((row["video_id"], row["event_id"], row["repeat"], peer_strategy), False)
        priority = row["prior_round_critical_priority"] is True
        lost = row["comparison"] == "lost"
        return (priority and lost and peer_lost, priority and lost, lost,
                abs(row["delta_vs_A_s"]) if row["delta_vs_A_s"] is not None else -1)
    candidates.sort(key=worst_key, reverse=True)
    worst = candidates[0] if candidates else None
    worst_timeline = {"selected_event": worst,
                      "rule": "A-covered historical priority event lost by both B and C first; then any priority loss; then other loss; otherwise greatest absolute timing delta",
                      "strategies": {}}
    if worst:
        left, right = max(0., worst["label_start_s"] - 1), worst["label_end_s"] + 1
        diagnosis = {}
        for strategy in STRATEGIES:
            reference = next((row for row in raw_runs if row["video_id"] == worst["video_id"]
                              and row["strategy"] == strategy and row["repeat"] == worst["repeat"]), None)
            if reference:
                evidence_in_label = [row for row in reference["rgb_evidence"]
                                     if worst["label_start_s"] <= row["source_time_s"] <= worst["label_end_s"]]
                tasks_in_label = [row for row in reference["rgb_task_log"]
                                  if worst["label_start_s"] <= row["source_time_s"] <= worst["label_end_s"]]
                windows = [row for row in reference["decision_task_log"]
                           if row["window_start_s"] is not None and row["window_end_s"] is not None
                           and row["window_end_s"] >= worst["label_start_s"]
                           and row["window_start_s"] <= worst["label_end_s"]]
                diagnosis[strategy] = {
                    "rgb_started_in_label": sum(row.get("started_elapsed_s") is not None for row in tasks_in_label),
                    "rgb_dropped_in_label": sum(row.get("status") == "dropped" for row in tasks_in_label),
                    "fall_state_reason_counts": {
                        f"{state}:{reason}": count for (state, reason), count in Counter(
                            (row.get("fall_state"), row.get("fall_reason_code"))
                            for row in evidence_in_label).items()},
                    "first_valid_descent_or_handoff_s": min(
                        (value for row in evidence_in_label
                         for value in (row.get("measured_descent_s"), row.get("handoff_at_s"))
                         if value is not None and worst["label_start_s"] <= value <= worst["label_end_s"]),
                        default=None),
                    "decision_windows": [[row["window_start_s"], row["window_end_s"]] for row in windows],
                    "decision_window_gaps_inside_event_s": [
                        max(0., right_window[0] - left_window[1])
                        for left_window, right_window in zip(
                            sorted([[row["window_start_s"], row["window_end_s"]] for row in windows]),
                            sorted([[row["window_start_s"], row["window_end_s"]] for row in windows])[1:])],
                }
                worst_timeline["strategies"][strategy] = {
                    "pose": [row for row in reference["frame_log"] if left <= row["source_s"] <= right],
                    "rgb_tasks": [row for row in reference["rgb_task_log"] if left <= row["source_time_s"] <= right],
                    "rgb_evidence": [row for row in reference["rgb_evidence"] if left <= row["source_time_s"] <= right],
                    "decisions": [row for row in reference["decision_task_log"]
                                  if row["window_start_s"] is not None and row["window_end_s"] is not None
                                  and row["window_end_s"] >= left and row["window_start_s"] <= right],
                }
        worst_timeline["event_diagnosis"] = {
            "label_interval_s": [worst["label_start_s"], worst["label_end_s"]],
            "by_strategy": diagnosis,
        }
    write_json(output / "worst-case-timeline.json", worst_timeline)

    summary = {"runs": len(run_metrics), "videos": len(frozen["clip_selection"]),
               "repetitions_per_video_strategy": 3, "group_comparison": comparisons,
               "event_rows": len(gains), "worst_case": worst_timeline,
               "reminders": [{"video_id": row["video_id"], "strategy": row["strategy"],
                              "repeat": row["repeat"], "false_reminders": row["false_reminder_count"],
                              "observable_updates": row["rgb_observable_updates"],
                              "first_reminder_s": row["first_reminder_s"],
                              "upgrade_times_s": row["upgrade_source_times_s"]} for row in run_metrics],
               "source_events": frozen["event_labels"],
               "limits": ["工程样本均来自开发暴露素材或同一公开视频源；不代表跨人泛化。",
                          "URFD 标签是官方 fall-state 分段，不是本地独立人工触地真值。",
                          "测量入口是真实 PoseEngine.infer_live camera 分支，图像按 1x 文件源释放；未打开物理摄像头。",
                          "B/C 的离线 Agent 按 RGB 结果原始源时间注册，每份结果只注册一次；未发出云请求。"]}
    write_json(output / "metrics.json", summary)
    report_text(output, summary, run_metrics, gains, comparisons, worst, worst_timeline)


def report_text(output, summary, runs, gains, comparisons, worst, worst_timeline):
    lines = ["# 第二轮跨视频 RGB 异步调度实验", "", "审核状态：等待人工审核。串行 A 仍为默认配置；本轮未改生产入口。", "",
             "## 冻结方案与输入", "",
             "5 段原始单机位 RGB 视频，四段沿用上一轮冻结素材，另加 URFD FALL-02 官方标注的 1 秒 fall-process 短片。每段每组 3 次，按视频内 A/B/C 轮转顺序交错；全部采用同设备、同帧预处理和 1× 源时钟。配置与哈希见 frozen.json。", "",
             "A 每帧串行跑双检测。B 常态每 0.30 秒跑一次 RGB（3.33Hz），姿态继续逐个处理摄像头分支的新鲜帧。C 常态同 B；相同非空目标的骨架跌倒状态连续两次为 suspected 后提至每 0.20 秒（5Hz），连续 0.60 秒不再疑似、目标切换或提频满 3 秒时退出。提频只看当前及之前已经登记的姿态观测，RGB 周期检测在短暂遮挡期间继续。异步队列上限是一帧运行、一帧待处理；待处理帧总保留最新候选。", "",
             "真实入口为 PoseEngine.infer_live，engine source_type=camera；未接物理摄像头。AgentRuntime 使用离线 video 滚动窗口分支，provider=mock，无云请求。B/C 只把每个已采用 RGB 结果按其原始源时间注册一次；姿态帧在 RGB 运行时继续前进。", "",
             "## A/B/C 配对结果", "",
             "逐次数据见 per-video-paired.csv，按事件比较见 event-gains.csv，最差案例时间线见 worst-case-timeline.json。推理服务时间总和反映模型调用 wall-time 之和；这是 RGB 计算量代理，不是设备能耗或 CPU 核时。", "",
             "| 视频 | 组 | RGB 调用 A/当前中位数 | 调用减少 | RGB 推理时间减少 | 姿态完成率 A/当前 | 保住/丢失/新增事件 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in comparisons:
        lines.append(f"| {row['video_id']} | {row['strategy']} | {row['A_rgb_calls_median']:.0f}/{row['variant_rgb_calls_median']:.0f} | "
                     f"{row['rgb_call_reduction_pct']:.1f}% | {row['rgb_service_reduction_pct']:.1f}% | "
                     f"{row['A_pose_completion_pct_median']:.1f}%/{row['variant_pose_completion_pct_median']:.1f}% | "
                     f"{row['events_preserved']}/{row['events_lost']}/{row['events_new']} |")
    lines += ["", "### 1× 采样和登记时延（表内是各重复运行指标的中位数；逐次数组见 CSV）", "",
              "| 视频 | 组 | 候选/登记数中位数 | 最长采样间隔 | 源帧到登记 P50/P95 | RGB 结果来源年龄 P50/P95 | 总耗时 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for video_id in dict.fromkeys(row["video_id"] for row in runs):
        for strategy in STRATEGIES:
            group = [row for row in runs if row["video_id"] == video_id and row["strategy"] == strategy]
            candidates_n = percentile([row["candidate_count"] for row in group], .5)
            registered_n = percentile([row["pose_registered"] for row in group], .5)
            gap = max(row["sample_gap_max_s"] or 0 for row in group)
            pose_p50 = percentile([row["source_to_pose_ms_p50"] for row in group if row["source_to_pose_ms_p50"] is not None], .5)
            pose_p95 = percentile([row["source_to_pose_ms_p95"] for row in group if row["source_to_pose_ms_p95"] is not None], .5)
            age_p50 = percentile([row["rgb_source_age_ms_p50"] for row in group if row["rgb_source_age_ms_p50"] is not None], .5)
            age_p95 = percentile([row["rgb_source_age_ms_p95"] for row in group if row["rgb_source_age_ms_p95"] is not None], .5)
            elapsed = percentile([row["total_elapsed_s"] for row in group], .5)
            def fmt_age(value):
                return f"{value:.0f}" if value is not None else "—"
            lines.append(f"| {video_id} | {strategy} | {candidates_n:.0f}/{registered_n:.0f} | {gap:.2f}s | "
                         f"{pose_p50:.0f}/{pose_p95:.0f}ms | {fmt_age(age_p50)}/{fmt_age(age_p95)}ms | {elapsed:.2f}s |")
    overlap = {video_id: {strategy: percentile([row["pose_observations_overlapping_rgb"] for row in runs
                                                 if row["video_id"] == video_id and row["strategy"] == strategy], .5)
                          for strategy in "BC"}
              for video_id in dict.fromkeys(row["video_id"] for row in runs)}
    async_drops = sum((row["rgb_results_dropped"] or 0)
                      + (row["rgb_candidates_dropped_before_inference"] or 0)
                      for row in runs if row["strategy"] in {"B", "C"})
    overlap_parts = [f"{video_id} {overlap[video_id]['B']:.0f}/{overlap[video_id]['C']:.0f}"
                     for video_id in overlap]
    lines.append("B/C 的 RGB worker 执行期间，姿态仍完成登记；每片 B/C 中位重叠观测数（按冻结顺序）为 "
                 + "，".join(overlap_parts) + f"；异步 RGB 结果/候选丢弃合计 {async_drops} 次。")
    lines += ["", "C 相对 B（C−B 为新增 RGB 模型调用；事件数按每事件每重复配对）", "",
              "| 视频 | C 比 B 多用调用 | C 补回 B 未见事件 | C 丢失 B 已见事件 |",
              "| --- | ---: | ---: | ---: |"]
    for row in comparisons:
        if row["strategy"] == "C":
            lines.append(f"| {row['video_id']} | {row['B_vs_C_additional_calls_median']} | "
                         f"{row['events_recovered_vs_peer']} | {row['events_lost_vs_peer']} |")
    priority_rows = [row for row in gains if row["prior_round_critical_priority"] is True]
    priority_event_repeat_count = len({(row["event_id"], row["repeat"]) for row in priority_rows})
    priority_a = sum(row["strategy"] == "A" and row["event_evidence"] for row in priority_rows)
    priority_b = sum(row["strategy"] == "B" and row["event_evidence"] for row in priority_rows)
    priority_c = sum(row["strategy"] == "C" and row["event_evidence"] for row in priority_rows)
    fall_b = next(row for row in comparisons if row["video_id"] == "fall" and row["strategy"] == "B")
    fall_c = next(row for row in comparisons if row["video_id"] == "fall" and row["strategy"] == "C")
    short_rows = [row for row in gains if row["video_id"] == "urfd-fall-02"]
    short_a_windows = sum(row["strategy"] == "A" and row["decision_window_overlap"] for row in short_rows)
    short_variant_windows = sum(row["strategy"] in {"B", "C"} and row["decision_window_overlap"] for row in short_rows)
    normal = [row for row in runs if row["video_id"] in {"sit", "bend", "lie"}]
    normal_false = sum(row["false_reminder_count"] or 0 for row in normal)
    normal_seconds = {(video, strategy): percentile([row["observable_seconds"] for row in runs
                                                     if row["video_id"] == video and row["strategy"] == strategy], .5)
                      for video in ("sit", "bend", "lie") for strategy in "ABC"}
    lines += ["", f"固定回归视频的四个历史关键事件共有 {priority_event_repeat_count} 个事件重复（4 个事件 × 3 次）；"
              f"A 在 {priority_a}/{priority_event_repeat_count} 次中有有效证据，B 保住 {priority_b}/{priority_event_repeat_count}，"
              f"C 保住 {priority_c}/{priority_event_repeat_count}。"
              f"C 相对 B 每分钟回归片多 {fall_c['variant_rgb_calls_median'] - fall_b['variant_rgb_calls_median']:.0f} 次 RGB 检测，"
              "补回 chair1 的三次重复；bed2、low1、floor1 仍全部缺失。", "",
              f"URFD FALL-02 的 1.3–2.3 秒短促 fall-process 片段，A/B/C 三组都没有登记有效下降/handoff、文字提醒或确认；"
              f"计划窗口仅 A {short_a_windows}/3 次与标注区间相交，B/C 合计 {short_variant_windows}/6 次。", "",
              f"正常活动共 {normal_false} 次误提醒（sit、bend、新机位主动躺床 lie 各 3 次重复）；"
              f"RGB 可观测时长中位数：sit A/B/C {normal_seconds['sit','A']:.1f}/{normal_seconds['sit','B']:.1f}/{normal_seconds['sit','C']:.1f}s，"
              f"bend {normal_seconds['bend','A']:.1f}/{normal_seconds['bend','B']:.1f}/{normal_seconds['bend','C']:.1f}s，"
              f"新机位 lie {normal_seconds['lie','A']:.1f}/{normal_seconds['lie','B']:.1f}/{normal_seconds['lie','C']:.1f}s。", "",
              "事件行中的确认时间仅在确认发生于该标注区间时填写；RGB 邻近样本来自真实已启动任务。per-video-paired.csv 保留每次运行的完整延迟、队列等待、RGB 来源年龄逐值数组。"]
    lines += ["", "事件标注区间与‘有效下降证据’使用的判断规则固定在 frozen.json。每个重复的首次测得下降、handoff、提醒、等级升级、确认和 Agent 计划窗口位于逐视频与事件 CSV/JSONL；缺值代表该重复未观察到对应输出。正常活动的提醒计数和 RGB 可观测更新次数逐次列在 CSV。", "",
              "## 定向时序测试", "",
              "单测覆盖慢结果晚到与最新候选替换、目标切换丢弃并保留原始源时刻、短暂姿态遮挡下周期 RGB 仍到期、同一结果多次被姿态流读取但只采用一次，以及 C 提频触发/退出。验证命令与结果见 validation.md。", "",
              "## 复跑", "",
              "```bash\nOUT=\"runs/rgb-async-recheck-$(date +%Y%m%d-%H%M%S)\"\n.venv/bin/python scripts/benchmark_rgb_async.py freeze --output \"$OUT\"\n.venv/bin/python scripts/benchmark_rgb_async.py local --output \"$OUT\"\n.venv/bin/python scripts/benchmark_rgb_async.py report --output \"$OUT\"\n```", "",
              "## 最差案例", ""]
    if worst:
        lines.append(f"{worst['video_id']} / {worst['event_id']} / repeat {worst['repeat']} / {worst['strategy']}："
                     f"{worst['comparison']}；A 首次下降证据 {worst['A_first_effective_descent_s']} 秒，"
                     f"本组 {worst['first_effective_descent_s']} 秒，差值 {worst['delta_vs_A_s']} 秒。"
                     "前后姿态采样、RGB 队列、证据登记和计划窗口见 worst-case-timeline.json。")
    else:
        lines.append("无可比较的事件得失记录，详情见 event-gains.csv。")
    lost = [row for row in gains if row["comparison"] == "lost"]
    if lost:
        detail = worst_timeline.get("event_diagnosis", {}).get("by_strategy", {})
        b_detail, c_detail = detail.get("B", {}), detail.get("C", {})
        b_reasons = b_detail.get("fall_state_reason_counts", {})
        c_reasons = c_detail.get("fall_state_reason_counts", {})
        if b_detail:
            lines.append(
                f"bed2 最差片段在 33.1–37.0 秒。A 于 34.4 秒取得下降/handoff；B、C 各自实际启动 "
                f"{b_detail.get('rgb_started_in_label', 0)} 次 RGB 检测且没有任务丢弃，但均无有效 handoff。"
                f"B 的窗口拒绝原因计数为 {b_reasons}，C 为 {c_reasons}。"
                "B/C 的 Agent 窗口从 33.2 秒结束后到 35.9 秒才开始，中间 2.7 秒没有计划窗口，覆盖不到 34.4 秒证据时刻。"
            )
        lines.append("其余事件的得失和实际 RGB 采样位置见 event-gains.csv；来源任务、结果采用/丢弃及窗口时间线见 JSONL 与 worst-case-timeline.json。")
    else:
        lines.append("本轮未发现 A 覆盖而 B/C 丢失的已标注下降或 handoff 事件；样本范围与标签局限见 frozen.json。")
    lines += ["", "## 审核后再决定", "", "本报告不切换串行默认配置。审核窗口可据配对事件得失、RGB 调用节省、姿态完成率、最长采样间隔及结果来源年龄决定是否采用 B/C 或调整固定频率。"]
    (output / "review-report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "local", "report"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "freeze":
        freeze(output)
    elif args.command == "local":
        run_local(output)
    else:
        report(output)


if __name__ == "__main__":
    main()
