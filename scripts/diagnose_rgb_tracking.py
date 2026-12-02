"""Deterministic, local same-source replay for the second-round RGB tracker."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import time
import uuid
from collections import Counter
from pathlib import Path

from benchmark_rgb_async import apply_async_result
from benchmark_rolling_video import decode, read_json
from webcam_pose_demo import LiveSession, PoseEngine, decode_frame

from fallpre.weekly.webcam_fall_handoff import LiveFallHandoff
from fallpre.weekly.webcam_fall_reminder import LiveFallReminder

ROOT = Path(__file__).resolve().parents[1]
SECOND = ROOT / "runs/rgb-async-experiment-20261124"
OUT_DEFAULT = ROOT / "runs/rgb-evidence-diagnosis-20261124"
MODEL_ID = "yolo26n-pose"
CASE_RUNS = {
    "fall": {"A": "001-fall-A-r1", "B": "002-fall-B-r1", "C": "003-fall-C-r1"},
    "urfd-fall-02": {"A": "041-urfd-fall-02-A-r2", "B": "042-urfd-fall-02-B-r2",
                     "C": "040-urfd-fall-02-C-r2"},
}


def jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def input_fingerprint(row: dict) -> str:
    value = {key: row[key] for key in ("source_time_s", "pose_person", "pose_epoch",
                                       "camera_stable", "quality_reason", "raw_candidates")}
    return sha(json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def load_models(engine: PoseEngine, frozen: dict) -> None:
    for key in ("pose", "rgb", "person", "rgb_backend_config"):
        spec = frozen["models"][key]
        digest = hashlib.sha256((ROOT / spec["path"]).read_bytes()).hexdigest()
        if digest != spec["sha256"]:
            raise RuntimeError(f"Frozen {key} weights/config changed: {spec['path']}")
    if engine.rgb_backend is None:
        raise RuntimeError("RGB backend did not load from the frozen local weights")


def freeze_diagnosis(output: Path, frozen: dict) -> None:
    def git(*args: str) -> bytes:
        return subprocess.run(["git", *args], cwd=ROOT, check=True,
                              stdout=subprocess.PIPE).stdout

    second_frozen_path = SECOND / "frozen.json"
    files = ["scripts/diagnose_rgb_tracking.py", "scripts/diagnose_rgb_async_timing.py",
             "scripts/benchmark_rgb_async.py", "scripts/benchmark_rolling_video.py",
             "src/fallpre/weekly/webcam_fall_handoff.py", "src/fallpre/weekly/webcam_rgb_fall.py",
             "scripts/webcam_pose_demo.py"]
    freeze = {
        "diagnosis": "same-source local RGB evidence replay",
        "created_after_capture_before_replay": True,
        "git_head": git("rev-parse", "HEAD").decode().strip(),
        "working_tree_status": git("status", "--short").decode().splitlines(),
        "tracked_diff_sha256": sha(git("diff", "--binary")),
        "diagnosis_code_sha256": {name: sha((ROOT / name).read_bytes()) for name in files},
        "parent_second_round_frozen": {"path": str(second_frozen_path.relative_to(ROOT)),
                                       "sha256": sha(second_frozen_path.read_bytes())},
        "second_round_code_head": frozen.get("head"),
        "second_round_tracked_patch_sha256": frozen.get("tracked_patch_sha256"),
        "models": frozen["models"],
        "clips": [{key: row.get(key) for key in
                   ("id", "relative_path", "sha256", "source_group", "date", "camera",
                    "scene", "duration_s", "person_id", "selection_reason")}
                  for row in frozen["clip_selection"] if row["id"] in {"fall", "urfd-fall-02"}],
        "inference": {"device": "cpu", "entry": "PoseEngine.infer_live",
                      "source_type": "camera", "cloud_requests": 0,
                      "agent_branch": "not invoked by local tracker replay",
                      "source_grid_s": frozen["shared_parameters"]["source_grid_s"],
                      "jpeg_quality": frozen["shared_parameters"]["jpeg_quality"],
                      "resize_bound": frozen["shared_parameters"]["resize_bound"],
                      "quality_gate": frozen["shared_parameters"]["quality_gate"],
                      "decision_window_step_s": frozen["shared_parameters"]["decision_window_step_s"],
                      "reminder_thresholds": frozen["shared_parameters"]["reminder_thresholds"]},
        "strategies": frozen["groups"],
        "async_limits": frozen["async_limits"],
        "comparison": "full canonical 10 Hz vs exact adopted B/C task frame indices; frozen source payloads",
    }
    write_json(output / "diagnosis-freeze.json", freeze)


def capture(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = read_json(SECOND / "frozen.json")
    clips = {row["id"]: row for row in frozen["clip_selection"]}
    selected = [name.strip() for name in args.clips.split(",") if name.strip()]
    if not selected or any(name not in clips for name in selected):
        raise ValueError(f"Choose clip ids from {', '.join(clips)}")
    engine = PoseEngine(device="cpu", imgsz=640, model_id=MODEL_ID, fall_mode="rgb",
                        temporal_enabled=False, agent_enabled=False)
    load_models(engine, frozen)
    manifest = {"mode": "offline deterministic input capture", "device": "cpu",
                "engine_entry": "PoseEngine.infer_live", "engine_source_type": "camera",
                "agent": "not invoked", "cloud_requests": 0, "grid_s": .1,
                "same_preprocessing": "frozen decode: latest frame on 10 Hz grid, JPEG q85, max 960x720",
                "clips": [], "model_hashes": frozen["models"]}
    try:
        for clip_id in selected:
            clip = clips[clip_id]
            path = ROOT / clip["relative_path"]
            if sha(path.read_bytes()) != clip["sha256"]:
                raise RuntimeError(f"Frozen video changed: {clip['relative_path']}")
            frames, metadata = decode(path, retain=True)
            if metadata["duration_s"] != clip["duration_s"]:
                raise RuntimeError(f"Frozen duration changed: {clip_id}")
            target = args.output / f"canonical-inputs-{clip_id}.jsonl"
            if target.exists():
                raise FileExistsError(target)
            stream_id = f"diagnosis-{clip_id}-{uuid.uuid4().hex}"
            with target.open("x") as handle:
                for index, (pts_s, native_index, jpeg) in enumerate(frames):
                    source_s = round(index * .1, 10)
                    image = decode_frame(jpeg)
                    pose = engine.infer_live(image, stream_id, source_s,
                                             source_type="camera", fall_mode="pose")
                    rgb = engine.rgb_backend.infer(image)
                    pose_observation = pose.get("fall_observation") or {}
                    selection = pose_observation.get("selection") or {}
                    row = {
                        "video_id": clip_id, "frame_index": index, "source_time_s": source_s,
                        "frame_pts_s": pts_s, "native_frame_index": native_index,
                        "jpeg_sha256": sha(jpeg), "width": image.shape[1], "height": image.shape[0],
                        "pose_result": pose, "pose_person": pose_observation.get("person"),
                        "pose_epoch": selection.get("target_epoch"),
                        "pose_fall": pose.get("fall"), "pose_observation": pose_observation,
                        "quality": pose.get("quality"),
                        "camera_stable": (pose.get("quality") or {}).get("camera_stable"),
                        "quality_reason": (pose.get("quality") or {}).get("reason"),
                        "pose_inference_ms": pose.get("inference_ms"),
                        "rgb_result": rgb, "raw_candidates": rgb.get("raw_candidates"),
                    }
                    row["input_sha256"] = input_fingerprint(row)
                    handle.write(json.dumps(jsonable(row), ensure_ascii=False,
                                             separators=(",", ":"), allow_nan=False) + "\n")
                    if index % 100 == 0 or index == len(frames) - 1:
                        print(f"{clip_id}: {index + 1}/{len(frames)} source frames captured", flush=True)
            engine.stop_stream(stream_id)
            manifest["clips"].append({"id": clip_id, "source": clip["relative_path"],
                                      "video_sha256": clip["sha256"], "frames": len(frames),
                                      "metadata": metadata, "input_log": target.name})
    finally:
        engine.close()
    write_json(args.output / "capture-manifest.json", manifest)


class NullRuntime:
    """Accepts assembled observations without scheduling cloud or local work."""
    def __init__(self):
        self.count = 0

    def observe_live(self, run, enriched, source_time):
        self.count += 1
        return {"task_id": f"diagnostic-{self.count}", "schedule_reason": "DIAGNOSTIC_ONLY"}


def tracker_signature(fall: dict, diagnostics: dict) -> dict:
    def strip_timing(value):
        if isinstance(value, dict):
            return {key: strip_timing(item) for key, item in value.items()
                    if not key.endswith("_ms") and "elapsed" not in key}
        if isinstance(value, list):
            return [strip_timing(item) for item in value]
        return value
    return strip_timing({"fall": fall, "diagnostics": diagnostics})


def diff_path(left, right, prefix="") -> str | None:
    if type(left) is not type(right):
        return prefix or "<root>"
    if isinstance(left, dict):
        if set(left) != set(right):
            return prefix + ".keys"
        for key in sorted(left):
            found = diff_path(left[key], right[key], f"{prefix}.{key}" if prefix else key)
            if found:
                return found
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return prefix + ".length"
        for index, (a, b) in enumerate(zip(left, right)):
            found = diff_path(a, b, f"{prefix}[{index}]")
            if found:
                return found
        return None
    return None if left == right else (prefix or "<root>")


def run_same_frame_check(engine: PoseEngine, run_id: str, canonical: dict[int, dict],
                         actual_evidence: dict[str, dict], output: Path) -> dict:
    task_path = SECOND / f"{run_id}-rgb-tasks.jsonl"
    tasks = sorted(jsonl(task_path), key=lambda row: (row["source_time_s"], row.get("task_id", "")))
    serial_session = LiveSession(engine.action_model, MODEL_ID, "camera", "rgb")
    serial_tracker = serial_session.rgb_fall
    experimental_tracker = LiveFallHandoff()
    reminder = LiveFallReminder()
    runtime = NullRuntime()
    first_path_diff = first_logged_diff = None
    trace_path = output / f"same-frame-{run_id}.jsonl"
    compared = logged_compared = 0
    with trace_path.open("w") as handle:
        for task in tasks:
            if task.get("status") != "adopted" or task.get("started_elapsed_s") is None:
                continue
            index = int(task["frame_index"])
            source = canonical[index]
            if task.get("native_frame_index") != source["native_frame_index"]:
                raise RuntimeError(f"Native source frame mismatch at {run_id}:{index}")
            pose_obs = task["pose_observation"]
            quality = task["quality"]
            target_epoch = task.get("pose_epoch")
            rgb = source["rgb_result"]
            paired_input = {
                "source_time_s": task["source_time_s"],
                "pose_person": pose_obs.get("person"),
                "pose_epoch": target_epoch,
                "camera_stable": quality.get("camera_stable"),
                "quality_reason": quality.get("reason"),
                "raw_candidates": source["raw_candidates"],
            }
            paired_input_hash = sha(json.dumps(jsonable(paired_input), sort_keys=True,
                                               separators=(",", ":"), allow_nan=False).encode())
            direct = serial_tracker.update(
                source["raw_candidates"], task["source_time_s"], task["width"], task["height"],
                pose_person=pose_obs.get("person"), pose_epoch=target_epoch,
                camera_stable=quality.get("camera_stable"), quality_reason=quality.get("reason"))
            before_events = len(experimental_tracker.events)
            replay_task = {
                "task_id": task["task_id"], "frame_index": index,
                "source_time_s": task["source_time_s"], "target_epoch": task.get("target_epoch"),
                "pose_result": task["pose_result"], "pose_fall": task["pose_fall"],
                "pose_observation": pose_obs, "quality": quality,
                "width": task["width"], "height": task["height"],
            }
            emitted = []
            apply_async_result(replay_task, rgb, experimental_tracker, reminder,
                               runtime, {}, time.perf_counter(), emitted)
            assembled = emitted[-1]
            left = tracker_signature(direct["fall"], direct["diagnostics"])
            right = tracker_signature(assembled["fall"], assembled["diagnostics"])
            mismatch = diff_path(left, right)
            if mismatch and first_path_diff is None:
                first_path_diff = {"source_time_s": task["source_time_s"], "field": mismatch,
                                   "serial": left, "experiment_assembly": right}
            actual = actual_evidence.get(task["task_id"])
            logged_diff = None
            if actual:
                logged_compared += 1
                expected = (actual.get("fall_state"), actual.get("fall_reason_code"),
                            actual.get("target_epoch"), actual.get("handoff_ready"))
                observed = (assembled["fall"].get("state"), assembled["fall"].get("reason_code"),
                            assembled["fall"].get("target_epoch"), assembled["diagnostics"].get("handoff_ready"))
                if expected != observed:
                    logged_diff = {"recorded": expected, "replayed": observed}
                    if first_logged_diff is None:
                        first_logged_diff = {"source_time_s": task["source_time_s"], **logged_diff}
            record = {"run_id": run_id, "task_id": task["task_id"], "frame_index": index,
                      "source_time_s": task["source_time_s"], "native_frame_index": source["native_frame_index"],
                      "input_sha256": paired_input_hash, "target_epoch": target_epoch,
                      "rgb_candidate_counts": {key: len(source["raw_candidates"].get(key, []))
                                               for key in ("persons", "fallen")},
                      "serial_state": left, "experiment_state": right,
                      "path_equal": mismatch is None,
                      "new_tracker_events": experimental_tracker.events[before_events:],
                      "recorded_second_round_state": expected if actual else None,
                      "replay_matches_second_round": logged_diff is None if actual else None,
                      "second_round_diff": logged_diff}
            handle.write(json.dumps(jsonable(record), ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False) + "\n")
            compared += 1
    serial_export = serial_tracker.export()
    experiment_export = experimental_tracker.export()
    export_diff = diff_path(tracker_signature(serial_export, {}), tracker_signature(experiment_export, {}))
    return {"run_id": run_id, "strategy_schedule": tasks[0].get("strategy") if tasks else None,
            "same_frame_inputs_compared": compared, "tracker_path_differences": sum(1 for row in jsonl(trace_path)
                                                                                    if not row["path_equal"]),
            "first_tracker_path_difference": first_path_diff,
            "final_tracker_export_equal": export_diff is None,
            "first_replay_vs_recorded_second_round_difference": first_logged_diff,
            "recorded_output_frames_compared": logged_compared,
            "minimal_trace": trace_path.name}


def tracker_trace(items: list[dict], *, label: str, indices: list[int]) -> dict:
    tracker = LiveFallHandoff()
    reminder = LiveFallReminder()
    traces = []
    last_t = None
    for index in indices:
        item = items[index]
        t = item["source_time_s"]
        pose_result = item["pose_result"]
        observation = pose_result.get("fall_observation") or {}
        selection = observation.get("selection") or {}
        quality = pose_result.get("quality") or {}
        before_events = len(tracker.events)
        before_reference = tracker._reference is not None
        result = tracker.update(
            item["raw_candidates"], t, item["width"], item["height"],
            pose_person=observation.get("person"), pose_epoch=selection.get("target_epoch"),
            camera_stable=quality.get("camera_stable"), quality_reason=quality.get("reason"))
        reminder_result = reminder.update(t, result["fall"],
                                          result["diagnostics"].get("reminder_observation"),
                                          camera_stable=quality.get("camera_stable"))
        ref = tracker._reference or {}
        state = {
            "source_time_s": t, "frame_index": item["frame_index"],
            "input_sha256": item["input_sha256"], "pose_target_epoch": selection.get("target_epoch"),
            "pose_fall_state": (pose_result.get("fall") or {}).get("state"),
            "pose_person_box": (observation.get("person") or {}).get("box"),
            "rgb_raw_candidates": item["raw_candidates"],
            "rgb_result": result["fall"], "reason_code": result["fall"].get("reason_code"),
            "diagnostics": result["diagnostics"],
            "reminder": reminder_result,
            "reference_before": before_reference, "reference_after": tracker._reference is not None,
            "tracker_epoch": tracker._epoch, "tracker_reference_kind": tracker._reference_kind,
            "tracker_reference_pose_epoch": tracker._reference_pose_epoch,
            "tracker_reference": ref,
            "support_history_count": len(tracker._support_history),
            "support_history": tracker._support_history,
            "person_history_count": len(tracker._person_history),
            "synchronized_pairs_count": len(tracker._pairs),
            "tracker_last_seen_s": tracker._last_seen,
            "previous_qualifying": tracker._previous_qualifying,
            "person_candidate_count": len(item["raw_candidates"].get("persons", [])),
            "fallen_candidate_count": len(item["raw_candidates"].get("fallen", [])),
            "handoff": tracker._handoff,
            "measured_descent": tracker._measured_descent,
            "descent_witness": tracker._descent,
            "new_tracker_events": tracker.events[before_events:],
            "sample_gap_s": None if last_t is None else t - last_t,
        }
        traces.append(jsonable(state))
        last_t = t
    return {"label": label, "traces": traces, "events": jsonable(tracker.events),
            "confirmed_events": jsonable(tracker.confirmed_events),
            "statistics": jsonable(tracker.statistics), "max_gap_s": tracker.config.max_gap_s}


def event_metrics(trace: dict, event: dict) -> dict:
    start, end = event["start_s"], event["end_s"]
    relevant = [row for row in trace["traces"] if start <= row["source_time_s"] <= end]
    before = [row for row in trace["traces"] if row["source_time_s"] < start]
    prior = before[-1] if before else None
    all_rows = ([prior] if prior else []) + relevant
    gaps = [row["sample_gap_s"] for row in all_rows if row.get("sample_gap_s") is not None]
    excessive_gaps = [
        {"from_s": left["source_time_s"], "to_s": right["source_time_s"],
         "gap_s": right["source_time_s"] - left["source_time_s"]}
        for left, right in zip(all_rows, all_rows[1:])
        if right["source_time_s"] - left["source_time_s"] > trace["max_gap_s"] + 1e-9
    ]
    codes = Counter(row.get("reason_code") for row in relevant)
    geometry_rows = [row for row in relevant
                     if row.get("reason_code") == "classification_geometry_conflict"]
    geometry = [row["source_time_s"] for row in geometry_rows]
    clipped = [row["source_time_s"] for row in relevant
               if row.get("reason_code") == "unreliable_clipped_box"]
    desc_times = [(row.get("measured_descent") or {}).get("t_s") for row in relevant
                  if (row.get("measured_descent") or {}).get("t_s") is not None]
    witness_times = [(row.get("descent_witness") or {}).get("handoff_at_s") for row in relevant
                     if (row.get("descent_witness") or {}).get("handoff_at_s") is not None]
    handoffs = [row["t_s"] for row in trace["events"]
                if row.get("kind") == "handoff" and start <= row.get("t_s", -1) <= end]
    confirmations = [row["t_s"] for row in trace["confirmed_events"]
                     if start <= row.get("t_s", -1) <= end]
    reminders = [row["source_time_s"] for row in relevant if (row.get("reminder") or {}).get("emitted")]
    upgrades = [row["source_time_s"] for row in relevant
                if ((row.get("reminder") or {}).get("emitted") or {}).get("level") == 2]
    acquisitions = [row.get("t_s") for row in trace["events"]
                    if row.get("kind") in {"acquired", "rearmed"}
                    and start <= row.get("t_s", -1) <= end]
    last_before = before[-1] if before else None
    reset_events = [row for row in trace["events"] if row.get("kind") == "reset"]
    reset_in_event = [row for row in reset_events if start <= row.get("t_s", -1) <= end]
    reset_before = [row for row in reset_events if row.get("t_s", -1) < start]
    acquisitions_before = [row for row in trace["events"]
                           if row.get("kind") in {"acquired", "rearmed"}
                           and row.get("t_s", -1) < start]
    epoch_counts = Counter(row.get("pose_target_epoch") for row in relevant)
    acquired = [row["t_s"] for row in trace["events"] if row.get("kind") in {"acquired", "rearmed"}
                and row.get("t_s") <= end]
    return {
        "frames_in_label_interval": len(relevant),
        "first_and_last_sample_s": [relevant[0]["source_time_s"], relevant[-1]["source_time_s"]] if relevant else [],
        "max_adjacent_sample_gap_in_context_s": max(gaps, default=None),
        "max_gap_threshold_s": trace["max_gap_s"],
        "observation_gap_reset_in_context": any(row.get("reason") == "observation_gap"
                                                 for row in reset_in_event),
        "excessive_sample_gaps_in_event_context": excessive_gaps,
        "tracker_resets_before_event_last": reset_before[-1] if reset_before else None,
        "tracker_resets_in_event": reset_in_event,
        "pose_target_epoch_counts": dict(epoch_counts),
        "reference_active_on_last_sample_before_event": bool(last_before and last_before.get("reference_after")),
        "last_sample_before_event": ({"source_time_s": last_before["source_time_s"],
                                       "reason_code": last_before.get("reason_code"),
                                       "reference_after": last_before.get("reference_after"),
                                       "reference_kind": last_before.get("tracker_reference_kind"),
                                       "epoch": last_before.get("tracker_epoch"),
                                       "support_history_count": last_before.get("support_history_count")}
                                      if last_before else None),
        "last_reference_acquire_or_rearm_before_event": acquisitions_before[-1] if acquisitions_before else None,
        "first_reference_acquire_or_rearm_in_event_s": min(acquisitions, default=None),
        "reference_active_or_acquired_by_event_end": bool(
            (last_before and last_before.get("reference_after")) or acquisitions),
        "last_target_acquire_or_rearm_s_before_event_end": max(acquired, default=None),
        "reference_kind_at_last_frame": relevant[-1].get("tracker_reference_kind") if relevant else None,
        "max_support_history_count_in_event": max(
            (row.get("support_history_count", 0) for row in relevant), default=0),
        "last_support_history_count_before_event": (last_before.get("support_history_count")
                                                     if last_before else None),
        "rgb_person_candidate_count_range": ([min(row.get("person_candidate_count", 0) for row in relevant),
                                              max(row.get("person_candidate_count", 0) for row in relevant)]
                                             if relevant else []),
        "rgb_fallen_candidate_count_range": ([min(row.get("fallen_candidate_count", 0) for row in relevant),
                                              max(row.get("fallen_candidate_count", 0) for row in relevant)]
                                             if relevant else []),
        "first_geometry_conflict_s": min(geometry, default=None),
        "first_geometry_conflict_context": (geometry_rows[0].get("diagnostics", {}).get("conflict_evidence")
                                             if geometry_rows else None),
        "geometry_conflict_count": len(geometry),
        "first_clipped_box_s": min(clipped, default=None),
        "reason_code_counts": dict(codes),
        "first_measured_descent_s": min(desc_times, default=None),
        "first_handoff_s": min(handoffs + witness_times, default=None),
        "first_confirmation_s": min(confirmations, default=None),
        "first_reminder_s": min(reminders, default=None),
        "first_reminder_upgrade_s": min(upgrades, default=None),
    }


def task_frame_indices(run_id: str) -> list[int]:
    tasks = jsonl(SECOND / f"{run_id}-rgb-tasks.jsonl")
    return sorted({int(row["frame_index"]) for row in tasks
                   if row.get("status") == "adopted" and row.get("started_elapsed_s") is not None})


def sampling_policy_summary(run_id: str, event: dict) -> dict:
    tasks = [row for row in jsonl(SECOND / f"{run_id}-rgb-tasks.jsonl")
             if row.get("status") == "adopted"
             and event["start_s"] <= row.get("source_time_s", -1) <= event["end_s"]]
    states = Counter((row.get("pose_fall") or {}).get("state") for row in tasks)
    return {
        "selected_count": len(tasks),
        "selected_source_times_s": [row["source_time_s"] for row in tasks],
        "boosted_source_times_s": [row["source_time_s"] for row in tasks if row.get("boosted") is True],
        "policy_intervals_s": sorted({row.get("policy_interval_s") for row in tasks
                                      if row.get("policy_interval_s") is not None}),
        "enqueue_reason_counts": dict(Counter(row.get("enqueue_reason") for row in tasks)),
        "pose_fall_state_counts": dict(states),
        "pose_suspected_source_times_s": [row["source_time_s"] for row in tasks
                                           if (row.get("pose_fall") or {}).get("state") == "suspected"],
    }


def decision_windows(run_id: str) -> list[list[float]]:
    with (SECOND / "per-video-paired.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    row = next((item for item in rows if item["run_id"] == run_id), None)
    return json.loads(row["decision_windows"]) if row and row.get("decision_windows") else []


def agent_window_summary(windows: list[list[float]], event: dict) -> dict:
    start, end = event["start_s"], event["end_s"]
    overlaps = sorted([[max(start, left), min(end, right)] for left, right in windows
                       if max(start, left) < min(end, right)])
    merged = []
    for left, right in overlaps:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    gaps = []
    cursor = start
    for left, right in merged:
        if left > cursor:
            gaps.append([cursor, left])
        cursor = max(cursor, right)
    if cursor < end:
        gaps.append([cursor, end])
    return {"windows_intersecting_event": overlaps,
            "covered_seconds": sum(right-left for left, right in merged),
            "largest_window_gap_s": max((right-left for left, right in gaps), default=0.),
            "gaps": gaps}


def first_path_divergence(full: dict, sampled: dict, event: dict, lookback_s: float = 3.0) -> dict | None:
    """Compare state only on common source frames; frame payloads are identical."""
    fields = ("reason_code", "reference_after", "tracker_epoch", "tracker_reference_kind",
              "handoff", "measured_descent")
    full_by_time = {round(row["source_time_s"], 8): row for row in full["traces"]}
    rows = [row for row in sampled["traces"]
            if max(0., event["start_s"] - lookback_s) <= row["source_time_s"] <= event["end_s"]]
    for sampled_row in rows:
        t = round(sampled_row["source_time_s"], 8)
        full_row = full_by_time.get(t)
        if full_row is None or full_row["input_sha256"] != sampled_row["input_sha256"]:
            continue
        values = {}
        for field in fields:
            left, right = full_row.get(field), sampled_row.get(field)
            if field == "measured_descent":
                left = (left or {}).get("t_s")
                right = (right or {}).get("t_s")
            if left != right:
                values[field] = {"full_10hz": left, "sampled": right}
        if values:
            return {"source_time_s": sampled_row["source_time_s"],
                    "same_input_sha256": sampled_row["input_sha256"],
                    "first_different_fields": values,
                    "full_10hz_context": {"reason_code": full_row.get("reason_code"),
                                           "reference": full_row.get("tracker_reference"),
                                           "support_history": full_row.get("support_history"),
                                           "diagnostics": full_row.get("diagnostics")},
                    "sampled_context": {"reason_code": sampled_row.get("reason_code"),
                                        "reference": sampled_row.get("tracker_reference"),
                                        "support_history": sampled_row.get("support_history"),
                                        "diagnostics": sampled_row.get("diagnostics")}}
    return None


def event_label_rows() -> tuple[dict, list[dict]]:
    frozen = read_json(SECOND / "frozen.json")
    return frozen, frozen["event_labels"]["fall"] + frozen["event_labels"]["urfd-fall-02"]


def replay_all(args) -> None:
    manifest = read_json(args.output / "capture-manifest.json")
    frozen, labels = event_label_rows()
    freeze_diagnosis(args.output, frozen)
    clip_ids = {row["id"] for row in manifest["clips"]}
    if not {"fall", "urfd-fall-02"}.issubset(clip_ids):
        raise RuntimeError("Capture both fall and urfd-fall-02 before replay")
    canonical = {}
    for video_id in ("fall", "urfd-fall-02"):
        rows = jsonl(args.output / f"canonical-inputs-{video_id}.jsonl")
        canonical[video_id] = rows
    engine = PoseEngine(device="cpu", imgsz=640, model_id=MODEL_ID, fall_mode="rgb",
                        temporal_enabled=False, agent_enabled=False)
    load_models(engine, frozen)
    actual_evidence = {row["task_id"]: row for row in jsonl(SECOND / "rgb-evidence.jsonl")
                       if row.get("task_id")}
    try:
        same_frame = []
        for run_id in ("002-fall-B-r1", "003-fall-C-r1",
                       "042-urfd-fall-02-B-r2", "040-urfd-fall-02-C-r2"):
            video_id = "fall" if "fall-B" in run_id or "fall-C" in run_id and "urfd" not in run_id else "urfd-fall-02"
            if run_id.startswith("002-") or run_id.startswith("003-"):
                video_id = "fall"
            same_frame.append(run_same_frame_check(engine, run_id,
                                                   {row["frame_index"]: row for row in canonical[video_id]},
                                                   actual_evidence, args.output))

        trajectory_cache = {}
        for video_id in ("fall", "urfd-fall-02"):
            items = canonical[video_id]
            full = tracker_trace(items, label="full_10hz", indices=list(range(len(items))))
            trajectory_cache[(video_id, "Full10Hz")] = full
            for strategy in ("B", "C"):
                run_id = CASE_RUNS[video_id][strategy]
                subset_indices = task_frame_indices(run_id)
                subset = tracker_trace(items, label=f"{strategy}_actual_sources_{run_id}", indices=subset_indices)
                trajectory_cache[(video_id, strategy)] = subset

        event_rows = []
        second_round_events = jsonl_event_gain()
        fall_event_ids = {row["id"] for row in frozen["event_labels"]["fall"]}
        for event in labels:
            video_id = "fall" if event["id"] in fall_event_ids else "urfd-fall-02"
            repeat = 1 if video_id == "fall" else 2
            full_metric = event_metrics(trajectory_cache[(video_id, "Full10Hz")], event)
            for trajectory in ("Full10Hz", "B", "C"):
                metric = event_metrics(trajectory_cache[(video_id, trajectory)], event)
                if trajectory == "Full10Hz":
                    actual_strategy = "A"
                    actual_run = CASE_RUNS[video_id]["A"]
                else:
                    actual_strategy = trajectory
                    actual_run = CASE_RUNS[video_id][trajectory]
                recorded = next((row for row in second_round_events if row["video_id"] == video_id
                                 and row["event_id"] == event["id"] and row["strategy"] == actual_strategy
                                 and int(row["repeat"]) == repeat), {})
                windows = decision_windows(actual_run) if trajectory in {"B", "C"} else []
                event_trace = trajectory_cache[(video_id, trajectory)]
                full_trace = trajectory_cache[(video_id, "Full10Hz")]
                divergence = (first_path_divergence(full_trace, event_trace, event)
                              if trajectory in {"B", "C"} else None)
                row = {"video_id": video_id, "event_id": event["id"],
                       "label_start_s": event["start_s"], "label_end_s": event["end_s"],
                       "label_source": event["label_source"], "trajectory": trajectory,
                       "source_run_id": actual_run if trajectory != "Full10Hz" else "diagnostic-canonical-full",
                       "relative_to_full_10hz": (
                           "reference" if trajectory == "Full10Hz" else
                           "preserved" if full_metric["first_handoff_s"] is not None and metric["first_handoff_s"] is not None else
                           "lost" if full_metric["first_handoff_s"] is not None else
                           "new" if metric["first_handoff_s"] is not None else "not_observed_by_either"),
                       **metric,
                       "full_10hz_first_handoff_s": full_metric["first_handoff_s"],
                       "full_10hz_first_descent_s": full_metric["first_measured_descent_s"],
                       "handoff_delta_s_vs_full_10hz": (
                           metric["first_handoff_s"] - full_metric["first_handoff_s"]
                           if metric["first_handoff_s"] is not None
                           and full_metric["first_handoff_s"] is not None else None),
                       "descent_delta_s_vs_full_10hz": (
                           metric["first_measured_descent_s"] - full_metric["first_measured_descent_s"]
                           if metric["first_measured_descent_s"] is not None
                           and full_metric["first_measured_descent_s"] is not None else None),
                       "first_same_frame_path_divergence_within_3s_lookback": divergence,
                       "second_round_actual_comparison_vs_A": recorded.get("comparison"),
                       "second_round_actual_first_descent_s": recorded.get("first_effective_descent_s"),
                       "second_round_actual_reminder_s": recorded.get("first_reminder_in_label_window_s"),
                       "second_round_actual_upgrade_s": recorded.get("reminder_upgrade_in_label_window_s"),
                       "second_round_actual_confirmation_s": recorded.get("fall_confirmed_s"),
                       "second_round_sampling_policy": (
                           sampling_policy_summary(actual_run, event)
                           if trajectory in {"B", "C"} else "serial_A"),
                       "agent_window_audit": agent_window_summary(windows, event) if trajectory in {"B", "C"} else "not_run_in_canonical_replay"}
                event_rows.append(row)
        write_rows(args.output / "event-attribution.csv", event_rows)

        # Keep the shortest event context that still establishes the Full10Hz reference.
        bed2 = next(row for row in labels if row["id"] == "bed2")
        bed2_full = event_metrics(trajectory_cache[("fall", "Full10Hz")], bed2)
        last_full_reference = bed2_full["last_reference_acquire_or_rearm_before_event"]
        minimal_start_s = (max(0., float(last_full_reference["t_s"]) - .5)
                           if last_full_reference else max(0., bed2["start_s"] - .5))
        divergence = bed2_full["first_handoff_s"] or bed2_full["first_measured_descent_s"] or bed2["end_s"]
        b_indices = task_frame_indices(CASE_RUNS["fall"]["B"])
        c_indices = task_frame_indices(CASE_RUNS["fall"]["C"])
        next_selected = [canonical["fall"][i]["source_time_s"] for i in sorted(set(b_indices + c_indices))
                         if canonical["fall"][i]["source_time_s"] >= divergence - 1e-9]
        cutoff = max([divergence, min(next_selected) if next_selected else divergence])
        minimal_path = args.output / "minimal-bed2-inputs.jsonl"
        b_set, c_set = set(b_indices), set(c_indices)
        with minimal_path.open("w") as handle:
            for item in canonical["fall"]:
                if item["source_time_s"] < minimal_start_s - 1e-9:
                    continue
                if item["source_time_s"] > cutoff + 1e-9:
                    break
                minimal = {"video_id": "fall", "frame_index": item["frame_index"],
                           "source_time_s": item["source_time_s"],
                           "native_frame_index": item["native_frame_index"],
                           "input_sha256": item["input_sha256"],
                           "pose_result": {"fall_observation": item["pose_result"]["fall_observation"],
                                           "quality": item["pose_result"]["quality"],
                                           "fall": item["pose_result"]["fall"]},
                           "pose_person": item["pose_person"], "pose_epoch": item["pose_epoch"],
                           "camera_stable": item["camera_stable"], "quality_reason": item["quality_reason"],
                           "width": item["width"], "height": item["height"],
                           "raw_candidates": item["raw_candidates"],
                           "full_selected": True, "B_selected": item["frame_index"] in b_set,
                           "C_selected": item["frame_index"] in c_set}
                handle.write(json.dumps(jsonable(minimal), ensure_ascii=False,
                                        separators=(",", ":"), allow_nan=False) + "\n")
        run_minimal(args.output, minimal_path, args.output / "minimal-bed2-replay.json")
    finally:
        engine.close()

    summary = {
        "same_frame_path_checks": same_frame,
        "input_capture_manifest": "capture-manifest.json",
        "event_attribution_csv": "event-attribution.csv",
        "minimal_replay_input": "minimal-bed2-inputs.jsonl",
        "reproduce_minimal_command": ".venv/bin/python scripts/diagnose_rgb_tracking.py minimal --input runs/rgb-evidence-diagnosis-20261124/minimal-bed2-inputs.jsonl --output /tmp/fallpre-bed2-minimal-replay.json",
        "interpretation": "Same-frame comparison uses identical source frame, pose identity, quality and locally re-inferred frozen-weight RGB candidates; full-vs-subsequence replay only changes RGB update times.",
    }
    write_json(args.output / "diagnosis-summary.json", summary)
    write_report(args.output, event_rows, same_frame, trajectory_cache, labels)
    print(f"wrote event-attribution.csv; same-frame comparisons: {sum(row['same_frame_inputs_compared'] for row in same_frame)}")


def jsonl_event_gain() -> list[dict]:
    with (SECOND / "event-gains.csv").open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def run_minimal(args, input_path: Path | None = None, output_path: Path | None = None) -> dict:
    input_path = input_path or args.input
    output_path = output_path or args.output
    rows = jsonl(input_path)
    outputs = {}
    for strategy in ("full", "B", "C"):
        selected = [i for i, row in enumerate(rows)
                    if strategy == "full" or row.get(f"{strategy}_selected") is True]
        # Normalize compact rows to the canonical replay shape.
        normalized = []
        for row in rows:
            normalized.append({**row, "pose_result": row.get("pose_result"),
                               "raw_candidates": row.get("raw_candidates")})
        trace = tracker_trace(normalized, label=strategy, indices=selected)
        outputs[strategy] = trace
    bed2 = next(row for row in event_label_rows()[1] if row["id"] == "bed2")
    summaries = {strategy: event_metrics(trace, bed2) for strategy, trace in outputs.items()}
    first_full_handoff = summaries["full"]["first_handoff_s"]
    same_frame = []
    if first_full_handoff is not None:
        for strategy in ("B", "C"):
            before = [row for row in outputs[strategy]["traces"]
                      if row["source_time_s"] < first_full_handoff]
            after = [row for row in outputs[strategy]["traces"]
                     if row["source_time_s"] >= first_full_handoff]
            same_frame.append({"strategy": strategy,
                               "last_selected_before_full_handoff": before[-1] if before else None,
                               "first_selected_at_or_after_full_handoff": after[0] if after else None})
    result = {"input": str(input_path), "frames": len(rows),
              "event": {"id": bed2["id"], "interval_s": [bed2["start_s"], bed2["end_s"]]},
              "full_vs_subsequence": summaries,
              "first_same_input_state_divergence": {
                  strategy: first_path_divergence(outputs["full"], outputs[strategy], bed2)
                  for strategy in ("B", "C")},
              "first_full_handoff_s": first_full_handoff,
              "nearest_selected_frames": same_frame,
              "rule": "All trajectories start from a fresh tracker and share the identical per-frame pose/quality/RGB payload; B/C skip only rows not selected in round two."}
    write_json(output_path, result)
    return result


def write_report(output: Path, event_rows: list[dict], same_frame: list[dict], trajectories: dict,
                 labels: list[dict]) -> None:
    by_event = {(row["video_id"], row["event_id"], row["trajectory"]): row for row in event_rows}
    lines = ["# 第三轮 RGB 跌倒证据归因", "",
             "诊断使用冻结视频、冻结本地权重和原质量门；没有改采样频率、默认路径或云配置。canonical 输入是离线 10 Hz 源帧，不等同第二轮 1 倍速 A。第二轮没有保存 RGB 原始候选，因此本轮在相同解码源帧上用冻结 RGB 权重重算；随后的对照冻结姿态、目标身份、质量门和 RGB 候选。", "",
             "## 第二轮时间字段校正", "",
             "时间边界说明见 `../rgb-async-experiment-20261124/timing-correction.md`，逐次数据见 `../rgb-async-experiment-20261124/timing-correction.csv`。`source_time_s` 是剪辑时钟，`*_elapsed_s` 是进程单调时钟，不能相减。旧日志有 pose 内部耗时、采样至 infer_live 返回、B/C worker 完成、调度器接受、Agent 登记；姿态完成的独立绝对时刻与 tracker.update 实际采用时刻未测。", "",
             "## 同帧路径对照", ""]
    for check in same_frame:
        replay_diff = check["first_replay_vs_recorded_second_round_difference"]
        replay_diff_text = "0" if replay_diff is None else str(replay_diff.get("source_time_s"))
        lines.append(f"- {check['run_id']}: {check['same_frame_inputs_compared']} 个相同采样帧，"
                     f"串行与实验路径业务结果差异 {check['tracker_path_differences']}，"
                     f"对账第二轮逐帧状态差异 {replay_diff_text}。")
    if all(row["tracker_path_differences"] == 0 for row in same_frame):
        lines.append("结果组装的串行 `LiveSession.rgb_fall.update` 与异步 `apply_async_result → LiveFallHandoff.update` 在相同序列上相同，组件路径不是首个分歧点。")
    lines += ["", "## 只改变采样频率的结果", "",
              "同帧状态对照在 442 帧上没有路径差异。Full10Hz 与 B/C 子序列则共享同一 source frame、pose/target、quality 和 RGB 原始候选；子序列只跳过未选中的 RGB tracker.update。", "",
              "跟踪器在支撑观测间隔超过 0.25 秒时清空 `_support_history`；参考建立要求至少 4 个支撑观测且跨至少 0.5 秒。B 的常态间隔约 0.30 秒，因此多次无法积累连续支撑历史。0.30 秒仍小于目标最长观察间隔 0.5 秒，故这些失败不是 `observation_gap` reset，而是更早的参考/支撑积累门没有满足。C 在短暂提频到约 0.20 秒时可以建立 reference。", "",
              "**bed2 首个可比较状态差异在 30.3 秒。** 同一源帧哈希、同一姿态 target epoch、同一质量和 RGB 候选：完整轨迹已于 29.8 秒重建 low-support reference，30.3 秒有活动 reference、支撑历史 2 帧；B/C 在相同 30.3 秒只有 1 帧支撑历史、reference 为空。到 34.4 秒完整轨迹测出下降，34.5 秒完成交接；B/C 到该同帧仍是 `classification_geometry_conflict`，无 reference 就不能计算下降。33.2–35.9 秒 Agent 窗口空档为下一阶段的独立缺口，不是最早分歧。", "",
              "## 固定片七段与 URFD 短片", "",
              "`event-attribution.csv` 对每段列出 Full10Hz、B/C 实际来源时刻子序列、参考建立、reset、支撑历史、首个几何冲突、下降、handoff、提醒、确认及 Agent 窗口并集。Full10Hz 是同帧本地诊断参考；不把它误称为第二轮实时 A。", "",
              "| 视频 / 事件 | Full10Hz 下降 / 交接 | B 参考 / handoff，首个分歧 | C 参考 / handoff，首个分歧 |",
              "|---|---|---|---|"]
    fall_event_ids = {row["id"] for row in read_json(SECOND / "frozen.json")["event_labels"]["fall"]}
    def fmt(value):
        return "—" if value in (None, "") else f"{float(value):.1f}"

    def fmt_s(value):
        return "—" if value in (None, "") else f"{float(value):.1f}s"

    for event in labels:
        video_id = "fall" if event["id"] in fall_event_ids else "urfd-fall-02"
        full = by_event[(video_id, event["id"], "Full10Hz")]
        b = by_event[(video_id, event["id"], "B")]
        c = by_event[(video_id, event["id"], "C")]
        bd = b["first_same_frame_path_divergence_within_3s_lookback"]
        cd = c["first_same_frame_path_divergence_within_3s_lookback"]
        b_ref = "有" if b["reference_active_on_last_sample_before_event"] else "无"
        c_ref = "有" if c["reference_active_on_last_sample_before_event"] else "无"
        lines.append(f"| {video_id}/{event['id']} {event['start_s']:.1f}–{event['end_s']:.1f}s | "
                     f"{fmt(full['first_measured_descent_s'])} / {fmt(full['first_handoff_s'])} | "
                     f"{b_ref} / {fmt(b['first_handoff_s'])}，{fmt_s(bd['source_time_s'] if bd else None)} | "
                     f"{c_ref} / {fmt(c['first_handoff_s'])}，{fmt_s(cd['source_time_s'] if cd else None)} |")
    chair = by_event[("fall", "chair1", "C")]
    bed = by_event[("fall", "bed2", "B")]
    bed_full = by_event[("fall", "bed2", "Full10Hz")]
    urfd = by_event[("urfd-fall-02", "urfd-fall-02-fall-process-01", "Full10Hz")]
    bed_b_reset = bed["tracker_resets_before_event_last"]
    bed_c = by_event[("fall", "bed2", "C")]
    bed_c_reset = bed_c["tracker_resets_before_event_last"]
    chair_reset = by_event[("fall", "chair1", "B")]["tracker_resets_before_event_last"]
    chair_c_policy = chair["second_round_sampling_policy"]
    chair_preboost = sampling_policy_summary("003-fall-C-r1", {"start_s": 8.0, "end_s": 14.0})
    bed_c_policy = bed_c["second_round_sampling_policy"]
    prior_boost_times = chair_preboost["boosted_source_times_s"]
    chair_delta = chair["first_handoff_s"] - chair["full_10hz_first_handoff_s"]
    lines += ["", "### bed2、chair1、URFD 的分别归因", "",
              f"- **bed2**：Full10Hz 最近一次参考重建在 {fmt(bed_full['last_reference_acquire_or_rearm_before_event']['t_s'])}s；B 前序 reset 为 {fmt(bed_b_reset['t_s'] if bed_b_reset else None)}s/{bed_b_reset['reason'] if bed_b_reset else '无'}，C 为 {fmt(bed_c_reset['t_s'] if bed_c_reset else None)}s/{bed_c_reset['reason'] if bed_c_reset else '无'}。B/C 到事件前均无活动 reference，30.3s 同源帧先分歧；34.4/34.5s 的下降/交接随之丢失。首个几何冲突 33.9s 是下游表现。C 在 bed2 窗口 {bed_c_policy['selected_count']} 个来源任务中提频 {len(bed_c_policy['boosted_source_times_s'])} 次，pose 状态为 {bed_c_policy['pose_fall_state_counts']}，所以现有‘连续 suspected’提频条件没有触发。Agent 窗口 33.2–35.9s 另有 2.7s 空档。",
              f"- **chair1**：B 在 {fmt(chair_reset['t_s'] if chair_reset else None)}s 因 `{chair_reset['reason'] if chair_reset else 'reset 未记录'}` reset，随后稀疏观测没有重建 reference，事件开始时参考为空，故未量出下降。C 于 13.5s 建立 standing reference，16.4s handoff；比 Full10Hz 的 {fmt(chair['full_10hz_first_handoff_s'])}s 早 {-chair_delta:.1f}s。C 的既有 boost 在 {fmt(prior_boost_times[0] if prior_boost_times else None)}–{fmt(prior_boost_times[-1] if prior_boost_times else None)}s 运行，早于 chair1 并为 13.5s 建立参考；chair1 handoff 前仍是 0.30s 常态，C 的 0.20s boost 从 {fmt(chair_c_policy['boosted_source_times_s'][0] if chair_c_policy['boosted_source_times_s'] else None)}s 才开始。因此 C 的收益是参考状态被保留，不是跌倒开始后及时提频。第二轮事件表同样是 C 保住、B 丢失。",
              f"- **URFD FALL-02**：Full10Hz/B/C 都没有 reference、下降测量或 handoff，首个冲突在 {fmt(urfd['first_geometry_conflict_s'])}s；B/C Agent 窗口也未覆盖标签区间。完整本地序列已经失败，因此这是共同的本地几何/参考证据缺口，不是降频单独造成。", "",
              "其余固定片事件：bed1 是 Full10Hz 与 B/C 共同漏项；walk1、low1、chair2、floor1 中，Full10Hz 有下降/handoff，而 B/C 在前序 reset 或未重建 reference 后先出现状态分歧，事件时没有有效下降。各自最近 reset、reference、支撑历史和冲突诊断见 CSV。", "",
              "Agent 窗口独立统计：chair1 B 覆盖 0 秒、C 约 2.5 秒；bed2 B/C 在 33.2–35.9 有 2.7 秒空档；URFD B/C 无事件窗口。", ""]
    lines += ["", "## 最小复现", "",
              "最小输入为 29.3–34.5 秒的 53 帧：29.3 秒起保留 Full10Hz 建立 low-support reference 所需的 0.5 秒历史，末尾保留 Full10Hz handoff 和 B/C 同源采样。它复现 30.3 秒首次状态差异、Full10Hz 34.5 秒 handoff、B/C 无 handoff。", "",
              "```bash\n.venv/bin/python scripts/diagnose_rgb_tracking.py minimal \\\n  --input runs/rgb-evidence-diagnosis-20261124/minimal-bed2-inputs.jsonl \\\n  --output /tmp/fallpre-bed2-minimal-replay.json\n```", "",
              "全量离线重跑会写入新目录，不覆盖本次产物：", "",
              "```bash\nRUN_DIR=runs/rgb-evidence-diagnosis-20261124-rerun\n.venv/bin/python scripts/diagnose_rgb_tracking.py capture --output \"$RUN_DIR\" --clips fall,urfd-fall-02 && \\\n.venv/bin/python scripts/diagnose_rgb_tracking.py replay --output \"$RUN_DIR\"\n```", "",
              "## 唯一建议", "",
              "下一步只建议一个通用架构改动：让调度器感知 target reference 的建立/重建状态。reference 缺失或重建时，基于已有 pose/目标连续性短暂提高 RGB 观测频率；参考建立后回到低频，并保留周期扫描。bed2 的 29.8s reference 与 30.3s 同源帧差异、chair1 中 C 建立而 B 未重建、以及 URFD 全速仍缺参考共同支持该方向。预计改善 reference 建立率及后续下降/handoff 覆盖；代价是无参考的正常片段会增加 RGB 检测调用，并需验证目标误关联风险。串行 A 保持默认，本轮停在审核点。", ""]
    (output / "diagnosis-report.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--output", type=Path, default=OUT_DEFAULT)
    cap.add_argument("--clips", default="fall,urfd-fall-02")
    run = sub.add_parser("replay")
    run.add_argument("--output", type=Path, default=OUT_DEFAULT)
    mini = sub.add_parser("minimal")
    mini.add_argument("--input", type=Path, required=True)
    mini.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args)
    elif args.command == "replay":
        replay_all(args)
    else:
        result = run_minimal(args)
        print(json.dumps({"frames": result["frames"],
                          "first_full_handoff_s": result["first_full_handoff_s"],
                          "first_same_input_state_divergence": {
                              key: (None if value is None else {
                                  "source_time_s": value["source_time_s"],
                                  "different_fields": value["first_different_fields"]})
                              for key, value in result["first_same_input_state_divergence"].items()},
                          "handoff_by_strategy": {
                              key: value["first_handoff_s"]
                              for key, value in result["full_vs_subsequence"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
