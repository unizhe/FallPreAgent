"""Paired 1x local-file replay of the frozen clips for serial/parallel RGB inference."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from webcam_pose_demo import PoseEngine, cv2, model_spec  # noqa: E402
from fallpre.agent_api import AgentRuntime  # noqa: E402
from fallpre.decision_config import load_decision_config  # noqa: E402
from fallpre.runtime_resources import sha256  # noqa: E402

STEP = 0.1
POLL_S = 0.02


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def encode(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, 960 / width, 720 / height)
    if scale < 1:
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return jpeg.tobytes()


def decode_grid(path: Path, duration: float):
    """Choose the latest decoded source frame at or before each 10 Hz candidate time."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = math.ceil(duration / STEP - 1e-9)
    grid = []
    first_pts = None
    previous = None
    index = 0
    next_candidate = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if first_pts is None:
                first_pts = pts
            pts -= first_pts
            while next_candidate < count and next_candidate * STEP < pts - 1e-9 and previous is not None:
                candidate_s = next_candidate * STEP
                grid.append({"source_s": candidate_s, "frame_pts_s": previous[0],
                             "native_frame_index": previous[1], "jpeg": previous[2]})
                next_candidate += 1
            previous = (pts, index, encode(frame))
            index += 1
        if previous is None or fps <= 0:
            raise RuntimeError(f"Invalid video: {path}")
        while next_candidate < count:
            candidate_s = next_candidate * STEP
            grid.append({"source_s": candidate_s, "frame_pts_s": previous[0],
                         "native_frame_index": previous[1], "jpeg": previous[2]})
            next_candidate += 1
        if len(grid) != count:
            raise RuntimeError(f"Expected {count} candidates, decoded {len(grid)} from {path}")
        return grid, {"duration_s": round(index / fps, 6), "frame_count": index,
                      "nominal_fps": fps, "first_pts_s": first_pts,
                      "last_pts_s": previous[0], "candidate_count": count}
    finally:
        cap.release()


def compact_result(result, receipt, scheduled_s, observed_source_s, started_elapsed_s, finished_elapsed_s,
                   registered_elapsed_s, frame):
    fall = result.get("fall") or {}
    reminder = result.get("fall_reminder") or {}
    events = []
    for transition in fall.get("transitions") or []:
        if transition.get("kind") in {"descent", "handoff", "confirmed", "recovery", "state"}:
            events.append({k: transition.get(k) for k in (
                "kind", "t_s", "state", "target_epoch", "event_id", "previous_event_id",
                "reason_code", "reference_kind", "recovery_scope", "event_type", "descent_witness")
                if k in transition})
    return {
        "candidate_index": frame["candidate_index"],
        "scheduled_source_s": scheduled_s,
        "frame_pts_s": frame["frame_pts_s"],
        "native_frame_index": frame["native_frame_index"],
        "observed_source_s": observed_source_s,
        "inference_started_elapsed_s": started_elapsed_s,
        "inference_finished_elapsed_s": finished_elapsed_s,
        "registered_elapsed_s": registered_elapsed_s,
        "source_to_registration_ms": max(0.0, registered_elapsed_s * 1000 - observed_source_s * 1000),
        "source_type": "video",
        "inference_pair": result.get("inference_pair"),
        "local_visual_ms": result.get("local_visual_ms"),
        "quality": result.get("quality"),
        "scene_quality": result.get("scene_quality"),
        "fall": {k: fall.get(k) for k in (
            "state", "reason_code", "target_epoch", "current_target_confirmed", "current_event_id",
            "new_event", "lifecycle", "event_type", "recovery_status", "recovery_scope", "transitions")},
        "fall_events": events,
        "reminder": reminder,
        "agent": {k: receipt.get(k) for k in (
            "status", "schedule_reason", "missing_reasons", "task_id", "decision_id", "trace")},
    }


def run_one(engine, runtime, clip, grid, strategy: str, repeat: int, out: Path):
    client = uuid.uuid4().hex
    run_ref, _ = runtime.create_run(client_session_id=client, request_id=uuid.uuid4().hex, source_type="video")
    run = runtime.runs.get_run(run_ref["run_id"], client)
    output_path = out / f"{clip['id']}-r{repeat}-{strategy}.jsonl"
    output_path.write_text("")
    candidates = [{"candidate_index": i, "scheduled_source_s": point["source_s"],
                   "frame_pts_s": point["frame_pts_s"], "native_frame_index": point["native_frame_index"],
                   "status": "pending", "skip_reason": None} for i, point in enumerate(grid)]
    start = time.perf_counter()
    future = None
    future_info = None
    next_index = 0
    registered = []
    records = []
    frame_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"pair-{clip['id']}-{strategy}")

    def complete_job():
        nonlocal future, future_info
        result = future.result()
        done = time.perf_counter() - start
        receipt = runtime.observe_live(run, result, source_time=future_info["observed_source_s"])
        registered_at = time.perf_counter() - start
        row = compact_result(result, receipt, future_info["scheduled_source_s"],
                             future_info["observed_source_s"], future_info["started_elapsed_s"],
                             done, registered_at, future_info["frame"])
        row["run_id"] = run["run_id"]
        row["inference_strategy"] = strategy
        records.append(row)
        registered.append(row["observed_source_s"])
        candidates[future_info["frame"]["candidate_index"]].update(
            status="registered", registered_source_s=row["observed_source_s"],
            registered_elapsed_s=registered_at,
            registration_latency_ms=max(0, (registered_at-future_info["candidate_elapsed_s"])*1000))
        with output_path.open("a") as log:
            log.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        future = None
        future_info = None

    try:
        while next_index < len(candidates):
            elapsed = time.perf_counter() - start
            if future is not None and future.done():
                complete_job()
                continue
            source_clock = min(elapsed, clip["duration_s"])
            due_end = next_index - 1
            while due_end + 1 < len(candidates) and candidates[due_end + 1]["scheduled_source_s"] <= source_clock + 1e-9:
                due_end += 1
            if due_end >= next_index:
                if future is not None:
                    for i in range(next_index, due_end + 1):
                        candidates[i].update(status="skipped", skip_reason="inference_busy", skip_elapsed_s=elapsed)
                    next_index = due_end + 1
                else:
                    if due_end > next_index:
                        for i in range(next_index, due_end):
                            candidates[i].update(status="skipped", skip_reason="latest_due_candidate_kept",
                                                 skip_elapsed_s=elapsed)
                    chosen = due_end
                    point = candidates[chosen]
                    observed_s = max(source_clock, registered[-1] + 0.001 if registered else 0.0)
                    observed_s = min(observed_s, clip["duration_s"])
                    frame = dict(point)
                    candidate_elapsed = time.perf_counter() - start
                    started_elapsed = candidate_elapsed
                    future_info = {"frame": frame, "scheduled_source_s": point["scheduled_source_s"],
                                   "observed_source_s": observed_s, "candidate_elapsed_s": candidate_elapsed,
                                   "started_elapsed_s": started_elapsed}
                    image = cv2.imdecode(np.frombuffer(grid[chosen]["jpeg"], np.uint8), cv2.IMREAD_COLOR)
                    future = frame_pool.submit(engine.infer_live, image, run["stream_id"], observed_s,
                                               source_type="video", fall_mode="rgb",
                                               inference_strategy=strategy)
                    point["status"] = "inference_pending"
                    next_index = chosen + 1
                    continue
            if elapsed >= clip["duration_s"]:
                for i in range(next_index, len(candidates)):
                    candidates[i].update(status="skipped", skip_reason="playback_ended", skip_elapsed_s=elapsed)
                next_index = len(candidates)
                break
            time.sleep(POLL_S)

        playback_end = time.perf_counter() - start
        if future is not None:
            future.result()
            complete_job()
        local_end = time.perf_counter() - start
        page = runtime.decisions_after(run["run_id"], client, after_id=0, limit=100)
        deadline = time.monotonic() + 15
        while page["unfinished_tasks"]:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Mock Agent tasks did not drain for {run['run_id']}")
            time.sleep(.1)
            page = runtime.decisions_after(run["run_id"], client, after_id=0, limit=100)
        runtime.stop_run(run["run_id"], client)
        gaps = [b-a for a, b in zip(registered, registered[1:])]
        inference = [r["inference_pair"]["parallel_wall_ms"] for r in records if r.get("inference_pair")]
        summary = {
            "run_id": run["run_id"], "clip": clip["id"], "repeat": repeat, "group": strategy,
            "source": "offline-engine-replay, production PoseEngine.infer_live; same 10 Hz frame bytes per A/B pair",
            "duration_s": clip["duration_s"], "playback_end_elapsed_s": playback_end,
            "last_registration_elapsed_s": max((r["registered_elapsed_s"] for r in records), default=None),
            "task_drain_elapsed_s": local_end, "tail_drain_s": max(0, local_end-playback_end),
            "candidate_count": len(candidates),
            "registered_before_playback_end": sum(r["registered_elapsed_s"] <= playback_end for r in records),
            "registered_count": len(records), "skipped_count": sum(x["status"] == "skipped" for x in candidates),
            "skip_reasons": {reason: sum(x["skip_reason"] == reason for x in candidates)
                             for reason in sorted({x["skip_reason"] for x in candidates if x["skip_reason"]})},
            "max_registered_source_gap_s": max(gaps, default=None),
            "source_to_registration_ms": {
                "p50": sorted(r["source_to_registration_ms"] for r in records)[(len(records)-1)//2]
                if records else None,
                "p95": sorted(r["source_to_registration_ms"] for r in records)[math.ceil(.95*len(records))-1]
                if records else None,
                "n": len(records)},
            "inference_pair_wall_ms": {"p50": sorted(inference)[(len(inference)-1)//2] if inference else None,
                                       "p95": sorted(inference)[math.ceil(.95*len(inference))-1] if inference else None,
                                       "n": len(inference)},
            "task_count": len(page["items"]), "valid_result_count": sum(bool(x.get("result")) for x in page["items"]),
            "candidate_status_counts": {status: sum(x["status"] == status for x in candidates)
                                        for status in sorted({x["status"] for x in candidates})},
            "candidate_log": candidates,
            "local_events": [{"source_s": r["observed_source_s"], **event, "run_id": run["run_id"]}
                             for r in records for event in r["fall_events"]],
            "reminder_events": [{"source_s": r["observed_source_s"], "level": (r.get("reminder") or {}).get("level"),
                                 "run_id": run["run_id"]} for r in records if (r.get("reminder") or {}).get("emitted")],
            "records_path": str(output_path.relative_to(ROOT)),
        }
        write_json(out / f"{clip['id']}-r{repeat}-{strategy}-summary.json", summary)
        print(f"DONE {clip['id']} repeat={repeat} {strategy}: {summary['registered_count']}/{len(candidates)} registered; "
              f"tasks={summary['task_count']}; elapsed={summary['task_drain_elapsed_s']:.1f}s", flush=True)
        return summary
    finally:
        frame_pool.shutdown(wait=True, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, default=ROOT / "runs/safari-1x-parallel-20261126")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--clips", nargs="*", default=None)
    args = parser.parse_args()
    frozen = read_json(args.experiment_dir / "frozen.json")
    selected = [clip for clip in frozen["materials"] if args.clips is None or clip["id"] in args.clips]
    if not selected:
        raise SystemExit("No frozen clips selected")
    for clip in selected:
        path = ROOT / clip["relative_path"]
        if sha256(path) != clip["sha256"]:
            raise RuntimeError(f"Input hash mismatch: {path}")
    engine = PoseEngine(device="cpu", imgsz=640, model_id="yolo26n-pose", fall_mode="rgb",
                        temporal_enabled=True, agent_enabled=True, decision_head_variant="cd")
    status = engine.agent_resource_status()
    if not all(row["status"] == "ready" for row in status.values()):
        raise RuntimeError(f"Local Agent resources are not ready: {status}")
    output = args.experiment_dir / "offline-repeats"
    output.mkdir(exist_ok=True)
    cfg = replace(load_decision_config(include_credentials=False), db_path=str(output / "agent.sqlite3"),
                  provider="mock", timeout_s=3.0, max_retries=1, max_source_age_s=2.5, max_wall_age_s=5.0)
    runtime = AgentRuntime(cfg, provider="mock", enable_network=False, resource_status=status)
    completed = []
    try:
        for clip in selected:
            path = ROOT / clip["relative_path"]
            grid, metadata = decode_grid(path, clip["duration_s"])
            write_json(output / f"{clip['id']}-decoded.json", {**metadata, "sha256": clip["sha256"]})
            for repeat in range(1, args.repeats + 1):
                strategies = ["serial", "parallel"] if repeat % 2 else ["parallel", "serial"]
                for strategy in strategies:
                    completed.append(run_one(engine, runtime, clip, grid, strategy, repeat, output))
        write_json(output / "completed-runs.json", completed)
    finally:
        runtime.close()
        engine.close()


if __name__ == "__main__":
    main()
