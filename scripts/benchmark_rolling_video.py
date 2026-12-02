"""Run the frozen rolling-video experiment on original local RGB recordings."""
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
from dataclasses import replace
from pathlib import Path

from webcam_pose_demo import ROOT, PoseEngine, cv2, decode_frame, model_spec

from fallpre.agent_api import AgentRuntime
from fallpre.decision_config import load_decision_config
from fallpre.decision_contracts import DecisionEvidence
from fallpre.runtime_resources import resource_path, sha256
from fallpre.video_decision_schedule import VIDEO_WINDOW_STEP_S
from fallpre.weekly.replay_scheduling import ReplaySchedule

STEP = 0.1
POLL = 0.5
VSYNC = 1 / 60
PROFILES = {
    "fall": ("fall-capture-20261026-154301", "6fe062b7", "2026-10-25", "original-room",
             "staged mixed falls from walking, chair, bed and floor", "fixed historical regression"),
    "sit": ("personal-capture-20261023/source", "73738905", "2026-10-23", "original-room",
            "normal chair and bed sitting and standing", "hash-bound visual prelabels"),
    "bend": ("natural-batch-20261024/clip04", "54a674f9", "2026-10-24", "original-room",
             "normal bending and squatting", "user-corrected clip purpose and temporal prelabels"),
    "lie": ("new-camera-diagnosis-20261108/clip06", "156c775a", "2026-11-08", "new-camera",
            "intentional bed lying and recovery", "existing new-camera audit describes clip 06"),
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def lines(path):
    with open(path) as file:
        return [json.loads(line) for line in file if line.strip()]


def write_row(file, data):
    file.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    file.flush()


def config_for(provider, database):
    return replace(load_decision_config(include_credentials=provider == "aliyun"), provider=provider,
                   db_path=str(database), fall_head="cd", timeout_s=3.0, max_retries=1,
                   max_source_age_s=2.5, max_wall_age_s=5.0)


def decode(path, *, retain):
    """Read original PTS sequentially and choose the latest decoded frame on the 10 Hz grid."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise RuntimeError(f"Cannot decode {path}")
    fps = video.get(cv2.CAP_PROP_FPS)
    frames = []
    last_time = -1
    count = 0
    current = None
    first_pts = None
    width = height = None

    def add(until):
        while len(frames) * STEP < until - 1e-9:
            if not retain:
                frames.append(None)
                continue
            pts, index, frame = current
            h, w = frame.shape[:2]
            scale = min(1.0, 960 / w, 720 / h)
            if scale < 1:
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            frames.append((pts, index, jpeg.tobytes()))

    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            pts = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if first_pts is None:
                first_pts = pts
                height, width = frame.shape[:2]
            pts -= first_pts
            if pts <= last_time:
                raise RuntimeError(f"Non-monotonic decoded PTS in {path}")
            if current is not None:
                add(pts)
            current = (pts, count, frame)
            last_time = pts
            count += 1
        if count < 2 or fps <= 0:
            raise RuntimeError(f"Invalid video timing in {path}")
        duration = last_time + 1 / fps
        add(duration)
        return frames, {"duration_s": round(duration, 6), "frames": count, "nominal_fps": fps,
                        "width": width, "height": height, "last_pts_s": last_time, "first_pts_s": first_pts}
    finally:
        video.release()


def freeze(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "frozen.json").exists():
        raise FileExistsError(output / "frozen.json")
    clips = []
    seen = set()
    for key, (directory, suffix, date, camera, scene, reason) in PROFILES.items():
        path, = (ROOT / "runs" / directory).glob(f"*{suffix}.webm")
        digest = sha256(path)
        if digest in seen:
            raise ValueError(f"Duplicate video bytes: {path}")
        seen.add(digest)
        _, metadata = decode(path, retain=False)
        clips.append(dict(id=key, relative_path=str(path.relative_to(ROOT)), sha256=digest,
                          source_group=directory.split("/")[0], date=date, camera=camera, scene=scene,
                          selection_reason=reason, development_exposed=True, **metadata))
    models = {name: resource_path(name) for name in ("action-v7", "stgcn-ntu60", "fall-head-c", "fall-head-d")}
    models.update(pose=ROOT / "models/yolo26n-pose.pt", rgb=ROOT / model_spec()["path"],
                  person=ROOT / model_spec()["person_model"]["path"])
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT)
    (output / "working-tree.patch").write_bytes(diff)
    status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=ROOT)
    snapshot = output / "untracked"
    for name in filter(None, untracked.decode().split("\0")):
        source = ROOT / name
        if source.is_file():
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    budget_path = "runs/video-rolling-validation/aliyun-final.sqlite3"
    with db_open(ROOT / budget_path) as budget_db:
        maximum, used = budget_db.execute("SELECT maximum,used FROM agent_http_budget").fetchone()
    audit = {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "working_tree_status": status, "tracked_patch_sha256": sha256(output / "working-tree.patch"),
        "untracked_hashes": {str(p.relative_to(snapshot)): sha256(p) for p in snapshot.rglob("*") if p.is_file()},
        "models": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for name, path in models.items()},
        "clip_selection": clips,
        "excluded": [
            {"groups": "other Oct 23–25 recordings and Nov 8 clips", "reason": "redundant scene strata for this first four-video run"},
            {"groups": "overlays, joined clips, RGB-D composites and duplicate copies", "reason": "require original single-view RGB and unique payload"},
            {"groups": "other subjects", "reason": "cross-person validation pending; no independence claimed"},
        ],
        "parameters": {"device": "cpu", "imgsz": 640, "fall_mode": "verified RGB handoff", "fall_head": "cd",
                       "candidate_step_s": STEP, "jpeg_quality": 85, "resize_bound": [960, 720],
                       "A": "full shared source grid, serial, no pacing",
                       "B": "release same grid at 1x, one in flight, newest arrived frame, estimated 60 Hz RAF boundary",
                       "rolling_step_s": VIDEO_WINDOW_STEP_S, "poll_s": POLL,
                       "quality": "decision-eligibility-p0-v1 unchanged",
                       "reminder": {"source_gap_s": .35, "middle_s": .2, "high_s": .3, "rearm_quiet_s": .8},
                       "timeout_s": 3.0, "max_retries": 1, "source_freshness_s": 2.5, "wall_freshness_s": 5.0,
                       "historical_timeouts_s": [8, 3],
                       "cloud_budget": {"db": budget_path,
                                        "max": maximum, "used_before": used, "additional_max": min(2, maximum - used),
                                        "representatives": ["fall", "sit"], "per_video_max": 1,
                                        "selection": "fall: first B priority window overlapping annotated fall onset-to-low interval, otherwise same selector in A; sit: first B qualified planned window, otherwise A",
                                        "replay": "paced structured observations; physical inference timings replayed from measured run; no images"},
                       "C": "Safari service/UI readiness only per site availability; no camera capture"},
    }
    write_json(output / "frozen.json", audit)


def timing_payload(result):
    fall = result["fall"]
    temporal = result.get("temporal") or {}
    return {"visual_ms": result["local_visual_ms"], "pose_ms": result["inference_ms"],
            "postpose_ms": result["action_ms"], "rgb_ms": result.get("rgb_inference_ms"),
            "temporal_status": temporal.get("status"), "target": fall.get("target_epoch"),
            "target_observed": fall.get("observed") is True, "camera_stable": result["quality"].get("camera_stable"),
            "fall_state": fall.get("state"), "event_id": fall.get("current_event_id"),
            "new_event": fall.get("new_event") is True,
            "reminder": result["fall_reminder"]["emitted"]}


def poll_display(runtime, run, start, polls, duration=None):
    started = time.perf_counter()
    projection = runtime.latest(run["run_id"], run["client_session_id"])["projection"]
    elapsed = time.perf_counter() - start
    current = projection["current"] if projection["current_applicable"] else None
    polls.append({"poll_start_s": started-start, "display_elapsed_s": elapsed,
                  "playhead_source_s": min(elapsed, duration) if duration else projection.get("latest_source_time_s"),
                  "observation_source_s": projection.get("latest_source_time_s"),
                  "applicable_decision": current["decision_id"] if current else None,
                  "reasons": projection["stale_reason_codes"] if not current else []})


def capture(engine, runtime, clip, frames, mode, out):
    client = uuid.uuid4().hex
    # Video schedule is shared in both modes. The B source kind below selects the actual camera engine path.
    run_ref, _ = runtime.create_run(client_session_id=client, request_id=uuid.uuid4().hex, source_type="video")
    run = runtime.runs.get_run(run_ref["run_id"], client)
    last_poll = 0
    polls = []
    duration = clip["duration_s"]
    start_wall = time.time()
    start = time.perf_counter()
    schedule = ReplaySchedule([index * STEP for index in range(len(frames))], "latest" if mode == "B" else "fifo")
    # A keeps the source clock paused during processing. B releases source frames against monotonic wall time.
    with (out / f"{clip['id']}-{mode}-frames.jsonl").open("x") as log:
        while not schedule.complete:
            elapsed = time.perf_counter() - start
            if mode == "B" and elapsed >= duration:
                break
            if elapsed >= last_poll:
                poll_display(runtime, run, start, polls, duration if mode == "B" else None)
                last_poll = (math.floor(elapsed / POLL)+1) * POLL
            ready = time.perf_counter() - start if mode == "B" else schedule.next_arrival_s
            selected = schedule.next(ready)
            if selected is None:
                time.sleep(min(0.005, max(0.0, schedule.next_arrival_s-ready)))
                continue
            index = selected.index
            pts, frame_index, jpeg = frames[index]
            stamp = index * STEP
            sampled = time.perf_counter() - start
            result = engine.infer_live(decode_frame(jpeg), run["stream_id"], stamp,
                                       source_type="camera" if mode == "B" else "video", fall_mode="rgb")
            inferred = time.perf_counter() - start
            receipt = runtime.observe_live(run, result, source_time=stamp)
            registered = time.perf_counter() - start
            write_row(log, {"index": index, "source_s": stamp, "frame_pts_s": pts, "native_frame_index": frame_index,
                            "sampled_elapsed_s": sampled, "inference_done_elapsed_s": inferred,
                            "registered_elapsed_s": registered, "discarded": selected.dropped_indices,
                            "pending_before": selected.arrived_pending_before,
                            "task": receipt["task_id"], "schedule_reason": receipt["schedule_reason"],
                            "missing_reasons": receipt["missing_reasons"], **timing_payload(result)})
            if mode == "B":
                now = time.perf_counter() - start
                time.sleep(max(0, (math.floor(now / VSYNC)+1)*VSYNC-now))
    local_s = time.perf_counter() - start
    if mode == "B" and local_s < duration:
        time.sleep(duration - local_s)
        local_s = time.perf_counter() - start
    def result_page():
        return runtime.decisions_after(run["run_id"], client, after_id=0, limit=100)

    page = result_page()
    drain_deadline = time.monotonic() + 15.0
    while page["unfinished_tasks"]:
        if time.monotonic() >= drain_deadline:
            raise TimeoutError("Offline fixture queue did not drain in 15 seconds")
        time.sleep(.1)
        page = result_page()
    poll_display(runtime, run, start, polls, duration if mode == "B" else None)
    meta = dict(run_id=run["run_id"], start_unix_s=start_wall, local_elapsed_s=local_s,
                total_elapsed_s=time.perf_counter()-start, candidates=len(frames), polls=polls,
                history_count=len(page["items"]))
    runtime.stop_run(run["run_id"], client)
    engine.stop_stream(run["stream_id"])
    write_json(out / f"{clip['id']}-{mode}-run.json", meta)
    print(f"{clip['id']} {mode} finished in {local_s:.1f}s", flush=True)


def run_local(output):
    audit = read_json(output / "frozen.json")
    for model in audit["models"].values():
        if sha256(ROOT / model["path"]) != model["sha256"]:
            raise RuntimeError(f"Frozen model changed: {model['path']}")
    engine = PoseEngine(fall_mode="rgb", temporal_enabled=True, agent_enabled=True)
    resources = engine.agent_resource_status()
    if not all(stage["status"] == "ready" for stage in resources.values()):
        raise RuntimeError(f"Model resources unavailable: {resources}")
    write_json(output / "measured-resources.json", resources)
    cfg = config_for("mock", output / "local.sqlite3")
    runtime = AgentRuntime(cfg, provider="mock", enable_network=False, resource_status=resources)
    try:
        for clip in audit["clip_selection"]:
            path = ROOT / clip["relative_path"]
            if sha256(path) != clip["sha256"]:
                raise RuntimeError(f"Frozen input changed: {path}")
            frames, metadata = decode(path, retain=True)
            if metadata["duration_s"] != clip["duration_s"]:
                raise RuntimeError(f"Frozen duration changed: {path}")
            for mode in ("A", "B"):
                capture(engine, runtime, clip, frames, mode, output)
    finally:
        runtime.close()
        engine.close()


def frozen_falls():
    report = read_json(ROOT / "runs/fall-capture-20261026-154301/visual-preannotations.json")
    return report["events"]


def db_open(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def observations(db, run_id):
    return {round(row["source_time"], 6): row for row in db.execute(
        "SELECT * FROM decision_observations WHERE run_id=? ORDER BY source_time", (run_id,))}


def tasks(db, run_id):
    return db.execute(
        "SELECT t.*,r.result_json,r.completed_at FROM decision_tasks t LEFT JOIN decision_results r "
        "ON r.decision_id=t.decision_id AND r.accepted=1 WHERE t.run_id=? ORDER BY t.source_time",
        (run_id,),
    ).fetchall()


def task_window(row):
    w = json.loads(row["evidence_json"])["source_window"]
    return w["start_s"], w["end_s"]


def choose_cloud(output, clip_id, db):
    for mode in ("B", "A"):
        meta = read_json(output / f"{clip_id}-{mode}-run.json")
        for row in tasks(db, meta["run_id"]):
            if clip_id == "sit":
                return mode, row
            if not row["critical"]:
                continue
            a, b = task_window(row)
            if any(min(b, event["low_posture_by_s"]) > max(a, event["motion_start_s"]) for event in frozen_falls()):
                return mode, row
    return None, None


def run_cloud(output):
    from concurrent.futures import ThreadPoolExecutor

    from fallpre.adapters.aliyun_decision import DecisionProviderError, HTTPSJsonTransport
    from fallpre.agent_api import AgentRunStore
    from fallpre.decision_loop import DecisionLoop, DecisionWorker

    frozen = read_json(output / "frozen.json")
    budget_params = frozen["parameters"]["cloud_budget"]
    if budget_params["additional_max"] != len(budget_params["representatives"]):
        raise RuntimeError("Frozen persistent budget does not cover the two authorized representatives.")
    database = output / "cloud.sqlite3"
    if database.exists():
        raise FileExistsError("Cloud experiment already has a journal; each new send requires remaining persisted budget.")
    cfg = config_for("aliyun", database)
    cfg.require_aliyun_configuration()
    source_budget = ROOT / budget_params["db"]
    with db_open(source_budget) as inspect:
        maximum, used = inspect.execute("SELECT maximum,used FROM agent_http_budget").fetchone()
        active = inspect.execute("SELECT count(*) FROM agent_runs WHERE status='active'").fetchone()[0]
    if active or (maximum, used) != (budget_params["max"], budget_params["used_before"]):
        raise RuntimeError("Existing cloud budget/run state differs from the frozen baseline.")
    local = db_open(output / "local.sqlite3")
    chosen = {clip["id"]: choose_cloud(output, clip["id"], local)
              for clip in frozen["clip_selection"] if clip["id"] in budget_params["representatives"]}
    # Keep the existing persistent ledger. A separate decision journal keeps the experiment
    # isolated from previous results, and the per-clip gate permits only one transport attempt.
    budget = AgentRunStore(source_budget, network_budget=maximum)

    class OneSend:
        def __init__(self):
            self.real = HTTPSJsonTransport()
            self.sent = []
            self.anchor = time.perf_counter()

        def post_json(self, **kwargs):
            if self.sent or not budget.reserve_http_send():
                raise DecisionProviderError("RUN_HTTP_BUDGET_EXHAUSTED", retryable=False)
            self.sent.append({"send_started_elapsed_s": time.perf_counter()-self.anchor})
            try:
                return self.real.post_json(**kwargs)
            finally:
                self.sent[-1]["transport_returned_elapsed_s"] = time.perf_counter()-self.anchor

    for clip in frozen["clip_selection"]:
        clip_id = clip["id"]
        if clip_id not in chosen:
            continue
        mode, picked = chosen[clip_id]
        if picked is None:
            write_json(output / f"{clip_id}-cloud-run.json", {"status": "no_eligible_representative", "sent": []})
            continue
        meta = read_json(output / f"{clip_id}-{mode}-run.json")
        frames = lines(output / f"{clip_id}-{mode}-frames.jsonl")
        local_observations = observations(local, meta["run_id"])
        envelopes = [(frame, json.loads(local_observations[round(frame["source_s"], 6)]["envelope_json"])) for frame in frames]
        run_id = "run-" + uuid.uuid4().hex
        instance = uuid.uuid4().hex
        transport = OneSend()
        args = {"config": cfg, "provider": "aliyun", "enable_network": True, "service_instance_id": instance}
        with DecisionLoop(str(database), **args) as loop, DecisionWorker(
                str(database), **args, provider_transport=transport) as worker, ThreadPoolExecutor(max_workers=1) as pool:
            start_wall = time.time()
            start = transport.anchor = time.perf_counter()
            timeline_end = clip["duration_s"] if mode == "B" else meta["local_elapsed_s"]
            polls = []
            registration = []
            first_envelope = envelopes[0][1]
            session, stream = first_envelope["session_id"], first_envelope["stream_id"]
            work = None
            submitted_id = None
            events = [(frame["registered_elapsed_s"], (frame, env)) for frame, env in envelopes]
            events += [(n * POLL, None) for n in range(math.ceil(timeline_end / POLL))]
            for due, item in sorted(events, key=lambda pair: pair[0]):
                delay = due - (time.perf_counter()-start)
                if delay > 0:
                    time.sleep(delay)
                if item is not None:
                    frame, envelope = item
                    selected = abs(frame["source_s"] - picked["source_time"]) < 1e-6
                    receipt = loop.observe(envelope, run_id=run_id, video_schedule=True, allow_task=selected,
                                           task_suppression_reason=None if selected else "OUTSIDE_FROZEN_SAMPLE")
                    registration.append({"source_s": frame["source_s"], "registered_elapsed_s": time.perf_counter()-start})
                    if selected:
                        submitted_id = receipt["task_id"]
                        if not submitted_id:
                            raise RuntimeError("Frozen representative did not register a cloud task")

                        def drain_worker():
                            result = worker.run_one()
                            while result and result["status"] == "retry_pending":
                                time.sleep(.2)
                                result = worker.run_one()

                        work = pool.submit(drain_worker)
                else:
                    poll_start = time.perf_counter() - start
                    projection = loop.latest(session, stream)
                    now = time.perf_counter() - start
                    current = projection["current"] if projection["current_applicable"] else None
                    polls.append({"poll_start_s": poll_start, "display_elapsed_s": now,
                                  "playhead_source_s": min(now, timeline_end) if mode == "B" else projection.get("latest_source_time_s"),
                                  "observation_source_s": projection.get("latest_source_time_s"),
                                  "applicable_decision": current["decision_id"] if current else None,
                                  "reasons": projection["stale_reason_codes"] if not current else []})
            if work is not None:
                work.result()
            if loop.store.unfinished_run_tasks(run_id):
                worker.run_one()
            if loop.store.unfinished_run_tasks(run_id):
                raise RuntimeError("Representative cloud task did not reach a terminal state")
            loop.stop(session, stream)
        write_json(output / f"{clip_id}-cloud-run.json",
                   {"status": "completed", "mode": mode, "run_id": run_id, "start_unix_s": start_wall,
                    "sent": transport.sent, "task_id": submitted_id, "selected_window": task_window(picked),
                    "selected_source_s": picked["source_time"], "registration": registration, "polls": polls,
                    "budget_after": budget.http_budget()})
        print(f"Cloud {clip_id} {mode}: HTTP sends {len(transport.sent)}", flush=True)
    local.close()


def interval_total(windows):
    total = 0.0
    edge = 0.0
    for start, end in sorted(windows):
        total += max(0.0, end - max(start, edge))
        edge = max(edge, end)
    return total


def gap_seconds(duration, eligible, sent, ready):
    cuts = sorted({0.0, duration, *(max(0, min(duration, s)) for pair in eligible + sent + ready for s in pair)})
    totals = dict(no_eligible_s=0.0, eligible_not_scheduled_s=0.0, submitted_no_valid_s=0.0)
    for start, end in zip(cuts, cuts[1:]):
        mid = (start + end) / 2
        if any(a <= mid <= b for a, b in ready):
            continue
        reason = "submitted_no_valid_s" if any(a <= mid <= b for a, b in sent) else (
            "eligible_not_scheduled_s" if any(a <= mid <= b for a, b in eligible) else "no_eligible_s")
        totals[reason] += end - start
    return totals


def quantitative(values):
    arr = sorted(values)
    if not arr:
        return {"n": 0, "p50": None, "p95": None, "values": []}
    def percentile(p):
        rank = (len(arr) - 1) * p
        lo, hi = math.floor(rank), math.ceil(rank)
        return round(arr[lo] + (arr[hi] - arr[lo]) * (rank - lo), 4)
    return {"n": len(arr), "p50": percentile(.5), "p95": percentile(.95),
            "values": [round(x, 4) for x in values] if len(arr) <= 12 else None}


def evidence_at(row):
    if not row["evidence_json"]:
        return None
    evidence = DecisionEvidence.model_validate_json(row["evidence_json"])
    return evidence if evidence.eligible else None


def identity(evidence):
    return (evidence.action_epoch, evidence.generation, evidence.fall_target_epoch,
            evidence.event_key, evidence.event_state, evidence.recovery_status)


def available_from(*, display_s, completed_s, trigger_source_s, window_end_s):
    # At 1x the playhead and relative wall time share a zero point.
    return max(display_s, completed_s, trigger_source_s, window_end_s)


def live_coverage(meta, duration, rows, observed, registration, *, paced=True):
    """Build valid intervals from displayed polls, causal observations, and both freshness clocks."""
    by_id = {row["decision_id"]: row for row in rows}
    obs = [(row["registered_elapsed_s"], observed[round(row["source_s"], 6)]) for row in registration]
    spans = []
    first = {}
    polls = meta["polls"]
    for index, display in enumerate(polls):
        match = by_id.get(display["applicable_decision"])
        if match is None or not match["result_json"]:
            continue
        trigger_evidence = DecisionEvidence.model_validate_json(match["evidence_json"])
        visible = display["display_elapsed_s"]
        next_poll = polls[index+1]["display_elapsed_s"] if index+1 < len(polls) else duration
        completed = match["completed_at"] - meta["start_unix_s"]
        if display["observation_source_s"] < trigger_evidence.source_window.end_s:
            continue
        if not paced:
            if visible >= completed:
                first.setdefault(match["decision_id"], visible)
            continue
        low = available_from(display_s=visible, completed_s=completed, trigger_source_s=match["source_time"],
                             window_end_s=trigger_evidence.source_window.end_s)
        high = min(duration, next_poll, completed + 5.0, trigger_evidence.source_window.end_s + 2.5)
        if high <= low:
            continue
        for j, (registered, row) in enumerate(obs):
            end_obs = obs[j+1][0] if j+1 < len(obs) else duration
            start, end = max(low, registered), min(high, end_obs)
            if end <= start:
                continue
            evidence = evidence_at(row)
            if evidence is not None and identity(evidence) == identity(trigger_evidence):
                spans.append((start, end))
                first.setdefault(match["decision_id"], start)
    return (interval_total(spans) if paced else None), first


def critical_coverage(clip_id, windows):
    if clip_id != "fall":
        return None
    return sum(any(a <= event["motion_start_s"] and b >= event["low_posture_by_s"] for a, b in windows)
               for event in frozen_falls())


def record_fall_windows(trace, clip_id, mode, provider, task_rows):
    if clip_id != "fall":
        return
    for event in frozen_falls():
        start, end = event["motion_start_s"], event["low_posture_by_s"]
        bindings = []
        for task in task_rows:
            a, b = task_window(task)
            if min(b, end) <= max(a, start):
                continue
            bindings.append({
                "task": task["task_id"],
                "target": json.loads(task["evidence_json"])["fall_target_epoch"],
                "source_window_s": [a, b],
                "trigger_source_s": task["source_time"],
                "full_event": a <= start and b >= end,
                "priority": bool(task["critical"]),
                "valid": bool(task["result_json"] and json.loads(task["result_json"])["status"] == "ready"),
            })
        write_row(trace, {"type": "visual_event_windows", "clip": clip_id, "mode": mode,
                          "provider": provider, "event": event["id"], "events_source_s": [start, end],
                          "bindings": bindings})


def normal_annotations(clip_id, duration):
    if clip_id == "sit":
        source = ROOT / "runs/personal-capture-20261023/annotations.json"
        rows = read_json(source)["segments"]
        return [(r["start_s"], r["end_s"], r["label"]) for r in rows if r["include_four_class"]], "existing visual prelabels"
    if clip_id == "bend":
        source = ROOT / "runs/natural-batch-20261024/clip04/annotations.json"
        return [(r["start_s"], r["end_s"], r["label"]) for r in read_json(source)["segments"]
                if r["label"] != "setup"], "existing visual prelabels and corrected recording purpose"
    if clip_id == "lie":
        return [(0, duration, "intentional_lying_recording")], "existing clip-level audit; exact action boundaries unverified"
    return [], None


def reminder_rows(clip_id, mode, frames, duration):
    old = read_json(ROOT / "runs/video-rolling-validation/comparison.json")
    contacts = {r["id"]: r.get("first_new_contact_s") for r in old["visual_segments"]}
    contacts["chair1"] = [15.85, 16.03]  # Decoded source PTS, reviewers can inspect the first supported hand.
    reminders = [f for f in frames if f["reminder"]]
    emitted = []
    normal, provenance = normal_annotations(clip_id, duration)
    if clip_id != "fall":
        for frame in reminders:
            t = frame["source_s"]
            label = next((label for start, end, label in normal if start <= t < end), None)
            emitted.append(dict(video=clip_id, mode=mode, target=frame["target"], source_s=t, task=frame["task"],
                                level=frame["reminder"]["level"], upgrade=frame["reminder"]["level"] == 2
                                and frame["reminder"]["target_epoch"] in {r["target"] for r in emitted},
                                outcome="normal_false_reminder" if label else "unverified_activity",
                                label=label, annotation=provenance))
        observed_intervals = []
        for first, second in zip(frames, frames[1:]):
            a, b = first["source_s"], second["source_s"]
            if b - a <= .45 and all(f["target_observed"] and f["camera_stable"] for f in (first, second)):
                observed_intervals += [(max(a, x), min(b, y)) for x, y, _ in normal if max(a, x) < min(b, y)]
        return emitted, interval_total(observed_intervals), sum(r["outcome"] == "normal_false_reminder" and not r["upgrade"] for r in emitted)
    for event in frozen_falls():
        hits = [f for f in reminders if event["window"][0] <= f["source_s"] <= event["window"][1]]
        hit = hits[0] if hits else None
        t = hit["source_s"] if hit else None
        onset = event["motion_start_s"]
        contact = contacts.get(event["id"])
        if not hit:
            outcome = "no_reminder"
        elif t < onset:
            outcome = "before_descent"
        elif contact is None or contact[0] <= t <= contact[1]:
            outcome = "contact_uncertain"
        elif t < contact[0]:
            outcome = "descent_before_contact"
        else:
            outcome = "after_contact"
        emitted.append(dict(video=clip_id, mode=mode, visual_event=event["id"], source_s=t,
                            target=hit["target"] if hit else None, task=hit["task"] if hit else None,
                            level=hit["reminder"]["level"] if hit else None, upgrade=False,
                            outcome=outcome, onset_s=onset, contact_s=contact,
                            annotation="existing visual onset prelabels; decoded-frame contact check when available"))
        for later in hits[1:]:
            emitted.append(dict(video=clip_id, mode=mode, visual_event=event["id"], source_s=later["source_s"],
                                target=later["target"], task=later["task"],
                                level=later["reminder"]["level"], upgrade=True, outcome="escalation"))
    unassigned = [f for f in reminders if not any(event["window"][0] <= f["source_s"] <= event["window"][1]
                                                for event in frozen_falls())]
    emitted.extend(dict(video=clip_id, mode=mode, target=f["target"], source_s=f["source_s"], task=f["task"],
                        level=f["reminder"]["level"], upgrade=False, outcome="unverified_activity") for f in unassigned)
    return emitted, None, None


def decision_metrics(db, meta, task_rows, first_display, log, clip, mode, provider):
    queues, triggers, requests = [], [], []
    for task in task_rows:
        evidence = json.loads(task["evidence_json"])
        result = json.loads(task["result_json"]) if task["result_json"] else None
        attempts = list(db.execute("SELECT started_at,finished_at,http_status,error_code,diagnostic_code,field_path FROM decision_attempts "
                                   "WHERE task_id=? ORDER BY attempt_no", (task["task_id"],)))
        first = first_display.get(task["decision_id"])
        completed = task["completed_at"] - meta["start_unix_s"] if task["completed_at"] else None
        first_history_poll = (next((p["display_elapsed_s"] for p in meta["polls"]
                                    if p["poll_start_s"] >= completed), None)
                              if completed is not None and result and result["status"] == "ready" else None)
        queued = task["created_at"] - meta["start_unix_s"]
        queue = attempts[0]["started_at"] - task["created_at"] if attempts else None
        if task["critical"] and queue is not None:
            queues.append(max(0, queue))
        if first is not None:
            triggers.append(first - queued)
        cloud_sent = meta.get("sent", []) if provider == "aliyun" and task["task_id"] == meta["task_id"] else []
        for request in cloud_sent:
            delta = request.get("transport_returned_elapsed_s", 0) - request["send_started_elapsed_s"]
            requests.append(delta)
        write_row(log, {"type":"task", "clip":clip, "mode":mode, "provider":provider,
                        "task":task["task_id"], "decision":task["decision_id"], "target":evidence["fall_target_epoch"],
                        "event_key": evidence["event_key"].split("/")[-1] if evidence["event_key"] else None,
                        "window_source_s": task_window(task), "trigger_source_s": task["source_time"],
                        "queued_elapsed_s": queued, "priority":bool(task["critical"]),
                        "attempts":[{"start_elapsed_s":a["started_at"]-meta["start_unix_s"],
                                     "finish_elapsed_s":a["finished_at"]-meta["start_unix_s"] if a["finished_at"] else None,
                                     "http_status":a["http_status"], "error_code":a["error_code"],
                                     "diagnostic_code":a["diagnostic_code"], "field_path":a["field_path"]} for a in attempts],
                        "actual_http":cloud_sent, "ready": bool(result and result["status"]=="ready"),
                        "result_status":result["status"] if result else None,
                        "result_codes":result["reason_codes"] if result else [],
                        "committed_elapsed_s":completed,
                        "first_history_poll_after_commit_elapsed_s":first_history_poll,
                        "first_current_projection_elapsed_s":first})
    return {"critical_queue_s":quantitative(queues), "trigger_to_current_s":quantitative(triggers),
            "http_transport_s":quantitative(requests)}


def report(output):
    frozen = read_json(output / "frozen.json")
    history = read_json(ROOT / "runs/video-rolling-validation/safari-diagnostics.json")["video_agent_history"]
    baseline = read_json(ROOT / "runs/video-rolling-validation/comparison.json")["safari_aliyun"]
    old_task = max((r for r in history if r["result"]["status"]=="ready"
                    and r["result"]["source_window"]["start_s"] <= 49.2 <= r["result"]["source_window"]["end_s"]),
                   key=lambda r:r["source_time"])
    assert round(old_task["source_time"],1)==49.9
    assert round(old_task["result"]["source_window"]["end_s"],1)==49.7
    historical = dict(source=49.2, trigger=old_task["source_time"], window=old_task["result"]["source_window"],
                      task=old_task["task_id"], counts_in_history=True, first_live_browser_paint=None)
    # Qualifying history can cover 49.2, even though neither its window nor its trigger existed at 49.2.
    historical["counts_at_49_2_in_live"] = 49.2 >= available_from(
        display_s=0, completed_s=0, trigger_source_s=old_task["source_time"],
        window_end_s=old_task["result"]["source_window"]["end_s"])
    assert not historical["counts_at_49_2_in_live"]
    from datetime import datetime
    historical["server_completed_elapsed_s"] = old_task["completed_at"] - datetime.fromisoformat(
        baseline["first_capture_at"].replace("Z", "+00:00")).timestamp()

    local = db_open(output / "local.sqlite3")
    cloud = db_open(output / "cloud.sqlite3") if (output / "cloud.sqlite3").exists() else None
    result = []
    reminder_audit = []
    detailed = {}
    with (output / "timeline.jsonl").open("w") as trace:
        write_row(trace, {"type":"historical_regression", **historical})
        for clip in frozen["clip_selection"]:
            key, duration = clip["id"], clip["duration_s"]
            wide = {"video_id":key, "scene":clip["scene"], "duration_s":duration,
                    "native_frames":clip["frames"], "sha256":clip["sha256"]}
            for mode in ("A","B"):
                meta = read_json(output / f"{key}-{mode}-run.json")
                frows = lines(output / f"{key}-{mode}-frames.jsonl")
                rows = observations(local, meta["run_id"])
                task_rows = tasks(local, meta["run_id"])
                assert len(rows) == len(frows)
                candidates = set(range(meta["candidates"]))
                skipped = sorted(candidates - {f["index"] for f in frows})
                assert mode == "B" or not skipped
                ontime = sum(f["registered_elapsed_s"] <= duration for f in frows)
                eligible = [(e.source_window.start_s, e.source_window.end_s)
                            for row in rows.values() if (e:=evidence_at(row)) is not None]
                planned = [task_window(task) for task in task_rows]
                valid = [task_window(task) for task in task_rows if task["result_json"]
                         and json.loads(task["result_json"])["status"]=="ready"]
                display, first = live_coverage(meta, duration, task_rows, rows, frows, paced=mode=="B")
                reminder, observed_normal, false = reminder_rows(key,mode,frows,duration)
                reminder_audit.extend(reminder)
                counters = {
                    "local_elapsed_s":meta["local_elapsed_s"], "observations":len(frows),
                    "first_to_last_registration_s":list(rows.values())[-1]["created_at"]-next(iter(rows.values()))["created_at"],
                    "skipped_10hz":len(skipped), "candidate_frames_10hz":len(candidates),
                    "native_selected_distinct":len({f["native_frame_index"] for f in frows}),
                    "source_span_s":frows[-1]["source_s"]-frows[0]["source_s"],
                    "source_last_observed_s":frows[-1]["source_s"],
                    "processed_source_equivalent_s_per_min":ontime * STEP *60/duration if mode=="B" else len(frows)*STEP*60/meta["local_elapsed_s"],
                    "registered_before_end":ontime, "planned_windows":len(planned),
                    "offline_fixture_valid":len(valid), "offline_planned_review_pct":100*interval_total(planned)/duration,
                    "offline_fixture_live_pct":None if display is None else 100*display/duration,
                    "offline_critical_planned":critical_coverage(key, planned),
                    "normal_observed_s":observed_normal, "false_first_reminders":false,
                    "first_reminders":sum(r["source_s"] is not None and not r["upgrade"] for r in reminder),
                    "upgrades":sum(bool(r["upgrade"]) for r in reminder),
                    **gap_seconds(duration,eligible,planned,valid),
                }
                timings = decision_metrics(local, meta, task_rows, first, trace, key, mode, "offline_fixture")
                record_fall_windows(trace, key, mode, "offline_fixture", task_rows)
                for frame in frows:
                    row = rows[round(frame["source_s"], 6)]
                    write_row(trace, {"type":"sample", "clip":key, "mode":mode, "provider":"offline_fixture",
                                      **frame, "observation_registered_elapsed_s":row["created_at"]-meta["start_unix_s"]})
                for poll in meta["polls"]:
                    write_row(trace, {"type":"projection", "clip":key, "mode":mode, "provider":"offline_fixture", **poll})
                write_row(trace, {"type":"skipped_10hz", "clip":key, "mode":mode, "source_s":[i*STEP for i in skipped]})
                timings.update(
                    source_to_sample_s=quantitative([max(0,f["sampled_elapsed_s"]-f["source_s"]) for f in frows]) if mode=="B" else None,
                    visual_service_s=quantitative([f["visual_ms"]/1000 for f in frows]),
                    rgb_service_s=quantitative([f["rgb_ms"]/1000 for f in frows if f["rgb_ms"] is not None]),
                    local_return_s=quantitative([f["registered_elapsed_s"]-f["sampled_elapsed_s"] for f in frows]),
                    frame_return_source_lag_s=quantitative([f["registered_elapsed_s"]-f["source_s"] for f in frows]) if mode=="B" else None,
                    register_overhead_s=quantitative([f["registered_elapsed_s"]-f["inference_done_elapsed_s"] for f in frows]),
                )
                detailed[f"{key}-{mode}"] = {**counters,"timing":timings,
                                             "temporal_status":dict(Counter(f["temporal_status"] for f in frows)),
                                             "reason":dict(Counter(f["schedule_reason"] for f in frows))}
                wide.update({f"{mode}_{name}":value for name,value in counters.items()})
                for metric, stat in timings.items():
                    if stat:
                        wide.update({f"{mode}_{metric}_{col}":stat[col] for col in ("p50","p95","n")})
            cloud_path = output / f"{key}-cloud-run.json"
            cloud_counters = dict(mode=None, status="not_selected", actual_http_requests=0, requests_per_video_min=0.0,
                                  valid_results=None, live_projection_pct=None, retrospective_pct=None,
                                  critical_segments=None, no_eligible_s=None, eligible_not_scheduled_s=None,
                                  submitted_no_valid_s=None)
            if cloud and cloud_path.exists():
                meta = read_json(cloud_path)
                cloud_counters["status"] = meta["status"]
                if meta["status"] == "completed":
                    mode = meta["mode"]
                    task_rows = tasks(cloud, meta["run_id"])
                    rows = observations(cloud, meta["run_id"])
                    eligible = [(e.source_window.start_s,e.source_window.end_s)
                                for r in rows.values() if (e:=evidence_at(r)) is not None]
                    sent = [task_window(t) for t in task_rows if meta["sent"]]
                    valid = [task_window(t) for t in task_rows if t["result_json"]
                             and json.loads(t["result_json"])["status"]=="ready"]
                    coverage, first = live_coverage(meta,duration,task_rows,rows,meta["registration"],paced=mode=="B")
                    timing = decision_metrics(cloud,meta,task_rows,first,trace,key,mode,"aliyun")
                    record_fall_windows(trace, key, mode, "aliyun", task_rows)
                    for frame in meta["registration"]:
                        write_row(trace,{"type":"registration", "clip":key,"mode":mode,"provider":"aliyun", **frame})
                    for poll in meta["polls"]:
                        write_row(trace,{"type":"projection","clip":key,"mode":mode,"provider":"aliyun",**poll})
                    cloud_counters.update(mode=mode, actual_http_requests=len(meta["sent"]),
                                          requests_per_video_min=60*len(meta["sent"])/duration, valid_results=len(valid),
                                          live_projection_pct=None if coverage is None else 100*coverage/duration,
                                          retrospective_pct=100*interval_total(valid)/duration,
                                          critical_segments=critical_coverage(key,valid),
                                          **gap_seconds(duration,eligible,sent,valid))
                    for metric, stat in timing.items():
                        cloud_counters.update({f"{metric}_{col}":stat[col] for col in ("p50","p95","n")})
                    detailed[f"{key}-cloud"] = {**cloud_counters, "timing": timing, "budget_after": meta["budget_after"]}
            for metric in ("critical_queue_s","trigger_to_current_s","http_transport_s"):
                for col in ("p50","p95","n"):
                    cloud_counters.setdefault(f"{metric}_{col}",None)
            wide.update({f"aliyun_{name}":value for name,value in cloud_counters.items()})
            result.append(wide)
        for row in reminder_audit:
            write_row(trace, {"type":"reminder_audit", **row})

    camera = read_json(output / "camera.json") if (output / "camera.json").exists() else {"status":"not_run"}
    columns = list(dict.fromkeys(k for row in result for k in row))
    with (output / "per-video.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in result:
            writer.writerow({k:round(v,4) if type(v) is float else v for k,v in row.items()})
    write_json(output/"metrics.json", dict(per_run=detailed, reminders=reminder_audit,
                                         historical_49_2=historical, camera=camera,
                                         baseline={k:baseline[k] for k in ("observations","first_to_last_observation_s",
                                                                          "http_requests","valid_probability")}))
    local.close()
    if cloud:
        cloud.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "local", "report", "cloud"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "freeze":
        freeze(output)
    elif args.command == "local":
        run_local(output)
    elif args.command == "cloud":
        run_cloud(output)
    else:
        report(output)


if __name__ == "__main__":
    main()
