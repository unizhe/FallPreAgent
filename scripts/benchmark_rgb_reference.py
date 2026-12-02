"""Fourth-round experiment: bounded RGB bursts while a pose target lacks reference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import benchmark_rgb_async as base
from benchmark_rolling_video import read_json, sha256, write_json
from fallpre.weekly.rgb_detection_scheduler import RgbFrequencyPolicy, RgbReferencePolicy
from fallpre.weekly.webcam_fall_handoff import LiveFallHandoff
from fallpre.weekly.webcam_fall_reminder import LiveFallReminder

ROOT = base.ROOT
SECOND = ROOT / "runs/rgb-async-experiment-20261124"
THIRD = ROOT / "runs/rgb-evidence-diagnosis-20261124"
STRATEGIES = ("A", "B", "D")
base.STRATEGIES = STRATEGIES


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def freeze(output: Path) -> None:
    base.STRATEGIES = STRATEGIES
    base.freeze(output)
    frozen = read_json(output / "frozen.json")
    capture_manifest = read_json(THIRD / "capture-manifest.json")
    canon = {clip["id"]: clip for clip in capture_manifest["clips"]}
    required = {"fall", "urfd-fall-02"}
    if set(canon) != required:
        raise RuntimeError(f"Third-round canonical input set differs from the frozen pair: {sorted(canon)}")
    inputs = {}
    for clip_id, item in canon.items():
        path = THIRD / item["input_log"]
        inputs[clip_id] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                           "rows": item["frames"], "video_sha256": item["video_sha256"]}
    frozen["deterministic_same_source"] = {
        "source": "third-round frozen 10 Hz canonical pose and RGB candidate payloads",
        "capture_manifest": {"path": str((THIRD / "capture-manifest.json").relative_to(ROOT)),
                             "sha256": sha256(THIRD / "capture-manifest.json")},
        "inputs": inputs,
        "agent": "not invoked in same-source tracker replay; 1x pair uses offline local mock Agent",
        "cloud_requests": 0,
    }
    frozen["groups"]["D"].update({
        "max_burst_s": base.REFERENCE_BURST_MAX_S,
        "retry_cooldown_s": base.REFERENCE_RETRY_COOLDOWN_S,
        "qualified_pose_support": "quality camera_stable=true; non-null pose target epoch; pose confidence >= existing 0.60 admission threshold; in-frame full body box; existing pose_geometry standing/seated/low_support witness; standing also requires existing _pose_upright witness",
        "reference_identity": "pose target epoch and RGB reference pose epoch are stored separately; eligibility is pose target present and reference absent or tied to a different pose target",
        "retry_after_other_exits": "target/quality/support exits do not carry a cooldown; only max-duration exit starts same-target cooldown; a target change clears previous-target cooldown",
        "all_clips_same_parameters": True,
        "default_strategy_unchanged": "serial A",
    })
    frozen["run_order"] = base.make_run_order(frozen["clip_selection"])
    frozen["experiment"] = "fourth-round RGB target-reference rebuild scheduling"
    write_json(output / "frozen.json", frozen)
    write_json(output / "run-order.json", frozen["run_order"])
    # Save an explicit input/code configuration digest before any new result is read.
    write_json(output / "measurement-freeze.json", {
        "created_before_this_round_measurement": True,
        "head": frozen["head"],
        "tracked_patch_sha256": frozen["tracked_patch_sha256"],
        "untracked_hashes": frozen["untracked_hashes"],
        "code_sha256": frozen["code_sha256"],
        "models": frozen["models"],
        "clips": [{key: clip.get(key) for key in
                   ("id", "relative_path", "sha256", "source_group", "date", "camera", "scene", "person_id")}
                  for clip in frozen["clip_selection"]],
        "D_policy": frozen["groups"]["D"],
        "B_policy": frozen["groups"]["B"],
        "shared_parameters": frozen["shared_parameters"],
        "deterministic_inputs": frozen["deterministic_same_source"],
        "strategy_order": frozen["run_order"],
        "cloud_requests": 0,
    })


def canonical_summary(trace: dict, event: dict) -> dict:
    start, end = event["start_s"], event["end_s"]
    samples = trace["samples"]
    before = [row for row in samples if row["source_time_s"] < start]
    within = [row for row in samples if start <= row["source_time_s"] <= end]
    timeline = trace["tracker_events"]
    reference_events = [row for row in timeline if row.get("kind") in {"acquired", "rearmed"}]
    first_reference_in_event = min((row["t_s"] for row in reference_events
                                    if start <= row["t_s"] <= end), default=None)
    last_reference_before_event = max((row["t_s"] for row in reference_events if row["t_s"] < start),
                                      default=None)
    descent = min((row["measured_descent_s"] for row in within
                   if row.get("measured_descent_s") is not None), default=None)
    handoff = min((row["t_s"] for row in timeline if row.get("kind") == "handoff"
                   and start <= row["t_s"] <= end), default=None)
    reminder = min((row["source_time_s"] for row in within if row.get("reminder_emitted")), default=None)
    upgrade = min((row["source_time_s"] for row in within
                   if (row.get("reminder_emitted") or {}).get("level") == 2), default=None)
    confirmed = min((row["t_s"] for row in timeline if row.get("kind") == "confirmed"
                     and start <= row["t_s"] <= end), default=None)
    supporting = [row["source_time_s"] for row in samples
                  if row.get("support_accepted") and row.get("source_time_s") <= end]
    support_intervals = [round(b - a, 6) for a, b in zip(supporting, supporting[1:])]
    current_at_end = ([within[-1]] if within else [before[-1]] if before else [])
    return {"video_id": trace["video_id"], "event_id": event["id"],
            "label_start_s": start, "label_end_s": end, "strategy": trace["strategy"],
            "rgb_calls_in_event": sum(row.get("rgb_started") is True for row in within),
            "last_reference_before_event_s": last_reference_before_event,
            "first_reference_in_event_s": first_reference_in_event,
            "first_accepted_support_in_event_s": min((row["source_time_s"] for row in within
                                                        if row.get("support_accepted")), default=None),
            "accepted_support_observation_times_s": json.dumps(supporting, separators=(",", ":")),
            "accepted_support_interval_values_s": json.dumps(support_intervals, separators=(",", ":")),
            "first_effective_descent_s": descent, "first_handoff_s": handoff,
            "first_reminder_s": reminder, "first_reminder_upgrade_s": upgrade,
            "first_confirmation_s": confirmed,
            "support_history_count_before_event": before[-1].get("support_history_count") if before else 0,
            "reference_established_by_event_end": bool(current_at_end and current_at_end[0]["reference_after"]),
            "handoff_sequence_complete": bool(descent is not None and handoff is not None),
            "agent_windows": "not invoked in deterministic local tracker comparison"}


def deterministic_run(clip_id: str, strategy: str, items: list[dict], labels: list[dict], output: Path) -> dict:
    tracker = LiveFallHandoff()
    reminder = LiveFallReminder()
    policy = (RgbFrequencyPolicy("B") if strategy == "B" else
              RgbReferencePolicy(max_burst_s=base.REFERENCE_BURST_MAX_S,
                                 retry_cooldown_s=base.REFERENCE_RETRY_COOLDOWN_S))
    samples = []
    path = output / "deterministic" / f"{clip_id}-{strategy}-trace.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        for item in items:
            t = float(item["source_time_s"])
            pose_result = item["pose_result"]
            fall = pose_result.get("fall") or {}
            pose_person = item.get("pose_person")
            target = fall.get("target_epoch")
            quality = pose_result.get("quality") or {}
            if strategy == "D":
                support_kind = base.pose_support_candidate(
                    tracker, pose_person, target, quality, item["width"], item["height"])
                policy_state = policy.observe_pose(
                    t, target_epoch=target, support_candidate=support_kind is not None,
                    camera_stable=quality.get("camera_stable"),
                    reference_epoch=tracker._reference_pose_epoch,
                    reference_available=tracker._reference is not None)
                policy_state["support_kind"] = support_kind
            else:
                policy_state = policy.observe_pose(t, fall)
            due, due_reason = policy.due(t)
            if not due:
                continue
            policy.selected(t)
            pose_observation = pose_result.get("fall_observation") or {}
            before_events = len(tracker.events)
            before_ref = tracker._reference is not None
            track = tracker.update(
                item["raw_candidates"], t, item["width"], item["height"],
                pose_person=pose_person, pose_epoch=target,
                camera_stable=quality.get("camera_stable"), quality_reason=quality.get("reason"))
            reminder_result = reminder.update(t, track["fall"],
                                              track["diagnostics"].get("reminder_observation"),
                                              camera_stable=quality.get("camera_stable"))
            history = tracker._support_history
            last_support = history[-1] if history else None
            accepted = bool(last_support and last_support.get("t") == t
                            and last_support.get("epoch") == target)
            row = {"video_id": clip_id, "strategy": strategy, "frame_index": item["frame_index"],
                   "source_time_s": t, "pose_target_epoch": target,
                   "pose_candidate_present": pose_person is not None,
                   "pose_support_candidate": policy_state.get("support_candidate", support_kind if strategy == "D" else None),
                   "policy_boosted": bool(policy_state.get("boosted")),
                   "policy_interval_s": policy_state.get("interval_s"),
                   "policy_reason": due_reason, "burst_number": policy_state.get("burst_number"),
                   "reference_before": before_ref, "reference_after": tracker._reference is not None,
                   "reference_pose_epoch_after": tracker._reference_pose_epoch,
                   "reference_kind_after": tracker._reference_kind,
                   "support_accepted": accepted,
                   "support_kind": last_support.get("kind") if accepted else None,
                   "support_history_count": len(history),
                   "rgb_started": True, "fall_state": track["fall"].get("state"),
                   "fall_reason_code": track["fall"].get("reason_code"),
                   "measured_descent_s": (track["diagnostics"].get("measured_descent") or {}).get("t_s"),
                   "handoff_ready": track["diagnostics"].get("handoff_ready"),
                   "reminder_level": reminder_result.get("level"),
                   "reminder_emitted": reminder_result.get("emitted"),
                   "new_tracker_events": tracker.events[before_events:]}
            samples.append(row)
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    if strategy == "D":
        policy.close(float(items[-1]["source_time_s"]))
    final_reference_time = min((event["t_s"] for event in tracker.events
                                if event.get("kind") in {"acquired", "rearmed"}), default=None)
    trace = {"video_id": clip_id, "strategy": strategy, "samples": samples,
             "tracker_events": tracker.events, "confirmed_events": tracker.confirmed_events,
             "final_reference_time_s": final_reference_time,
             "policy": policy.export() if strategy == "D" else
             {"normal_interval_s": policy.normal_interval_s,
              "selected_count": len(samples), "boosted_rgb_calls": 0,
              "boosted_source_seconds": 0.0, "burst_events": []}}
    event_rows = [canonical_summary(trace, event) for event in labels]
    support_times = [row["source_time_s"] for row in samples if row["support_accepted"]]
    support_intervals = [round(b - a, 6) for a, b in zip(support_times, support_times[1:])]
    run = {"video_id": clip_id, "strategy": strategy, "duration_s": items[-1]["source_time_s"] + .1,
           "candidate_pose_frames": len(items), "rgb_selected_calls": len(samples),
           "support_accepted_count": len(support_times),
           "support_observation_times_s": json.dumps(support_times, separators=(",", ":")),
           "support_interval_values_s": json.dumps(support_intervals, separators=(",", ":")),
           "reference_events": json.dumps(trace["tracker_events"], ensure_ascii=False, separators=(",", ":")),
           "boosted_rgb_calls": trace["policy"].get("boosted_rgb_calls", 0),
           "boosted_source_seconds": trace["policy"].get("boosted_source_seconds", 0.0),
           "burst_events": json.dumps(trace["policy"].get("burst_events", []), ensure_ascii=False,
                                       separators=(",", ":")),
           "trace": str(path.relative_to(output))}
    return {"run": run, "events": event_rows}


def deterministic(output: Path) -> None:
    frozen = read_json(output / "frozen.json")
    expected = frozen["deterministic_same_source"]["inputs"]
    out_runs, out_events = [], []
    for clip_id, spec in expected.items():
        path = ROOT / spec["path"]
        if sha256(path) != spec["sha256"]:
            raise RuntimeError(f"Third-round canonical input changed: {spec['path']}")
        items = load_jsonl(path)
        if len(items) != spec["rows"]:
            raise RuntimeError(f"Frozen row count changed for {clip_id}")
        labels = frozen["event_labels"].get(clip_id, [])
        for strategy in ("B", "D"):
            outcome = deterministic_run(clip_id, strategy, items, labels, output)
            out_runs.append(outcome["run"])
            out_events.extend(outcome["events"])
    write_csv(output / "deterministic" / "paired-summary.csv", out_runs)
    write_csv(output / "deterministic" / "event-attribution.csv", out_events)


def run_local(output: Path) -> None:
    base.STRATEGIES = STRATEGIES
    base.run_local(output)


def enrich_event_rows(rows: list[dict], raw_runs: list[dict]) -> list[dict]:
    indexed = {(row["video_id"], row["strategy"], row["repeat"]): row for row in raw_runs}
    for event in rows:
        run = indexed.get((event["video_id"], event["strategy"], event["repeat"]), {})
        start, end = event["label_start_s"], event["label_end_s"]
        ref_events = [item for item in run.get("event_log", [])
                      if item.get("kind") in {"acquired", "rearmed"}]
        event["first_reference_in_event_s"] = min((item["t_s"] for item in ref_events
                                                   if start <= item["t_s"] <= end), default=None)
        event["last_reference_before_event_s"] = max((item["t_s"] for item in ref_events
                                                       if item["t_s"] < start), default=None)
        supports = [item["source_time_s"] for item in run.get("rgb_evidence", [])
                    if item.get("support_accepted")]
        event["accepted_support_observation_times_s"] = json.dumps(supports, separators=(",", ":"))
        event["accepted_support_interval_values_s"] = json.dumps(
            [round(b-a, 6) for a, b in zip(supports, supports[1:])], separators=(",", ":"))
        event["D_boost_rgb_calls_in_label"] = sum(
            item.get("started_elapsed_s") is not None and item.get("boosted") is True
            and start <= item.get("source_time_s", -1) <= end for item in run.get("rgb_task_log", []))
        event["D_extra_calls_vs_B"] = None
        if event["strategy"] == "D":
            b_run = indexed.get((event["video_id"], "B", event["repeat"]), {})
            event["D_extra_calls_vs_B"] = run.get("rgb_inference_calls", 0) - b_run.get("rgb_inference_calls", 0)
    return rows


def report(output: Path) -> None:
    frozen = read_json(output / "frozen.json")
    raw_runs, compact = [], []
    for clip in frozen["clip_selection"]:
        for job in [item for item in frozen["run_order"] if item["video_id"] == clip["id"]]:
            metric = base.collect_run(output, frozen, clip, job)
            run_meta = read_json(output / f"{job['sequence']:03d}-{clip['id']}-{job['strategy']}-r{job['repeat']}-run.json")
            metric["boosted_source_seconds"] = (run_meta.get("reference_policy") or {}).get("boosted_source_seconds", 0.)
            metric["boost_attempts"] = (run_meta.get("reference_policy") or {}).get("burst_count", 0)
            metric["boosted_rgb_scheduled"] = (run_meta.get("reference_policy") or {}).get("boosted_rgb_calls", 0)
            metric["boosted_rgb_started"] = sum(item.get("boosted") is True
                                                  and item.get("started_elapsed_s") is not None
                                                  for item in metric["rgb_task_log"])
            supports = [item["source_time_s"] for item in metric["rgb_evidence"]
                        if item.get("support_accepted")]
            metric["accepted_support_times_s"] = supports
            metric["accepted_support_intervals_s"] = [round(b-a, 6) for a, b in zip(supports, supports[1:])]
            raw_runs.append(metric)
            compact.append({key: value for key, value in metric.items()
                            if key not in {"event_log", "rgb_evidence", "rgb_task_log", "frame_log", "decision_task_log"}})
    write_csv(output / "per-video-run-results.csv", compact)
    event_rows = enrich_event_rows(base.event_rows(raw_runs, frozen), raw_runs)
    write_csv(output / "per-event-paired-results.csv", event_rows)

    paired = []
    for clip in frozen["clip_selection"]:
        for repeat in range(1, 4):
            group = {(row["strategy"], row["repeat"]): row for row in raw_runs if row["video_id"] == clip["id"]}
            a, b, d = (group.get((strategy, repeat), {}) for strategy in STRATEGIES)
            paired.append({"video_id": clip["id"], "repeat": repeat,
                           "A_rgb_calls": a.get("rgb_inference_calls"),
                           "B_rgb_calls": b.get("rgb_inference_calls"),
                           "D_rgb_calls": d.get("rgb_inference_calls"),
                           "D_extra_calls_vs_B": (d.get("rgb_inference_calls", 0) - b.get("rgb_inference_calls", 0)),
                           "D_boost_rgb_started": d.get("boosted_rgb_started"),
                           "D_boosted_source_seconds": d.get("boosted_source_seconds"),
                           "A_pose_completion_pct": a.get("pose_completion_pct"),
                           "B_pose_completion_pct": b.get("pose_completion_pct"),
                           "D_pose_completion_pct": d.get("pose_completion_pct"),
                           "A_first_descent_s": a.get("first_effective_descent_s"),
                           "B_first_descent_s": b.get("first_effective_descent_s"),
                           "D_first_descent_s": d.get("first_effective_descent_s"),
                           "A_first_handoff_s": a.get("first_handoff_s"),
                           "B_first_handoff_s": b.get("first_handoff_s"),
                           "D_first_handoff_s": d.get("first_handoff_s"),
                           "A_first_reminder_s": a.get("first_reminder_s"),
                           "B_first_reminder_s": b.get("first_reminder_s"),
                           "D_first_reminder_s": d.get("first_reminder_s"),
                           "A_confirmed_s": a.get("fall_confirmed_s"),
                           "B_confirmed_s": b.get("fall_confirmed_s"),
                           "D_confirmed_s": d.get("fall_confirmed_s"),
                           "A_agent_windows": json.dumps(a.get("decision_windows", []), separators=(",", ":")),
                           "B_agent_windows": json.dumps(b.get("decision_windows", []), separators=(",", ":")),
                           "D_agent_windows": json.dumps(d.get("decision_windows", []), separators=(",", ":")),
                           "A_false_reminders": a.get("false_reminder_count"),
                           "B_false_reminders": b.get("false_reminder_count"),
                           "D_false_reminders": d.get("false_reminder_count"),
                           "A_observable_seconds": a.get("observable_seconds"),
                           "B_observable_seconds": b.get("observable_seconds"),
                           "D_observable_seconds": d.get("observable_seconds")})
    write_csv(output / "paired-video-comparison.csv", paired)

    # Causal pairing: for every event and repeat, compare evidence states and times.
    event_compare = []
    index = {(row["video_id"], row["event_id"], row["repeat"], row["strategy"]): row for row in event_rows}
    for event in event_rows:
        if event["strategy"] != "D":
            continue
        key = (event["video_id"], event["event_id"], event["repeat"])
        b_row, a_row = index.get((*key, "B"), {}), index.get((*key, "A"), {})
        event_compare.append({"video_id": event["video_id"], "event_id": event["event_id"],
                              "repeat": event["repeat"], "A_evidence": a_row.get("event_evidence"),
                              "B_evidence": b_row.get("event_evidence"), "D_evidence": event.get("event_evidence"),
                              "D_vs_B": ("recovered" if event.get("event_evidence") and not b_row.get("event_evidence")
                                         else "lost" if not event.get("event_evidence") and b_row.get("event_evidence")
                                         else "retained" if event.get("event_evidence") and b_row.get("event_evidence")
                                         else "neither"),
                              "A_first_descent_s": a_row.get("first_effective_descent_s"),
                              "B_first_descent_s": b_row.get("first_effective_descent_s"),
                              "D_first_descent_s": event.get("first_effective_descent_s"),
                              "D_first_reference_in_event_s": event.get("first_reference_in_event_s"),
                              "D_last_reference_before_event_s": event.get("last_reference_before_event_s"),
                              "D_first_handoff_s": event.get("first_handoff_in_label_window_s"),
                              "D_first_reminder_s": event.get("first_reminder_in_label_window_s"),
                              "D_first_confirmed_s": event.get("fall_confirmed_s"),
                              "D_agent_windows": json.dumps(event.get("decision_windows_intersecting_event", []), separators=(",", ":")),
                              "D_boost_rgb_calls_in_label": event.get("D_boost_rgb_calls_in_label"),
                              "D_extra_calls_vs_B": event.get("D_extra_calls_vs_B")})
    write_csv(output / "extra-calls-event-returns.csv", event_compare)

    normal = [row for row in compact if row["video_id"] in {"sit", "bend", "lie"}]
    normal_summary = []
    for video in ("sit", "bend", "lie"):
        for strategy in STRATEGIES:
            runs = [row for row in normal if row["video_id"] == video and row["strategy"] == strategy]
            normal_summary.append({"video_id": video, "strategy": strategy, "repeats": len(runs),
                                   "false_reminders_total": sum(row.get("false_reminder_count") or 0 for row in runs),
                                   "observable_seconds_median": base.percentile([row.get("observable_seconds") for row in runs], .5),
                                   "rgb_calls_median": base.percentile([row.get("rgb_inference_calls") for row in runs], .5),
                                   "D_boost_seconds_median": base.percentile([row.get("boosted_source_seconds") for row in runs], .5)})
    write_csv(output / "normal-activity-summary.csv", normal_summary)

    # Preserve the worst event where D still loses an A-covered event, then the
    # largest additional-call case that yields no new event evidence.
    d_rows = [row for row in event_compare if row["D_vs_B"] in {"lost", "neither"}]
    worst_event = next((row for row in d_rows if row["A_evidence"] and row["D_vs_B"] == "lost"), None)
    worst_calls = max(paired, key=lambda row: (row["D_extra_calls_vs_B"], row["video_id"] == "urfd-fall-02"))
    worst = {"worst_A_covered_loss": worst_event, "worst_extra_calls_without_event_return": worst_calls,
             "raw_pose_and_rgb_timeline": []}
    if worst_event:
        run = next((row for row in raw_runs if row["video_id"] == worst_event["video_id"]
                    and row["strategy"] == "D" and row["repeat"] == worst_event["repeat"]), None)
        if run:
            event = next(label for label in frozen["event_labels"][worst_event["video_id"]]
                         if label["id"] == worst_event["event_id"])
            start, end = max(0., event["start_s"] - 1.), event["end_s"] + 1.
            worst["raw_pose_and_rgb_timeline"] = {
                strategy: {"pose": [row for row in raw["frame_log"] if start <= row.get("source_s", -1) <= end],
                           "rgb_tasks": [row for row in raw["rgb_task_log"] if start <= row.get("source_time_s", -1) <= end],
                           "evidence": [row for row in raw["rgb_evidence"] if start <= row.get("source_time_s", -1) <= end],
                           "windows": [row for row in raw["decision_task_log"]
                                       if row.get("window_start_s") is not None and row.get("window_end_s") is not None
                                       and row["window_end_s"] >= start and row["window_start_s"] <= end]}
                for strategy in STRATEGIES
                for raw in [next((item for item in raw_runs if item["video_id"] == worst_event["video_id"]
                                 and item["strategy"] == strategy and item["repeat"] == worst_event["repeat"]), {})]
            }
    write_json(output / "worst-case-timeline.json", worst)

    summary = {"runs": len(compact), "videos": len(frozen["clip_selection"]),
               "strategies": list(STRATEGIES), "repeats_per_video_strategy": 3,
               "event_rows": len(event_rows), "worst_case": worst,
               "cloud_requests": 0,
               "timing_clock": "source timestamps are source_time_s; elapsed queues/processing use time.perf_counter from run start",
               "files": ["frozen.json", "measurement-freeze.json", "deterministic/paired-summary.csv",
                         "deterministic/event-attribution.csv", "per-video-run-results.csv",
                         "per-event-paired-results.csv", "paired-video-comparison.csv",
                         "extra-calls-event-returns.csv", "normal-activity-summary.csv",
                         "worst-case-timeline.json", "rgb-tasks.jsonl", "rgb-evidence.jsonl"]}
    write_json(output / "summary.json", summary)
    report_text(output, frozen, paired, event_compare, normal_summary, worst)


def report_text(output: Path, frozen: dict, paired: list[dict], events: list[dict],
                normal: list[dict], worst: dict) -> None:
    lines = ["# 第四轮：按目标参考状态提频（D）", "",
             "## 冻结与运行", "",
             f"设备为 {frozen['shared_parameters']['device']}；1x 输入来自 {frozen['shared_parameters']['engine_entry']}，Agent 使用本地 mock，云请求 0 次。串行 A 仍是默认配置。",
             "D 先按每 0.30 秒周期扫描；仅当当前稳定质量、同一非空姿态目标、合格支持姿态候选存在且 RGB 参考缺失时，以 0.20 秒尝试，最长 0.80 源秒。最长时长退出后同目标冷却 2.0 源秒，期间周期扫描不中断。目标、质量或支持候选退出不继承冷却。姿态身份与 RGB 参考 epoch 分开检查。参数在新结果读取前冻结于 measurement-freeze.json。", "",
             "第三轮同源确定性阶段只有已冻结的 fall 60 秒片与 URFD FALL-02 输入，不将此阶段计入 1x 处理耗时；第二轮的五段原片随后按 A/B/D 每片各三次交错运行。", "",
             "## D 额外 RGB 调用换回的事件", "",
             "| 视频 | 事件 | 重复 | A/B/D 证据 | D 对 B | D 首次下降 | D 首次交接 | D 事件内提频检测 | D 对 B 多用检测 |", "|---|---|---:|---|---|---:|---:|---:|---:|"]
    for row in events:
        lines.append(f"| {row['video_id']} | {row['event_id']} | {row['repeat']} | {row['A_evidence']}/{row['B_evidence']}/{row['D_evidence']} | {row['D_vs_B']} | {row['D_first_descent_s']} | {row['D_first_handoff_s']} | {row['D_boost_rgb_calls_in_label']} | {row['D_extra_calls_vs_B']} |")
    lines += ["", "## 五段 1x 配对逐次值", "",
              "| 视频 | 重复 | RGB A/B/D | D-B 调用 | D 提频源秒 | 姿态完成率 A/B/D | 下降证据 A/B/D | 交接 A/B/D | 提醒 A/B/D |", "|---|---:|---:|---:|---:|---|---|---|---|"]
    for row in paired:
        lines.append(f"| {row['video_id']} | {row['repeat']} | {row['A_rgb_calls']}/{row['B_rgb_calls']}/{row['D_rgb_calls']} | {row['D_extra_calls_vs_B']} | {row['D_boosted_source_seconds']} | {row['A_pose_completion_pct']}/{row['B_pose_completion_pct']}/{row['D_pose_completion_pct']} | {row['A_first_descent_s']}/{row['B_first_descent_s']}/{row['D_first_descent_s']} | {row['A_first_handoff_s']}/{row['B_first_handoff_s']}/{row['D_first_handoff_s']} | {row['A_first_reminder_s']}/{row['B_first_reminder_s']}/{row['D_first_reminder_s']} |")
    lines += ["", "## 正常动作与误提醒", "",
              "| 视频 | 方案 | 重复 | 误提醒总数 | 可观察时长中位数 | RGB 调用中位数 | D 提频时长中位数 |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in normal:
        lines.append(f"| {row['video_id']} | {row['strategy']} | {row['repeats']} | {row['false_reminders_total']} | {row['observable_seconds_median']} | {row['rgb_calls_median']} | {row['D_boost_seconds_median']} |")
    lines += ["", "## 结论", "",
              "deterministic/event-attribution.csv 逐项列出同源 B/D 的参考建立、合格支撑间隔、下降、交接、提醒与确认；extra-calls-event-returns.csv 将 D 的增量检测与具体事件对应。URFD 持续缺参考时的调用成本与重试退出见 burst_events 与 worst-case-timeline.json。bed2 和 chair1 的参考是否恢复、以及建立参考后仍未形成下降或交接的事件，以逐事件表的重复记录为准。", "",
              "最差案例：", json.dumps(worst, ensure_ascii=False, indent=2), "",
              "## 复跑命令", "",
              "```bash\nOUT=\"runs/rgb-reference-experiment-20261124\"\n.venv/bin/python scripts/benchmark_rgb_reference.py freeze --output \"$OUT\"\n.venv/bin/python scripts/benchmark_rgb_reference.py deterministic --output \"$OUT\"\n.venv/bin/python scripts/benchmark_rgb_reference.py local --output \"$OUT\"\n.venv/bin/python scripts/benchmark_rgb_reference.py report --output \"$OUT\"\n```", "",
              "报告交付后保持串行 A 为默认，等待审核决定下一步。"]
    (output / "review-report.md").write_text("\n".join(lines) + "\n")


def verify_freeze(output: Path) -> None:
    frozen = read_json(output / "frozen.json")
    for name, digest in frozen["code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise RuntimeError(f"Frozen code changed after measurement freeze: {name}")
    for model in frozen["models"].values():
        if sha256(ROOT / model["path"]) != model["sha256"]:
            raise RuntimeError(f"Frozen model/config changed: {model['path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "deterministic", "local", "report"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "freeze":
        freeze(output)
        print(f"Frozen fourth-round experiment at {output}", flush=True)
        return
    verify_freeze(output)
    if args.command == "deterministic":
        deterministic(output)
    elif args.command == "local":
        run_local(output)
    else:
        report(output)


if __name__ == "__main__":
    main()
