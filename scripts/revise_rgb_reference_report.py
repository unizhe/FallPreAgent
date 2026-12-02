"""Rebuild fourth-round RGB reference report from existing logs only.

No inference or network calls are made. The output directory contains derived
tables and reports; source logs are read-only and remain in place.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EPS = 1e-6
DEFAULT_MAX_SUPPORT_GAP_S = 0.25
STRATEGIES = ("A", "B", "D")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nonempty(value: Any) -> bool:
    return value is not None and value != ""


def interval_contains(start: float, end: float, t: float) -> bool:
    return start - EPS <= t <= end + EPS


def handoffs_for_interval(events: list[dict], run_id: str, start_s: float,
                          end_s: float) -> list[dict]:
    """Return primary tracker handoff events; auxiliary witness fields are irrelevant."""
    return [event for event in events
            if event.get("run_id") == run_id and event.get("kind") == "handoff"
            and event.get("t_s") is not None
            and interval_contains(start_s, end_s, float(event["t_s"]))]


def audit_handoff_auxiliary(event: dict, evidence_by_run: dict[str, list[dict]]) -> dict:
    """Compare an event-log handoff with the secondary descent-witness timestamp."""
    t_s = float(event["t_s"])
    target = event.get("target_epoch")
    same_time = [row for row in evidence_by_run.get(event["run_id"], [])
                 if abs(float(row["source_time_s"]) - t_s) <= EPS]
    same_target = [row for row in same_time if nonempty(target)
                   and row.get("target_epoch") == target]
    values = [float(row["handoff_at_s"]) for row in same_target
              if row.get("handoff_at_s") is not None]
    if any(abs(value - t_s) <= EPS for value in values):
        auxiliary_status = "matches_primary_event"
    elif same_target and all(row.get("handoff_at_s") is None for row in same_target):
        auxiliary_status = "auxiliary_empty_at_event"
    elif same_target:
        auxiliary_status = "different_auxiliary_at_event"
    else:
        auxiliary_status = "target_or_same_time_evidence_unverified"
    return {
        "target_epoch": target,
        "same_time_evidence_rows": len(same_time),
        "same_target_evidence_rows": len(same_target),
        "auxiliary_values_at_event_s": json.dumps(values, separators=(",", ":")),
        "auxiliary_status": auxiliary_status,
        "target_attribution_verified": bool(same_target),
    }


def support_pair_is_valid(left: dict, right: dict, left_target: Any,
                           right_target: Any, max_gap_s: float) -> bool:
    """Validate two *adjacent raw* observations without compressing invalid rows."""
    left_t = float(left.get("rgb_source_frame_time_s", left["source_time_s"]))
    right_t = float(right.get("rgb_source_frame_time_s", right["source_time_s"]))
    gap = right_t - left_t
    left_kind, right_kind = left.get("support_kind"), right.get("support_kind")
    return bool(
        left.get("support_accepted") is True
        and right.get("support_accepted") is True
        and nonempty(left_kind) and left_kind == right_kind
        and nonempty(left_target) and left_target == right_target
        and gap > 0 and gap <= max_gap_s + EPS
    )


def support_pair_audit(left: dict, right: dict, left_target: Any,
                       right_target: Any, max_gap_s: float) -> dict:
    left_t = float(left.get("rgb_source_frame_time_s")
                   if left.get("rgb_source_frame_time_s") is not None else left["source_time_s"])
    right_t = float(right.get("rgb_source_frame_time_s")
                    if right.get("rgb_source_frame_time_s") is not None else right["source_time_s"])
    gap = right_t - left_t
    checks = {
        "left_support_accepted": left.get("support_accepted") is True,
        "right_support_accepted": right.get("support_accepted") is True,
        "support_kind_nonempty_and_equal": nonempty(left.get("support_kind"))
            and left.get("support_kind") == right.get("support_kind"),
        "target_nonempty_and_equal": nonempty(left_target) and left_target == right_target,
        "source_gap_in_range": gap > 0 and gap <= max_gap_s + EPS,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {"left_source_time_s": left_t, "right_source_time_s": right_t,
            "source_gap_s": round(gap, 6), **checks,
            "eligible": not failed,
            "rejection_reasons": ";".join(failed)}


def audit_adjacent_support_pairs(raw_rows: list[dict], tasks: dict[str, dict],
                                 max_gap_s: float) -> list[tuple[dict, dict, Any, Any, dict]]:
    """Audit consecutive entries in the unfiltered raw RGB observation sequence."""
    output = []
    for left, right in zip(raw_rows, raw_rows[1:]):
        left_target = tasks.get(left.get("task_id"), {}).get("target_epoch")
        right_target = tasks.get(right.get("task_id"), {}).get("target_epoch")
        audit = support_pair_audit(left, right, left_target, right_target, max_gap_s)
        output.append((left, right, left_target, right_target, audit))
    return output


def read_agent_windows(source: Path, run_meta_by_local: dict[str, dict]) -> dict[str, list[dict]]:
    db_path = source / "agent.sqlite3"
    windows: dict[str, list[dict]] = defaultdict(list)
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        for local_run_id, meta in run_meta_by_local.items():
            internal_run_id = meta.get("run_id")
            if not internal_run_id:
                continue
            for row in db.execute(
                    "SELECT task_id, source_time, evidence_json, provider, status "
                    "FROM decision_tasks WHERE run_id=? ORDER BY source_time", (internal_run_id,)):
                evidence = json.loads(row["evidence_json"] or "{}")
                window = evidence.get("source_window") or {}
                start, end = window.get("start_s"), window.get("end_s")
                if start is None or end is None:
                    continue
                windows[local_run_id].append({
                    "task_id": row["task_id"], "source_time_s": row["source_time"],
                    "window_start_s": float(start), "window_end_s": float(end),
                    "provider": row["provider"], "status": row["status"],
                })
    finally:
        db.close()
    return windows


def intersecting_windows(windows: list[dict], start_s: float, end_s: float) -> list[dict]:
    # Closed source-time intervals: a shared endpoint is considered an intersection.
    return [window for window in windows
            if max(start_s, window["window_start_s"])
            <= min(end_s, window["window_end_s"]) + EPS]


def make_event_tables(source: Path, frozen: dict, runs: list[dict],
                      tracker_events: list[dict], evidence_rows: list[dict],
                      agent_windows: dict[str, list[dict]], output: Path) -> tuple[list[dict], list[dict], dict]:
    run_meta_by_local = {run["run_id"]: read_json(source / f"{run['run_id']}-run.json")
                         for run in runs}
    tracker_by_run: dict[str, list[dict]] = defaultdict(list)
    evidence_by_run: dict[str, list[dict]] = defaultdict(list)
    for event in tracker_events:
        tracker_by_run[event["run_id"]].append(event)
    for row in evidence_rows:
        evidence_by_run[row["run_id"]].append(row)

    labels = frozen["event_labels"]
    output_rows: list[dict] = []
    handoff_audit: list[dict] = []
    for run in runs:
        video_id = run["video_id"]
        if video_id not in labels or not isinstance(labels[video_id], list):
            continue
        run_id = run["run_id"]
        local_events = tracker_by_run.get(run_id, [])
        local_evidence = evidence_by_run.get(run_id, [])
        for label in labels[video_id]:
            start_s, end_s = float(label["start_s"]), float(label["end_s"])
            primary_handoffs = handoffs_for_interval(local_events, run_id, start_s, end_s)
            for event in primary_handoffs:
                aux = audit_handoff_auxiliary(event, evidence_by_run)
                handoff_audit.append({
                    "video_id": video_id, "event_id": label["id"], "strategy": run["strategy"],
                    "repeat": run["repeat"], "run_id": run_id,
                    "label_start_s": start_s, "label_end_s": end_s,
                    "handoff_source_time_s": float(event["t_s"]),
                    **aux,
                    "geometry_evidence": event.get("geometry_evidence"),
                    "auxiliary_role": "secondary descent-witness diagnostic; not event authority",
                })

            # Do not count a cached helper timestamp as a second handoff.
            # Reminders are point events at their source observation time.
            descents = sorted({(round(float(row["measured_descent_s"]), 6), row.get("target_epoch"))
                               for row in local_evidence
                               if row.get("measured_descent_s") is not None
                               and interval_contains(start_s, end_s, float(row["measured_descent_s"]))
                               and nonempty(row.get("target_epoch"))})
            confirmations = [event for event in local_events
                             if event.get("kind") == "confirmed" and event.get("t_s") is not None
                             and interval_contains(start_s, end_s, float(event["t_s"]))]
            reminders = [row for row in local_evidence
                         if row.get("reminder_emitted")
                         and interval_contains(start_s, end_s, float(row["source_time_s"]))]
            reminders.sort(key=lambda row: float(row["source_time_s"]))
            upgrades = [row for row in reminders
                        if (row.get("reminder_emitted") or {}).get("level") == 2]
            overlap = intersecting_windows(agent_windows.get(run_id, []), start_s, end_s)
            evidence_by_rule = bool(descents or primary_handoffs)
            output_rows.append({
                "video_id": video_id, "event_id": label["id"],
                "label_start_s": start_s, "label_end_s": end_s,
                "label_source": label.get("label_source"),
                "strategy": run["strategy"], "repeat": run["repeat"], "run_id": run_id,
                "descent_evidence": bool(descents),
                "first_descent_s": descents[0][0] if descents else "",
                "descent_target_epochs": json.dumps(sorted({target for _, target in descents}, key=str),
                                                    ensure_ascii=False),
                "handoff_count": len(primary_handoffs),
                "handoff_times_s": json.dumps([round(float(event["t_s"]), 6)
                                                for event in primary_handoffs], separators=(",", ":")),
                "handoff_target_epochs": json.dumps([event.get("target_epoch")
                                                     for event in primary_handoffs], ensure_ascii=False),
                "handoff_target_attribution_verified": all(
                    audit_handoff_auxiliary(event, evidence_by_run)["target_attribution_verified"]
                    for event in primary_handoffs) if primary_handoffs else True,
                "fall_event_evidence_descent_or_handoff": evidence_by_rule,
                "confirmation_count": len(confirmations),
                "confirmation_times_s": json.dumps([round(float(event["t_s"]), 6)
                                                     for event in confirmations], separators=(",", ":")),
                "first_text_reminder_s": (round(float(reminders[0]["source_time_s"]), 6)
                                           if reminders else ""),
                "first_text_reminder_level": ((reminders[0].get("reminder_emitted") or {}).get("level", "")
                                               if reminders else ""),
                "reminder_upgrade_times_s": json.dumps([round(float(row["source_time_s"]), 6)
                                                         for row in upgrades], separators=(",", ":")),
                "agent_planned_window_intersects": bool(overlap),
                "agent_planned_window_count": len(overlap),
                "agent_provider": ",".join(sorted({str(window["provider"]) for window in overlap})),
                "agent_window_intersections": json.dumps([
                    {"task_id": w["task_id"], "window_start_s": w["window_start_s"],
                     "window_end_s": w["window_end_s"],
                     "intersection_start_s": max(start_s, w["window_start_s"]),
                     "intersection_end_s": min(end_s, w["window_end_s"]),
                     "provider": w["provider"], "status": w["status"]}
                    for w in overlap], ensure_ascii=False, separators=(",", ":")),
                "agent_window_semantics": "closed source-time intervals share at least one point",
            })

    # Every primary fall handoff must be assigned to exactly one frozen label and
    # its target must match an RGB evidence row at that source time.
    fall_primary = [row for row in tracker_events if row.get("video_id") == "fall"
                    and row.get("kind") == "handoff"]
    outside_label = [event for event in fall_primary if not any(
        event.get("run_id") == run["run_id"] and any(
            interval_contains(float(label["start_s"]), float(label["end_s"]), float(event["t_s"]))
            for label in labels["fall"])
        for run in runs if run["video_id"] == "fall")]
    unverified = [row for row in handoff_audit if not row["target_attribution_verified"]]
    handoff_counts = Counter(row["strategy"] for row in handoff_audit)
    if outside_label:
        raise AssertionError(f"Fall primary handoff outside frozen label intervals: {outside_label}")
    if unverified:
        raise AssertionError(f"Fall handoff target attribution failed: {unverified}")
    if {key: handoff_counts[key] for key in STRATEGIES} != {"A": 17, "B": 0, "D": 11}:
        raise AssertionError(f"Unexpected fall handoff counts: {dict(handoff_counts)}")
    return output_rows, handoff_audit, {"primary_fall_handoff_counts":
                                         {key: handoff_counts[key] for key in STRATEGIES},
                                         "fall_primary_handoff_events": len(fall_primary),
                                         "fall_handoffs_outside_labels": len(outside_label),
                                         "fall_handoff_targets_unverified": len(unverified)}


def make_support_tables(source: Path, runs: list[dict], evidence_rows: list[dict],
                        max_gap_s: float) -> tuple[list[dict], list[dict], list[dict], dict]:
    evidence_by_run: dict[str, list[dict]] = defaultdict(list)
    for row in evidence_rows:
        evidence_by_run[row["run_id"]].append(row)
    summary_rows, valid_pairs, pair_audit_rows = [], [], []
    for video_id in sorted({run["video_id"] for run in runs},
                           key=lambda name: (name == "urfd-fall-02", name)):
        for strategy in STRATEGIES:
            subset = [run for run in runs if run["video_id"] == video_id
                      and run["strategy"] == strategy]
            repeat_counts = []
            missing_support_metadata = 0
            adjacent_pairs = 0
            for run in subset:
                task_path = source / f"{run['run_id']}-rgb-tasks.jsonl"
                tasks = {row.get("task_id"): row for row in read_jsonl(task_path)
                         if row.get("task_id")}
                raw = sorted(evidence_by_run.get(run["run_id"], []),
                             key=lambda row: (float(row.get("rgb_source_frame_time_s")
                                                  if row.get("rgb_source_frame_time_s") is not None
                                                  else row["source_time_s"]), row.get("task_id") or ""))
                ids = [row.get("task_id") for row in raw]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate raw RGB task observations in {run['run_id']}")
                pair_count = 0
                missing_support_metadata += sum(
                    row.get("support_accepted") is None or not nonempty(row.get("support_kind"))
                    or not nonempty(tasks.get(row.get("task_id"), {}).get("target_epoch"))
                    for row in raw)
                adjacent_pairs += max(0, len(raw) - 1)
                for left, right, left_target, right_target, audit in audit_adjacent_support_pairs(
                        raw, tasks, max_gap_s):
                    pair_audit_rows.append({
                        "video_id": video_id, "strategy": strategy, "repeat": run["repeat"],
                        "run_id": run["run_id"], "left_task_id": left.get("task_id"),
                        "right_task_id": right.get("task_id"), "left_target_epoch": left_target,
                        "right_target_epoch": right_target,
                        "left_support_kind": left.get("support_kind"),
                        "right_support_kind": right.get("support_kind"),
                        **audit,
                    })
                    if not audit["eligible"]:
                        continue
                    left_t, right_t, gap = (audit["left_source_time_s"], audit["right_source_time_s"],
                                            audit["source_gap_s"])
                    pair_count += 1
                    valid_pairs.append({
                        "video_id": video_id, "strategy": strategy, "repeat": run["repeat"],
                        "run_id": run["run_id"], "left_task_id": left.get("task_id"),
                        "right_task_id": right.get("task_id"), "left_source_time_s": left_t,
                        "right_source_time_s": right_t, "source_gap_s": round(gap, 6),
                        "support_kind": left.get("support_kind"), "target_epoch": left_target,
                        "left_support_accepted": left.get("support_accepted"),
                        "right_support_accepted": right.get("support_accepted"),
                    })
                repeat_counts.append(pair_count)
            if strategy == "A" and missing_support_metadata:
                status, count_display = "not_measured_missing_support_or_pose_target_fields", "not measured"
            else:
                status, count_display = "measured", sum(repeat_counts)
            summary_rows.append({
                "video_id": video_id, "strategy": strategy, "repeats": len(subset),
                "status": status, "adjacent_raw_pairs_considered": adjacent_pairs,
                "raw_observations_missing_required_support_metadata": missing_support_metadata,
                "qualified_support_intervals_total": count_display,
                "repeat_counts": json.dumps(repeat_counts, separators=(",", ":")),
                "max_source_gap_s": max_gap_s,
                "pairing_rule": "adjacent raw rgb-evidence observations; no filtering before pairing",
            })

    expected_d = {"fall": 54, "sit": 30, "bend": 36, "lie": 18, "urfd-fall-02": 0}
    d_rows = {row["video_id"]: row for row in summary_rows if row["strategy"] == "D"}
    actual_d = {video: int(row["qualified_support_intervals_total"]) for video, row in d_rows.items()}
    if actual_d != expected_d:
        raise AssertionError(f"Unexpected corrected D support interval counts: {actual_d}")
    d_sum = sum(actual_d.values())
    repeat_component_sum = sum(sum(json.loads(row["repeat_counts"])) for row in d_rows.values())
    if d_sum != 138 or d_sum != repeat_component_sum:
        raise AssertionError(f"D support total/component mismatch: total={d_sum}, components={actual_d}")
    b_counts = {row["video_id"]: row["qualified_support_intervals_total"]
                for row in summary_rows if row["strategy"] == "B"}
    if any(row["strategy"] == "A" and row["status"].startswith("not_measured")
           and row["qualified_support_intervals_total"] != "not measured" for row in summary_rows):
        raise AssertionError("A missing fields must not be rendered as measured zero")
    return summary_rows, valid_pairs, pair_audit_rows, {"D_interval_counts_by_video": actual_d,
                                                         "D_interval_sum": d_sum,
                                                         "B_interval_counts_by_video": b_counts,
                                                         "max_source_gap_s": max_gap_s,
                                                         "component_sum_check": "passed"}


def event_summaries(event_rows: list[dict]) -> tuple[list[dict], list[dict], dict]:
    by: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in event_rows:
        by[(row["video_id"], row["event_id"], row["strategy"])].append(row)
    summaries = []
    for video_id, event_id, strategy in sorted(by):
        rows = by[(video_id, event_id, strategy)]
        summaries.append({
            "video_id": video_id, "event_id": event_id, "strategy": strategy,
            "repeats": len(rows),
            "descent_evidence_runs": sum(bool(row["descent_evidence"]) for row in rows),
            "primary_handoff_events": sum(int(row["handoff_count"]) for row in rows),
            "handoff_runs": sum(int(row["handoff_count"]) > 0 for row in rows),
            "fall_event_evidence_runs_descent_or_handoff": sum(
                bool(row["fall_event_evidence_descent_or_handoff"]) for row in rows),
            "confirmation_runs": sum(int(row["confirmation_count"]) > 0 for row in rows),
            "confirmation_events": sum(int(row["confirmation_count"]) for row in rows),
            "text_reminder_runs": sum(bool(row["first_text_reminder_s"] != "") for row in rows),
            "agent_window_intersection_runs": sum(bool(row["agent_planned_window_intersects"]) for row in rows),
        })
    compare = []
    for video_id, event_id in sorted({(row["video_id"], row["event_id"]) for row in event_rows}):
        per_repeat = {(row["strategy"], row["repeat"]): row for row in event_rows
                      if row["video_id"] == video_id and row["event_id"] == event_id}
        row = {"video_id": video_id, "event_id": event_id}
        for strategy in STRATEGIES:
            selected = [per_repeat[(strategy, str(repeat))] for repeat in sorted(
                int(key[1]) for key in per_repeat if key[0] == strategy)]
            row[f"{strategy}_evidence_runs"] = sum(
                bool(item["fall_event_evidence_descent_or_handoff"]) for item in selected)
            row[f"{strategy}_handoff_runs"] = sum(int(item["handoff_count"]) > 0 for item in selected)
            row[f"{strategy}_handoff_events"] = sum(int(item["handoff_count"]) for item in selected)
        for variant in ("B", "D"):
            outcomes = []
            for repeat in range(1, 4):
                a = bool(per_repeat[("A", str(repeat))]["fall_event_evidence_descent_or_handoff"])
                v = bool(per_repeat[(variant, str(repeat))]["fall_event_evidence_descent_or_handoff"])
                outcomes.append("preserved" if a and v else "lost_vs_A" if a and not v
                                else "new_vs_A" if v and not a else "neither")
            row[f"{variant}_vs_A_repeat_outcomes"] = json.dumps(outcomes)
            row[f"{variant}_vs_A_preserved"] = outcomes.count("preserved")
            row[f"{variant}_vs_A_lost"] = outcomes.count("lost_vs_A")
            row[f"{variant}_vs_A_new"] = outcomes.count("new_vs_A")
        compare.append(row)

    fall_rows = [row for row in event_rows if row["video_id"] == "fall"]
    counts = {f"{strategy}_event_evidence_runs": sum(
        bool(row["fall_event_evidence_descent_or_handoff"]) for row in fall_rows
        if row["strategy"] == strategy) for strategy in STRATEGIES}
    counts["event_repeats"] = len({(row["event_id"], row["repeat"]) for row in fall_rows})
    counts["primary_handoff_events"] = {
        strategy: sum(int(row["handoff_count"]) for row in fall_rows if row["strategy"] == strategy)
        for strategy in STRATEGIES}
    counts["D_vs_A"] = {key: sum(int(row[f"D_vs_A_{key}"]) for row in compare if row["video_id"] == "fall")
                         for key in ("preserved", "lost", "new")}
    counts["D_vs_B_recovered_runs"] = 0
    for event in fall_rows:
        if event["strategy"] != "D":
            continue
        baseline = next(row for row in fall_rows if row["event_id"] == event["event_id"]
                        and row["repeat"] == event["repeat"] and row["strategy"] == "B")
        if (event["fall_event_evidence_descent_or_handoff"]
                and not baseline["fall_event_evidence_descent_or_handoff"]):
            counts["D_vs_B_recovered_runs"] += 1
    if counts["primary_handoff_events"] != {"A": 17, "B": 0, "D": 11}:
        raise AssertionError(f"Event and handoff table disagree: {counts}")
    return summaries, compare, counts


def write_reports(output: Path, source: Path, frozen: dict, event_summary: list[dict],
                  event_compare: list[dict], counts: dict, handoff_summary: dict,
                  handoff_audit: list[dict], support_summary: list[dict], support_checks: dict,
                  event_rows: list[dict]) -> None:
    total_aux_rows = 0
    stale_aux_rows = 0
    unique_aux_events: set[tuple] = set()
    primary_keys = {(row["run_id"], row["target_epoch"], round(float(row["handoff_source_time_s"]), 6))
                    for row in handoff_audit}
    evidence = read_jsonl(source / "rgb-evidence.jsonl")
    for row in evidence:
        if row.get("video_id") != "fall" or row.get("handoff_at_s") is None:
            continue
        total_aux_rows += 1
        key = (row["run_id"], row.get("target_epoch"), round(float(row["handoff_at_s"]), 6))
        if abs(float(row["source_time_s"]) - float(row["handoff_at_s"])) > EPS:
            stale_aux_rows += 1
        if key in primary_keys:
            unique_aux_events.add(key)
    current_matches = sum(row["auxiliary_status"] == "matches_primary_event" for row in handoff_audit)
    current_empty = sum(row["auxiliary_status"] == "auxiliary_empty_at_event" for row in handoff_audit)

    lines = [
        "# 第四轮报告修订：交接归因与支撑间隔",
        "",
        f"原始实验目录：`{source}`。本修订只读取冻结日志和 Agent SQLite，并在 `{output}` 写入派生产物；没有运行推理、改动 D 参数或访问云端。原报告及原始日志保持原位。",
        "",
        "## R1：交接事件归因",
        "",
        "`tracker-events.jsonl` 中同一 run 的 `kind=handoff` 是交接事件的主记录。事件只有同时落在冻结标注区间内，并能在同一 run、同一源时刻找到相同非空 `target_epoch` 的 RGB 观测时，才记入该标注事件。`rgb-evidence.jsonl` 的 `descent_witness.handoff_at_s`（导出字段 `handoff_at_s`）只作辅助核验；它为空不能抹掉主事件，非空也不能单独创建交接事件。",
        "",
        f"fall 固定片共核到 {handoff_summary['fall_primary_handoff_events']} 条主交接事件；按目标及标注区间对账后，A/B/D 为 {handoff_summary['primary_fall_handoff_counts']['A']}/{handoff_summary['primary_fall_handoff_counts']['B']}/{handoff_summary['primary_fall_handoff_counts']['D']}。辅助字段在主事件对应的同刻观测上有 {current_matches} 条吻合、{current_empty} 条为空；另有 {stale_aux_rows} 条后续观测继续携带既有辅助时间戳（{total_aux_rows} 条非空辅助记录共指向 {len(unique_aux_events)} 个主交接时刻）。后续携带值是诊断状态延续，不代表新事件。实现原因是常规配对路径会追加 tracker handoff 事件，但不在 `descent_witness` 中写入 `handoff_at_s`；带时间戳的 witness 是部分几何路径才写入，随后诊断可能继续暴露该值。",
        "",
        "| 标注事件 | A 主交接 | B 主交接 | D 主交接 | A/B/D 有下降或交接证据 |",
        "|---|---:|---:|---:|---:|",
    ]
    for event_id in [label["id"] for label in frozen["event_labels"]["fall"]]:
        by_event = {(row["event_id"], row["strategy"]): row for row in event_summary
                    if row["video_id"] == "fall"}
        a = by_event[(event_id, "A")]
        b = by_event[(event_id, "B")]
        d = by_event[(event_id, "D")]
        lines.append(f"| {event_id} | {a['primary_handoff_events']}/3 | {b['primary_handoff_events']}/3 | {d['primary_handoff_events']}/3 | {a['fall_event_evidence_runs_descent_or_handoff']}/3 / {b['fall_event_evidence_runs_descent_or_handoff']}/3 / {d['fall_event_evidence_runs_descent_or_handoff']}/3 |")
    lines += [
        "",
        f"D 的指定事件对账为 chair1 {by_event[('chair1','D')]['primary_handoff_events']}/3、walk1 {by_event[('walk1','D')]['primary_handoff_events']}/3、chair2 {by_event[('chair2','D')]['primary_handoff_events']}/3。证据得失按逐次运行、同一标注事件重新计算：A/B/D 有下降或交接证据的运行数为 {counts['A_event_evidence_runs']}/{counts['B_event_evidence_runs']}/{counts['D_event_evidence_runs']}（共 {counts['event_repeats']} 个事件重复）；D 对 A 保住 {counts['D_vs_A']['preserved']}、丢失 {counts['D_vs_A']['lost']}、新增 {counts['D_vs_A']['new']}；D 对 B 恢复 {counts['D_vs_B_recovered_runs']} 次。该证据口径是 measured descent witness 或主 tracker handoff 任一成立；交接事件数另列，不重复折算。",
        "",
        "## R2：相邻原始 RGB 支撑观测间隔",
        "",
        f"每个 run 先按 `rgb_source_frame_time_s`（缺失时回退 `source_time_s`）排序全部原始 RGB 观测，再只检查相邻两条。两端必须都 `support_accepted=true`、支撑类型相同且非空、任务记录的姿态目标 `target_epoch` 相同且非空，源间隔在 (0, {support_checks['max_source_gap_s']:.2f}] 秒内。无效观测保留在序列中，因此不能跨过它与更远的有效观测配对。A 的必要支撑字段缺失时列为未测，不报零。",
        "",
        "| 视频 | A | B | D | D 分重复计数 |",
        "|---|---:|---:|---:|---|",
    ]
    support_by = {(row["video_id"], row["strategy"]): row for row in support_summary}
    for video_id in [clip["id"] for clip in frozen["clip_selection"]]:
        values = []
        for strategy in STRATEGIES:
            row = support_by[(video_id, strategy)]
            value = row["qualified_support_intervals_total"]
            values.append("未测" if value == "not measured" else str(value))
        d_repeats = support_by[(video_id, "D")]["repeat_counts"]
        lines.append(f"| {video_id} | {values[0]} | {values[1]} | {values[2]} | `{d_repeats}` |")
    d_total = support_checks["D_interval_sum"]
    lines += [
        "",
        f"D 的分视频计数为 {json.dumps(support_checks['D_interval_counts_by_video'], ensure_ascii=False)}，总数 {d_total}；分项一致性检查：{support_checks['component_sum_check']}。逐对来源时刻见 `support-interval-pairs.csv`，分方案/分重复状态见 `support-interval-summary.csv`。",
        "",
        "## 逐事件对照和口径",
        "",
        "`per-event-run-comparison.csv` 每行是一段视频、一个冻结标注事件、一个策略和一次重复，分别列出下降证据、主交接事件、跌倒确认、首次文字提醒/等级、提醒升级，以及计划 Agent 窗口是否与标注区间相交。计划窗口从 `agent.sqlite3` 的任务 evidence `source_window` 读取，provider 为 mock；“相交”指两者闭合源时间区间至少共享一个源时刻（仅端点相等也算）。这只代表排定的 mock Agent 窗口覆盖到标注区间，不代表请求已返回、通过校验或页面已显示。",
        "",
        "修订文件：`difference-list.md`、`revision-differences.json`、`event-comparison.csv`、`event-strategy-summary.csv`、`per-event-run-comparison.csv`、`handoff-event-audit.csv`、`support-interval-summary.csv`、`support-interval-pairs.csv`、`support-adjacent-pair-audit.csv`、`summary.json`。数据源 SHA-256 和报告脚本 SHA-256 见 `source-manifest.json` 与 `reporting-code-freeze.json`。",
        "",
        "## 复跑",
        "",
        "以下命令只重建派生报告，不会重跑视频推理或发起云请求：",
        "",
        "```bash",
        ".venv/bin/python scripts/revise_rgb_reference_report.py \\",
        "  --source runs/rgb-reference-experiment-20261124 \\",
        "  --output runs/rgb-reference-report-revision-20261124",
        "```",
        "",
        "本修订停在审核点；D 策略和串行 A 默认配置均未修改。",
    ]
    (output / "review-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_difference_list(source: Path, output: Path, event_summary: list[dict],
                          event_counts: dict, support_checks: dict) -> dict:
    old_summary = read_json(source / "summary.json")
    old_handoff = read_csv(source / "event-rollup.csv")
    old_support = read_csv(source / "video-strategy-summary.csv")
    old_d_total = sum(int(row.get("D_handoff_n") or 0) for row in old_handoff
                      if row.get("video_id") == "fall")
    old_by_event = {row["event_id"]: int(row.get("D_handoff_n") or 0)
                    for row in old_handoff if row.get("video_id") == "fall"}
    new_by_event = {row["event_id"]: int(row["primary_handoff_events"])
                    for row in event_summary if row["video_id"] == "fall" and row["strategy"] == "D"}
    old_support_d = {row["video_id"]: int(row.get("accepted_support_interval_n") or 0)
                     for row in old_support if row.get("strategy") == "D"}
    old_summary_support = old_summary.get("support_interval_median_by_video_strategy", {})
    old_prose_support_d = {key[:-2]: values.get("n") for key, values in old_summary_support.items()
                           if key.endswith(":D")}
    old_findings = old_summary.get("event_findings", {})
    differences = {
        "R1": {
            "old_report_D_handoff_count_auxiliary_based": old_d_total,
            "revised_primary_tracker_ABD_handoff_counts": event_counts["primary_handoff_events"],
            "old_D_handoff_by_event": old_by_event,
            "revised_D_handoff_by_event": new_by_event,
            "old_event_evidence_counts": {key: old_findings.get(key) for key in
                                           ("A_evidence", "B_evidence", "D_evidence")},
            "revised_event_evidence_counts": {key: event_counts[f"{key}_event_evidence_runs"]
                                                for key in STRATEGIES},
            "revised_D_vs_A": event_counts["D_vs_A"],
            "revised_D_vs_B_recovered_runs": event_counts["D_vs_B_recovered_runs"],
        },
        "R2": {
            "old_report_table_D_support_intervals_by_video": old_support_d,
            "old_report_summary_D_support_intervals_by_video": old_prose_support_d,
            "revised_adjacent_raw_D_support_intervals_by_video": support_checks["D_interval_counts_by_video"],
            "revised_D_total": support_checks["D_interval_sum"],
            "A_status": "not measured when required support acceptance or pose-target fields are absent",
            "pairing_change": "pair adjacent raw RGB observations without filtering invalid rows first",
        },
        "scope": {"inference_runs": 0, "cloud_requests": 0, "source_logs_modified": False},
    }
    write_json(output / "revision-differences.json", differences)
    current_aux_empty = sum(row["auxiliary_status"] == "auxiliary_empty_at_event"
                            for row in read_csv(output / "handoff-event-audit.csv"))
    lines = [
        "# 差异清单", "",
        "本次只重算第四轮既有日志；未重跑 45 次推理、未改 D、未调用云端。原报告及原始日志保留。", "",
        "## R1：交接事件及依赖它的归因", "",
        f"- 主记录从辅助时间戳改为 tracker `kind=handoff`。原摘要按辅助字段得到 D 交接数 {old_d_total}；修订后固定片 A/B/D 为 {event_counts['primary_handoff_events']['A']}/{event_counts['primary_handoff_events']['B']}/{event_counts['primary_handoff_events']['D']}。",
        f"- D 分事件交接：chair1 {old_by_event.get('chair1', 0)}/3 → {new_by_event.get('chair1', 0)}/3；walk1 {old_by_event.get('walk1', 0)}/3 → {new_by_event.get('walk1', 0)}/3；chair2 {old_by_event.get('chair2', 0)}/3 → {new_by_event.get('chair2', 0)}/3。",
        f"- 下降或主交接证据的运行数重算为 A/B/D {event_counts['A_event_evidence_runs']}/{event_counts['B_event_evidence_runs']}/{event_counts['D_event_evidence_runs']}；D 对 A 保住/丢失/新增 {event_counts['D_vs_A']['preserved']}/{event_counts['D_vs_A']['lost']}/{event_counts['D_vs_A']['new']}，D 对 B 恢复 {event_counts['D_vs_B_recovered_runs']} 次。",
        f"- 增加“主交接事件存在但同刻辅助时间戳为空”的回归用例。本次 {event_counts['primary_handoff_events']['A'] + event_counts['primary_handoff_events']['B'] + event_counts['primary_handoff_events']['D']} 条主交接中有 {current_aux_empty} 条同刻辅助值为空。", "",
        "## R2：支撑间隔统计", "",
        f"- 改为对原始 RGB 观测序列逐对检查相邻项；无效观测不会从序列中移除后再跨空档配对。源间隔阈值为 {support_checks['max_source_gap_s']:.2f} 秒。",
        f"- D 重算分项为 `{json.dumps(support_checks['D_interval_counts_by_video'], ensure_ascii=False)}`，合计 {support_checks['D_interval_sum']}。上一版正文/summary 的分项是 `{json.dumps(old_prose_support_d, ensure_ascii=False)}`，但上一版 `video-strategy-summary.csv` 表格是 `{json.dumps(old_support_d, ensure_ascii=False)}`；本修订按相邻原始行重新核算，并由同一份新计算同时生成正文和表格。分项总数检查通过。",
        "- A 需要的支撑接受或姿态目标字段不全，状态明确改为“未测”，不把缺失值显示成实测零。", "",
        "## 逐事件表", "",
        "新增逐运行对照：下降证据、主交接、确认、首次文字提醒/等级与升级、mock Agent 计划窗口相交。相交按闭合源时间区间至少共享一个时刻定义；不表示 Agent 结果已返回、通过校验或显示。",
        "机器可读差异见 `revision-differences.json`；逐行结果见 `per-event-run-comparison.csv`。",
    ]
    (output / "difference-list.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return differences


def build(source: Path, output: Path, max_gap_s: float = DEFAULT_MAX_SUPPORT_GAP_S) -> dict:
    source, output = source.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frozen = read_json(source / "frozen.json")
    runs = read_csv(source / "per-video-run-results.csv")
    tracker = read_jsonl(source / "tracker-events.jsonl")
    evidence = read_jsonl(source / "rgb-evidence.jsonl")
    run_meta = {run["run_id"]: read_json(source / f"{run['run_id']}-run.json") for run in runs}
    windows = read_agent_windows(source, run_meta)
    event_rows, handoff_audit, handoff_summary = make_event_tables(
        source, frozen, runs, tracker, evidence, windows, output)
    support_summary, support_pairs, support_pair_audit_rows, support_checks = make_support_tables(
        source, runs, evidence, max_gap_s)
    event_summary, event_compare, event_counts = event_summaries(event_rows)

    # Verify the explicitly requested D handoff cases from the same summary rows.
    d_by_event = {row["event_id"]: row for row in event_summary
                  if row["video_id"] == "fall" and row["strategy"] == "D"}
    requested = {"chair1": 2, "walk1": 3, "chair2": 3}
    for event_id, expected in requested.items():
        actual = d_by_event[event_id]["primary_handoff_events"]
        if actual != expected:
            raise AssertionError(f"D {event_id} handoff count {actual} != {expected}")

    write_csv(output / "per-event-run-comparison.csv", event_rows)
    write_csv(output / "handoff-event-audit.csv", handoff_audit)
    write_csv(output / "support-interval-summary.csv", support_summary)
    write_csv(output / "support-interval-pairs.csv", support_pairs)
    write_csv(output / "support-adjacent-pair-audit.csv", support_pair_audit_rows)
    write_csv(output / "event-strategy-summary.csv", event_summary)
    write_csv(output / "event-comparison.csv", event_compare)

    aux_counts = Counter(row["auxiliary_status"] for row in handoff_audit)
    summary = {
        "source_directory": str(source),
        "output_directory": str(output),
        "inference_rerun": False,
        "cloud_calls": 0,
        "runs_reused": len(runs),
        "event_rows": len(event_rows),
        "handoff_reconciliation": {**handoff_summary,
                                   "auxiliary_status_by_primary_event": dict(aux_counts)},
        "event_evidence_findings": event_counts,
        "support_interval_checks": support_checks,
        "agent_window_semantics": "mock planned source_window intersects annotation as closed intervals",
        "consistency_checks": {"fall_handoff_counts": "passed",
                               "D_requested_event_counts": "passed",
                               "support_sum_matches_components": "passed",
                               "A_missing_fields_are_not_measured_zero": "passed"},
    }
    write_json(output / "summary.json", summary)
    write_reports(output, source, frozen, event_summary, event_compare, event_counts,
                  handoff_summary, handoff_audit, support_summary, support_checks, event_rows)
    differences = write_difference_list(source, output, event_summary, event_counts, support_checks)
    summary["revision_differences"] = differences
    write_json(output / "summary.json", summary)

    source_files = ["frozen.json", "review-report.md", "tracker-events.jsonl", "rgb-evidence.jsonl",
                    "rgb-tasks.jsonl", "per-video-run-results.csv", "event-rollup.csv",
                    "video-strategy-summary.csv", "summary.json", "agent.sqlite3"]
    write_json(output / "source-manifest.json", {
        "source_directory": str(source),
        "files": {name: {"sha256": sha256(source / name), "bytes": (source / name).stat().st_size}
                  for name in source_files},
    })
    script_path = Path(__file__).resolve()
    write_json(output / "reporting-code-freeze.json", {
        "script": str(script_path), "sha256": sha256(script_path),
        "source_manifest_sha256": sha256(output / "source-manifest.json"),
        "parameters": {"max_support_gap_s": max_gap_s, "inference_rerun": False, "cloud_calls": 0},
    })
    # Reports mention their final outputs, all of which are generated from the same in-memory tables.
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-support-gap-s", type=float, default=DEFAULT_MAX_SUPPORT_GAP_S)
    args = parser.parse_args()
    if not math.isfinite(args.max_support_gap_s) or args.max_support_gap_s <= 0:
        parser.error("--max-support-gap-s must be finite and positive")
    summary = build(args.source, args.output, args.max_support_gap_s)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
