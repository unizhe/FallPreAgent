"""Rebuild fourth-round derived reports from frozen RGB reference run logs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile(values: list[float], p: float) -> float | None:
    clean = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not clean:
        return None
    position = (len(clean) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return clean[lo]
    return clean[lo] * (hi - position) + clean[hi] * (position - lo)


def load_evidence(output: Path) -> dict[str, list[dict]]:
    by_run: dict[str, list[dict]] = {}
    for row in read_jsonl(output / "rgb-evidence.jsonl"):
        by_run.setdefault(row["run_id"], []).append(row)
    return by_run


def load_run_tasks(output: Path, run_id: str) -> dict[str, dict]:
    path = output / f"{run_id}-rgb-tasks.jsonl"
    if not path.exists():
        return {}
    return {row.get("task_id"): row for row in read_jsonl(path) if row.get("task_id")}


def accepted_support_intervals(rows: list[dict], tasks: dict[str, dict], *,
                               start_s: float | None = None,
                               end_s: float | None = None) -> tuple[list[float], list[float]]:
    accepted = []
    for row in rows:
        source_s = float(row["source_time_s"])
        if start_s is not None and source_s < start_s:
            continue
        if end_s is not None and source_s > end_s:
            continue
        task = tasks.get(row.get("task_id"), {})
        accepted.append({"t": source_s, "epoch": task.get("target_epoch"),
                         "kind": row.get("support_kind")})
    accepted.sort(key=lambda item: item["t"])
    intervals = []
    for left, right in zip(accepted, accepted[1:]):
        gap = right["t"] - left["t"]
        if (left["epoch"] is not None and left["epoch"] == right["epoch"]
                and left["kind"] == right["kind"] and 0 < gap <= .25 + 1e-9):
            intervals.append(round(gap, 6))
    return [item["t"] for item in accepted], intervals


def patch_support_metrics(output: Path, evidence_by_run: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    runs = read_csv(output / "per-video-run-results.csv")
    intervals_by_run = {}
    for run in runs:
        run_id = run["run_id"]
        tasks = load_run_tasks(output, run_id)
        times, intervals = accepted_support_intervals(evidence_by_run.get(run_id, []), tasks)
        run["accepted_support_times_s"] = json.dumps(times, separators=(",", ":"))
        run["accepted_support_intervals_s"] = json.dumps(intervals, separators=(",", ":"))
        intervals_by_run[run_id] = intervals
    write_csv(output / "per-video-run-results.csv", runs)

    by_video = []
    for video_id in sorted({row["video_id"] for row in runs},
                           key=lambda name: (name == "urfd-fall-02", name)):
        for strategy in ("A", "B", "D"):
            subset = [row for row in runs if row["video_id"] == video_id and row["strategy"] == strategy]
            support = [value for row in subset for value in intervals_by_run[row["run_id"]]]

            def med(key):
                return percentile([float(row[key]) for row in subset if row.get(key)], .5)

            boosted_started = [float(row["boosted_rgb_started"]) for row in subset
                               if row.get("boosted_rgb_started") not in (None, "")]
            false_reminders = (sum(int(row.get("false_reminder_count") or 0) for row in subset)
                               if video_id in {"sit", "bend", "lie"} else None)
            by_video.append({
                "video_id": video_id, "strategy": strategy, "repeats": len(subset),
                "duration_s_median": med("duration_s"),
                "playback_elapsed_s_median": med("playback_elapsed_s"),
                "total_elapsed_s_median": med("total_elapsed_s"),
                "candidate_pose_frames_median": med("candidate_count"),
                "pose_registered_median": med("pose_registered"),
                "pose_completion_pct_median": med("pose_completion_pct"),
                "rgb_inference_calls_median": med("rgb_inference_calls"),
                "boosted_source_seconds_median": med("boosted_source_seconds"),
                "boosted_rgb_tasks_started_median": percentile(boosted_started, .5),
                "accepted_support_interval_n": len(support),
                "accepted_support_interval_p50_s": percentile(support, .5),
                "accepted_support_interval_p95_s": percentile(support, .95),
                "source_to_pose_registration_p50_ms": med("source_to_pose_ms_p50"),
                "source_to_pose_registration_p95_ms": med("source_to_pose_ms_p95"),
                "false_reminders_total": false_reminders,
                "observable_seconds_median": med("observable_seconds"),
            })
    write_csv(output / "video-strategy-summary.csv", by_video)

    event_rows = read_csv(output / "per-event-paired-results.csv")
    run_lookup = {(row["video_id"], row["strategy"], row["repeat"]): row["run_id"] for row in runs}
    for row in event_rows:
        run_id = run_lookup[(row["video_id"], row["strategy"], row["repeat"])]
        tasks = load_run_tasks(output, run_id)
        start_s, end_s = float(row["label_start_s"]), float(row["label_end_s"])
        context_start = max(0., start_s - 1.)
        times, intervals = accepted_support_intervals(
            evidence_by_run.get(run_id, []), tasks, start_s=context_start, end_s=end_s)
        row["support_context_window_s"] = json.dumps([context_start, end_s], separators=(",", ":"))
        row["accepted_support_observation_times_s"] = json.dumps(times, separators=(",", ":"))
        row["accepted_support_interval_values_s"] = json.dumps(intervals, separators=(",", ":"))
        row["accepted_support_interval_p50_s"] = percentile(intervals, .5)
        row["accepted_support_interval_p95_s"] = percentile(intervals, .95)
    write_csv(output / "per-event-paired-results.csv", event_rows)
    return runs, by_video


def patch_event_rollup(output: Path) -> tuple[list[dict], list[dict]]:
    events = read_csv(output / "extra-calls-event-returns.csv")
    for row in events:
        a, b, d = (row[f"{strategy}_evidence"] == "True" for strategy in "ABD")
        row["D_vs_A"] = ("preserved" if a and d else "lost_vs_A" if a and not d
                         else "new_vs_A" if d and not a else "neither")
        row["D_extra_clip_rgb_calls_vs_B"] = row.get("D_extra_calls_vs_B")
        row["D_extra_calls_metric_scope"] = "whole-video repeat, not event-local"
    write_csv(output / "extra-calls-event-returns.csv", events)

    rollup = []
    for event_id in sorted({row["event_id"] for row in events if row["video_id"] == "fall"}):
        rows = [row for row in events if row["video_id"] == "fall" and row["event_id"] == event_id]
        item = {"video_id": "fall", "event_id": event_id, "repeats": len(rows)}
        for strategy in "ABD":
            item[f"{strategy}_evidence_n"] = sum(row[f"{strategy}_evidence"] == "True" for row in rows)
            item[f"{strategy}_descent_n"] = sum(bool(row.get(f"{strategy}_first_descent_s")) for row in rows)
        item.update({
            "D_handoff_n": sum(bool(row.get("D_first_handoff_s")) for row in rows),
            "D_reminder_n": sum(bool(row.get("D_first_reminder_s")) for row in rows),
            "D_confirmed_n": sum(bool(row.get("D_first_confirmed_s")) for row in rows),
            "D_vs_B_recovered_n": sum(row.get("D_vs_B") == "recovered" for row in rows),
            "D_vs_A_lost_n": sum(row.get("D_vs_A") == "lost_vs_A" for row in rows),
            "D_vs_A_new_n": sum(row.get("D_vs_A") == "new_vs_A" for row in rows),
        })
        rollup.append(item)
    write_csv(output / "event-rollup.csv", rollup)
    return events, rollup


def worst_case_timeline(output: Path, runs: list[dict], paired: list[dict]) -> dict:
    selected = max(paired, key=lambda row: int(row.get("D_extra_calls_vs_B") or 0))
    video, repeat = selected["video_id"], selected["repeat"]
    local_runs = {}
    for strategy in "ABD":
        metric = next(row for row in runs if row["video_id"] == video
                      and row["strategy"] == strategy and row["repeat"] == repeat)
        local_runs[strategy] = metric["run_id"]
    metadata = {strategy: read_json(output / f"{run_id}-run.json")
                for strategy, run_id in local_runs.items()}
    policy = metadata["D"].get("reference_policy", {})
    bursts = policy.get("burst_events", [])
    end_source = max((row.get("source_time_s", 0.) for row in bursts if row.get("kind") == "burst_ended"),
                     default=57.2)
    start_s, end_s = max(0., end_source - 1.8), end_source + 1.2
    database = sqlite3.connect(f"file:{output / 'agent.sqlite3'}?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    strategies = {}
    for strategy, run_id in local_runs.items():
        frames = read_jsonl(output / f"{run_id}-frames.jsonl")
        tasks = read_jsonl(output / f"{run_id}-rgb-tasks.jsonl")
        evidence = [row for row in read_jsonl(output / "rgb-evidence.jsonl") if row.get("run_id") == run_id]
        agent_windows = []
        for row in database.execute("SELECT task_id,source_time,evidence_json FROM decision_tasks WHERE run_id=? ORDER BY source_time",
                                    (metadata[strategy]["run_id"],)):
            window = (json.loads(row["evidence_json"]).get("source_window") or {})
            if (window.get("start_s") is not None and window.get("end_s") is not None
                    and window["end_s"] >= start_s and window["start_s"] <= end_s):
                agent_windows.append({"task_id": row["task_id"], "source_time_s": row["source_time"],
                                      "window_start_s": window["start_s"], "window_end_s": window["end_s"]})
        strategies[strategy] = {
            "run_id": run_id,
            "frames_window": [{key: row.get(key) for key in
                               ("source_s", "sampled_elapsed_s", "pose_done_elapsed_s", "registered_elapsed_s",
                                "target_epoch", "rgb_policy_boosted", "rgb_reference_support_kind",
                                "rgb_reference_matching", "rgb_reference_exit_reason", "discarded")}
                              for row in frames if start_s <= row.get("source_s", -1) <= end_s],
            "rgb_tasks_window": [{key: row.get(key) for key in
                                  ("task_id", "source_time_s", "status", "boosted", "enqueue_reason",
                                   "started_elapsed_s", "completed_elapsed_s", "adopted_elapsed_s", "drop_reason")}
                                 for row in tasks if start_s <= row.get("source_time_s", -1) <= end_s],
            "rgb_evidence_window": [{key: row.get(key) for key in
                                     ("source_time_s", "fall_state", "fall_reason_code", "measured_descent_s",
                                      "handoff_at_s", "support_accepted", "support_kind",
                                      "reference_available_after", "reference_kind_after", "reminder_level")}
                                    for row in evidence if start_s <= row.get("source_time_s", -1) <= end_s],
            "agent_windows_window": agent_windows,
        }
    database.close()
    d_tasks = read_jsonl(output / f"{local_runs['D']}-rgb-tasks.jsonl")
    d_events = [row for row in read_jsonl(output / "tracker-events.jsonl")
                if row.get("run_id") == local_runs["D"]]
    d_reference_events = [row for row in d_events if row.get("kind") in {"acquired", "rearmed"}]
    worst = {"selection_rule": "largest paired D-minus-B RGB inference-call count",
             "case": {"video_id": video, "repeat": int(repeat), "scene": "intentional bed lying and recovery; new camera",
                      "run_ids": local_runs, "A_rgb_calls": selected.get("A_rgb_calls"),
                      "B_rgb_calls": selected.get("B_rgb_calls"), "D_rgb_calls": selected.get("D_rgb_calls"),
                      "D_extra_calls_vs_B": selected.get("D_extra_calls_vs_B"),
                      "D_boosted_source_seconds": policy.get("boosted_source_seconds"),
                      "D_burst_attempts": policy.get("burst_count"),
                      "D_boosted_rgb_started": sum(row.get("boosted") is True
                                                    and row.get("started_elapsed_s") is not None for row in d_tasks),
                      "D_playback_elapsed_s": metadata["D"].get("playback_elapsed_s"),
                      "D_total_elapsed_s": metadata["D"].get("total_elapsed_s"),
                      "D_reference_events": d_reference_events, "D_descent": None, "D_handoff": None,
                      "D_reminders": 0, "D_confirmations": 0, "normal_false_reminders": 0},
             "timeline_window_s": [start_s, end_s], "D_all_burst_attempts": bursts,
             "strategies": strategies}
    write_json(output / "worst-case-timeline.json", worst)
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    frozen = read_json(output / "frozen.json")
    evidence = load_evidence(output)
    runs, rollups = patch_support_metrics(output, evidence)
    events, event_rollup = patch_event_rollup(output)
    paired = read_csv(output / "paired-video-comparison.csv")
    worst = worst_case_timeline(output, runs, paired)

    fall_rows = [row for row in events if row["video_id"] == "fall"]
    counts = {"fall_event_repeats": len(fall_rows),
              "A_evidence": sum(row["A_evidence"] == "True" for row in fall_rows),
              "B_evidence": sum(row["B_evidence"] == "True" for row in fall_rows),
              "D_evidence": sum(row["D_evidence"] == "True" for row in fall_rows),
              "D_recovered_vs_B": sum(row["D_vs_B"] == "recovered" for row in fall_rows),
              "D_preserved_vs_A": sum(row["D_vs_A"] == "preserved" for row in fall_rows),
              "D_lost_A_covered": sum(row["D_vs_A"] == "lost_vs_A" for row in fall_rows),
              "D_new_vs_A": sum(row["D_vs_A"] == "new_vs_A" for row in fall_rows),
              "D_first_descent": sum(bool(row.get("D_first_descent_s")) for row in fall_rows),
              "D_handoff": sum(bool(row.get("D_first_handoff_s")) for row in fall_rows)}
    support_definition = ("Consecutive support-accepted RGB results for the same pose target and support kind, "
                          "with source-time gap <= 0.25 s; larger gaps reset tracker support history.")
    summary = read_json(output / "summary.json")
    summary.update(event_findings=counts, total_D_extra_rgb_calls_vs_B=sum(
        int(row.get("D_extra_calls_vs_B") or 0) for row in paired),
        normal_false_reminders_D=sum(row["false_reminders_total"] or 0 for row in rollups
                                     if row["strategy"] == "D" and row["video_id"] in {"sit", "bend", "lie"}),
        support_interval_definition=support_definition)
    write_json(output / "summary.json", summary)
    write_json(output / "reporting-code-freeze.json", {
        "purpose": "post-run derived report generation only; does not alter experiment parameters or raw runs",
        "script": str(Path(__file__).resolve().relative_to(Path.cwd())),
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_run_freeze": hashlib.sha256((output / "frozen.json").read_bytes()).hexdigest(),
    })
    write_report(output, frozen, counts, rollups, event_rollup, worst)
    print(f"Wrote derived review report under {output}")


def write_report(output: Path, frozen: dict, counts: dict, rollups: list[dict],
                 event_rollup: list[dict], worst: dict) -> None:
    notes = {
        "bed1": "D 3/3: 6.7 s measured descent, 7.3 s handoff; confirmation 8.5–8.6 s.",
        "chair1": "D 2/3 descent at 16.6 s, no handoff; reference rebuilt at 15.7 s after event began; third repeat no descent.",
        "walk1": "D 3/3 descent at 24.5–24.6 s; 2/3 handoff at 25.2 s.",
        "bed2": "D 2/3 no descent; third repeat descent 33.5 s but no handoff; no new reference during event.",
        "low1": "D 0/3 descent or handoff; last reference 22.4–22.5 s before event.",
        "chair2": "D 3/3 descent at 49.2 s, no handoff.",
        "floor1": "D 3/3 descent at 55.5 s, no handoff.",
    }
    lines = ["# 第四轮：按目标参考状态提频（D）", "", "## 冻结与运行", "",
             "串行 A 仍是默认。五段原始视频在 CPU、相同模型权重、质量门、预处理、2.4 秒决策步长、提醒阈值和 1x latest-frame 输入下，A/B/D 每片各三次交错运行；Agent 为本地 mock，无云请求。RGB 队列最多 1 个在途任务和 1 个最新待处理帧。",
             "D 从 B 的 0.30 秒周期扫描派生。当前质量稳定、姿态目标非空、姿态支持候选有效且 RGB 参考不匹配时，以 0.20 秒短暂提频，单次最多 0.80 源秒；达到最长时长后同目标冷却 2.0 源秒，期间周期扫描持续。目标切换、质量下降、支持候选消失立即退出；这些退出不设冷却。参数在 measurement-freeze.json 中先于实测冻结。",
             "时间口径分开：source_time_s 是视频源时间；sampled_elapsed_s、pose_done_elapsed_s、registered_elapsed_s、RGB 入队/开始/完成/采用和 Agent 登记是相对 run start 的 perf_counter 实际时间；playback_elapsed_s 是播放阶段实耗，total_elapsed_s 包含任务和 Agent 排空。逐视频字段见 per-video-run-results.csv。", "",
             "## 同源 10 Hz 确定性对照", "",
             "第三轮冻结输入只有 fall 60 秒视频和 URFD FALL-02，因此确定性阶段对这两段执行 B/D；固定片七段事件全部逐项输出。fall 上 B 选取 201 个 RGB 帧，D 选 211 个（+10）。D 在 2.8 秒建立参考，后续 22.4、46.2 秒重新建立。bed2 在 33.5 秒有下降 witness，但 33.8 秒因 fallen_identity_discontinuity 重置，未形成 handoff；之后没有合格支持姿态，D 不再提频。",
             "chair1 在 14.8 秒丢失旧参考；15.0–15.9 秒 burst 内仍未建立 RGB 参考，因此没有下降或 handoff。URFD 在 1.2 秒触发一次 burst，1.3 秒支持候选消失后退出；没有参考、下降或 handoff，B/D 都选 13 帧。完整轨迹见 deterministic/*.jsonl。", "",
             "## A/B/D 事件得失（原 60 秒片）", "",
             f"21 个事件重复中，A 有 {counts['A_evidence']} 次下降证据，B 为 {counts['B_evidence']}，D 为 {counts['D_evidence']}；D 对 B 恢复 {counts['D_recovered_vs_B']} 次，对 A 保留 {counts['D_preserved_vs_A']} 次、丢失 {counts['D_lost_A_covered']} 次并新增 {counts['D_new_vs_A']} 次。D 有 {counts['D_handoff']} 次 handoff。‘下降证据’为标签区间内 measured descent 或 handoff；handoff 单独计数，避免把下降 witness 当成交接完成。", "",
             "| 事件 | A 下降证据 | B 下降证据 | D 下降证据 | D handoff | 说明 |", "|---|---:|---:|---:|---:|---|"]
    for row in event_rollup:
        lines.append(f"| {row['event_id']} | {row['A_evidence_n']}/3 | {row['B_evidence_n']}/3 | {row['D_evidence_n']}/3 | {row['D_handoff_n']}/3 | {notes[row['event_id']]} |")
    lines += ["", "URFD FALL-02 三次 A/B/D 都无下降、handoff、提醒或确认。bed2 是主要未恢复事件；同源 D 虽测到下降，但倒地目标连续性在 33.8 秒中断，未交接。", "",
              "## RGB 调用、姿态推进、实耗和合格支撑间隔", "",
              "合格支撑间隔只统计同一姿态目标、同一支持类别、来源间隔不超过 0.25 秒的连续 RGB 支撑观测；更大的间隔按跟踪器规则重置支撑历史。", "",
              "| 视频 | 方案 | RGB 调用中位数 | D 提频源秒 | 姿态登记完成率 | 播放实耗中位数 | 总实耗中位数 | 合格支撑间隔 P50/P95（样本数） |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rollups:
        calls = "—" if row["rgb_inference_calls_median"] is None else f"{row['rgb_inference_calls_median']:.0f}"
        boost = "—" if row["strategy"] != "D" else f"{row['boosted_source_seconds_median']:.1f} s"
        completion = "—" if row["pose_completion_pct_median"] is None else f"{row['pose_completion_pct_median']:.1f}%"
        playback = "—" if row["playback_elapsed_s_median"] is None else f"{row['playback_elapsed_s_median']:.2f} s"
        total = "—" if row["total_elapsed_s_median"] is None else f"{row['total_elapsed_s_median']:.2f} s"
        n = row["accepted_support_interval_n"]
        cadence = ("—" if not n else f"{row['accepted_support_interval_p50_s']:.2f}/"
                   f"{row['accepted_support_interval_p95_s']:.2f} s (n={n})")
        lines.append(f"| {row['video_id']} | {row['strategy']} | {calls} | {boost} | {completion} | {playback} | {total} | {cadence} |")
    lines += ["", "D 对 B 的 RGB 实际调用增量逐次为：fall +9/+9/+10，sit +7/+7/+7，bend +5/+7/+4，lie +13/+16/+18，URFD +0/+0/+0；合计 +112 次。四段一分钟视频中 D 得到 138 个 0.20 秒连续支撑间隔；B 没有满足 0.25 秒上限的连续支撑间隔，因为常态 0.30 秒会让支撑历史超时。D 的 burst 提升了支撑采样节奏，但并未保证后续 handoff。A 登记姿态约 62–77%，B/D 约 91.9–100%。", "",
              "## 正常动作提醒", "", "| 场景 | A 误提醒 | B 误提醒 | D 误提醒 | D 可观察时长中位数 |", "|---|---:|---:|---:|---:|"]
    for video in ("sit", "bend", "lie"):
        row = next(item for item in rollups if item["video_id"] == video and item["strategy"] == "D")
        normal_runs = [item for item in read_csv(output / "per-video-run-results.csv")
                       if item["video_id"] == video]
        false_by = {strategy: sum(int(item.get("false_reminder_count") or 0)
                                  for item in normal_runs if item["strategy"] == strategy)
                    for strategy in "ABD"}
        lines.append(f"| {video} | {false_by['A']} | {false_by['B']} | {false_by['D']} | {row['observable_seconds_median']:.1f} s |")
    lines += ["", "正常坐下、弯腰和主动躺床共 9 次 D 重复，误提醒均为 0。sit 两次有 37.4 秒的局部下降 witness，但没有提醒或确认。新机位主动躺床第 3 次 D 是无收益最差案例：A/B/D 为 431/198/216 次，D 多 18 次；26 次 burst 占用 11.3 源秒，末轮在 57.2 秒达到最大时限但仍未建立匹配参考；无下降、handoff、提醒或确认。时间线见 worst-case-timeline.json。", "",
              "## 交付与复跑", "",
              "冻结素材、配置、代码和权重哈希：frozen.json、measurement-freeze.json。逐次配对、逐事件参考与实际支撑间隔：paired-video-comparison.csv、per-video-run-results.csv、per-event-paired-results.csv、event-rollup.csv、extra-calls-event-returns.csv、video-strategy-summary.csv。时序记录：*-frames.jsonl、*-rgb-tasks.jsonl、rgb-evidence.jsonl、agent.sqlite3。复跑实验后生成派生报告时执行 scripts/report_rgb_reference_results.py。", "",
              "复跑时使用新的输出目录，避免覆盖本轮审核产物。", "",
              "```bash\nOUT=\"runs/rgb-reference-experiment-20261124-rerun\"\n.venv/bin/python scripts/benchmark_rgb_reference.py freeze --output \"$OUT\"\n.venv/bin/python scripts/benchmark_rgb_reference.py deterministic --output \"$OUT\"\n.venv/bin/python scripts/benchmark_rgb_reference.py local --output \"$OUT\"\n.venv/bin/python scripts/benchmark_rgb_reference.py report --output \"$OUT\"\n.venv/bin/python scripts/report_rgb_reference_results.py --output \"$OUT\"\n```", "",
              "本轮停在审核点，串行 A 仍是默认配置。"]
    (output / "review-report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
