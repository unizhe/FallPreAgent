"""Correct the elapsed-time boundaries in the second-round RGB logs."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "runs/rgb-async-experiment-20261124"


def jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile(values: list[float], q: float) -> float | None:
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_metrics(run_path: Path, evidence_by_task: dict[str, dict]) -> dict:
    meta = json.loads(run_path.read_text())
    prefix = meta["local_run_id"]
    frames = jsonl(run_path.with_name(f"{prefix}-frames.jsonl"))
    tasks = jsonl(run_path.with_name(f"{prefix}-rgb-tasks.jsonl"))
    sampled = {row["index"]: row.get("sampled_elapsed_s") for row in frames}
    pose_ms = [row["pose_ms"] for row in frames if row.get("pose_ms") is not None]
    live_return_ms = [(row["pose_done_elapsed_s"] - row["sampled_elapsed_s"]) * 1000
                      for row in frames if row.get("pose_done_elapsed_s") is not None
                      and row.get("sampled_elapsed_s") is not None]
    rgb_duration = [row["rgb_ms"] for row in tasks if row.get("rgb_ms") is not None]
    pose_sample_to_rgb_ready = []
    queue_wait = []
    scheduler_accept_delay = []
    sample_to_agent = []
    scheduler_to_agent = []
    for row in tasks:
        sample_elapsed = sampled.get(row.get("frame_index"))
        if sample_elapsed is None:
            continue
        evidence = evidence_by_task.get(row.get("task_id"), {})
        agent_registered = row.get("agent_registered_elapsed_s") or evidence.get("agent_registered_elapsed_s")
        if agent_registered is not None:
            sample_to_agent.append((agent_registered - sample_elapsed) * 1000)
        if meta["strategy"] in {"B", "C"}:
            if row.get("completed_elapsed_s") is not None:
                pose_sample_to_rgb_ready.append((row["completed_elapsed_s"] - sample_elapsed) * 1000)
            if row.get("started_elapsed_s") is not None and row.get("enqueued_elapsed_s") is not None:
                queue_wait.append((row["started_elapsed_s"] - row["enqueued_elapsed_s"]) * 1000)
            if row.get("adopted_elapsed_s") is not None and row.get("completed_elapsed_s") is not None:
                scheduler_accept_delay.append((row["adopted_elapsed_s"] - row["completed_elapsed_s"]) * 1000)
            if agent_registered is not None and row.get("adopted_elapsed_s") is not None:
                scheduler_to_agent.append((agent_registered - row["adopted_elapsed_s"]) * 1000)
    return {
        "run_id": prefix,
        "video_id": meta["video_id"],
        "strategy": meta["strategy"],
        "repeat": meta["repeat"],
        "source_duration_s": meta["source_duration_s"],
        "playback_elapsed_s": meta["playback_elapsed_s"],
        "sample_candidates": meta["candidate_count"],
        "pose_registered": meta["pose_registered_count"],
        "pose_model_duration_ms_p50": percentile(pose_ms, .50),
        "pose_model_duration_ms_p95": percentile(pose_ms, .95),
        "sample_to_infer_live_return_ms_p50": percentile(live_return_ms, .50),
        "sample_to_infer_live_return_ms_p95": percentile(live_return_ms, .95),
        "rgb_model_duration_ms_p50": percentile(rgb_duration, .50),
        "rgb_result_available_delay_ms_p50": percentile(pose_sample_to_rgb_ready, .50),
        "rgb_result_available_delay_ms_p95": percentile(pose_sample_to_rgb_ready, .95),
        "rgb_result_available_basis": "worker completed_elapsed minus matched sampled_elapsed" if meta["strategy"] in {"B", "C"} else "unmeasured; A completion is reconstructed, not clock-captured",
        "rgb_queue_wait_ms_p50": percentile(queue_wait, .50),
        "rgb_queue_wait_ms_p95": percentile(queue_wait, .95),
        "scheduler_accept_after_result_ms_p50": percentile(scheduler_accept_delay, .50),
        "scheduler_accept_to_agent_registration_ms_p50": percentile(scheduler_to_agent, .50),
        "sample_to_agent_registration_ms_p50": percentile(sample_to_agent, .50),
        "sample_to_agent_registration_ms_p95": percentile(sample_to_agent, .95),
        "tracker_apply_start_or_finish": "unmeasured; adopted_elapsed_s is scheduler acceptance before tracker.update",
        "frame_count": len(frames),
        "rgb_task_count": len(tasks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.run / "timing-correction.csv"
    evidence_by_task = {row["task_id"]: row for row in jsonl(args.run / "rgb-evidence.jsonl")
                        if row.get("task_id")}
    runs = [run_metrics(path, evidence_by_task) for path in sorted(args.run.glob("*-run.json"))
            if path.name != "metrics.json"]
    write_csv(output, runs)
    text = """# 第二轮时间戳口径更正

视频 `source_time_s` 是剪辑内媒体时钟；`*_elapsed_s` 是各进程启动后的单调时钟。二者原点不同，不能直接相减。原报告中的 `registered_elapsed_s - source_s` 与 `adopted_elapsed_s - source_time_s` 不是可解释的延迟；本目录的 `timing-correction.csv` 以同一任务的 `sampled_elapsed_s` 为经过时间起点重算。

| 阶段 | 可核实时刻与定义 | 边界/缺项 |
| --- | --- | --- |
| 姿态推理 | `pose_ms` 是模型调用内部计时的持续时间。`sampled_elapsed_s → pose_done_elapsed_s` 是采样到整个 `infer_live` 返回的真实时长。 | 没有独立记录模型推理结束的绝对时刻。A 的 `pose_done_elapsed_s` 还包括同步 RGB 和跟踪；不能称作姿态完成时间。 |
| RGB 结果可用 | B/C 的 `completed_elapsed_s` 是 worker 实际完成时刻；延迟为该值减同帧 `sampled_elapsed_s`。 | A 的 `rgb_completed_elapsed_s` 是从持续时间推算的值，非独立时钟采样；A 的绝对可用时刻标为未测。 |
| 跟踪器采用 | B/C 的 `adopted_elapsed_s` 记录调度器接受结果的时刻。 | 该时刻早于 `apply_async_result` 中的 `tracker.update`；A 也未分别记录 tracker 开始/结束。实际跟踪器采用时刻全部标为未测。 |
| Agent 观测登记 | `agent_registered_elapsed_s` 在 `observe_live` 返回后记录。样本到登记延迟以同帧 `sampled_elapsed_s` 为起点。 | 它表示观测登记回执，不是 Agent 决策完成时刻。 |

`timing-correction.csv` 保留每次运行的 P50/P95。RGB 队列入队/开始/worker 完成/调度器接受与 Agent 登记可按 B/C 的 elapsed 字段核对；若字段缺失，统计留空，不以视频源时钟补值。姿态绝对完成和真实 tracker.update 边界没有旧日志，不能从既有文件还原。
"""
    (args.run / "timing-correction.md").write_text(text)
    print(f"wrote {output} ({len(runs)} runs) and {args.run / 'timing-correction.md'}")


if __name__ == "__main__":
    main()
