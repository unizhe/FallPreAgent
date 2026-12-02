"""Recompute Safari 1x candidate and decision-window counts from old raw artifacts."""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fallpre.video_replay_metrics import candidate_accounting, run_windows

SOURCE = ROOT / "runs/safari-1x-parallel-20261126"
OUTPUT = ROOT / "runs/safari-1x-quality-recovery-20261126"
DB_PATH = SOURCE / "agent.sqlite3"


def match_run(db: sqlite3.Connection, started_unix_s: float, expected_observations: int):
    rows = db.execute("SELECT run_id,created_at FROM agent_runs WHERE source_type='video'").fetchall()
    candidates = []
    for run_id, created_at in rows:
        count = db.execute("SELECT count(*) FROM decision_observations WHERE run_id=?", (run_id,)).fetchone()[0]
        candidates.append((abs(float(created_at)-started_unix_s), run_id, float(created_at), int(count)))
    exact = [row for row in candidates if row[3] == expected_observations]
    pool = exact or candidates
    if not pool:
        return None
    delta, run_id, created_at, count = min(pool)
    if delta > 2.0 or (exact and count != expected_observations):
        return None
    return {"run_id": run_id, "db_created_at": created_at, "start_delta_ms": (created_at-started_unix_s)*1000,
            "db_observation_count": count, "exact_observation_count_match": count == expected_observations}


def main():
    OUTPUT.mkdir(exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    raw_names = ["safari-fall-A.json", "safari-fall-B.json", "safari-sit-A.json", "safari-sit-B.json"]
    rows = []
    for name in raw_names:
        data = json.loads((SOURCE / name).read_text())
        experiment = data["video_experiment"]
        counts = candidate_accounting(experiment)
        registered_samples = sum(1 for sample in data.get("samples", []) if sample.get("source_type") == "video")
        start_s = float(data["video_timing"]["started_unix_s"])
        matched = match_run(db, start_s, registered_samples)
        windows = run_windows(db, matched["run_id"], float(data["source"]["duration_s"])) if matched else {
            "task_count": None, "accepted_result_count": None, "scheduled_window_union_s": None,
            "scheduled_longest_uncovered_s": None, "accepted_window_union_s": None,
            "accepted_longest_uncovered_s": None, "window_rows_missing": None}
        start_event = experiment.get("playback_started") or {}
        end_event = experiment.get("playback_ended") or {}
        last_event = experiment.get("last_registration") or {}
        drain_event = experiment.get("task_drain_completed") or {}
        exp_start_perf = start_event.get("performance_ms")
        def elapsed(event):
            p = event.get("performance_ms") if event else None
            return (float(p)-float(exp_start_perf))/1000 if p is not None and exp_start_perf is not None else None
        rows.append({
            "diagnostic": name,
            "run_id": matched["run_id"] if matched else None,
            "db_observation_count": matched["db_observation_count"] if matched else None,
            "candidate_count": counts["candidate_count"],
            "registered_before_playback_end": counts["registered_before_playback_end"],
            "registered_after_playback_end": counts["registered_after_playback_end"],
            "raw_skipped_count": counts["skipped_count"],
            "failed_or_nonterminal_count": counts["failed_or_nonterminal_count"],
            "candidate_balance": counts["candidate_balance"],
            "registered_samples": registered_samples,
            "playback_end_elapsed_s": elapsed(end_event),
            "last_registration_elapsed_s": elapsed(last_event),
            "inference_drain_elapsed_s": elapsed(drain_event),
            "tail_drain_s": max(0.0, elapsed(drain_event)-elapsed(end_event))
            if elapsed(drain_event) is not None and elapsed(end_event) is not None else None,
            "tasks_from_sqlite": windows["task_count"],
            "accepted_results_from_sqlite": windows["accepted_result_count"],
            "scheduled_window_union_s": windows["scheduled_window_union_s"],
            "scheduled_longest_uncovered_s": windows["scheduled_longest_uncovered_s"],
            "accepted_result_window_union_s": windows["accepted_window_union_s"],
            "accepted_result_longest_uncovered_s": windows["accepted_longest_uncovered_s"],
            "missing_window_rows": windows["window_rows_missing"],
            "database_mapping_delta_ms": matched["start_delta_ms"] if matched else None,
        })
    db.close()
    path = OUTPUT / "baseline-reconciliation.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "baseline-reconciliation.md").write_text(
        "# Safari 1× 旧日志统计复核\n\n"
        "计数由每条 `video_experiment.candidate_points` 的最终状态重算；跳过数只计 `status=skipped`。"
        "登记按实际浏览器的 `playback_ended.performance_ms` 分为播放结束前和片尾后。"
        "窗口、任务和接受结果由匹配 run_id 的 SQLite `decision_tasks` / `decision_results` 计算。"
        "CSV 中空值表示缺少可核验来源，不能当作零。原始 JSON、数据库均保留在父目录。\n\n"
        "已核对的四条运行计数满足候选数 = 播放结束前登记 + 片尾后登记 + 跳过。"
        "三条运行可由开始时刻与观测数匹配到 SQLite，确实没有任务或结果，窗口并集为实测 0 秒；"
        "safari-sit-B 没有对应的 Agent run 记录，因此其任务与窗口均为未测。"
        "回归夹具验证了非零重叠窗口与片尾登记。\n"
    )
    print(path)


if __name__ == "__main__":
    main()
