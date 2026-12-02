import json
import sqlite3

from fallpre.video_replay_metrics import candidate_accounting, run_windows


def test_candidate_partition_includes_tail_registration_and_skips_and_window_union():
    experiment = {
        "playback_ended": {"performance_ms": 100.0},
        "candidate_points": [
            {"status": "registered", "registered_performance_ms": 90.0},
            {"status": "skipped", "skip_reason": "inference_busy"},
            {"status": "registered", "registered_performance_ms": 105.0},
            {"status": "skipped", "skip_reason": "playhead_advanced_before_callback"},
        ],
    }
    counts = candidate_accounting(experiment)
    assert counts["candidate_count"] == 4
    assert counts["registered_before_playback_end"] == 1
    assert counts["registered_after_playback_end"] == 1
    assert counts["skipped_count"] == 2
    assert counts["candidate_balance"] is True

    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE decision_tasks (
            decision_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, source_time REAL NOT NULL,
            evidence_json TEXT NOT NULL
        );
        CREATE TABLE decision_results (
            decision_id TEXT NOT NULL, accepted INTEGER NOT NULL, result_json TEXT NOT NULL
        );
    """)
    tasks = [
        ("d1", "r1", 2.0, json.dumps({"source_window": {"start_s": 1.0, "end_s": 3.0}})),
        ("d2", "r1", 3.0, json.dumps({"source_window": {"start_s": 2.0, "end_s": 4.0}})),
    ]
    db.executemany("INSERT INTO decision_tasks VALUES(?,?,?,?)", tasks)
    db.executemany("INSERT INTO decision_results VALUES(?,?,?)", [
        ("d1", 1, json.dumps({"status": "ready"})),
        ("d2", 0, json.dumps({"status": "invalid"})),
    ])
    windows = run_windows(db, "r1", duration_s=5.0)
    assert windows["task_count"] == 2
    assert windows["accepted_result_count"] == 1
    assert windows["scheduled_window_union_s"] == 3.0
    assert windows["accepted_window_union_s"] == 2.0
    assert windows["window_rows_missing"] == 0


def test_missing_window_evidence_is_not_reported_as_zero_coverage():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE decision_tasks (
            decision_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, source_time REAL NOT NULL,
            evidence_json TEXT NOT NULL
        );
        CREATE TABLE decision_results (
            decision_id TEXT NOT NULL, accepted INTEGER NOT NULL, result_json TEXT NOT NULL
        );
    """)
    db.execute("INSERT INTO decision_tasks VALUES(?,?,?,?)", ("d1", "r1", 1.0, "{}"))
    row = run_windows(db, "r1", duration_s=5.0)
    assert row["task_count"] == 1
    assert row["scheduled_window_union_s"] is None
    assert row["accepted_window_union_s"] is None
    assert row["window_rows_missing"] == 1
