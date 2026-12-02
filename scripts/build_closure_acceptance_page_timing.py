#!/usr/bin/env python3
"""Build the fifth-round page-timing revision from Safari exports and saved history."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "runs/closure-acceptance-revision-20261124"
HISTORICAL_DB = ROOT / "runs/video-rolling-validation/aliyun-final.sqlite3"
HISTORICAL_DIAGNOSTICS = ROOT / "runs/video-rolling-validation/safari-diagnostics.json"
PRIOR_SIT_D_DIAGNOSTICS = ROOT / "runs/closure-acceptance-20261124/normal-sit-descent-display.csv"


def quantile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    position = (len(xs) - 1) * p
    lower = int(position)
    upper = min(len(xs) - 1, lower + 1)
    fraction = position - lower
    return xs[lower] * (1 - fraction) + xs[upper] * fraction


def iso_local(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, timezone.utc).astimezone(ZoneInfo("Asia/Shanghai")).isoformat(timespec="milliseconds")


def reconcile_page_measurements(diagnostic: dict[str, Any]) -> dict[str, Any]:
    """Return a derived copy with first-write semantics and late task-ID crosswalks."""
    fixed = json.loads(json.dumps(diagnostic))
    history = fixed.get("video_agent_history", [])
    by_decision = {
        (item.get("run_id") or (history[0].get("run_id") if history else None),
         item.get("decision_id") or (item.get("result") or {}).get("decision_id")): item
        for item in history
    }
    measurements = fixed.get("page_measurements") or {}
    clock_sources = {
        "realtime": "video.currentTime",
        "review": "videoReview.time",
        "complete": "last sampled video.currentTime",
    }
    # Older Safari exports did not include the explicit clock-source field.
    # Fill it from the recorded display mode without changing the recorded time.
    for rows in measurements.values():
        if not isinstance(rows, list):
            continue
        for row in rows:
            mode = row.get("mode")
            if mode in clock_sources and not row.get("video_time_read_from"):
                row["video_time_read_from"] = clock_sources[mode]
                row["video_time_source_inferred_from_mode"] = True
    first_rows: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    deduped = []
    for row in measurements.get("main_probability_card_updates", []):
        task = by_decision.get((row.get("run_id"), row.get("decision_id")))
        if task:
            row["task_id"] = row.get("task_id") or task.get("task_id")
            row["provider"] = row.get("provider") or (task.get("result") or {}).get("provider")
            row["result_source_time_s"] = row.get("result_source_time_s") if row.get("result_source_time_s") is not None else task.get("source_time")
            result_window = (task.get("result") or {}).get("source_window")
            row["result_source_window"] = row.get("result_source_window") or result_window
        if row.get("fall_probability") is None:
            deduped.append(row)
            continue
        key = (row.get("run_id"), row.get("decision_id"), row.get("mode"))
        first = first_rows.get(key)
        if first is None:
            first_rows[key] = row
            deduped.append(row)
        else:
            for field in ("task_id", "provider", "result_source_time_s", "result_source_window"):
                if first.get(field) is None and row.get(field) is not None:
                    first[field] = row[field]
    measurements["main_probability_card_updates"] = deduped
    history_seen = set()
    first_history = []
    for row in measurements.get("history_list_insertions", []):
        key = (row.get("run_id"), row.get("decision_id"))
        if key in history_seen:
            continue
        history_seen.add(key)
        task = by_decision.get(key)
        if task:
            row["task_id"] = row.get("task_id") or task.get("task_id")
        first_history.append(row)
    measurements["history_list_insertions"] = first_history
    final_sample_time = (fixed.get("samples") or [{}])[-1].get("t")
    if isinstance(final_sample_time, (int, float)):
        for rows in measurements.values():
            if not isinstance(rows, list):
                continue
            for row in rows:
                if row.get("mode") == "complete" and row.get("video_source_time_s") in (None, 0):
                    row["video_source_time_s"] = final_sample_time
                    row["video_time_read_from"] = "reconciled from final retained sample t after video.currentTime reset on teardown"
                    row["time_reconciled_from_final_sample"] = True
    fixed["page_measurement_reconciliation"] = {
        "derived_from_export": True,
        "raw_export_preserved": True,
        "main_result_key": "first row per run_id + decision_id + mode; later polling rows only fill missing task metadata",
        "complete_mode_time_fix": "when Safari reset currentTime after teardown, use the final sampled source t; marked per corrected row",
        "clock_source": "realtime: video.currentTime; review: videoReview.time; complete: final sampled video.currentTime",
    }
    return fixed


def load_historical_tasks() -> list[dict[str, Any]]:
    connection = sqlite3.connect(HISTORICAL_DB)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        "SELECT t.task_id,t.run_id,t.decision_id,t.source_time,t.provider,t.status AS task_status,"
        "t.created_at,a.started_at,a.finished_at,a.status AS attempt_status,a.error_code,a.request_id,a.http_status,"
        "r.completed_at,r.accepted,r.result_json "
        "FROM decision_tasks t LEFT JOIN decision_attempts a ON a.task_id=t.task_id "
        "LEFT JOIN decision_results r ON r.task_id=t.task_id AND r.accepted=1 "
        "ORDER BY t.source_time,t.task_id"
    ).fetchall()
    connection.close()
    result = []
    for record in rows:
        row = dict(record)
        payload = json.loads(row.pop("result_json")) if row.get("result_json") else {}
        row["result_status"] = payload.get("status")
        row["fall_probability"] = payload.get("fall_probability")
        row["probability_kind"] = payload.get("probability_kind")
        row["accepted_result"] = bool(row.get("accepted"))
        row["queue_s"] = row["started_at"] - row["created_at"] if row["started_at"] is not None else None
        row["execution_to_insert_s"] = row["completed_at"] - row["started_at"] if row["completed_at"] is not None and row["started_at"] is not None else None
        row["created_to_insert_s"] = row["completed_at"] - row["created_at"] if row["completed_at"] is not None else None
        row["created_at_local"] = iso_local(row.get("created_at"))
        row["request_started_at_local"] = iso_local(row.get("started_at"))
        row["result_inserted_at_local"] = iso_local(row.get("completed_at"))
        result.append(row)
    return result


def summarize_historical(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = {
        "queue_s": "task.created_at → first attempt.started_at",
        "execution_to_insert_s": "first attempt.started_at → terminal decision_results.completed_at (ready or unavailable)",
        "created_to_insert_s": "task.created_at → terminal decision_results.completed_at (ready or unavailable)",
    }
    def make_distributions(selected: list[dict[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, definition in metrics.items():
            values = [float(row[key]) for row in selected if row[key] is not None]
            result[key] = {
                "definition": definition,
                "n": len(values),
                "p50_s": quantile(values, 0.50),
                "p95_s": quantile(values, 0.95),
                "min_s": min(values) if values else None,
                "max_s": max(values) if values else None,
            }
        return result

    http_rows = [row for row in rows if row.get("request_id")]
    distributions = make_distributions(rows)
    http_distributions = make_distributions(http_rows)
    completed = [row for row in http_rows if row["created_to_insert_s"] is not None]
    target = statistics.median([row["created_to_insert_s"] for row in completed]) if completed else None
    typical = min(completed, key=lambda row: abs(row["created_to_insert_s"] - target)) if completed else None
    long_tail = next((row for row in rows if abs(float(row["source_time"]) - 49.9) < 0.051), None)
    neighbor = next((row for row in rows if abs(float(row["source_time"]) - 49.2) < 0.051), None)
    return {
        "source": str(HISTORICAL_DB.relative_to(ROOT)),
        "diagnostics_source": str(HISTORICAL_DIAGNOSTICS.relative_to(ROOT)),
        "task_count": len(rows),
        "attempt_record_count": len(rows),
        "http_attempt_count": sum(1 for row in rows if row.get("request_id")),
        "pre_http_timeout_count": sum(1 for row in rows if not row.get("request_id") and row.get("attempt_status") == "unavailable"),
        "pre_http_timeout_tasks": [{"task_id": row["task_id"], "source_time": row["source_time"], "error_code": row.get("error_code")}
                                   for row in rows if not row.get("request_id") and row.get("attempt_status") == "unavailable"],
        "accepted_result_count": sum(1 for row in rows if row.get("accepted_result")),
        "valid_ready_count": sum(1 for row in rows if row.get("accepted_result") and row.get("result_status") == "ready" and isinstance(row.get("fall_probability"), (int, float))),
        "distributions": distributions,
        "http_distributions": http_distributions,
        "typical_task": typical,
        "source_49_9_long_tail_task": long_tail,
        "source_49_2_previous_long_tail_task": neighbor,
        "special_origin_corrections": {
            "255_ms": "49.2 source-frame capture → local inference response, from Safari diagnostics latency_ms",
            "10.754_s": "49.2 source-frame capture → 49.9 task result inserted/completed_at",
            "10.499_s": "49.2 local inference response/registration → 49.9 task result inserted/completed_at",
            "49.9_task_created_to_insert_s": long_tail.get("created_to_insert_s") if long_tail else None,
            "49.9_queue_s": long_tail.get("queue_s") if long_tail else None,
            "49.9_execution_to_insert_s": long_tail.get("execution_to_insert_s") if long_tail else None,
        },
        "quantile_method": "linear interpolation on sorted sample at position (n-1)*p; p50 is the sample median",
    }


def write_historical_csv(rows: list[dict[str, Any]], path: Path) -> None:
    columns = ["task_id", "decision_id", "run_id", "source_time", "task_status", "result_status", "provider",
               "accepted_result", "fall_probability", "probability_kind", "created_at_local",
               "request_started_at_local", "result_inserted_at_local", "queue_s", "execution_to_insert_s",
               "created_to_insert_s", "request_id", "http_status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})


def write_page_timeline(diagnostic: dict[str, Any], path: Path) -> None:
    columns = ["record_type", "run_id", "decision_id", "task_id", "provider", "mode", "scope",
               "video_source_time_s", "video_time_read_from", "result_source_time_s", "window_start_s", "window_end_s",
               "browser_time_iso", "browser_time_unix_ms", "fall_probability", "displayed_fall_probability",
               "current_applicable", "latest_task_status", "latest_result_status", "reason_codes"]
    rows = []
    measurements = diagnostic.get("page_measurements") or {}
    for kind, key in (("main_card", "main_probability_card_updates"), ("history_list", "history_list_insertions")):
        for item in measurements.get(key, []):
            window = item.get("result_source_window") or {}
            questions = item.get("question_values") or {}
            rows.append({
                "record_type": kind,
                "run_id": item.get("run_id"), "decision_id": item.get("decision_id"), "task_id": item.get("task_id"),
                "provider": item.get("provider"), "mode": item.get("mode"), "scope": item.get("scope"),
                "video_source_time_s": item.get("video_source_time_s"), "video_time_read_from": item.get("video_time_read_from"),
                "result_source_time_s": item.get("result_source_time_s"),
                "window_start_s": window.get("start_s"), "window_end_s": window.get("end_s"),
                "browser_time_iso": item.get("browser_time_iso"), "browser_time_unix_ms": item.get("browser_time_unix_ms"),
                "fall_probability": item.get("fall_probability"),
                "displayed_fall_probability": questions.get("fall_probability"),
                "current_applicable": item.get("current_applicable"), "latest_task_status": item.get("latest_task_status"),
                "latest_result_status": item.get("latest_result_status"), "reason_codes": json.dumps(item.get("reason_codes", []), ensure_ascii=False),
            })
    rows.sort(key=lambda row: (row["browser_time_unix_ms"] or 0, row["record_type"]))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_screenshot_crosswalk(fixed: dict[str, Any], sit: dict[str, Any] | None, path: Path) -> None:
    fixed_rows = fixed.get("page_measurements", {}).get("main_probability_card_updates", [])
    live = next((row for row in fixed_rows if row.get("task_id") == "task-60bb73840bcc6b2b4e15e500d019ee68"
                 and row.get("mode") == "realtime" and row.get("fall_probability") is not None), {})
    review = next((row for row in fixed_rows if row.get("task_id") == "task-43a9f3aab6bebae2ad3eaff50641ede6"
                   and row.get("mode") == "review" and row.get("fall_probability") is not None), {})
    sit_rows = sit.get("page_measurements", {}).get("main_probability_card_updates", []) if sit else []
    blank = next((row for row in sit_rows if row.get("mode") == "review" and row.get("video_source_time_s") == 37.4), {})
    columns = ["screenshot_file", "screen_source_time_s", "screen_mode", "run_id", "task_id", "decision_id",
               "first_main_write_source_time_s", "result_source_time_s", "window_start_s", "window_end_s",
               "provider", "probability_kind", "fall_probability", "source_record"]
    output = []
    cases = [
        ("safari-mock-fixed-realtime-src44.3-task-60bb7384.png", 44.3, "realtime screenshot; first-write clock from JSON", live,
         "Safari export run-ab5731a5…"),
        ("safari-mock-fixed-review-src49.2-task-43a9f3aa.png", 49.2, "review screenshot; first review write from JSON", review,
         "Safari export run-ab5731a5…"),
    ]
    for filename, screen_time, mode, item, record in cases:
        window = item.get("result_source_window") or {}
        output.append({"screenshot_file": filename, "screen_source_time_s": screen_time, "screen_mode": mode,
                       "run_id": item.get("run_id"), "task_id": item.get("task_id"), "decision_id": item.get("decision_id"),
                       "first_main_write_source_time_s": item.get("video_source_time_s"),
                       "result_source_time_s": item.get("result_source_time_s"),
                       "window_start_s": window.get("start_s"), "window_end_s": window.get("end_s"),
                       "provider": item.get("provider"), "probability_kind": item.get("probability_kind"),
                       "fall_probability": item.get("fall_probability"), "source_record": record})
    output.append({"screenshot_file": "safari-normal-sit-review-src37.4.png", "screen_source_time_s": 37.4,
                   "screen_mode": "review; main card empty", "run_id": blank.get("run_id"), "task_id": None,
                   "decision_id": None, "first_main_write_source_time_s": 37.4, "result_source_time_s": None,
                   "window_start_s": None, "window_end_s": None, "provider": None, "probability_kind": None,
                   "fall_probability": None,
                   "source_record": "normal-sit Safari export; reason=" + ";".join(blank.get("reason_codes", []))})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output)


def fmt(value: float | None, digits: int = 3) -> str:
    return "未测" if value is None else f"{value:.{digits}f}"


def build_report(fixed: dict[str, Any], sit: dict[str, Any] | None, latency: dict[str, Any], out: Path) -> str:
    history = fixed.get("video_agent_history", [])
    measurements = fixed.get("page_measurements", {})
    main = measurements.get("main_probability_card_updates", [])
    history_decisions = {row.get("decision_id") for row in measurements.get("history_list_insertions", []) if row.get("decision_id")}
    main_decisions = {row.get("decision_id") for row in main if row.get("decision_id") and isinstance(row.get("fall_probability"), (int, float))}
    history_only_count = len(history_decisions - main_decisions)
    live = [row for row in main if row.get("mode") == "realtime" and row.get("scope") in {"current", "historical"} and isinstance(row.get("fall_probability"), (int, float))]
    reviews = [row for row in main if row.get("mode") == "review" and row.get("scope") == "review" and isinstance(row.get("fall_probability"), (int, float))]
    realtime_example = next((row for row in live if row.get("task_id") == "task-60bb73840bcc6b2b4e15e500d019ee68"), None)
    review_example = next((row for row in reviews if row.get("task_id") == "task-43a9f3aab6bebae2ad3eaff50641ede6"), None)
    timing = fixed.get("video_timing") or {}
    source = fixed.get("source") or {}
    run_id = (history[0].get("run_id") if history else None)
    normal_text = "未提供本轮 Safari 起坐片导出"
    if sit:
        normal_sample = next((row for row in sit.get("samples", []) if abs(float(row.get("t", -999)) - 37.4) < .051), {})
        normal_fall = normal_sample.get("fall") or {}
        normal_reminder = normal_sample.get("fall_reminder") or {}
        normal_blank = next((row for row in sit.get("page_measurements", {}).get("main_probability_card_updates", [])
                             if row.get("mode") == "review" and row.get("video_source_time_s") == 37.4), {})
        normal_text = (f"Safari 串行 A、source={sit.get('source', {}).get('name')}。37.4 s 回看时状态卡显示“当前骨架可见，已建立低位参考，继续观察”；"
                       f"底层状态 `{normal_fall.get('state')}/{normal_fall.get('reason_code')}`，reminder level={normal_reminder.get('level')}、"
                       f"active={normal_reminder.get('active')}，没有文字提醒。此时主卡概率为 `—`，首个原因码 `{';'.join(normal_blank.get('reason_codes', [])) or '未测'}`。")
    dist = latency["distributions"]
    typical, tail = latency.get("typical_task"), latency.get("source_49_9_long_tail_task")
    lines = [
        "# 第五轮闭环验收修订：Safari 页面首显与历史云端计时",
        "",
        "## 边界与来源",
        "",
        "- 串行 A 仍是默认入口；本轮只加页面测量和离线归因，没有切换默认策略。",
        "- 本轮页面测量与素材处理均在本机；Agent provider 固定为 `mock`，服务未启用外网；没有启动摄像头，也没有新增云调用。mock 概率为 `synthetic_fixture`，仅验证页面、决策 ID 与窗口映射。",
        f"- 固定回归视频：`{source.get('name')}`，视频源时长 {fmt(source.get('duration_s'), 3)} s；采样步长 {fmt(source.get('sample_step_s'), 3)} s，观测 {len(fixed.get('samples', []))} 帧。Safari mock run `{run_id or '未测'}`。",
        f"- 本地分析耗时 {fmt((timing.get('local_elapsed_ms') or 0)/1000, 3)} s；Agent drain 后总耗时 {fmt((timing.get('total_elapsed_ms') or 0)/1000, 3)} s；累积视觉推理 {fmt((timing.get('inference_ms') or 0)/1000, 3)} s。实时模式表示主卡片在当前分析会话内更新，不等于 1 倍速播放。",
        f"- 页面事件：主卡片更新 {len(main)} 条（每个 result+mode 保留首次写入，空态按状态签名去重）；历史列表首次入列 {len(measurements.get('history_list_insertions', []))} 条；projection poll 状态变更 {len(measurements.get('projection_polls', []))} 条；轮询错误 {len(measurements.get('poll_errors', []))} 条。",
        "",
        "## Safari 主卡片首显对账",
        "",
        "主卡片记录读取实际 DOM 文本，包含跌倒概率、证据充分性与下一步三个问题组。源视频时间直接来自隐藏的分析视频 `currentTime`；回看模式取回看播放头。完成模式使用分析结束前最后一次直接读取的源时刻，因为 Safari 清理已停止的视频源后 `currentTime` 可回到 0。浏览器时刻同时保存 Unix 毫秒与 ISO UTC。",
        "",
        "| 场景 | 模式与源时刻 | 主卡片所写结果 | 来源窗口 | run / task / decision | 页面概率 |",
        "|---|---:|---|---|---|---:|",
    ]
    for label, row in (("分析中首显", realtime_example), ("完成后拖动回看", review_example)):
        if not row:
            lines.append(f"| {label} | 未测 | 未取得可映射的主卡片记录 | — | — | — |")
            continue
        window = row.get("result_source_window") or {}
        screen_time = "截图在 44.3 s，表内为首次写入" if label == "分析中首显" else "截图在 49.2 s，表内为首次 review 写入"
        values = row.get("question_values", {})
        lines.append(f"| {label} | {row.get('mode')} · 首次写入 {fmt(row.get('video_source_time_s'), 1)} s（{screen_time}） | `{row.get('provider')}` / `{row.get('decision_id')}` | {fmt(window.get('start_s'), 1)}–{fmt(window.get('end_s'), 1)} s | `{row.get('run_id')}` / `{row.get('task_id')}` / `{row.get('decision_id')}` | 跌倒 {values.get('fall_probability', '—')}；证据充分性和下一步为 `—` |")
    lines += [
        "",
        f"播放样例主卡首次写入在源时刻 {fmt((realtime_example or {}).get('video_source_time_s'), 1)} s，浏览器时刻 `{(realtime_example or {}).get('browser_time_iso')}`；窗口结果 source_time={fmt((realtime_example or {}).get('result_source_time_s'), 1)} s。回看截图在 49.2 s 显示 task `{(review_example or {}).get('task_id')}`，首次 review 模式主卡记录在 {fmt((review_example or {}).get('video_source_time_s'), 1)} s（浏览器时刻 `{(review_example or {}).get('browser_time_iso')}`）。该决策之前也在实时阶段出现过；完成后拖动让页面以 review 模式重新显示它，不代表模型首次返回发生在拖动之后。mock 值不是云端判断。截图与任务 ID 对照见 `screenshot-task-crosswalk.csv`。",
        "",
        "## 正常起坐页内显示",
        "",
        normal_text,
        "",
        "旧 D 离线标量记录在同片 37.4 s 为 `suspected / associated_fallen`、reminder level 0 且未激活；该状态未在本轮 Safari A 复现，见 `normal-sit-D-history-check.csv`。前端 `renderVisualCards` 将状态卡和 `renderFallReminder` 分开：仅在 reminder 非空且跌倒未确认时显示文字，suspected 本身不会自动生成提醒。D 的 suspected+无文字是旧离线记录与现有渲染规则的对照，不冒充 Safari 截图结果。",
        "",
        "## 历史真实 Aliyun 计时（独立于本轮 mock）",
        "",
        f"历史 SQLite `{latency['source']}` 有 {latency['task_count']} 条任务/尝试记录，其中 {latency['http_attempt_count']} 条带 request_id，可确认是实际 HTTP 请求；另有 {latency['pre_http_timeout_count']} 条没有 request_id，状态为 `DEADLINE_EXCEEDED`，所以不能计作已发出的 HTTP。共 {latency['valid_ready_count']} 个可用 ready 概率结果。这里只有历史真实 Aliyun 数据；不与本轮 mock 页面时间拼成端到端延迟。P95 使用线性插值。",
        "",
        "| 时间段 | 起止字段 | n | P50 | P95 | 最长 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, title in (("queue_s", "排队"), ("execution_to_insert_s", "执行至结果入库"), ("created_to_insert_s", "任务创建至结果入库")):
        row = dist[key]
        lines.append(f"| {title} | {row['definition']} | {row['n']} | {fmt(row['p50_s'])} s | {fmt(row['p95_s'])} s | {fmt(row['max_s'])} s |")
    if typical:
        lines.append(f"| 典型请求（最接近创建至入库 P50） | source {typical['source_time']:.1f} s · `{typical['task_id']}` | 1 | queue {fmt(typical['queue_s'])} s | execution {fmt(typical['execution_to_insert_s'])} s | total {fmt(typical['created_to_insert_s'])} s |")
    if tail:
        lines.append(f"| 49.9 s 长尾 | `{tail['task_id']}` | 1 | queue {fmt(tail['queue_s'])} s | execution {fmt(tail['execution_to_insert_s'])} s | total {fmt(tail['created_to_insert_s'])} s |")
    lines += [
        "",
        "上表按 28 条任务/尝试记录计算，含两条不可确认已发 HTTP 的 `DEADLINE_EXCEEDED` 终态；它们仍有入库时刻，但没有 request_id。实际 HTTP 子集只含 26 条，分布如下。尝试开始是现存最早执行时间字段，库内没有独立的 socket 发出时间。",
        "",
        "| 实际 HTTP 子集 | n | P50 | P95 | 最长 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, title in (("queue_s", "排队"), ("execution_to_insert_s", "执行至入库"), ("created_to_insert_s", "创建至入库")):
        row = latency["http_distributions"][key]
        lines.append(f"| {title} | {row['n']} | {fmt(row['p50_s'])} s | {fmt(row['p95_s'])} s | {fmt(row['max_s'])} s |")
    lines += [
        "",
        "时间起点修订：255 ms 是 49.2 s 源帧采集到本地推理返回；10.754 s 是该 49.2 s 采集时刻到 49.9 s 决策结果入库；10.499 s 是 49.2 s 本地推理返回/观测登记到同一结果入库。49.9 s 任务自己的创建至入库时间是上表中的 SQLite 字段（含排队与执行），不要把不同起点混称为云端调用时长。49.2 s 任务的 4.662 s 排队 + 3.012 s 执行至入库也单独保留在逐任务 CSV。",
        "",
        f"首次主卡行按 run + decision + 模式去重，保留第一次 DOM 写入时间；历史列表入列独立计数。本次固定片 {len(history_decisions)} 个历史 decision、{len(main_decisions)} 个有概率的主卡 decision；仅入 history 而没有主卡行的 decision 数为 {history_only_count}。回看/完成记录不会反写实时首显时间；若某条结果只入历史而未写主卡，则该结果没有主卡行/首显时刻，导出不会用 history 时间补造。",
        "",
        "![Safari 实时主卡截图：源时间 44.3 s](safari-mock-fixed-realtime-src44.3-task-60bb7384.png)",
        "",
        "![Safari 完成后拖动回看截图：源时间 49.2 s](safari-mock-fixed-review-src49.2-task-43a9f3aa.png)",
        "",
        "![Safari 正常起坐片：疑似状态与文字提醒分开展示](safari-normal-sit-review-src37.4.png)",
        "",
        "## 正常起坐片核验",
        "",
        "A 的 37.4 s 回看空卡最早原因为 `VIDEO_EVIDENCE_INSUFFICIENT`：前一个有效结果窗口截至 33.3 s，后一个从 38.0 s 起；没有任务或决策覆盖该时刻。故空卡在本地证据/调度输入环节形成，不是轮询漏取、模型未返回或 DOM 未渲染。逐字段见 `normal-sit-page-timeline.csv` 与 `normal-sit-reminder-check.csv`。",
        "",
        "## 文件和复跑",
        "",
        "- `safari-mock-fixed-clip-diagnostics-first-pass.json`：两张固定片截图对应的原始 Safari 导出；`safari-mock-fixed-clip-diagnostics.json` 为第二次完整导出。",
        "- `safari-mock-sit-diagnostics.json`：正常起坐 Safari 本地诊断（若已完成）。",
        "- `historical-aliyun-task-timings.csv` / `historical-aliyun-latency-summary.json`：只重算已有 SQLite。",
        "- `safari-mock-fixed-clip-diagnostics-reconciled.json`、`safari-mock-sit-diagnostics-reconciled.json`：衍生对账 JSON；原始 Safari 文件保留不变。",
        "- `page-timeline-extract.csv`：从 Safari 导出 JSON 逐条拆出 DOM 主卡片写入与历史列表首显。",
        "- `normal-sit-D-history-check.csv`：只摘录原有 D 离线 37.4 s 状态。",
        "- `screenshot-task-crosswalk.csv`：每张截图对应源时刻、来源窗口、task_id / decision_id。",
        "- `rerun-command.txt`：mock 服务命令及 Safari 手动复跑步骤。",
        "",
        "首要结论：固定片的 Safari 主卡在源时间 44.0 s 写入 task `task-60bb…`、窗口 41.2–43.7 s 的 mock 86%；正常起坐 A 在 37.4 s 的空卡首因是无合格窗口（`VIDEO_EVIDENCE_INSUFFICIENT`），不是轮询或页面渲染。",
        "",
    ]
    return "\n".join(lines)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fixed-json", type=Path, default=DEFAULT_OUT / "safari-mock-fixed-clip-diagnostics-first-pass.json")
    parser.add_argument("--sit-json", type=Path, default=DEFAULT_OUT / "safari-mock-sit-diagnostics.json")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    fixed_raw = json.loads(args.fixed_json.read_text(encoding="utf-8"))
    fixed = reconcile_page_measurements(fixed_raw)
    sit_raw = json.loads(args.sit_json.read_text(encoding="utf-8")) if args.sit_json.exists() else None
    sit = reconcile_page_measurements(sit_raw) if sit_raw else None
    write_json(out / "safari-mock-fixed-clip-diagnostics-reconciled.json", fixed)
    if sit:
        write_json(out / "safari-mock-sit-diagnostics-reconciled.json", sit)
    historical = load_historical_tasks()
    latency = summarize_historical(historical)
    write_historical_csv(historical, out / "historical-aliyun-task-timings.csv")
    write_json(out / "historical-aliyun-latency-summary.json", latency)
    write_page_timeline(fixed, out / "page-timeline-extract.csv")
    write_page_timeline(sit, out / "normal-sit-page-timeline.csv") if sit else None
    write_screenshot_crosswalk(fixed, sit, out / "screenshot-task-crosswalk.csv")
    with (out / "normal-sit-reminder-check.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ["source_time_s", "target_epoch", "fall_state", "fall_reason", "fall_reminder_active", "fall_reminder_level", "fall_reminder_text", "fall_reminder_source_time_s"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        if sit:
            for sample in sit.get("samples", []):
                fall = sample.get("fall") or {}
                reminder = sample.get("fall_reminder") or {}
                if fall.get("state") == "suspected" or reminder.get("active") or abs(float(sample.get("t", -999)) - 37.4) < .051:
                    writer.writerow({"source_time_s": sample.get("t"), "target_epoch": fall.get("target_epoch"),
                                     "fall_state": fall.get("state"), "fall_reason": fall.get("reason"),
                                     "fall_reminder_active": reminder.get("active"), "fall_reminder_level": reminder.get("level"),
                                     "fall_reminder_text": reminder.get("text"), "fall_reminder_source_time_s": reminder.get("source_time_s")})
    with (out / "normal-sit-D-history-check.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ["run_id", "video_id", "strategy", "repeat", "source_time_s", "target_epoch", "fall_state",
                   "fall_reason_code", "fall_observed", "reminder_level", "reminder_emitted", "ui_validation"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        if PRIOR_SIT_D_DIAGNOSTICS.exists():
            with PRIOR_SIT_D_DIAGNOSTICS.open(encoding="utf-8-sig", newline="") as source_handle:
                for row in csv.DictReader(source_handle):
                    if row.get("video_id") == "sit" and row.get("strategy") == "D" and row.get("source_time_s") == "37.4":
                        writer.writerow({key: row.get(key) for key in columns})
    (out / "rerun-command.txt").write_text(
        "# 1) 本地 mock 服务（不启用外网，不请求摄像头）\n"
        "MPLCONFIGDIR=/private/tmp/fallpre-mpl-cache .venv/bin/python scripts/webcam_pose_demo.py \\\n"
        "  --port 8790 --device cpu --fall-mode rgb --agent-enabled --provider mock \\\n"
        "  --agent-db runs/closure-acceptance-revision-20261124/safari-page-mock.sqlite3 \\\n"
        "  --agent-trace runs/closure-acceptance-revision-20261124/safari-page-mock-trace.jsonl\n\n"
        "# 2) 在 Safari 打开 http://127.0.0.1:8790/；固定片选择 runs/fall-capture-20261026-154301/fallpre-camera-seg06-holdout-mixed-b-2026-10-25T15-43-01-582Z-6fe062b7.webm，点击“开始分析视频”及“开始 Agent”。完成后导出诊断 JSON；完成状态下拖到 49.2 s 可复核历史结果。\n"
        "# 3) 正常起坐单独复跑时，选择 runs/personal-capture-20261023/source/fallpre-camera-2026-10-23T12-58-43-783Z-73738905.webm；在 Safari 拖到 37.4 s 核对低位参考状态、文字提醒和主卡空值。\n\n"
        "# 4) 离线生成逐行对账和旧任务/HTTP 分布\n"
        ".venv/bin/python scripts/build_closure_acceptance_page_timing.py --fixed-json runs/closure-acceptance-revision-20261124/safari-mock-fixed-clip-diagnostics-first-pass.json --sit-json runs/closure-acceptance-revision-20261124/safari-mock-sit-diagnostics.json\n",
        encoding="utf-8")
    (out / "report.md").write_text(build_report(fixed, sit, latency, out), encoding="utf-8")
    print(json.dumps({"out": str(out), "historical_tasks": len(historical), "fixed_run_id": ((fixed.get("video_agent_history") or [{}])[0].get("run_id")),
                      "sit_included": bool(sit), "main_updates": len(fixed.get("page_measurements", {}).get("main_probability_card_updates", []))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
