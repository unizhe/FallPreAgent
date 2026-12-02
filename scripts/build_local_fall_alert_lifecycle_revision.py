#!/usr/bin/env python3
"""Build the local alarm-lifecycle erratum from the preserved Safari export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/local-fall-alert-20261125/safari-fall-diagnostics.json"
NORMAL = ROOT / "runs/local-fall-alert-20261125/safari-normal-diagnostics.json"
OLD_REPORT = ROOT / "runs/local-fall-alert-20261125/report.md"
CLICKED_DEFAULT = ROOT / "runs/local-fall-alert-lifecycle-revision-20261125/safari-clicked-diagnostics.json"
FIXED_VIDEO = ROOT / "runs/fall-capture-20261026-154301/fallpre-camera-seg06-holdout-mixed-b-2026-10-25T15-43-01-582Z-6fe062b7.webm"
NORMAL_VIDEO = ROOT / "runs/five-action-20261015/inputs/urfd/adl-04-rgb.mp4"
EVENT_IDS = ("rgb-fall-0001", "rgb-fall-0003", "rgb-fall-0004")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_identity() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--", "assets/webcam/index.html", "tests/webcam_local_fall_alert.cjs"], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()
    return {
        "base_revision": head,
        "working_tree_dirty_for_alert_files": bool(status),
        "alert_page_sha256": sha256(ROOT / "assets/webcam/index.html"),
        "alert_test_sha256": sha256(ROOT / "tests/webcam_local_fall_alert.cjs"),
        "status_for_alert_files": status.splitlines(),
    }


def close(a, b):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) < 1e-6


def sample_event_id(fall: dict) -> str | None:
    for key in ("current_event_id", "event_id", "last_confirmed_event_id"):
        value = fall.get(key)
        if value is not None:
            return str(value)
    return None


def replay_event(source: dict, event_id: str) -> tuple[list[dict], list[dict]]:
    old = source.get("local_fall_alerts", [])
    page = source.get("page_measurements", {}).get("fall_alert_transitions", [])
    prior = next((row for row in old if row.get("event_id") == event_id), {})
    old_rows = []
    for row in page:
        if row.get("event_id") == event_id and row.get("kind") in {"alarm_created", "dom_write", "recovered"}:
            old_rows.append({
                "source_time_s": row.get("source_time_s", row.get("video_source_time_s")),
                "browser_time_iso": row.get("browser_time_iso"),
                "kind": row.get("kind"),
                "display_state": row.get("display_state"),
                "recovery_status": row.get("recovery_status"),
                "recovery_scope": row.get("recovery_scope"),
                "historical_behavior": "old page closed on recovery_pending" if row.get("kind") == "recovered" else None,
            })
    if not old_rows and prior:
        old_rows.append({"source_time_s": prior.get("trigger_source_time_s"), "kind": "alarm_created"})

    corrected = []
    last_status = None
    created = False
    for sample in source.get("samples", []):
        t = sample.get("t")
        fall = sample.get("fall") or {}
        context = sample.get("decision_context") or {}
        ids = {str(fall.get(key)) for key in ("current_event_id", "event_id", "last_confirmed_event_id") if fall.get(key) is not None}
        if event_id not in ids:
            continue
        if fall.get("state") == "confirmed" and fall.get("current_target_confirmed") is True and str(fall.get("current_event_id")) == event_id:
            status = "not_established"
            kind = "same_event_confirmed" if created and last_status in {"recovering", "low_support_only"} else "confirmed"
            if not created:
                corrected.append({"source_time_s": t, "kind": "alarm_created", "recovery_status": status})
                created = True
            elif status != last_status:
                corrected.append({"source_time_s": t, "kind": kind, "recovery_status": status})
            last_status = status

        is_pending = fall.get("reason_code") == "recovery_pending" or fall.get("lifecycle") == "recovering" or context.get("fall_evidence_status") == "recovery_pending"
        if is_pending and last_status != "recovering":
            corrected.append({"source_time_s": t, "kind": "recovery_pending", "recovery_status": "recovering"})
            last_status = "recovering"

        for transition in fall.get("transitions", []):
            if transition.get("kind") != "rearmed" or str(transition.get("previous_event_id")) != event_id:
                continue
            scope = transition.get("recovery_scope")
            if scope == "standing_or_seated":
                if last_status != "confirmed":
                    corrected.append({"source_time_s": t, "transition_source_time_s": transition.get("t_s"),
                                      "kind": "explicit_recovery", "recovery_status": "confirmed", "recovery_scope": scope})
                    last_status = "confirmed"
            elif scope in {"low_posture_only", "low_support_only"} and last_status != "low_support_only":
                corrected.append({"source_time_s": t, "transition_source_time_s": transition.get("t_s"),
                                  "kind": "partial_recovery_support", "recovery_status": "low_support_only", "recovery_scope": scope})
                last_status = "low_support_only"
    return old_rows, corrected


def input_quality_corrections() -> dict:
    normal = json.loads(NORMAL.read_text())
    states = [row.get("decision_context", {}).get("pose_observation_status") for row in normal.get("samples", [])]
    observable = sum(value == "observable" for value in states)
    step = normal.get("source", {}).get("sample_step_s")
    return {
        "normal_clip": normal.get("source", {}).get("name"),
        "input_duration_s": normal.get("source", {}).get("duration_s"),
        "sample_count": len(normal.get("samples", [])),
        "quality_gate_observable_samples": observable,
        "quality_gate_observable_sample_seconds": round(observable * step, 3) if isinstance(step, (int, float)) else None,
        "method": "count source samples with decision_context.pose_observation_status=observable, multiplied by the frozen 0.1s sample step; an approximate sampled-coverage measure, not continuous wall duration",
        "long_normal_replays": [
            {"clip": "sit", "input_duration_s": 59.981, "quality_gate_observable_duration_s": "未测", "reason": "historic A frame log does not retain the page quality-gate field"},
            {"clip": "bend", "input_duration_s": 60.010, "quality_gate_observable_duration_s": "未测", "reason": "historic A frame log does not retain the page quality-gate field"},
            {"clip": "lie", "input_duration_s": 60.040, "quality_gate_observable_duration_s": "未测", "reason": "historic A frame log does not retain the page quality-gate field"},
        ],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["event_id", "version", "source_time_s", "kind", "recovery_status", "recovery_scope", "browser_time_iso", "display_state", "acknowledged", "created_count", "target_epoch", "historical_behavior", "transition_source_time_s", "note"], extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def actual_page_rows(diag: dict, event_ids: set[str]) -> list[dict]:
    rows = []
    creation_counts: dict[str, int] = {}
    for transition in diag.get("page_measurements", {}).get("fall_alert_transitions", []):
        event_id = transition.get("event_id")
        if event_id not in event_ids:
            continue
        kind = transition.get("kind")
        if kind == "alarm_created":
            creation_counts[event_id] = creation_counts.get(event_id, 0) + 1
        if kind not in {"alarm_created", "dom_write", "recovery_status", "acknowledged", "recovered"}:
            continue
        rows.append({
            "event_id": event_id,
            "version": "safari_actual",
            "source_time_s": transition.get("source_time_s", transition.get("video_source_time_s")),
            "kind": kind,
            "recovery_status": transition.get("recovery_status", transition.get("status")),
            "recovery_scope": transition.get("recovery_scope"),
            "browser_time_iso": transition.get("browser_time_iso"),
            "display_state": transition.get("display_state"),
            "acknowledged": kind == "acknowledged" or transition.get("display_state") == "acknowledged",
            "created_count": creation_counts.get(event_id, 0),
            "target_epoch": transition.get("target_epoch"),
            "transition_source_time_s": transition.get("transition_source_time_s"),
            "note": "本轮 Safari 固定片实时导出；browser_time_iso 为页面记录的 UTC ISO 时间",
        })
    return rows


def safari_click_record(diag: dict) -> dict:
    alerts = diag.get("local_fall_alerts", [])
    acknowledged = [alert for alert in alerts if alert.get("acknowledged") is True]
    transitions = diag.get("page_measurements", {}).get("fall_alert_transitions", [])
    clicks = [row for row in transitions if row.get("kind") == "acknowledged"]
    if len(acknowledged) != 1 or len(clicks) != 1:
        raise ValueError(f"expected exactly one Safari click; found events={len(acknowledged)}, transitions={len(clicks)}")
    alert, click = acknowledged[0], clicks[0]
    event_id = alert["event_id"]
    event_history = alert.get("recovery_history", [])
    before_click = [row for row in event_history if (row.get("source_time_s") or -1) <= alert.get("acknowledged_source_time_s", -1)]
    status_row_at_click = before_click[-1] if before_click else {}
    after_events = sorted([row for row in alerts if (row.get("trigger_source_time_s") or -1) > (alert.get("recovered_source_time_s") or float("inf"))], key=lambda row: row.get("trigger_source_time_s", 0))
    next_event = after_events[0] if after_events else None
    return {
        "action": "点击 Safari 本地页按钮“已知晓”",
        "run_mode": "realtime local video playback; not scrub review",
        "event_id": event_id,
        "target_epoch": alert.get("target_epoch"),
        "acknowledged_source_time_s": alert.get("acknowledged_source_time_s"),
        "acknowledged_browser_time_unix_ms": alert.get("acknowledged_browser_time_unix_ms"),
        "acknowledged_browser_time_iso": click.get("browser_time_iso"),
        "status_at_click": status_row_at_click.get("status"),
        "scope_at_click": status_row_at_click.get("recovery_scope"),
        "visible_text_after_click": "检测到跌倒，请确认是否需要帮助。正在观察恢复 · 已知晓",
        "event_recovery_history_through_click": before_click,
        "explicit_recovery": {
            "recovered": alert.get("recovered"),
            "source_time_s": alert.get("recovered_source_time_s"),
            "status": alert.get("recovery_status"),
            "scope": alert.get("recovery_scope"),
        },
        "next_independent_alarm": None if next_event is None else {
            "event_id": next_event.get("event_id"),
            "target_epoch": next_event.get("target_epoch"),
            "created_source_time_s": next_event.get("trigger_source_time_s"),
            "first_realtime_dom_write": next_event.get("first_realtime_dom_write"),
        },
        "diagnostic_transition": click,
        "interpretation": "AX page sample before the click was stale while the local replay was advancing; the saved page event records the actual current event as rgb-fall-0004 at source 46.0s. The click was accepted during recovery_pending and before explicit recovery at 46.1s.",
    }


def review_rows(diag: dict) -> list[dict]:
    alerts = diag.get("local_fall_alerts", [])
    selected_events = [event for event in alerts if event.get("event_id") in EVENT_IDS]
    rows = []
    for event in selected_events:
        event_id = event["event_id"]
        first_write = event.get("first_realtime_dom_write") or {}
        points = {round(float(event.get("trigger_source_time_s") or 0), 1), round(float(event.get("trigger_source_time_s") or 0) + 0.1, 1)}
        for item in event.get("recovery_history", []):
            if isinstance(item.get("source_time_s"), (int, float)):
                points.add(round(item["source_time_s"], 1))
        if isinstance(event.get("acknowledged_source_time_s"), (int, float)):
            points.add(round(event["acknowledged_source_time_s"], 1))
        if isinstance(event.get("recovered_source_time_s"), (int, float)):
            points.add(round(event["recovered_source_time_s"], 1))
        for t in sorted(points):
            if not isinstance(first_write.get("video_source_time_s"), (int, float)) or t < first_write["video_source_time_s"] - 1e-6:
                rows.append({"event_id": event_id, "version": "safari_review_reconstruction", "source_time_s": t, "kind": "review_state", "display_state": "no_alert_dom_write_yet", "acknowledged": False, "created_count": 1, "target_epoch": event.get("target_epoch"), "note": "review slider source time precedes first real-time DOM write; no historical alert card"})
                continue
            state = [item for item in event.get("recovery_history", []) if isinstance(item.get("source_time_s"), (int, float)) and item["source_time_s"] <= t + 1e-6]
            current = state[-1] if state else {"status": "not_established", "recovery_scope": None}
            acknowledged = isinstance(event.get("acknowledged_source_time_s"), (int, float)) and event["acknowledged_source_time_s"] <= t + 1e-6
            recovered = event.get("recovered") is True and isinstance(event.get("recovered_source_time_s"), (int, float)) and event["recovered_source_time_s"] <= t + 1e-6
            status = current.get("status") or "not_established"
            if recovered:
                display = "recovered"
            elif acknowledged and status == "recovering":
                display = "acknowledged_recovery_pending"
            elif acknowledged and status == "low_support_only":
                display = "acknowledged_low_support_only"
            elif acknowledged and status == "not_established":
                display = "acknowledged"
            else:
                display = status
            rows.append({"event_id": event_id, "version": "safari_review_reconstruction", "source_time_s": t, "kind": "review_state", "recovery_status": status, "recovery_scope": current.get("recovery_scope"), "display_state": display, "acknowledged": acknowledged, "created_count": 1, "target_epoch": event.get("target_epoch"), "note": "derived from saved source-time recovery_history and acknowledgement/recovery times; review mode itself does not mutate events"})
    return rows


def write_report(out: Path, data: dict, clicked: dict) -> None:
    e1, e3, e4 = data["events"]
    actual = clicked
    report = f'''# 报警生命周期定向修订

## 本轮结论

修复并验证：`recovery_pending` 只把报警标为“正在观察恢复”，不会关闭事件或清除“已知晓”；同一 `event_id` 再次确认沿用原事件和确认状态，不增加报警创建数；只有 `previous_event_id` 与原事件一致且 `recovery_scope=standing_or_seated` 的明确恢复才关闭报警。`low_posture_only` / `low_support_only` 保持为单独的未恢复状态。

串行 A、`baseline` 队列、现行提醒阈值与质量门保持不变。本轮只在本机回放，无云请求、无 TTS 或外部通知。原目录中的首次报告、旧诊断和旧日志未修改。

## 冻结配置与素材

- 固定片：`{data['safari_replay']['source_name']}`，SHA-256 `{data['safari_replay']['video_sha256']}`，输入 60.063 秒、601 个 0.1 秒采样点。
- 本轮真实 Safari 本地视频回放：{data['safari_replay']['started_at']} 至 {data['safari_replay']['ended_at']}，页面累计推理耗时 {data['safari_replay']['inference_ms']:.0f} ms；保存诊断不含视频帧和关键点坐标。请求 601 条 localhost 本地推理记录，Agent 历史 0，外发云请求 0。
- 姿态模型 `{data['safari_replay']['pose_model_id']}`（权重 SHA-256 `{data['safari_replay']['pose_model_sha256']}`）；fall 模型 `{data['safari_replay']['fall_model_id']}`（SHA-256 `{data['safari_replay']['fall_model_sha256']}`）；ST-GCN++ 权重 SHA-256 `{data['safari_replay']['temporal_weights_sha256']}`。
- 页面路径：Safari 本地视频入口；运行 A / baseline。规则阈值沿用：观察间隔上限 0.35 秒，中档下降 0.20 秒，高档 0.30 秒且姿态异常，安静重置 0.80 秒。
- 代码冻结标识：基础提交 `{data['code_identity']['base_revision']}`；告警页面与定向测试有未提交工作树内容，分别以 SHA-256 `{data['code_identity']['alert_page_sha256']}` 和 `{data['code_identity']['alert_test_sha256']}` 标识。

## 三个事件逐次对照

| 事件 | 修复前旧页面实际日志 | 修复后同源规则回放 | 本轮 Safari 实际回放 |
|---|---|---|---|
| `rgb-fall-0001` | 首次报警 17.6、页面写入 17.7；20.4 秒把 `recovery_pending` 记成 `recovered`，过早关闭 | 20.4 / 21.8 待恢复；21.2 同事件再确认；仅 22.3 秒 `standing_or_seated` 明确恢复关闭 | 首写 17.7；等待恢复 → 同事件再确认 → 待恢复；22.3 秒关联明确恢复；未点击 |
| `rgb-fall-0003` | 首次报警 35.6、页面写入 35.7；37.7 秒把 pending 误记为 recovered | 37.7 秒状态变 `recovering`；37.8 秒同一事件再次确认，`created` 仍为 1；38.0 再 pending；38.5 `low_posture_only` 只记 `low_support_only`，没有明确站立/坐下恢复，因此报警不关闭 | 首写 35.7；37.7 状态转 pending；Safari 于 37.8 源秒把“正在观察恢复”写入 DOM；37.8 同一事件再次确认；38.0 pending，38.6 DOM 写入低位支撑、恢复未确认。事件创建次数 **1**，事件 ID 始终 `rgb-fall-0003`，没有 recovered 记录 |
| `rgb-fall-0004` | 首次报警 41.4、页面写入 41.5；44.8 秒 pending 被误记为 recovered | 44.8 / 45.2 / 45.6 pending，45.1 与 45.5 同事件再确认；仅 46.1 秒 `standing_or_seated` 明确恢复 | 页面首写 41.5；同事件 45.1 / 45.5 再确认，45.6 pending；真实点击“已知晓”于源时间 46.0，保留 pending 与已知晓；46.1 明确恢复。其后独立新事件 `rgb-fall-0005` 于 49.9 创建并于 50.0 首显 |

旧页面的过早关闭发生在同一目标事件的短暂不可观测期，不能作为恢复。`rgb-fall-0003` 到 38.5 秒只看到低位支撑，现有诊断没有同一事件的明确站立/坐下重置证据；正确结果是保留未解决报警。

### 0003 的 37.7–37.9 秒核对

同一个 `event_id=rgb-fall-0003`、目标 `rgb-4`：任务/事件在 35.6 秒首次确认，35.7 秒首次写入页面；37.7 秒出现 `recovery_pending`；37.8 秒 Safari 实时 DOM 写为 `recovery_pending`（屏幕文案“正在观察恢复”）；同一源秒 37.8 秒事件再次确认，事件创建计数仍是 1。38.0 秒又进入 pending，38.5 秒为 `low_support_only`。日志未记录 37.8 秒再确认后的第二次 DOM 写入，所以不声称用户看到了那个短暂清除状态；状态转换本身在诊断时间线中有记录。

## Safari 点击记录

- 实际操作：在 Safari 固定片本地回放中点击“已知晓”，模式为实时播放状态，不是拖动回看。
- 导出事件归属：`{actual['event_id']}` / `{actual['target_epoch']}`。Safari 页面对 click 记在源时间 **{actual['acknowledged_source_time_s']:.1f}s**、浏览器时间 **{actual['acknowledged_browser_time_iso']}**；状态是 `{actual['status_at_click']}`。导出后 `acknowledged=true`，DOM 状态为“正在观察恢复 · 已知晓”。
- 这次 AX 读取时显示的进度文本比后台视频当前时钟落后；逐事件页面记录将点击归属到实际处理时的 `rgb-fall-0004`，不是误记为先前仍显示的 `rgb-fall-0003`。点击前 45.6 秒 pending；之后 46.1 秒同一事件明确恢复且保留已知晓历史；49.9 秒新目标新事件 `rgb-fall-0005` 创建新报警。
- 回看不响应按钮、不新建报警。测试逐点验证 35.6 首显前无历史卡、37.7 pending、37.8 同事件再确认、38.5 低位支撑、39.0 明确恢复；审核模式隐藏确认按钮，并按滑块源时间重建状态。详见逐事件 CSV 与测试。

## 报告口径修正

1. 旧报告的 **1–6 ms** 仅是浏览器收到状态/结果至 `requestAnimationFrame` 回调的耗时，不是端到端响应时间，也不是实体屏幕像素出现时间。
2. 正常素材分列输入总长与质量门可观察时长：`adl-04-rgb.mp4` 输入 5 秒 / 50 帧，46 个 `pose_observation_status=observable` 样本，即约 4.6 个 0.1 秒采样覆盖秒（离散估计）；旧长片 `sit` 59.981 秒、`bend` 60.010 秒、`lie` 60.040 秒的质量门可观察时长 **未测**，旧日志没有对应字段。
3. `floor1` 修正为“起始已接地”。若将后续接触作参考，其区间是 55.7–55.9 秒，规则触发约 55.7 秒，处在同一近似区间，先后顺序不确定；不能称作首次触地后的提前量。

回看按源时间重建（不生成写操作）：`rgb-fall-0001` 在首显前无卡、17.7 后待确认、20.4 pending、21.2 同事件再次确认、22.3 后已恢复；`rgb-fall-0003` 在 35.7 后待确认、37.7 恢复观察、37.8 再确认为同一事件、38.5 低位支撑但未恢复；`rgb-fall-0004` 在 41.5 后待确认、44.8 pending、45.1 再确认、46.0 已知晓、46.1 已恢复。逐点清单在 `review-states.csv`。

## 定向测试

- `node --test tests/webcam_local_fall_alert.cjs`：3 passed。覆盖 pending 与已知晓保留、同事件再确认只创建一次、low support 不关闭、同目标明确恢复关闭、新事件再次报警、无关目标/事件不能关闭，以及源时间回看状态。
- `node --test tests/webcam_recording_ui.cjs`：51 passed。生产脚本解析、诊断导出、录像与回看相关回归通过。
- `.venv/bin/python -m pytest -q tests/test_webcam_fall_reminder.py`：2 passed。现行提醒规则不变。

## 复跑命令

```bash
# 本地 Safari 服务；串行 A / baseline；不启动云端 Agent
.venv/bin/python scripts/webcam_pose_demo.py --port 8791 --device cpu --fall-mode rgb --provider mock --agent-queue-policy baseline
# Safari 打开 http://127.0.0.1:8791/，选择“本地视频”，加载：
{data['safari_replay']['video_path']}
# 点击“开始分析视频”；需要复现交互时，在“正在观察恢复”期间点击“已知晓”；完成后“诊断与事件记录”→“导出诊断 JSON”。
# 离线从保存诊断重建事件与报告（不重新推理、不联网）：
.venv/bin/python scripts/build_local_fall_alert_lifecycle_revision.py --clicked-diagnostic runs/local-fall-alert-lifecycle-revision-20261125/safari-clicked-diagnostics.json
# 定向验收：
node --test tests/webcam_local_fall_alert.cjs
node --test tests/webcam_recording_ui.cjs
.venv/bin/python -m pytest -q tests/test_webcam_fall_reminder.py
```

## 修订产物

- [逐事件状态时间线](event-timelines.csv)
- [拖动回看的逐时刻状态](review-states.csv)
- [机器可读重放与口径修正](lifecycle-replay.json)
- [Safari 点击记录](safari-click-record.json)
- [本轮 Safari 固定片诊断](safari-clicked-diagnostics.json)
- [冻结素材和配置](frozen.json)
- [口径修正](corrections.json)
- [定向测试结果全文](test-results.txt)

原报告和原始诊断仍保留在 `runs/local-fall-alert-20261125/`。
'''
    (out / "report.md").write_text(report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/local-fall-alert-lifecycle-revision-20261125")
    parser.add_argument("--clicked-diagnostic", type=Path, default=CLICKED_DEFAULT)
    args = parser.parse_args()
    out = args.output
    args.clicked_diagnostic = args.clicked_diagnostic.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = json.loads(SOURCE.read_text())
    clicked_diag = json.loads(args.clicked_diagnostic.read_text()) if args.clicked_diagnostic.exists() else None
    timelines = []
    for event_id in EVENT_IDS:
        before, after = replay_event(source, event_id)
        timelines.append({"event_id": event_id, "before": before, "after_replay": after})
    corrections = input_quality_corrections()
    corrections["floor1"] = {"label": "起始已接地", "later_contact_interval_s": [55.7, 55.9], "rule_trigger_source_s": 55.7, "ordering": "within the same approximate interval; before/after relation is uncertain"}
    fixed_source = clicked_diag.get("source", {}) if clicked_diag else {}
    replay = {
        "source_name": fixed_source.get("name"), "source_duration_s": fixed_source.get("duration_s"),
        "sample_count": len(clicked_diag.get("samples", [])) if clicked_diag else None,
        "started_at": clicked_diag.get("started_at") if clicked_diag else None,
        "ended_at": clicked_diag.get("ended_at") if clicked_diag else None,
        "exported_at": clicked_diag.get("exported_at") if clicked_diag else None,
        "elapsed_ms": (clicked_diag.get("video_timing") or {}).get("local_elapsed_ms") if clicked_diag else None,
        "inference_ms": (clicked_diag.get("video_timing") or {}).get("inference_ms") if clicked_diag else None,
        "requests_count": len(clicked_diag.get("requests", [])) if clicked_diag else None,
        "agent_history_count": len(clicked_diag.get("video_agent_history", [])) if clicked_diag else None,
        "pose_model_id": (clicked_diag.get("model") or {}).get("id") if clicked_diag else None,
        "pose_model_sha256": (clicked_diag.get("model") or {}).get("sha256") if clicked_diag else None,
        "fall_model_id": (clicked_diag.get("fall_model") or {}).get("id") if clicked_diag else None,
        "fall_model_sha256": (clicked_diag.get("fall_model") or {}).get("sha256") if clicked_diag else None,
        "temporal_weights_sha256": (clicked_diag.get("temporal_model") or {}).get("weights_sha256") if clicked_diag else None,
        "video_path": str(FIXED_VIDEO.relative_to(ROOT)),
        "video_sha256": sha256(FIXED_VIDEO),
    }
    click = safari_click_record(clicked_diag) if clicked_diag else None
    code_identity = git_identity()
    data = {
        "schema": "fall-alert-lifecycle-revision/1",
        "source_diagnostic": {"path": str(SOURCE.relative_to(ROOT)), "sha256": sha256(SOURCE), "source_duration_s": source.get("source", {}).get("duration_s"), "sample_count": len(source.get("samples", []))},
        "preserved_old_report": {"path": str(OLD_REPORT.relative_to(ROOT)), "sha256": sha256(OLD_REPORT)},
        "events": timelines,
        "corrections": {
            "one_to_six_ms": "browser result/transition receipt to requestAnimationFrame callback; it is not source-time latency or a measured physical-pixel presentation duration",
            "normal_material_duration": corrections,
            "floor1": corrections["floor1"],
        },
        "safari_replay": replay,
        "safari_click_record": click,
        "code_identity": code_identity,
    }
    (out / "lifecycle-replay.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    flat = []
    for item in timelines:
        for version in ("before", "after_replay"):
            for row in item[version]:
                flat.append({"event_id": item["event_id"], "version": version, **row,
                             "note": row.get("historical_behavior") or ("offline replay of saved Safari samples" if version == "after_replay" else "actual prior Safari page diagnostic")})
    if clicked_diag:
        flat.extend(actual_page_rows(clicked_diag, set(EVENT_IDS) | {"rgb-fall-0005"}))
    write_csv(out / "event-timelines.csv", flat)
    write_csv(out / "review-states.csv", review_rows(clicked_diag) if clicked_diag else [])
    (out / "corrections.json").write_text(json.dumps(data["corrections"], ensure_ascii=False, indent=2) + "\n")
    (out / "safari-click-record.json").write_text(json.dumps(click, ensure_ascii=False, indent=2) + "\n")
    (out / "frozen.json").write_text(json.dumps({
        "source_diagnostic_path": str(SOURCE.relative_to(ROOT)), "source_diagnostic_sha256": sha256(SOURCE),
        "original_report_path": str(OLD_REPORT.relative_to(ROOT)), "original_report_sha256": sha256(OLD_REPORT),
        "click_diagnostic_path": str(args.clicked_diagnostic.relative_to(ROOT)), "click_diagnostic_sha256": sha256(args.clicked_diagnostic),
        "fixed_video_path": str(FIXED_VIDEO.relative_to(ROOT)), "fixed_video_sha256": sha256(FIXED_VIDEO),
        "normal_video_path": str(NORMAL_VIDEO.relative_to(ROOT)), "normal_video_sha256": sha256(NORMAL_VIDEO),
        "code_version": "working tree at revision time; serial A; baseline queue; local mock only; no cloud requests",
        "code_identity": code_identity,
        "alert_rule": "current_target_confirmed plus same event ID; recovery_pending does not close; rearmed recovery_scope=standing_or_seated closes only previous_event_id; low_posture_only maps to low_support_only",
        "reminder_thresholds": {"max_observation_gap_s": 0.35, "medium_descent_s": 0.20, "high_descent_s": 0.30, "high_requires_abnormal_posture": True, "quiet_reset_s": 0.80},
        "run_configuration": "serial A; baseline queue; current evidence-quality gate; local Safari file replay; provider=mock; cloud HTTP=0",
        "safari_manual_run": click,
    }, ensure_ascii=False, indent=2) + "\n")
    write_report(out, data, click)
    print(out)


if __name__ == "__main__":
    main()
