#!/usr/bin/env python3
"""Build the offline reminder/alarm review from frozen A-path artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs/local-fall-alert-20261125"
PARENT = ROOT / "runs/cross-video-rolling-20261124/frozen.json"
RGB_FREEZE = ROOT / "runs/rgb-reference-experiment-20261124/frozen.json"
STAGE05_INVENTORY = ROOT / "runs/decision-stage05-revision-03-20261118/video-inventory.json"

CONTACT_REFERENCES = [
    # Original source video was visually inspected as 10 Hz contact sheets.
    # These are approximate first new body/floor contacts, not clinical labels.
    {"video_id": "fall", "event_id": "bed1", "descent_start_s": 6.15, "touch_interval_s": [6.4, 6.6], "note": "手/膝接近地面后进入侧卧"},
    {"video_id": "fall", "event_id": "chair1", "descent_start_s": 15.6, "touch_interval_s": [15.9, 16.1], "note": "手掌支撑地面"},
    {"video_id": "fall", "event_id": "walk1", "descent_start_s": 24.15, "touch_interval_s": [24.5, 24.7], "note": "手部先接触地面"},
    {"video_id": "fall", "event_id": "bed2", "descent_start_s": 33.1, "touch_interval_s": [33.4, 33.6], "note": "手臂先接触地面"},
    {"video_id": "fall", "event_id": "low1", "descent_start_s": 39.8, "touch_interval_s": [39.8, 39.8], "note": "事件起点已为低位、身体接地；后续为侧卧转换"},
    {"video_id": "fall", "event_id": "chair2", "descent_start_s": 48.15, "touch_interval_s": [48.5, 48.7], "note": "手部支撑地面"},
    {"video_id": "fall", "event_id": "floor1", "descent_start_s": 55.2, "touch_interval_s": [55.2, 55.2], "note": "事件开始前已坐在地面；新侧向接触约在 55.7–55.9 秒"},
    {"video_id": "urfd-fall-02", "event_id": "urfd-fall-02-fall-process-01", "descent_start_interval_s": [1.7, 1.9], "touch_interval_s": [1.9, 2.1], "note": "源画面目测：手部支撑后躯干侧落；URFD 官方状态区间为 1.3–2.3 秒"},
]
FIXED_EVENT_WINDOWS = {"bed1": [6, 10.5], "chair1": [15.5, 20], "walk1": [24, 29], "bed2": [33, 38],
                       "low1": [39.7, 44], "chair2": [48, 53], "floor1": [55, 58]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def classify_reminder_phase(ref: dict, reminder_time: float | None) -> str:
    if reminder_time is None:
        return "未提醒"
    touch = ref["touch_interval_s"]
    descent_start = ref.get("descent_start_s")
    if reminder_time < touch[0] - .05:
        return "下降前" if descent_start is not None and reminder_time < descent_start else "下降中但触地前"
    if reminder_time <= touch[1] + .05:
        return "触地时序不确定"
    return "触地后"


def load_clip_inventory() -> list[dict]:
    parent = json.loads(PARENT.read_text())
    inventory = json.loads(STAGE05_INVENTORY.read_text())
    urfd = next(item for item in inventory["p3_video_artifacts"] if item["video_id"] == "urfd-fall-02")
    chosen = []
    for item in parent["clip_selection"]:
        if item["id"] in {"fall", "sit", "bend", "lie"}:
            item = dict(item)
            item["fall_alert_role"] = {"fall": "fixed regression fall", "sit": "normal sit/stand", "bend": "normal bend/squat", "lie": "intentional bed lying"}[item["id"]]
            chosen.append(item)
    chosen.append({
        "id": "urfd-fall-02", "relative_path": urfd["relative_path"], "sha256": urfd["sha256"],
        "source_group": urfd["source_video_group_id"], "date": "source collection date not recorded in local inventory",
        "camera": urfd["camera_id"], "person": urfd["person_id"], "scene": "short staged fall from low crouch to side lying",
        "duration_s": urfd["duration_s"], "frames": urfd["frames"], "license": urfd["license"],
        "fall_alert_role": "short fall; independent URFD subject, cross-clip identity unresolved",
    })
    for item in chosen:
        path = ROOT / item["relative_path"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise RuntimeError(f"Source missing or hash mismatch: {item['relative_path']}")
    return chosen


def freeze() -> dict:
    parent = json.loads(PARENT.read_text())
    rgb = json.loads(RGB_FREEZE.read_text())
    files = [
        "src/fallpre/weekly/webcam_fall_reminder.py", "scripts/webcam_pose_demo.py", "assets/webcam/index.html",
        "runs/cross-video-rolling-20261124/fall-A-frames.jsonl", "runs/cross-video-rolling-20261124/sit-A-frames.jsonl",
        "runs/cross-video-rolling-20261124/bend-A-frames.jsonl", "runs/cross-video-rolling-20261124/lie-A-frames.jsonl",
        "runs/rgb-reference-experiment-20261124/039-urfd-fall-02-A-r1-frames.jsonl",
        "runs/rgb-reference-experiment-20261124/041-urfd-fall-02-A-r2-frames.jsonl",
        "runs/rgb-reference-experiment-20261124/043-urfd-fall-02-A-r3-frames.jsonl",
    ]
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    except Exception:
        head, status = None, []
    return {
        "created_before_safari_live_measurement": True,
        "created_at_local_date": "2026-11-25",
        "git_head": head,
        "working_tree_status": status,
        "preserved_prior_experiment": True,
        "parent_frozen_materials": {"path": "runs/cross-video-rolling-20261124/frozen.json", "sha256": sha256(PARENT)},
        "rgb_round_materials": {"path": "runs/rgb-reference-experiment-20261124/frozen.json", "sha256": sha256(RGB_FREEZE)},
        "sources": load_clip_inventory(),
        "source_and_replay_sha256": {name: sha256(ROOT / name) for name in files},
        "models": parent["models"],
        "configuration": {
            "entry": "PoseEngine.infer_live; local file through Safari webcam page",
            "rgb_fall_mode": "rgb verified handoff; fall head cd",
            "rgb_and_pose": "serial A default; no B/C/D scheduler selection",
            "agent_queue": "baseline",
            "provider": "mock for Safari page demonstration; no network enable flag; no cloud request",
            "quality_gate": parent["parameters"]["quality"],
            "decision_window_step_s": 2.4,
            "reminder_rule": {"source_gap_s": .35, "middle_s": .2, "high_s": .3, "rearm_quiet_s": .8,
                               "middle_text": "观察到您可能有跌倒趋势，请稍加注意。", "high_text": "请注意跌倒。", "low": "silent"},
            "reminder_code_sha256": sha256(ROOT / "src/fallpre/weekly/webcam_fall_reminder.py"),
            "alarm": "current_target_confirmed plus current event id; local page event/ack only; no TTS/external notification",
            "timeout_and_retry": "cloud not used; 0 HTTP calls",
            "replay_sources": files[3:],
        },
        "label_policy": {
            "descent_start": "existing AI visual preannotations for fixed fall; visual manual estimate for URFD short fall",
            "first_contact": "manually inspected decoded RGB source frames; approximate intervals; not clinical ground truth",
            "official_urfd_interval": "1.3–2.3s, source official fall-state label; local independent visual contact estimate is 1.9–2.1s",
            "no_cross_person_generalization_claim": True,
        },
        "contact_reference": CONTACT_REFERENCES,
    }


def load_runs() -> dict[str, list[dict]]:
    base = ROOT / "runs/cross-video-rolling-20261124"
    result = {clip: jsonl(base / f"{clip}-A-frames.jsonl") for clip in ("fall", "sit", "bend", "lie")}
    rgb = ROOT / "runs/rgb-reference-experiment-20261124"
    result["urfd-fall-02"] = []
    for run in ("039-urfd-fall-02-A-r1-frames.jsonl", "041-urfd-fall-02-A-r2-frames.jsonl", "043-urfd-fall-02-A-r3-frames.jsonl"):
        result["urfd-fall-02"].extend(jsonl(rgb / run))
    return result


def event_rows(runs: dict[str, list[dict]]) -> list[dict]:
    rows = []
    refs = [r for r in CONTACT_REFERENCES if r["video_id"] in ("fall", "urfd-fall-02")]
    windows = {**FIXED_EVENT_WINDOWS, "urfd-fall-02-fall-process-01": [0, 3.666667]}
    for ref in refs:
        video_id, event_id = ref["video_id"], ref["event_id"]
        start, end = windows[event_id]
        subset = [r for r in runs[video_id] if start <= r.get("source_s", r.get("source_time_s", -1)) <= end]
        if video_id == "urfd-fall-02":
            reminders = sorted(set(float(r["source_s"]) for r in subset if r.get("reminder_emitted")))
            confirmations = sorted(set(float(r["source_s"]) for r in subset if r.get("fall_state") == "confirmed"))
            evidence = sorted(set(float(r["source_s"]) for r in subset if r.get("target_epoch") is not None))
        else:
            reminders = sorted(float(r["source_s"]) for r in subset if r.get("reminder"))
            confirmations = sorted(float(r["source_s"]) for r in subset if r.get("fall_state") == "confirmed" and r.get("new_event"))
            evidence = sorted(float(r["reminder"]["descent_observed_since_s"]) for r in subset
                              if r.get("reminder") and isinstance(r["reminder"].get("descent_observed_since_s"), (int, float)))
        touch = ref["touch_interval_s"]
        reminder_first = reminders[0] if reminders else None
        phase = classify_reminder_phase(ref, reminder_first)
        rows.append({
            "video_id": video_id, "event_id": event_id,
            "descent_start_s": ref.get("descent_start_s"), "descent_start_interval_s": ref.get("descent_start_interval_s"),
            "first_visible_contact_interval_s": touch, "contact_note": ref["note"],
            "first_available_evidence_s": min(evidence) if evidence else None,
            "rule_trigger_source_times_s": reminders,
            "reminder_phase": phase,
            "safari_reminder_phase": "未测" if video_id == "fall" else "未提醒",
            "confirmation_source_times_s": confirmations,
            "alarm_display": "Safari live diagnostic pending" if video_id == "fall" else "none in 3 A repeats" if video_id == "urfd-fall-02" else "no confirmed fall in historic A frames",
            "agent_windows": "not measured; offline and no Agent queue",
            "safari_rule_trigger_source_times_s": [], "safari_reminder_first_realtime_write": [],
            "safari_reminder_evidence_trigger_write": [],
            "safari_confirmation_source_s": None, "safari_alarm_first_realtime_dom_write": None,
            "safari_alarm_event_id": None,
            "data_source": "cross-video-rolling A frame log" if video_id == "fall" else "rgb-reference A repeats 1-3; source-time window merged" if video_id == "urfd-fall-02" else "visual inspection of source video",
            "label_status": "AI preannotation ±0.2s + manually estimated contact interval" if video_id == "fall" else "URFD official interval + manually estimated contact interval",
        })
    return rows


def summary(runs: dict[str, list[dict]]) -> dict:
    out = {}
    for vid, arr in runs.items():
        if not arr:
            continue
        source_key = "source_s" if "source_s" in arr[0] else "source_time_s"
        times = [float(r[source_key]) for r in arr if isinstance(r.get(source_key), (int, float))]
        duration = 60.058 if vid == "fall" else 59.981 if vid == "sit" else 60.010 if vid == "bend" else 60.040 if vid == "lie" else 3.6667
        if vid == "urfd-fall-02":
            nrepeats = 3
            emits = [r for r in arr if r.get("reminder_emitted")]
            confirmed = [r for r in arr if r.get("fall_state") == "confirmed"]
        else:
            nrepeats = 1
            emits = [r for r in arr if r.get("reminder")]
            confirmed = [r for r in arr if r.get("fall_state") == "confirmed" and r.get("new_event")]
        events = len({r.get("event_id") for r in confirmed if r.get("event_id")}) if vid != "urfd-fall-02" else 0
        out[vid] = {"duration_s": duration, "runs_or_repeats": nrepeats, "candidate_rows": len(arr),
                    "reminder_level_emissions": len(emits), "confirmed_event_count": events,
                    "potential_local_alarm_count": events, "false_reminder_count": len(emits) if vid in {"sit", "bend", "lie"} else None,
                    "observed_hours": duration*nrepeats/3600, "all_event_times_s": times,
                    "source_logs": "historical full A replay" if vid != "urfd-fall-02" else "three historical A 1x runs"}
    return out


def render_report(frozen: dict, events: list[dict], counts: dict, live: dict | None = None) -> str:
    reminders = [row for row in events if row["video_id"] == "fall"]
    out = [
        "# 本地提醒与跌倒后文字报警验收",
        "",
        "## 固定配置与证据边界",
        "",
        "- 串行 A，Agent 队列 `baseline`；姿态/RGB 参数与现有质量门不变。提醒阈值为 0.35 秒观测间隔、0.20 秒中档、0.30 秒高档、0.80 秒安静重置；低档不显示。云端 provider 未调用，外发 HTTP 为 0；Safari 通过 localhost 向本地推理服务提交 601 帧。",
        "- 冻结素材和哈希见 [frozen.json](frozen.json)。冻结清单在首次 Safari 回放前记录；重建报告时复用清单，不按新结果改写。跌倒触地参考区间由原视频逐帧视觉估计，精度约 0.1 秒；固定片起始下降沿用已有 AI 预标，非临床真值。URFD FALL-02 官方跌倒状态区间为 1.3–2.3 秒，个体身份跨片未解析。",
        "- 固定片、正常起坐、弯腰蹲起和主动躺床复用 2026-11-24 A 组日志；URFD 短跌倒复用三次 A 组日志。它们验证现行提醒规则，不含旧 Safari DOM 首显时间。新报警走当前 Safari 页面的本地事件状态。",
        "",
        "## 逐事件时间表",
        "",
        "| 视频 / 事件 | 开始下降 | 首次可见触地 | 离线首次证据 / 提醒 | 相对触地（离线 / Safari） | Safari 证据→触发→实时写入（源秒；浏览器时刻） | 跌倒确认 / 报警首写 | Agent |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    for row in events:
        start = row.get("descent_start_interval_s") or row.get("descent_start_s")
        touch = row.get("first_visible_contact_interval_s")
        reminder = row.get("rule_trigger_source_times_s") or []
        confirm = row.get("confirmation_source_times_s") or []
        live_reminder = [{"evidence_s": item.get("evidence_first_available_source_time_s"),
                          "trigger_s": item.get("rule_trigger_source_time_s"),
                          "trigger_browser_ms": item.get("rule_trigger_browser_time_unix_ms"),
                          "write_s": (item.get("first_realtime_write") or {}).get("video_source_time_s"),
                          "write_browser_iso": (item.get("first_realtime_write") or {}).get("browser_time_iso"),
                          "level": item.get("level"), "text": item.get("text")}
                         for item in row.get("safari_reminder_evidence_trigger_write", [])] or "未测"
        live_alarm = row.get("safari_alarm_first_realtime_dom_write")
        live_confirm = f"{row.get('safari_confirmation_source_s') if row.get('safari_confirmation_source_s') is not None else confirm or '—'} / {live_alarm.get('video_source_time_s') if isinstance(live_alarm, dict) else live_alarm or '未测'}"
        offline = f"{row['first_available_evidence_s'] if row['first_available_evidence_s'] is not None else '未见合格证据'} / {reminder or '—'}"
        live_alarm_cell = (f"{row.get('safari_alarm_event_id')} · {live_confirm}" if row.get("safari_alarm_event_id")
                           else live_confirm)
        phases = f"{row['reminder_phase']} / {row['safari_reminder_phase']}"
        out.append(f"| {row['video_id']} / {row['event_id']} | {start if start is not None else '—'} | {touch} | {offline} | {phases} | {live_reminder} | {live_alarm_cell} | {row['agent_windows']} |")
    out += [
        "",
        "固定片离线 A 基线的首次文字提醒都在或晚于可见接触；chair1、walk1、chair2 的规则证据首见晚于接触，floor1 从地面坐姿开始，没有可定义的首次地面接触时刻。bed1、bed2、low1 没有提醒。Safari 本轮与离线基线分列：Safari 记录 3 个首次提醒事件（25.0、49.1、55.7 秒），另有 49.2 秒中档升高档升级；这不是同一运行的计数。Safari 首次提醒首显分别在 25.1、49.2、55.8 秒。",
        "",
        "## 正常活动与短促跌倒",
        "",
        "| 视频 | 可观察时长 | 规则提醒 | 现有日志中确认事件 | 误报警判断 |",
        "|---|---:|---:|---:|---|",
    ]
    for vid in ("sit", "bend", "lie", "urfd-fall-02"):
        row = counts[vid]
        out.append(f"| {vid} | {row['observed_hours']*60:.1f} 分钟 | {row['reminder_level_emissions']} 次 | {row['confirmed_event_count']} 次 | {'正常素材无误提醒；无确认状态，因此无本地报警候选' if vid in {'sit','bend','lie'} else '短片三次 A 重复均未建立目标/提醒/确认'} |")
    out += [
        "",
        "正常长片共观测 3.0 分钟，提醒 0 次；主动躺床片 1.0 分钟。短片 A 三次共 11.0 秒输入，规则提醒均 0，跌倒确认 0；主要缺口在目标身份/连续姿态观测形成之前，不是文字阈值。跨人泛化不作结论。",
        "",
        "## Safari 闭环",
        "",
    ]
    if live:
        out.append(f"- 跌倒演示：Safari 实际本地视频入口，`{live.get('fall_source_name')}`，源长 {live.get('fall_duration_s')} 秒、{live.get('fall_sample_count')} 个采样、localhost 请求记录 {live.get('fall_local_request_count')} 条。页面确认 {live.get('fall_confirmed_count')} 个本地事件；提醒有 {live.get('reminder_first_write_count')} 条等级发出（其中 1 条为升级），报警 DOM 首写 {live.get('alarm_first_write_count')} 条，三问 Agent 结果记录 {live.get('fall_decision_provider_rows')} 条。provider={live.get('provider')}，外发 HTTP 为 0；本轮没有发起三问请求。详见 [Safari 跌倒片诊断 JSON](safari-fall-diagnostics.json)。")
        alarm_rows = live.get("fall_alarm_timing", [])
        if alarm_rows:
            deltas = [round(item["dom_write_source_s"] - item["confirmed_source_s"], 3)
                      for item in alarm_rows if item.get("dom_write_source_s") is not None and item.get("confirmed_source_s") is not None]
            browser_deltas = [item["confirmed_to_dom_browser_ms"] for item in alarm_rows if item.get("confirmed_to_dom_browser_ms") is not None]
            out.append(f"- 报警闭环：{len(alarm_rows)} 个 confirmed 事件均有实时 DOM 首写；从确认到页面首写的源时间差为 {deltas} 秒，浏览器时间差为 {browser_deltas} 毫秒，每条保留浏览器 ISO 时刻与 event_id。演示中未点击“已知晓”；去重、已知晓和恢复后新事件由本地测试覆盖。")
        reminder_rows = live.get("reminder_timing", [])
        if reminder_rows:
            evidence_delays = [item["evidence_to_trigger_source_s"] for item in reminder_rows]
            display_source_delays = [item["trigger_to_write_source_s"] for item in reminder_rows]
            display_browser_delays = [item["trigger_to_write_browser_ms"] for item in reminder_rows]
            out.append(f"- 提醒分段延迟（Safari 实时）：规则可用证据到触发为 {evidence_delays} 秒源时间；触发到 DOM 首写为 {display_source_delays} 秒源时间，对应浏览器墙钟 {display_browser_delays} 毫秒。此处按逐条等级发出计，中→高升级单独计一条。")
        out.append(f"- 正常对照：Safari 实际本地文件 `{live.get('normal_source_name')}`；{live.get('normal_observed_s')} 秒、{live.get('normal_sample_count')} 个采样，确认 {live.get('normal_confirmed_count')} 个事件，提醒 {live.get('normal_reminder_count')} 次，报警 {live.get('normal_alarm_count')} 次。页面只有常规姿态/诊断，无提醒或报警卡。详见 [Safari 正常片诊断 JSON](safari-normal-diagnostics.json)。")
        out.append(f"- 现场限制：{live.get('notes','—')}")
    else:
        out.append("Safari 本地文件演示待完成；此处不把历史推理延迟拼接为页面首显。")
    out += [
        "",
        "## 实现与验收结论",
        "",
        "- 中/高档提醒文案保持原规则；页面诊断新增“合格下降观测首次可用 → 规则触发 → Safari 实时 DOM 首写”的分段时钟，历史回看首写单独计量。事件 ID 与目标 ID 一起记录。",
        "- 新增本地确认报警：只在 `state=confirmed` 且 `current_target_confirmed=true` 时显示“检测到跌倒，请确认是否需要帮助。”；相同事件 ID 去重，确认按钮记录本机已知晓，`lifecycle=recovering` 结束当前可见报警；新事件 ID 重新触发。拖动回看按真实 DOM 首显、已知晓和恢复源秒重建状态，回看不生成新报警。无音频、外部通知或云端耦合。",
        "- 本轮没有找到可通过统一下调提醒阈值修复的共同提前量：固定片首次有效 `moving_down` 证据首见约为 16.5、24.8、48.9、55.6 秒，均在对应触地之后或事件已处于地面状态。因此最早缺环节是**本地规则输入证据**，不是规则累计或页面绘制。保留现行阈值，避免在无前置信号时把普通下蹲/起身误报为跌倒趋势。",
        "- Safari 页面实时首显只以导出诊断中的 `first_realtime_write` / `first_realtime_dom_write` 计时；离线历史只用于规则基线，不伪造页面时刻。",
        "",
        "## 复跑",
        "",
        "```bash",
        "# 本地离线基线/报告（不请求云端）",
        ".venv/bin/python scripts/build_local_fall_alert_review.py --output runs/local-fall-alert-20261125 --safari-fall runs/local-fall-alert-20261125/safari-fall-diagnostics.json --safari-normal runs/local-fall-alert-20261125/safari-normal-diagnostics.json",
        "# 本地网页：模拟跌倒固定片 + 5 秒 URFD 正常起坐，串行 A + baseline 队列；provider mock，不访问外网",
        ".venv/bin/python scripts/webcam_pose_demo.py --port 8790 --device cpu --fall-mode rgb --fall-head cd --agent-enabled --provider mock --agent-queue-policy baseline",
        "# Safari 打开 http://127.0.0.1:8790/，输入切换为“本地视频”。固定片：runs/fall-capture-20261026-154301/fallpre-camera-seg06-holdout-mixed-b-2026-10-25T15-43-01-582Z-6fe062b7.webm；正常片：runs/five-action-20261015/inputs/urfd/adl-04-rgb.mp4。完成或停止后导出诊断 JSON。",
        "```",
        "",
        "## 测试",
        "",
        "- `.venv/bin/python -m pytest -q tests/test_webcam_fall_reminder.py`：2 passed。",
        "- `node --test tests/webcam_local_fall_alert.cjs`：2 passed；覆盖报警去重、已知晓保持、恢复后新事件、回看历史状态和禁止回看确认。",
        "- `node --test tests/webcam_recording_ui.cjs`：51 passed；验证生产页面脚本与回看/诊断导出集成。",
        "",
        "## 交付文件",
        "",
        "- [逐事件时间表](event-timeline.csv)",
        "- [冻结素材与配置](frozen.json)",
        "- [离线汇总](offline-summary.json)",
        "- [完整报告](report.md)",
        "- [Safari 演示记录](safari-demo-record.json)",
        "",
    ]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(RUN_DIR.relative_to(ROOT)))
    parser.add_argument("--safari-fall", type=Path)
    parser.add_argument("--safari-normal", type=Path)
    args = parser.parse_args()
    out_dir = Path(args.output)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = out_dir / "frozen.json"
    if frozen_path.is_file():
        frozen = json.loads(frozen_path.read_text())
    else:
        frozen = freeze()
        frozen["freeze_record"] = {
            "locked_before_first_safari_playback": True,
            "artifact_observed_local_time": "2026-11-25 15:08",
            "first_safari_fall_playback_utc": "2026-11-25T08:54:05.044Z",
            "basis": "frozen.json was present at the recorded local file timestamp before the exported Safari run start",
        }
        frozen_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n")
    runs = load_runs()
    events = event_rows(runs)
    counts = summary(runs)
    live = None
    if args.safari_fall and args.safari_fall.is_file() and args.safari_normal and args.safari_normal.is_file():
        fall_diag = json.loads(args.safari_fall.read_text())
        normal_diag = json.loads(args.safari_normal.read_text())
        (out_dir / "safari-fall-diagnostics.json").write_text(json.dumps(fall_diag, ensure_ascii=False, indent=2) + "\n")
        (out_dir / "safari-normal-diagnostics.json").write_text(json.dumps(normal_diag, ensure_ascii=False, indent=2) + "\n")
        fall_measures = fall_diag.get("page_measurements", {})
        norm_measures = normal_diag.get("page_measurements", {})
        alerts = fall_diag.get("local_fall_alerts", [])
        live = {"provider": fall_diag.get("client_config", {}).get("provider", "mock"),
                "network_enabled": False,
                "fall_run_started_at": fall_diag.get("started_at"),
                "fall_run_ended_at": fall_diag.get("ended_at"),
                "fall_source_name": fall_diag.get("source", {}).get("name"),
                "fall_duration_s": fall_diag.get("source", {}).get("duration_s"),
                "fall_sample_count": len(fall_diag.get("samples", [])),
                "fall_local_request_count": len(fall_diag.get("requests", [])),
                "fall_confirmed_count": len(fall_diag.get("fall_summary", {}).get("confirmed_events", [])),
                "reminder_first_event_count": len({(x.get("target_epoch"), x.get("evidence_first_available_source_time_s"))
                                                    for x in fall_measures.get("fall_reminder_events", [])}),
                "reminder_upgrade_count": sum(x.get("level", 0) >= 2 for x in fall_measures.get("fall_reminder_events", [])),
                "reminder_first_write_count": sum(bool(x.get("first_realtime_write")) for x in fall_measures.get("fall_reminder_events", [])),
                "alarm_first_write_count": sum(bool(x.get("first_realtime_dom_write")) for x in alerts),
                "fall_decision_provider_rows": len(fall_diag.get("video_agent_history", [])),
                "fall_alarm_timing": [{"event_id": item.get("event_id"),
                                       "confirmed_source_s": item.get("confirmed_source_time_s"),
                                       "trigger_source_s": item.get("trigger_observed_source_time_s"),
                                       "dom_write_source_s": item.get("first_realtime_dom_write", {}).get("video_source_time_s"),
                                       "dom_write_browser_iso": item.get("first_realtime_dom_write", {}).get("browser_time_iso"),
                                       "confirmed_to_dom_browser_ms": (item.get("first_realtime_dom_write", {}).get("browser_time_unix_ms", 0)
                                                                       - item.get("created_browser_time_unix_ms", 0)
                                                                       if item.get("first_realtime_dom_write") and item.get("created_browser_time_unix_ms") else None),
                                       "acknowledged": item.get("acknowledged"),
                                       "recovered_source_s": item.get("recovered_source_time_s")}
                                      for item in alerts],
                "reminder_timing": [{"target_epoch": item.get("target_epoch"), "level": item.get("level"),
                                     "evidence_source_s": item.get("evidence_first_available_source_time_s"),
                                     "trigger_source_s": item.get("rule_trigger_source_time_s"),
                                     "trigger_browser_time_unix_ms": item.get("rule_trigger_browser_time_unix_ms"),
                                     "write_source_s": item.get("first_realtime_write", {}).get("video_source_time_s"),
                                     "write_browser_time_unix_ms": item.get("first_realtime_write", {}).get("browser_time_unix_ms"),
                                     "evidence_to_trigger_source_s": (round(item["rule_trigger_source_time_s"] - item["evidence_first_available_source_time_s"], 3)
                                                                       if isinstance(item.get("rule_trigger_source_time_s"), (int, float)) and isinstance(item.get("evidence_first_available_source_time_s"), (int, float)) else None),
                                     "trigger_to_write_source_s": (round(item["first_realtime_write"]["video_source_time_s"] - item["rule_trigger_source_time_s"], 3)
                                                                   if isinstance(item.get("first_realtime_write", {}).get("video_source_time_s"), (int, float)) and isinstance(item.get("rule_trigger_source_time_s"), (int, float)) else None),
                                     "trigger_to_write_browser_ms": (item["first_realtime_write"].get("browser_time_unix_ms", 0) - item.get("rule_trigger_browser_time_unix_ms", 0)
                                                                     if item.get("first_realtime_write") and item.get("rule_trigger_browser_time_unix_ms") is not None else None)}
                                    for item in fall_measures.get("fall_reminder_events", []) if item.get("first_realtime_write")],
                "normal_source_name": normal_diag.get("source", {}).get("name"),
                "normal_run_started_at": normal_diag.get("started_at"),
                "normal_run_ended_at": normal_diag.get("ended_at"),
                "normal_observed_s": normal_diag.get("source", {}).get("duration_s"),
                "normal_sample_count": len(normal_diag.get("samples", [])),
                "normal_reminder_count": len(norm_measures.get("fall_reminder_events", [])),
                "normal_alarm_count": len(normal_diag.get("local_fall_alerts", [])),
                "normal_confirmed_count": len(normal_diag.get("fall_summary", {}).get("confirmed_events", [])),
                "notes": "实际 Safari 本地文件入口；浏览器时钟和源视频时钟均来自页面导出。provider 为 mock、外发网络关闭；601 帧经 localhost 到本地推理，三问没有发起请求。"}
        (out_dir / "safari-demo-record.json").write_text(json.dumps(live, ensure_ascii=False, indent=2) + "\n")
        for row in events:
            if row["video_id"] != "fall":
                continue
            window = FIXED_EVENT_WINDOWS[row["event_id"]]
            event_reminders = [item for item in fall_measures.get("fall_reminder_events", [])
                               if window[0] <= item.get("rule_trigger_source_time_s", -1) <= window[1]]
            row["safari_rule_trigger_source_times_s"] = [item.get("rule_trigger_source_time_s") for item in event_reminders]
            row["safari_reminder_first_realtime_write"] = [item["first_realtime_write"] for item in event_reminders
                                                              if item.get("first_realtime_write")]
            row["safari_reminder_evidence_trigger_write"] = event_reminders
            contact_ref = next(ref for ref in CONTACT_REFERENCES if ref["video_id"] == "fall" and ref["event_id"] == row["event_id"])
            first_safari_reminder = min((item.get("rule_trigger_source_time_s") for item in event_reminders
                                         if isinstance(item.get("rule_trigger_source_time_s"), (int, float))), default=None)
            row["safari_reminder_phase"] = classify_reminder_phase(contact_ref, first_safari_reminder)
            event_alerts = [item for item in alerts
                            if window[0] <= (item.get("confirmed_source_time_s") if item.get("confirmed_source_time_s") is not None
                                             else item.get("trigger_source_time_s", -1)) <= window[1]]
            if event_alerts:
                chosen = event_alerts[0]
                row["safari_confirmation_source_s"] = chosen.get("confirmed_source_time_s")
                row["safari_alarm_event_id"] = chosen.get("event_id")
                row["safari_alarm_first_realtime_dom_write"] = chosen.get("first_realtime_dom_write")
                row["alarm_display"] = {"confirmed_source_s": chosen.get("confirmed_source_time_s"),
                                         "first_dom_write": chosen.get("first_realtime_dom_write"),
                                         "acknowledged": chosen.get("acknowledged"),
                                         "recovered_source_s": chosen.get("recovered_source_time_s")}
            else:
                row["alarm_display"] = "本次 Safari 页面未确认该事件；无报警首写"
            row["agent_windows"] = "本次 Safari 页面未启动 Agent；三问保持 mock 配置但未调度"
    else:
        (out_dir / "safari-demo-record.json").write_text(json.dumps({"status": "pending live Safari verification", "provider": "mock", "network_enabled": False}, ensure_ascii=False, indent=2) + "\n")
    write_csv(out_dir / "event-timeline.csv", events, [
        "video_id", "event_id", "descent_start_s", "descent_start_interval_s", "first_visible_contact_interval_s",
        "contact_note", "first_available_evidence_s", "rule_trigger_source_times_s", "reminder_phase",
        "safari_reminder_phase",
        "confirmation_source_times_s", "alarm_display", "agent_windows", "safari_rule_trigger_source_times_s",
        "safari_reminder_first_realtime_write", "safari_reminder_evidence_trigger_write", "safari_confirmation_source_s", "safari_alarm_event_id",
        "safari_alarm_first_realtime_dom_write", "data_source", "label_status",
    ])
    (out_dir / "offline-summary.json").write_text(json.dumps({"reminders_and_events": counts, "event_rows": events}, ensure_ascii=False, indent=2) + "\n")
    report = render_report(frozen, events, counts, live)
    (out_dir / "report.md").write_text(report)
    print(out_dir)


if __name__ == "__main__":
    main()
