"""Bounded RGB detector scheduling for a live pose stream.

The default product path remains serial. This module is an opt-in scheduling
primitive for experiments and future camera integration. It runs at most one
RGB task and retains at most the newest due frame while that task is running.
Every result keeps the source timestamp of the frame that produced it.
"""
from __future__ import annotations

import math
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from typing import Callable


class RgbFrequencyPolicy:
    """Causal fixed-rate (B) or pose-triggered burst (C) RGB schedule."""

    def __init__(self, strategy: str, *, normal_interval_s: float = .30,
                 burst_interval_s: float = .20, suspected_observations: int = 2,
                 clear_s: float = .60, max_burst_s: float = 3.0):
        if strategy not in {"B", "C"}:
            raise ValueError("RGB frequency strategy must be B or C")
        values = (normal_interval_s, burst_interval_s, clear_s, max_burst_s)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("RGB scheduling intervals must be finite and positive")
        if burst_interval_s > normal_interval_s or suspected_observations < 2:
            raise ValueError("Burst rate must be faster and require at least two observations")
        self.strategy = strategy
        self.normal_interval_s = normal_interval_s
        self.burst_interval_s = burst_interval_s
        self.suspected_observations = suspected_observations
        self.clear_s = clear_s
        self.max_burst_s = max_burst_s
        self._last_source_s: float | None = None
        self._last_target: object = None
        self._suspect_target: object = None
        self._suspect_count = 0
        self._burst_target: object = None
        self._burst_started_s: float | None = None
        self._clear_started_s: float | None = None
        self._last_rgb_source_s: float | None = None

    @property
    def boosted(self) -> bool:
        return self._burst_started_s is not None

    def observe_pose(self, source_time_s: float, fall: dict | None) -> dict:
        """Update C only from a pose observation already available at this time."""
        if not math.isfinite(source_time_s) or source_time_s < 0:
            raise ValueError("Pose source time must be finite and nonnegative")
        if self._last_source_s is not None and source_time_s <= self._last_source_s:
            raise ValueError("Pose source times must strictly increase")
        fall = fall if isinstance(fall, dict) else {}
        target = fall.get("target_epoch")
        suspected = (fall.get("state") == "suspected" and fall.get("observed") is True
                     and target is not None and fall.get("candidate_since_s") is not None)
        target_changed = self._last_target is not None and target is not None and target != self._last_target
        if target_changed:
            self._suspect_target, self._suspect_count = None, 0
            if self.boosted:
                self._burst_started_s = self._clear_started_s = None
                self._burst_target = None

        if suspected:
            if target == self._suspect_target and self._last_source_s is not None \
                    and source_time_s - self._last_source_s <= .25 + 1e-9:
                self._suspect_count += 1
            else:
                self._suspect_target, self._suspect_count = target, 1
            if self.strategy == "C" and not self.boosted and self._suspect_count >= self.suspected_observations:
                self._burst_target = target
                self._burst_started_s = source_time_s
                self._clear_started_s = None
        else:
            self._suspect_target, self._suspect_count = None, 0

        exit_reason = None
        if self.boosted:
            if target is not None and target != self._burst_target:
                exit_reason = "target_changed"
            elif source_time_s - self._burst_started_s >= self.max_burst_s - 1e-9:
                exit_reason = "max_burst_elapsed"
            elif suspected and target == self._burst_target:
                self._clear_started_s = None
            else:
                if self._clear_started_s is None:
                    self._clear_started_s = source_time_s
                elif source_time_s - self._clear_started_s >= self.clear_s - 1e-9:
                    exit_reason = "pose_evidence_clear"
            if exit_reason:
                self._burst_started_s = self._clear_started_s = None
                self._burst_target = None

        self._last_source_s, self._last_target = source_time_s, target
        interval = self.burst_interval_s if self.boosted else self.normal_interval_s
        return {"source_time_s": source_time_s, "target_epoch": target,
                "pose_suspected": suspected, "suspected_run": self._suspect_count,
                "boosted": self.boosted, "interval_s": interval,
                "exit_reason": exit_reason}

    def due(self, source_time_s: float) -> tuple[bool, str]:
        if self._last_rgb_source_s is None:
            return True, "initial_periodic"
        interval = self.burst_interval_s if self.boosted else self.normal_interval_s
        if source_time_s - self._last_rgb_source_s >= interval - 1e-9:
            return True, "boost_periodic" if self.boosted else "normal_periodic"
        return False, "interval_not_due"

    def selected(self, source_time_s: float) -> None:
        if self._last_rgb_source_s is not None and source_time_s <= self._last_rgb_source_s:
            raise ValueError("Selected RGB source times must strictly increase")
        self._last_rgb_source_s = source_time_s


class RgbReferencePolicy:
    """Fixed-rate RGB scan with a bounded burst while a pose target lacks a reference.

    The caller supplies only state already available at ``source_time_s``. Pose
    target identity is deliberately independent of RGB reference identity, so a
    missing RGB reference can trigger its own reconstruction attempt.
    """

    def __init__(self, *, normal_interval_s: float = .30,
                 rebuild_interval_s: float = .20, max_burst_s: float = .80,
                 retry_cooldown_s: float = 2.0):
        values = (normal_interval_s, rebuild_interval_s, max_burst_s, retry_cooldown_s)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("RGB reference scheduling intervals must be finite and positive")
        if rebuild_interval_s >= normal_interval_s:
            raise ValueError("Reference rebuild interval must be faster than normal interval")
        self.normal_interval_s = normal_interval_s
        self.rebuild_interval_s = rebuild_interval_s
        self.max_burst_s = max_burst_s
        self.retry_cooldown_s = retry_cooldown_s
        self._last_source_s: float | None = None
        self._last_rgb_source_s: float | None = None
        self._last_target: object = None
        self._burst_target: object = None
        self._burst_started_s: float | None = None
        self._retry_target: object = None
        self._retry_after_s: float | None = None
        self._burst_number = 0
        self._active_burst_calls = 0
        self._boosted_calls = 0
        self._events: list[dict] = []

    @property
    def boosted(self) -> bool:
        return self._burst_started_s is not None

    def observe_pose(self, source_time_s: float, *, target_epoch,
                     support_candidate: bool, camera_stable: bool,
                     reference_epoch=None, reference_available: bool = False) -> dict:
        """Update from the latest pose and tracker state before scheduling this frame."""
        if not math.isfinite(source_time_s) or source_time_s < 0:
            raise ValueError("Pose source time must be finite and nonnegative")
        if self._last_source_s is not None and source_time_s <= self._last_source_s:
            raise ValueError("Pose source times must strictly increase")

        target_changed = (self._last_source_s is not None and target_epoch != self._last_target)
        if target_changed:
            self._end_burst(source_time_s, "target_changed")
            # Retry limits belong to one pose identity and must never leak to a
            # newly selected person.
            self._retry_target = None
            self._retry_after_s = None

        matching_reference = bool(reference_available and target_epoch is not None
                                  and reference_epoch == target_epoch)
        eligible = bool(camera_stable is True and support_candidate is True
                        and target_epoch is not None and not matching_reference)
        exit_reason = None
        if self.boosted:
            if target_epoch != self._burst_target:
                exit_reason = "target_changed"
            elif camera_stable is not True:
                exit_reason = "quality_dropped"
            elif matching_reference:
                exit_reason = "reference_established"
            elif not support_candidate:
                exit_reason = "support_candidate_missing"
            elif source_time_s - self._burst_started_s >= self.max_burst_s - 1e-9:
                exit_reason = "max_burst_elapsed"
            if exit_reason:
                self._end_burst(source_time_s, exit_reason)
                if exit_reason == "max_burst_elapsed":
                    self._retry_target = target_epoch
                    self._retry_after_s = source_time_s + self.retry_cooldown_s

        entered = False
        if (not self.boosted and eligible
                and not (self._retry_target == target_epoch and self._retry_after_s is not None
                         and source_time_s < self._retry_after_s - 1e-9)):
            self._burst_number += 1
            self._burst_target = target_epoch
            self._burst_started_s = source_time_s
            self._active_burst_calls = 0
            self._events.append({"kind": "burst_started", "burst": self._burst_number,
                                 "source_time_s": source_time_s, "target_epoch": target_epoch})
            entered = True
            if self._retry_target == target_epoch:
                self._retry_target = None
                self._retry_after_s = None

        self._last_source_s, self._last_target = source_time_s, target_epoch
        return {"source_time_s": source_time_s, "target_epoch": target_epoch,
                "support_candidate": bool(support_candidate), "camera_stable": camera_stable,
                "reference_available": bool(reference_available),
                "reference_epoch": reference_epoch, "matching_reference": matching_reference,
                "eligible": eligible, "boosted": self.boosted,
                "boost_entered": entered, "exit_reason": exit_reason,
                "interval_s": self.rebuild_interval_s if self.boosted else self.normal_interval_s,
                "burst_number": self._burst_number,
                "retry_after_s": self._retry_after_s}

    def due(self, source_time_s: float) -> tuple[bool, str]:
        if self._last_rgb_source_s is None:
            return True, "initial_periodic"
        interval = self.rebuild_interval_s if self.boosted else self.normal_interval_s
        if source_time_s - self._last_rgb_source_s >= interval - 1e-9:
            return True, "reference_rebuild_burst" if self.boosted else "normal_periodic"
        return False, "interval_not_due"

    def selected(self, source_time_s: float) -> None:
        if self._last_rgb_source_s is not None and source_time_s <= self._last_rgb_source_s:
            raise ValueError("Selected RGB source times must strictly increase")
        self._last_rgb_source_s = source_time_s
        if self.boosted:
            self._active_burst_calls += 1
            self._boosted_calls += 1

    def _end_burst(self, source_time_s: float, reason: str) -> None:
        if self._burst_started_s is None:
            return
        self._events.append({"kind": "burst_ended", "burst": self._burst_number,
                             "source_time_s": source_time_s, "target_epoch": self._burst_target,
                             "duration_s": max(0., source_time_s - self._burst_started_s),
                             "rgb_calls": self._active_burst_calls, "reason": reason})
        self._burst_started_s = None
        self._burst_target = None
        self._active_burst_calls = 0

    def close(self, source_time_s: float) -> None:
        """Close an open burst when the source stream ends."""
        self._end_burst(source_time_s, "stream_ended")

    def export(self) -> dict:
        intervals = [row for row in self._events if row["kind"] == "burst_ended"]
        return {"normal_interval_s": self.normal_interval_s,
                "rebuild_interval_s": self.rebuild_interval_s,
                "max_burst_s": self.max_burst_s,
                "retry_cooldown_s": self.retry_cooldown_s,
                "boosted_rgb_calls": self._boosted_calls,
                "burst_count": self._burst_number,
                "boosted_source_seconds": sum(row["duration_s"] for row in intervals),
                "burst_events": deepcopy(self._events)}


class BoundedRgbTaskQueue:
    """One active detector call plus one replaceable newest pending frame."""

    def __init__(self, infer: Callable, *, clock: Callable[[], float], executor=None):
        self.infer = infer
        self.clock = clock
        self.executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="rgb-detect")
        self._owns_executor = executor is None
        self._future: Future | None = None
        self._active: dict | None = None
        self._pending: dict | None = None
        self.tasks: list[dict] = []
        self._closed = False

    def _begin(self, task: dict) -> None:
        def invoke():
            task["started_elapsed_s"] = self.clock()
            try:
                return self.infer(task["image"])
            finally:
                task["completed_elapsed_s"] = self.clock()

        task["status"] = "running"
        self._active = task
        self._future = self.executor.submit(invoke)

    def offer(self, candidate: dict) -> dict:
        if self._closed:
            raise RuntimeError("RGB task queue is closed")
        task = dict(candidate)
        task.update(task_id=uuid.uuid4().hex, enqueued_elapsed_s=self.clock(),
                    started_elapsed_s=None, completed_elapsed_s=None,
                    adopted_elapsed_s=None, status="queued", drop_reason=None)
        if self._future is None:
            self._begin(task)
        elif self._pending is None:
            self._pending = task
        else:
            old = self._pending
            old.update(status="dropped", drop_reason="superseded_by_newest_due_frame",
                       completed_elapsed_s=self.clock())
            self.tasks.append(self._public(old))
            self._pending = task
        return task

    @staticmethod
    def _public(task: dict) -> dict:
        private = {"image", "pose_person", "result"}
        return {key: deepcopy(value) for key, value in task.items() if key not in private}

    def poll(self, *, current_target_epoch=None) -> list[tuple[dict, dict]]:
        """Return each completion once; dispatch newest pending work afterwards.

        Returned task objects retain private in-process frame context for the
        caller. Persist only ``queue.tasks`` or ``_public(task)`` metadata.
        """
        completed = []
        if self._future is not None and self._future.done():
            task, future = self._active, self._future
            try:
                result = future.result()
            except Exception as exc:
                task.update(status="failed", drop_reason=type(exc).__name__)
            else:
                task["result"] = result
                task["rgb_ms"] = result.get("inference_ms") if isinstance(result, dict) else None
                task["result_source_time_s"] = task["source_time_s"]
                task["result_age_s"] = max(0., task["completed_elapsed_s"] - task["source_time_s"])
                target = task.get("target_epoch")
                if target is not None and current_target_epoch is not None and target != current_target_epoch:
                    task.update(status="dropped", drop_reason="target_epoch_changed_before_adoption")
                else:
                    task.update(status="adopted", adopted_elapsed_s=self.clock(),
                                adoption_reason="source_target_current_at_consume")
                    completed.append((task, result))
            self.tasks.append(self._public(task))
            self._future = self._active = None

        if self._future is None and self._pending is not None:
            pending, self._pending = self._pending, None
            target = pending.get("target_epoch")
            if target is not None and current_target_epoch is not None and target != current_target_epoch:
                pending.update(status="dropped", drop_reason="target_epoch_changed_while_queued",
                               completed_elapsed_s=self.clock())
                self.tasks.append(self._public(pending))
            else:
                self._begin(pending)
        return completed

    @property
    def busy(self) -> bool:
        return self._future is not None

    @property
    def active_task(self) -> dict | None:
        return self._active

    @property
    def pending(self) -> bool:
        return self._pending is not None

    def drain(self, *, current_target_epoch=None, sleep_s: float = .002) -> list[tuple[dict, dict]]:
        outputs = []
        while self._future is not None or self._pending is not None:
            outputs.extend(self.poll(current_target_epoch=current_target_epoch))
            if self._future is not None:
                time.sleep(sleep_s)
        outputs.extend(self.poll(current_target_epoch=current_target_epoch))
        return outputs

    def close(self) -> None:
        self._closed = True
        if self._owns_executor:
            self.executor.shutdown(wait=True, cancel_futures=False)
