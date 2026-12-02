import threading
import time

from fallpre.weekly.rgb_detection_scheduler import (BoundedRgbTaskQueue, RgbFrequencyPolicy,
                                                    RgbReferencePolicy)


def candidate(source_time, target="same"):
    return {"source_time_s": source_time, "frame_index": round(source_time * 10),
            "target_epoch": target, "image": object()}


def wait_for(predicate, timeout=1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.002)
    assert predicate()


def test_slow_result_keeps_origin_and_newest_pending_frame_only():
    entered, release = threading.Event(), threading.Event()

    def infer(image):
        entered.set()
        assert release.wait(1)
        return {"frame_marker": id(image)}

    queue = BoundedRgbTaskQueue(infer, clock=time.monotonic)
    try:
        first = candidate(1.0)
        queue.offer(first)
        assert entered.wait(1)
        queue.offer(candidate(1.3))
        queue.offer(candidate(1.6))
        release.set()
        wait_for(lambda: queue._future is not None and queue._future.done())
        result = queue.poll(current_target_epoch="same")
        assert result[0][0]["source_time_s"] == 1.0
        assert result[0][0]["result_source_time_s"] == 1.0
        assert [row["drop_reason"] for row in queue.tasks if row["status"] == "dropped"] == [
            "superseded_by_newest_due_frame"]
        remaining = queue.drain(current_target_epoch="same")
        assert [row[0]["source_time_s"] for row in remaining] == [1.6]
    finally:
        release.set()
        queue.close()


def test_late_result_is_dropped_after_target_switch():
    entered, release = threading.Event(), threading.Event()

    def infer(_image):
        entered.set()
        assert release.wait(1)
        return {"detections": []}

    queue = BoundedRgbTaskQueue(infer, clock=time.monotonic)
    try:
        queue.offer(candidate(2.0, "old"))
        assert entered.wait(1)
        release.set()
        wait_for(lambda: queue._future is not None and queue._future.done())
        assert queue.poll(current_target_epoch="new") == []
        assert queue.tasks[-1]["drop_reason"] == "target_epoch_changed_before_adoption"
        assert queue.tasks[-1]["result_source_time_s"] == 2.0
    finally:
        release.set()
        queue.close()


def test_periodic_rgb_continues_through_short_pose_occlusion():
    policy = RgbFrequencyPolicy("C")
    for stamp, fall in ((0.0, {"state": "normal", "target_epoch": "a", "observed": True}),
                        (.1, {"state": "unobservable", "target_epoch": "a", "observed": False}),
                        (.2, {"state": "normal", "target_epoch": "a", "observed": True})):
        policy.observe_pose(stamp, fall)
        due, _ = policy.due(stamp)
        if stamp == 0:
            assert due
            policy.selected(stamp)
    policy.observe_pose(.3, {"state": "unobservable", "target_epoch": "a", "observed": False})
    assert policy.due(.3)[0]
    policy.selected(.3)
    policy.observe_pose(.6, {"state": "normal", "target_epoch": "a", "observed": True})
    assert policy.due(.6)[0]


def test_completed_rgb_result_is_returned_once_when_pose_keeps_advancing():
    queue = BoundedRgbTaskQueue(lambda image: {"same": id(image)}, clock=time.monotonic)
    try:
        queue.offer(candidate(3.0))
        wait_for(lambda: queue._future is not None and queue._future.done())
        first = queue.poll(current_target_epoch="same")
        assert len(first) == 1
        cached = first[0][1]
        pose_frames_reading_cache = [cached for _ in range(4)]
        assert all(item is cached for item in pose_frames_reading_cache)
        assert queue.poll(current_target_epoch="same") == []
    finally:
        queue.close()


def test_adaptive_boost_requires_same_target_twice_and_exits_after_clear():
    policy = RgbFrequencyPolicy("C")
    normal = {"state": "normal", "observed": True, "target_epoch": "a"}
    suspect = {"state": "suspected", "observed": True, "target_epoch": "a", "candidate_since_s": 1.0}
    assert not policy.observe_pose(0.0, normal)["boosted"]
    assert policy.due(0.0)[0]
    policy.selected(0.0)
    assert not policy.observe_pose(.1, suspect)["boosted"]
    assert policy.observe_pose(.2, suspect)["boosted"]
    assert policy.due(.4) == (True, "boost_periodic")
    policy.selected(.4)
    policy.observe_pose(.5, normal)
    policy.observe_pose(1.0, normal)
    assert not policy.observe_pose(1.1, normal)["boosted"]


def test_reference_rebuild_separates_pose_identity_from_rgb_reference_and_resets_on_target_change():
    policy = RgbReferencePolicy()
    state = policy.observe_pose(0.0, target_epoch="pose-1", support_candidate=True,
                                camera_stable=True, reference_epoch=None,
                                reference_available=False)
    assert state["boosted"]  # A pose identity is enough to start building an RGB reference.
    assert policy.due(0.0)[0]
    policy.selected(0.0)
    state = policy.observe_pose(.1, target_epoch="pose-1", support_candidate=True,
                                camera_stable=True, reference_epoch=None,
                                reference_available=False)
    assert state["boosted"]
    state = policy.observe_pose(.2, target_epoch="pose-1", support_candidate=False,
                                camera_stable=True, reference_epoch="pose-1",
                                reference_available=True)
    assert not state["boosted"]
    assert state["exit_reason"] == "reference_established"
    # The old person's matching reference must not suppress the new person's burst.
    state = policy.observe_pose(.3, target_epoch="pose-2", support_candidate=True,
                                camera_stable=True, reference_epoch="pose-1",
                                reference_available=True)
    assert state["boosted"]
    assert state["target_epoch"] == "pose-2"
    switching = RgbReferencePolicy()
    switching.observe_pose(0.0, target_epoch="pose-1", support_candidate=True,
                           camera_stable=True, reference_epoch=None, reference_available=False)
    state = switching.observe_pose(.1, target_epoch="pose-2", support_candidate=True,
                                   camera_stable=True, reference_epoch="pose-1",
                                   reference_available=True)
    assert state["boosted"] and state["target_epoch"] == "pose-2"
    assert any(row.get("reason") == "target_changed"
               for row in switching.export()["burst_events"])


def test_reference_rebuild_max_duration_cools_down_but_periodic_scans_continue():
    policy = RgbReferencePolicy(max_burst_s=.8, retry_cooldown_s=2.0)
    for tick in range(29):
        t = round(tick / 10, 1)
        state = policy.observe_pose(t, target_epoch="pose-1", support_candidate=True,
                                    camera_stable=True, reference_epoch=None,
                                    reference_available=False)
        due, reason = policy.due(t)
        if due:
            policy.selected(t)
        if t == .8:
            assert state["exit_reason"] == "max_burst_elapsed"
            assert not state["boosted"]
        if 1.0 <= t < 2.8:
            assert not state["boosted"]
        if t == 2.8:
            assert state["boost_entered"]
            assert state["boosted"]
        if t == 1.2:
            assert due and reason == "normal_periodic"
