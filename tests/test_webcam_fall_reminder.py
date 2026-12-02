from fallpre.weekly.webcam_fall_reminder import LiveFallReminder


def test_reminder_emits_once_per_level_and_yields_to_confirmed_alarm():
    reminder = LiveFallReminder()
    target = dict(target_epoch=3, observed=True, state="normal")
    motion = dict(moving_down=True, supported=False, posture_abnormal=False)

    def update(t, fall=target, observation=motion):
        return reminder.update(t, fall, observation, camera_stable=True)

    assert update(0.0)["emitted"] is None
    assert update(0.1)["emitted"] is None
    assert update(0.2)["emitted"]["level"] == 1
    abnormal = {**motion, "posture_abnormal": True}
    assert update(0.3, observation=abnormal)["emitted"]["level"] == 2
    assert update(0.4, observation=abnormal)["emitted"] is None
    confirmed = {**target, "state": "confirmed", "current_target_confirmed": True}
    assert update(0.5, fall=confirmed, observation=abnormal)["active"] is None


def test_support_target_changes_and_visibility_gaps_break_descent():
    reminder = LiveFallReminder()
    motion = dict(moving_down=True, supported=False, posture_abnormal=False)

    def update(t, target, supported=False, stable=True):
        return reminder.update(t, dict(target_epoch=target, observed=True), {**motion, "supported": supported},
                               camera_stable=stable)

    for t in (0, 0.1, 0.2, 0.3):
        assert update(t, 3, supported=True)["level"] == 0
    assert update(0.4, 3)["level"] == 0
    assert update(0.5, 4)["level"] == 0
    assert update(0.6, 4, stable=False)["level"] == 0
    assert update(0.7, 4)["level"] == 0
    assert update(1.1, 4)["level"] == 0
    assert update(1.3, 4)["emitted"]["level"] == 1
