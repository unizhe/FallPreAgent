"""Text reminders from consecutive source-time observations of the RGB target."""

REMINDER_TEXT = {
    1: "观察到您可能有跌倒趋势，请稍加注意。",
    2: "请注意跌倒。",
}


class LiveFallReminder:
    def __init__(self):
        self._target = None
        self._last_t = None
        self._since = None
        self._quiet_since = None
        self._highest = 0
        self._event = None

    def update(self, t, fall, observation, *, camera_stable):
        target = fall.get("target_epoch")
        if target != self._target:
            self._highest = 0
            self._event = None
            self._target = target
            self._since = self._quiet_since = None
        if self._last_t is not None and t - self._last_t > 0.35 + 1e-9:
            self._since = self._quiet_since = None
            self._event = None
        self._last_t = t

        confirmed = fall.get("state") == "confirmed" and fall.get("current_target_confirmed") is True
        observed = camera_stable and target is not None and fall.get("observed") is True and bool(observation)
        descending = observed and observation["moving_down"] and not observation["supported"]
        if confirmed:
            self._event = None
            self._since = self._quiet_since = None
            return {"level": 0, "active": None, "emitted": None}
        if not descending:
            if not observed:
                self._event = None
            self._since = None
            self._quiet_since = (t if self._quiet_since is None else self._quiet_since) if observed else None
            if self._quiet_since is not None and t - self._quiet_since >= 0.8 - 1e-9:
                self._highest = 0
                self._event = None
            return {"level": 0, "active": self._event if observed else None, "emitted": None}

        self._quiet_since = None
        if self._since is None:
            self._since = t
        duration = t - self._since
        level = 0
        if duration >= 0.2 - 1e-9:
            level = 2 if duration >= 0.3 - 1e-9 and observation["posture_abnormal"] else 1
        emitted = None
        if level > self._highest:
            self._highest = level
            emitted = self._event = {
                "level": level, "text": REMINDER_TEXT[level], "source_time_s": t,
                "target_epoch": target, "descent_observed_since_s": self._since,
            }
        return {"level": level, "active": self._event, "emitted": emitted}
