"""Current, same-subject hip descent and increasing torso tilt for simulated care."""
from collections import deque
from statistics import median

from .webcam_fall_geometry import pose_geometry


class TiltedDescentCue:
    def __init__(self):
        self.rows = deque()
        self.epoch = None

    def update(self, t, persons, action, stable, width, height):
        epoch = action.get('selection', {}).get('target_epoch')
        cue = dict(name='rapid_hip_descent_with_increasing_torso_tilt', status='unavailable',
                   observed_at=t, support_window_s=None)
        if self.epoch != epoch or (self.rows and not 0 < t-self.rows[-1][0] <= .35):
            self.rows.clear()
        self.epoch = epoch
        person = persons[0] if len(persons) == 1 and action.get('target_index') == 0 else None
        geom = pose_geometry(person, person['box'], width, height) if stable and epoch is not None and person else None
        if not geom or not all(
            confidence >= .6 and 0 <= x < width and 0 <= y < height
            for x, y, confidence in (person['keypoints'][i] for i in (5, 6, 11, 12, 13, 14, 15, 16))
        ):
            self.rows.clear()
            return cue
        self.rows.append((t, geom['hip'][1], geom['length'], geom['tilt']))
        while self.rows and t-self.rows[0][0] > .25 + 1e-9:
            self.rows.popleft()
        start, hip, _, tilt = self.rows[0]
        if len(self.rows) < 3 or t-start < .2-1e-9:
            return cue
        rate = (geom['hip'][1]-hip) / median(r[2] for r in self.rows) / (t-start)
        cue['status'] = 'not_established'
        if rate >= .8 and geom['tilt'] >= 45 and geom['tilt']-tilt >= 15:
            cue.update(status='candidate', support_window_s=[start, t])
        return cue
