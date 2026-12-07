"""A local cue for visible weight transfer during a rise at a designated bedside."""
from math import dist

from .webcam_fall_geometry import pose_geometry
from .webcam_rgb_fall import _angle


class BedsideStepCue:
    def __init__(self):
        self.epoch = self.last_t = None
        self.clear()

    def clear(self):
        self.seat = self.ready_at = self.standing = self.warned_at = None
        self.risen = False

    def update(self, t, persons, observation, width, height, stable, fall_state):
        target = observation.get('selection', {})
        epoch = target.get('target_epoch')
        person = persons[0] if (len(persons) == 1 and observation.get('source') == 'raw'
                                and target.get('raw_index') == 0 and epoch is not None) else None
        geom = pose_geometry(person, person['box'], width, height) if person and stable is True else None
        if epoch != self.epoch or self.last_t is None or not 0 < t-self.last_t <= .55:
            self.clear()
        self.epoch, self.last_t = epoch, t
        out = dict(state='unavailable', target_epoch=epoch, triggered=False, cue_time_s=None)
        if not geom or len(geom['feet']) != 2 or fall_state != 'normal':
            self.clear()
            return out

        hip, shoulder, feet = geom['hip'], geom['shoulder'], geom['feet']
        out['state'] = 'observing'
        if self.seat:
            origin, scale = self.seat, self.seat['length']
            foot_motion = max(dist(a,b) for a,b in zip(feet, origin['feet'])) / scale
            if foot_motion > .12 or (self.ready_at is not None and t-self.ready_at > 2):
                self.clear()

        if self.seat and self.ready_at is not None:
            origin, scale = self.seat, self.seat['length']
            ascent = (origin['hip'][1]-hip[1]) / scale
            if ascent >= .12:
                self.risen = True
                p = person['keypoints']
                upright = geom['tilt'] <= 22 and all(_angle(p[h],p[k],p[a]) >= 155
                                                     for h,k,a in ((11,13,15),(12,14,16)))
                if upright:
                    if self.standing is None or dist(self.standing[1], hip) > .08*scale:
                        self.standing = t, hip
                    if t-self.standing[0] >= .45:
                        self.clear()
                        out['state'] = 'stood_still'
                        return out
                else:
                    self.standing = None
                # Movement toward the middle of the feet is a normal part of rising.
                # Require both hips and shoulders to travel toward the same outer foot.
                mid = sum(a[0] for a in feet)/2
                span = abs(feet[0][0]-feet[1][0])
                side = 1 if hip[0] >= mid else -1
                shift = min(side*(p[0]-origin[k][0]) for k,p in (('hip', hip),('shoulder', shoulder)))
                toward_foot = span >= .28*scale and side*(hip[0]-mid) >= .28*span and shift >= .16*scale
                if toward_foot and self.warned_at is None:
                    self.warned_at = t
                    out['triggered'] = True
                out.update(state='rising', cue_time_s=self.warned_at)
                return out
            if self.risen and geom['seated']:
                self.clear()

        if geom['seated'] and not geom['low_support']:
            if self.seat is None or dist(hip,self.seat['hip']) > .08*self.seat['length']:
                self.clear()
                self.seat = dict(geom, t=t)
            if t-self.seat['t'] >= .45:
                self.ready_at = t
                out['state'] = 'seated_ready'
        elif self.ready_at is None:
            self.clear()
        return out
