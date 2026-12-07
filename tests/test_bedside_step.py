from copy import deepcopy

import pytest

from fallpre.care_loop import CareLoop
from fallpre.event_store import EventStore
from fallpre.state_store import StateStore
from fallpre.weekly.webcam_bedside_step import BedsideStepCue


def person(up=0, shift=0, foot=0):
    pts = [[300, 100, .95] for _ in range(17)]
    for i, side in enumerate((-1, 1)):
        pts[5+i] = [300+9*side+shift, 130-up, .95]
        pts[11+i] = [300+9*side+shift, 210-up, .95]
        pts[13+i] = [300+45*side, 220, .95]
        pts[15+i] = [300+40*side+(foot if i else 0), 310, .95]
    return dict(box=[215, 40, 390, 330], keypoints=pts)


def feed(detector, t, body=None, *, epoch=1, stable=True, state='normal'):
    observation = dict(source='raw', selection=dict(raw_index=0, target_epoch=epoch))
    return detector.update(t, [body or person()], observation, 640, 480, stable, state)


def sit(detector):
    for t in (0, .25, .50):
        result = feed(detector, t)
    assert result['state'] == 'seated_ready'


def test_weight_transfer_precedes_first_moving_foot_and_emits_one_care_receipt(tmp_path):
    detector = BedsideStepCue()
    sit(detector)
    assert not feed(detector, .75, person(up=12, shift=4))['triggered']
    cue = feed(detector, 1., person(up=21, shift=27))
    assert cue['triggered'] and cue['cue_time_s'] == 1.
    held = feed(detector, 1.25, person(up=24, shift=28))
    assert not held['triggered'] and held['cue_time_s'] == 1.
    assert feed(detector, 1.5, person(up=26, shift=29, foot=18))['cue_time_s'] is None

    path = tmp_path/'care.sqlite3'
    with EventStore(path) as events:
        actions = StateStore(str(path))
        loop = CareLoop(events, actions)
        try:
            frame = dict(source_time=1., fall_mode='pose', persons=[person(up=21, shift=27)],
                         quality=dict(camera_stable=True), action=dict(label='unknown'),
                         fall=dict(state='normal'), bedside_step=cue)
            for _ in range(2):
                loop.observe_live('session', 'stream', deepcopy(frame))
            episodes = loop.webcam_history('session', 'stream')
            assert len(episodes) == 1
            assert [r['reason'] for r in episodes[0]['actions']] == ['bedside_step']
        finally:
            loop.close()
            actions.close()


@pytest.mark.parametrize('change', ['centered', 'moved_foot', 'lost_ankle', 'gap', 'target', 'camera', 'fall'])
def test_gates_before_emitting(change):
    d = BedsideStepCue()
    sit(d)
    body = person(up=22, shift=0 if change=='centered' else 27, foot=20 if change=='moved_foot' else 0)
    if change=='lost_ankle':
        body['keypoints'][16][2] = .1
    out = feed(d, 1.5 if change=='gap' else .8, body, epoch=2 if change=='target' else 1,
               stable=change!='camera', state='suspected' if change=='fall' else 'normal')
    assert not out['triggered'] and out['cue_time_s'] is None


def test_stable_stand_then_shift_does_not_warn():
    d = BedsideStepCue()
    sit(d)
    standing = person(up=38)
    for i, side in enumerate((-1,1)):
        standing['keypoints'][13+i] = [300+25*side,240,.95]
    for t in (.8, 1.05, 1.3):
        out = feed(d,t,standing)
    assert out['state'] == 'stood_still'
    assert not feed(d,1.55,person(up=40,shift=30))['triggered']


def test_distinct_rise_requires_a_new_settled_seat():
    detector = BedsideStepCue()
    sit(detector)
    assert feed(detector, .8, person(up=22, shift=28))['triggered']
    feed(detector, 1., person())
    assert not feed(detector, 1.15, person(up=22, shift=28))['triggered']
    for t in (1.4, 1.65, 1.9):
        feed(detector, t)
    assert feed(detector, 2.2, person(up=22, shift=28))['triggered']
