import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path

from fallpre.care_loop import CareLoop
from fallpre.event_store import EventStore
from fallpre.state_store import StateStore


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        store = self.stack.enter_context(EventStore(directory/'events.sqlite'))
        actions = self.stack.enter_context(closing(StateStore(str(directory/'actions.sqlite'))))
        self.loop = self.stack.enter_context(closing(CareLoop(store, actions, model_reminders=True)))

    def frame(self, t, *, present=True, label='unknown', epoch=1, observed_at=None):
        sample = dict(name='rapid_hip_descent_with_increasing_torso_tilt',
                      observed_at=t if observed_at is None else observed_at,
                      status='candidate' if present else 'not_established',
                      support_window_s=[t-.2, t] if present else None)
        payload = dict(schema_version=1, source_time_s=t, stream_id='camera', identity=dict(action_epoch=epoch),
                       observation=dict(observable=epoch is not None, event_decidable=epoch is not None),
                       event=dict(state='normal', event_key=None), notification=dict(emit=False),
                       current_action=dict(label=label), body_risk=sample)
        return self.loop.observe('demo', payload)

    def test_persistent_evidence_requires_same_event_and_separate_ack(self):
        cue, = self.frame(1)['executions']
        for t in (1.2, 1.4):
            self.assertFalse(self.frame(t)['executions'])
        result = self.frame(1.6)
        check, = result['executions']
        self.assertEqual(check['action_type'], 'REQUEST_CHECK')
        self.assertEqual(check['event_id'], cue['event_id'])
        self.assertNotIn('handoff', result['feedback'])
        self.assertFalse(self.frame(1.6)['executions'])
        key = result['feedback']['event_key']
        ack = self.loop.acknowledge_check(key)
        self.assertEqual(ack['action_id'], check['action_id'])
        self.assertEqual(ack, self.loop.acknowledge_check(key))

    def test_interruption_resets_risk_duration_and_standing_ends_observation(self):
        self.frame(1)
        self.frame(1.2)
        self.frame(1.4, observed_at=1)
        self.frame(1.5)
        self.assertFalse(self.frame(1.7)['executions'])
        self.frame(1.8, present=False, label='standing')
        result = self.frame(2.1, present=False, label='standing')
        self.assertEqual(result['feedback']['outcome'], 'observed_standing')
        self.assertFalse(result['executions'])
        with self.assertRaises(ValueError):
            self.loop.acknowledge_check(result['feedback']['event_key'])

    def test_visibility_loss_is_unknown_even_when_old_cue_is_present(self):
        self.frame(1)
        result = self.frame(1.2, epoch=None)
        self.assertEqual(result['feedback']['outcome'], 'observation_lost')
        self.assertFalse(result['executions'])
