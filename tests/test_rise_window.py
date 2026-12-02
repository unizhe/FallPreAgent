import json
import tempfile
import unittest
from pathlib import Path

from fallpre.care_loop import CareLoop, perception_payload
from fallpre.event_store import EventStore
from fallpre.state_store import StateStore


class RiseWindowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.events = EventStore(Path(directory.name) / 'events.sqlite')
        self.addCleanup(self.events.close)
        actions = StateStore(str(Path(directory.name) / 'actions.sqlite'))
        self.addCleanup(actions.close)
        self.loop = CareLoop(self.events, actions, model_reminders=True)
        self.addCleanup(self.loop.close)
        self.frame(0, 'seated')
        self.key = self.frame(.1, 'standing_up')['rise_request']['event_key']

    def frame(self, t, label, epoch=1):
        row = dict(source_time_s=t, primary=dict(state='normal'), action=label, target_epoch=epoch,
                   camera_stable=True, pose_count=1, temporal_status='ready')
        return self.loop.observe('session', perception_payload('video', row))

    def positive_reply(self, t):
        reply = dict(status='OK', question='reminder_needed', score=.8)
        return self.loop.apply_rise_reply(self.key, reply, received_at_s=t)

    def test_short_reversal_then_rise_can_prompt(self):
        self.frame(.2, 'seated')
        self.frame(.3, 'seated')
        self.frame(.4, 'unknown')
        self.frame(.5, 'standing_up')
        self.assertEqual(self.positive_reply(.51)['action'], 'simulate_reminder')

    def test_uncertain_frame_cannot_prompt(self):
        self.frame(.2, 'unknown')
        self.assertEqual(self.positive_reply(.21)['reason'], 'rise_not_currently_observed')

    def test_seated_runs_separated_by_unknown_do_not_accumulate(self):
        self.frame(.2, 'seated')
        self.frame(.32, 'seated')
        self.frame(.34, 'unknown')
        self.frame(.36, 'seated')
        self.frame(.5, 'seated')
        sql = 'SELECT body FROM care_feedback WHERE key=?'
        self.assertIsNone(self.events.db.execute(sql, (self.key,)).fetchone())
        self.frame(.66, 'seated')
        feedback = json.loads(self.events.db.execute(sql, (self.key,)).fetchone()[0])
        self.assertEqual(feedback['outcome'], 'returned_to_seated')
        self.assertEqual(feedback['first_observed_at_s'], .36)
        self.assertEqual(self.positive_reply(.67)['window_ended_at_s'], .66)

    def test_target_change_closes_immediately(self):
        self.frame(.2, 'standing_up', epoch=2)
        decision = self.positive_reply(.21)
        self.assertEqual((decision['action'], decision['window_ended_at_s']), ('continue_observing', .2))
