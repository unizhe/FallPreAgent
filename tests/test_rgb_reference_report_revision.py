import unittest

from scripts.revise_rgb_reference_report import (
    audit_adjacent_support_pairs,
    audit_handoff_auxiliary,
    handoffs_for_interval,
    support_pair_is_valid,
)


class HandoffReconciliationTests(unittest.TestCase):
    def test_primary_handoff_counts_when_auxiliary_timestamp_is_empty(self):
        tracker_events = [{
            "run_id": "run-1", "kind": "handoff", "t_s": 4.2,
            "target_epoch": "rgb-2",
        }]
        evidence = [{
            "run_id": "run-1", "source_time_s": 4.2,
            "target_epoch": "rgb-2", "handoff_at_s": None,
        }]

        selected = handoffs_for_interval(tracker_events, "run-1", 4.0, 5.0)
        audit = audit_handoff_auxiliary(selected[0], {"run-1": evidence})

        self.assertEqual(len(selected), 1)
        self.assertEqual(audit["auxiliary_status"], "auxiliary_empty_at_event")
        self.assertTrue(audit["target_attribution_verified"])


class AdjacentSupportPairTests(unittest.TestCase):
    def test_invalid_raw_observation_prevents_pairing_across_gap(self):
        raw = [
            {"task_id": "a", "source_time_s": 1.0,
             "support_accepted": True, "support_kind": "standing"},
            {"task_id": "b", "source_time_s": 1.1,
             "support_accepted": False, "support_kind": None},
            {"task_id": "c", "source_time_s": 1.2,
             "support_accepted": True, "support_kind": "standing"},
        ]
        tasks = {key: {"target_epoch": 7} for key in ("a", "b", "c")}

        audited = audit_adjacent_support_pairs(raw, tasks, 0.25)
        self.assertEqual(len(audited), 2)
        self.assertFalse(any(item[4]["eligible"] for item in audited))
        # If the middle raw row were removed first, a-c would appear eligible.
        self.assertTrue(support_pair_is_valid(raw[0], raw[2], 7, 7, 0.25))

    def test_pair_requires_nonempty_matching_target_and_support_type(self):
        left = {"source_time_s": 1.0, "support_accepted": True, "support_kind": "standing"}
        right = {"source_time_s": 1.2, "support_accepted": True, "support_kind": "standing"}

        self.assertFalse(support_pair_is_valid(left, right, None, None, 0.25))
        self.assertFalse(support_pair_is_valid(left, right, 7, 8, 0.25))
        self.assertFalse(support_pair_is_valid(left, {**right, "support_kind": "seated"}, 7, 7, 0.25))
        self.assertTrue(support_pair_is_valid(left, right, 7, 7, 0.25))


if __name__ == "__main__":
    unittest.main()
