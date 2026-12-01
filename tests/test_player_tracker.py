import unittest

import numpy as np

from badminton_analysis.tracking.player import PlayerTracker


class MemoryWriter:
    def __init__(self):
        self.records = []

    def write(self, record):
        self.records.append(record)

    def close(self):
        pass


class PlayerTrackerTest(unittest.TestCase):
    def make_tracker(self):
        writer = MemoryWriter()
        tracker = PlayerTracker(
            corners=[(0, 0), (100, 0), (100, 100), (0, 100)],
            threshold=50,
            detection_writer=writer,
            fps=30,
        )
        return tracker, writer

    def update(self, tracker, frame, centroids):
        tracker.update(frame, centroids, [0, 0], {}, {}, frame)

    def test_detects_doubles_and_emits_four_slots(self):
        tracker, writer = self.make_tracker()
        for frame in range(1, 13):
            self.update(tracker, frame, [(25 + frame, 25), (70 - frame, 30),
                                         (30 + frame, 70), (75 - frame, 75)])

        self.assertEqual(tracker.get_match_format()["type"], "doubles")
        self.assertEqual(tracker.get_match_format()["player_count"], 4)
        self.assertTrue(all(tracker.players[slot] is not None for slot in tracker.SLOT_NAMES))
        self.assertEqual(writer.records[-1]["schema_version"], "1.1")
        self.assertTrue(all(slot in writer.records[-1]["players"] for slot in tracker.SLOT_NAMES))

    def test_detects_singles(self):
        tracker, _writer = self.make_tracker()
        for frame in range(1, 11):
            self.update(tracker, frame, [(40, 25), (60, 75)])

        self.assertEqual(tracker.get_match_format()["type"], "singles")
        self.assertEqual(tracker.get_match_format()["player_count"], 2)
        self.assertIsNone(tracker.players["N1"])
        self.assertIsNone(tracker.players["F1"])

    def test_ignores_occasional_extra_detections(self):
        tracker, _writer = self.make_tracker()
        for frame in range(1, 11):
            points = [(40, 25), (60, 75)]
            if frame in (3, 7):
                points += [(70, 30), (30, 70)]
            self.update(tracker, frame, points)

        self.assertEqual(tracker.get_match_format()["type"], "singles")
        self.assertEqual(tracker.get_match_format()["player_count"], 2)

    def test_detects_single_focus_training(self):
        tracker, _writer = self.make_tracker()
        for frame in range(1, 11):
            self.update(tracker, frame, [(40 + frame / 2, 75)])

        self.assertEqual(tracker.get_match_format()["type"], "solo")
        self.assertEqual(tracker.get_match_format()["player_count"], 1)
        self.assertIsNotNone(tracker.players["F0"])
        self.assertIsNone(tracker.players["N0"])

    def test_focus_labels_do_not_change_after_doubles_upgrade(self):
        tracker, _writer = self.make_tracker()
        self.assertEqual(tracker.get_focus_label("F0"), "P3")

    def test_manual_identity_mapping_changes_labels_and_output_slots(self):
        writer = MemoryWriter()
        tracker = PlayerTracker(
            corners=[(0, 0), (100, 0), (100, 100), (0, 100)], threshold=50,
            detection_writer=writer, fps=30,
            output_mapping={"N0": "N1", "N1": "N0", "F0": "F0", "F1": "F1"})
        tracker.game_type = "doubles"
        tracker.update(1, [(20, 25), (80, 30), (30, 70), (75, 75)], [0, 0], {}, {}, 1)
        self.assertEqual(tracker.get_focus_label("N0"), "P2")
        self.assertEqual(writer.records[-1]["players"]["N0"]["image"], [80.0, 30.0])

    def test_appearance_keeps_identity_when_partners_cross(self):
        tracker, _writer = self.make_tracker()
        tracker.game_type = "doubles"
        tracker.last_positions["N0"] = (48, 25)
        tracker.last_positions["N1"] = (52, 30)
        tracker.history["N0"].append((48, 25))
        tracker.history["N1"].append((52, 30))
        tracker.appearance["N0"] = np.asarray([0, 220, 140], dtype=float)
        tracker.appearance["N1"] = np.asarray([60, 220, 140], dtype=float)
        appearances = {25: [0, 220, 140], 30: [60, 220, 140],
                       70: [100, 180, 120], 75: [130, 180, 120]}
        assignments = tracker._assign_region("upper", [(53, 25), (47, 30)], appearances)
        self.assertEqual(assignments["N0"], (53, 25))
        self.assertEqual(assignments["N1"], (47, 30))

    def test_history_selects_real_players_before_sideline_candidate(self):
        tracker, _writer = self.make_tracker()
        tracker.game_type = "doubles"
        tracker.last_positions["N0"] = (90, 25)
        tracker.last_positions["N1"] = (70, 30)
        assignments = tracker._assign_region(
            "upper", [(20, 40), (91, 25), (69, 30)], appearance_features={})
        self.assertEqual(assignments["N0"], (91, 25))
        self.assertEqual(assignments["N1"], (69, 30))

    def test_net_jitter_does_not_move_player_to_other_team(self):
        tracker, writer = self.make_tracker()
        tracker.game_type = "doubles"
        tracker.last_positions["N0"] = (50, 49)
        tracker.history["N0"].append((50, 49))
        tracker.update(1, [(50, 52)], [0, 0], {}, {}, 1)
        self.assertEqual(tracker.players["N0"], (50, 52))
        self.assertIsNone(tracker.players["F0"])
        self.assertLess(writer.records[-1]["players"]["N0"]["court"][1], 6.7)

    def test_track_id_keeps_slot_when_partners_cross(self):
        tracker, _writer = self.make_tracker()
        tracker.game_type = "doubles"
        first = [(48, 25), (52, 30), (30, 70), (75, 75)]
        tracker.update(1, first, [0, 0], {}, {}, 1,
                       track_ids={25: 101, 30: 102, 70: 201, 75: 202})
        crossed = [(53, 25), (47, 30), (32, 70), (73, 75)]
        tracker.update(2, crossed, [0, 0], {}, {}, 2,
                       track_ids={25: 101, 30: 102, 70: 201, 75: 202})
        self.assertEqual(tracker.players["N0"], (53, 25))
        self.assertEqual(tracker.players["N1"], (47, 30))

    def test_short_track_gap_uses_bounded_prediction(self):
        tracker, writer = self.make_tracker()
        tracker.game_type = "doubles"
        tracker.update(1, [(20, 25)], [0, 0], {}, {}, 1, track_ids={25: 101})
        tracker.update(2, [(22, 25)], [0, 0], {}, {}, 2, track_ids={25: 101})
        tracker.update(3, [], [0, 0], {}, {}, 3, track_ids={})
        self.assertTrue(writer.records[-1]["players"]["N0"]["predicted"])
        self.assertIsNotNone(writer.records[-1]["players"]["N0"]["court"])
        for frame in range(4, 4 + max(3, int(tracker.fps * .35))):
            tracker.update(frame, [], [0, 0], {}, {}, frame, track_ids={})
        self.assertIsNone(writer.records[-1]["players"]["N0"]["court"])

    def test_prediction_does_not_amplify_implausible_jump(self):
        tracker, _writer = self.make_tracker()
        tracker.history["N0"].append((10, 20))
        tracker.history["N0"].append((90, 20))
        self.assertEqual(tracker._predicted_position("N0"), (90, 20))

    def test_reappearance_cannot_jump_from_visible_prediction(self):
        tracker, _writer = self.make_tracker()
        tracker.last_positions["N0"] = (20, 25)
        tracker.last_emitted_positions["N0"] = (22, 25)
        tracker.missing_frames["N0"] = 5
        self.assertFalse(tracker._plausible_reassociation("N0", (70, 25)))

    def test_single_candidate_cannot_replace_distant_visible_player(self):
        tracker, _writer = self.make_tracker()
        tracker.game_type = "doubles"
        tracker.last_positions["N0"] = (20, 25)
        tracker.last_positions["N1"] = (80, 25)
        tracker.last_emitted_positions["N0"] = (20, 25)
        tracker.last_emitted_positions["N1"] = (80, 25)
        self.assertEqual(tracker._assign_region("upper", [(50, 25)]), {})

    def test_long_static_track_is_filtered_as_off_court_person(self):
        tracker, writer = self.make_tracker()
        tracker.game_type = "doubles"
        total = int(tracker.fps * 2) + max(3, int(tracker.fps * .35)) + 2
        for frame in range(1, total + 1):
            tracker.update(frame, [(40, 25)], [0, 0], {}, {}, frame,
                           track_ids={25: 999})
        self.assertIsNone(writer.records[-1]["players"]["N0"]["court"])
        for frame in range(1, 13):
            self.update(tracker, frame, [(25, 25), (70, 30), (30, 70), (75, 75)])
        self.assertEqual(tracker.get_match_format()["type"], "doubles")
        self.assertEqual(tracker.get_focus_label("F0"), "P3")


if __name__ == "__main__":
    unittest.main()
