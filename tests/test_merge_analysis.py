import unittest

from scripts.merge_analysis import interpolate_short_player_gaps


def record(frame, point=None):
    player = {"image": point, "court": point, "speed": 0, "predicted": False,
              "hands": {"left": None, "right": None}}
    empty = {"image": None, "court": None, "speed": None, "predicted": False,
             "hands": {"left": None, "right": None}}
    return {"frame": frame, "time_sec": frame / 30,
            "players": {"N0": dict(player), "N1": dict(empty),
                        "F0": dict(empty), "F1": dict(empty),
                        "upper": dict(player), "lower": dict(empty)}}


class MergeAnalysisTest(unittest.TestCase):
    def test_interpolates_short_missing_track(self):
        records = {1: record(1, [1.0, 2.0]), 2: record(2), 3: record(3, [1.2, 2.2])}
        filled = interpolate_short_player_gaps(records)
        self.assertEqual(filled, 1)
        self.assertTrue(records[2]["players"]["N0"]["predicted"])
        self.assertAlmostEqual(records[2]["players"]["N0"]["court"][0], 1.1)

    def test_does_not_interpolate_implausible_jump(self):
        records = {1: record(1, [0.0, 0.0]), 2: record(2), 3: record(3, [6.0, 13.0])}
        self.assertEqual(interpolate_short_player_gaps(records), 0)
        self.assertIsNone(records[2]["players"]["N0"]["court"])


if __name__ == '__main__':
    unittest.main()
