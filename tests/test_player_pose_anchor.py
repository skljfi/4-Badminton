import unittest

import numpy as np

from badminton_analysis.visualization.player_pose import PlayerPoseVisualizer


class PlayerPoseAnchorTest(unittest.TestCase):
    def test_uses_two_visible_ankles(self):
        points = np.zeros((17, 2), dtype=float)
        points[15] = [20, 80]
        points[16] = [40, 84]
        anchor = PlayerPoseVisualizer._estimate_court_anchor(points)
        np.testing.assert_allclose(anchor, [30, 92])

    def test_estimates_floor_from_two_thirds_body(self):
        points = np.zeros((17, 2), dtype=float)
        for index, point in {
            5: [20, 20], 6: [40, 20], 7: [18, 35], 8: [42, 35],
            9: [16, 48], 10: [44, 48], 11: [24, 48], 12: [36, 48],
            13: [25, 70], 14: [35, 70],
        }.items():
            points[index] = point
        anchor = PlayerPoseVisualizer._estimate_court_anchor(points)
        self.assertIsNotNone(anchor)
        self.assertAlmostEqual(anchor[0], 30)
        self.assertGreater(anchor[1], 76)

    def test_rejects_insufficient_partial_body(self):
        points = np.zeros((17, 2), dtype=float)
        points[11] = [20, 40]
        points[13] = [20, 60]
        self.assertIsNone(PlayerPoseVisualizer._estimate_court_anchor(points))


if __name__ == '__main__':
    unittest.main()
