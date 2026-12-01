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

    def test_uses_detection_box_for_edge_cropped_player(self):
        points = np.zeros((1, 17, 2), dtype=float)
        for index, point in {5: [20, 20], 6: [40, 20], 7: [18, 35],
                             8: [42, 35], 11: [24, 55], 12: [36, 55]}.items():
            points[0, index] = point

        class FakeProcessor:
            last_boxes = np.asarray([[10, 10, 50, 100]], dtype=float)

            def process_frame(self, _frame):
                return points, None

        visualizer = PlayerPoseVisualizer(rtmpose_processor=FakeProcessor())
        centroids, _left, _right = visualizer.detect_players(
            np.zeros((100, 80, 3), dtype=np.uint8), 0, 0)
        self.assertEqual(len(centroids), 1)
        self.assertAlmostEqual(centroids[0][0], 30)
        self.assertAlmostEqual(centroids[0][1], 99)

    def test_reid_descriptor_separates_clothing_colors(self):
        red = np.zeros((40, 20, 3), dtype=np.uint8)
        red[:] = (0, 0, 220)
        blue = np.zeros((40, 20, 3), dtype=np.uint8)
        blue[:] = (220, 0, 0)
        red_descriptor = PlayerPoseVisualizer._appearance_descriptor(red)
        blue_descriptor = PlayerPoseVisualizer._appearance_descriptor(blue)
        self.assertEqual(red_descriptor.shape, (128,))
        self.assertLess(float(np.dot(red_descriptor, blue_descriptor)), 0.2)

    def test_exclusion_zone_rejects_sideline_person(self):
        visualizer = PlayerPoseVisualizer(rtmpose_processor=object(),
                                          exclusion_zones=[[[10, 10], [50, 10], [50, 50], [10, 50]]])
        self.assertFalse(visualizer._is_on_court((30, 30), None))
        self.assertTrue(visualizer._is_on_court((70, 70), None))


if __name__ == '__main__':
    unittest.main()
