import unittest

from app import _identity_mapping, _point_in_polygon


class PlayerCorrectionsTest(unittest.TestCase):
    def test_identity_mapping_uses_unique_nearest_players(self):
        players = {
            "N0": {"image": [20, 20]}, "N1": {"image": [80, 20]},
            "F0": {"image": [25, 80]}, "F1": {"image": [75, 80]},
        }
        clicks = [[79, 21], [19, 20], [76, 79], [24, 81]]
        self.assertEqual(
            _identity_mapping(clicks, players, max_distance=10),
            {"N0": "N1", "N1": "N0", "F0": "F1", "F1": "F0"},
        )

    def test_identity_mapping_rejects_unclear_frame(self):
        players = {"N0": {"image": [20, 20]}}
        self.assertIsNone(_identity_mapping([[20, 20]] * 4, players, max_distance=10))

    def test_polygon_contains_only_inner_point(self):
        polygon = [[10, 10], [40, 10], [40, 40], [10, 40]]
        self.assertTrue(_point_in_polygon([20, 20], polygon))
        self.assertFalse(_point_in_polygon([50, 20], polygon))


if __name__ == '__main__':
    unittest.main()
