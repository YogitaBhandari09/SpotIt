import unittest

import numpy as np

from src.spotit.config import DetectorConfig
from src.spotit.matching import iou, non_maximum_suppression, similarity
from src.spotit.models import BoundingBox, Descriptor


class MatchingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.descriptor = Descriptor(np.ones(216, dtype=np.float32), (10.0, 180.0, 200.0), 0.8, 0.95, 1.0, 12.0, 0.02)

    def test_iou(self) -> None:
        self.assertAlmostEqual(iou(BoundingBox(0, 0, 10, 10), BoundingBox(5, 0, 10, 10)), 1 / 3)

    def test_same_descriptor_scores_highly(self) -> None:
        score, parts = similarity(self.descriptor, self.descriptor, DetectorConfig())
        self.assertAlmostEqual(score, 1.0)
        self.assertTrue(all(value == 1.0 for value in parts.values()))

    def test_nms_removes_overlapping_lower_score(self) -> None:
        kept = non_maximum_suppression([(0.9, BoundingBox(0, 0, 10, 10), "a"), (0.8, BoundingBox(1, 1, 10, 10), "b")], 0.3)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0][2], "a")


if __name__ == "__main__":
    unittest.main()
