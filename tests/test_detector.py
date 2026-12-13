import unittest

import cv2
import numpy as np

from src.spotit.config import DetectorConfig
from src.spotit.detector import ReferenceDetector
from src.spotit.models import BoundingBox


class DetectorIntegrationTests(unittest.TestCase):
    def test_detects_repeated_red_objects(self) -> None:
        image = np.full((240, 360, 3), 245, dtype=np.uint8)
        for center in [(70, 120), (180, 120), (290, 120)]:
            cv2.circle(image, center, 32, (20, 20, 220), -1)
        detector = ReferenceDetector(DetectorConfig(min_area=100, match_threshold=0.55))
        detector.add_reference(image, BoundingBox(38, 88, 64, 64))
        result, _ = detector.detect(image, "apple")
        self.assertEqual(len(result.detections), 3)
        self.assertEqual(result.candidate_count, 3)


if __name__ == "__main__":
    unittest.main()
