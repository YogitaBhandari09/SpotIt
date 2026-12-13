import unittest

import cv2
import numpy as np

from src.spotit.config import DetectorConfig
from src.spotit.detector import ReferenceDetector
from src.spotit.models import BoundingBox
from src.spotit.regions import generate_candidates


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

    def test_proposes_touching_objects_as_separate_regions(self) -> None:
        image = np.full((300, 420, 3), 245, dtype=np.uint8)
        for center in [(105, 150), (180, 150), (255, 150)]:
            cv2.circle(image, center, 45, (20, 20, 220), -1)
        candidates, _ = generate_candidates(image, DetectorConfig(min_area=100))
        self.assertGreaterEqual(len(candidates), 3)

    def test_candidate_generation_rejects_empty_and_grayscale_images(self) -> None:
        config = DetectorConfig()
        with self.assertRaisesRegex(ValueError, "empty image"):
            generate_candidates(np.empty((0, 0, 3), dtype=np.uint8), config)
        with self.assertRaisesRegex(ValueError, "3-channel BGR"):
            generate_candidates(np.zeros((40, 40), dtype=np.uint8), config)


if __name__ == "__main__":
    unittest.main()
