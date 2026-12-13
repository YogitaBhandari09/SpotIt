import unittest

import cv2
import numpy as np

from src.spotit.config import DetectorConfig
from src.spotit.fruit import detect_fruit_by_color


class FruitColorTests(unittest.TestCase):
    def test_labels_red_and_orange_circles(self) -> None:
        image = np.full((300, 500, 3), 245, dtype=np.uint8)
        objects = [
            ((100, 150), (20, 20, 220)),
            ((250, 150), (0, 145, 255)),
            ((400, 150), (20, 20, 220)),
        ]
        for center, color in objects:
            cv2.circle(image, center, 42, color, -1)

        result, mask = detect_fruit_by_color(image, DetectorConfig(min_area=100))

        self.assertEqual(result.class_counts, {"apple": 2, "orange": 1})
        self.assertEqual(len(result.detections), 3)
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertTrue(all(0.58 <= item.score <= 1.0 for item in result.detections))

    def test_rejects_empty_or_grayscale_image(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty image"):
            detect_fruit_by_color(np.empty((0, 0, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "3-channel BGR"):
            detect_fruit_by_color(np.zeros((40, 40), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()