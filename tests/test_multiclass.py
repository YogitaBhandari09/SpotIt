import json
import csv
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.spotit.config import DetectorConfig
from src.spotit.detector import MultiClassReferenceDetector, load_image
from src.spotit.io import save_result, serialize_csv
from src.spotit.models import BoundingBox


class MultiClassDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.full((240, 400, 3), 245, dtype=np.uint8)
        for center in [(65, 80), (65, 170)]:
            cv2.circle(self.image, center, 30, (20, 20, 220), -1)
        for center in [(245, 80), (245, 170)]:
            cv2.circle(self.image, center, 30, (0, 145, 255), -1)
        self.detector = MultiClassReferenceDetector(DetectorConfig(min_area=100, match_threshold=0.6))
        self.detector.add_reference("apple", self.image, BoundingBox(35, 50, 60, 60))
        self.detector.add_reference("orange", self.image, BoundingBox(215, 50, 60, 60))

    def test_assigns_multiple_classes_and_counts(self) -> None:
        result, _ = self.detector.detect(self.image)
        self.assertEqual(result.class_counts, {"apple": 2, "orange": 2})
        self.assertEqual(result.candidate_count, 4)
        self.assertEqual(set(result.stage_ms), {"candidate_generation", "feature_extraction", "matching", "nms"})

    def test_saves_original_annotation_and_json_report(self) -> None:
        result, _ = self.detector.detect(self.image)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_result(self.image, result, root / "annotated.png", root / "report.json", root / "original.png")
            self.assertTrue((root / "annotated.png").is_file())
            self.assertTrue((root / "original.png").is_file())
            report = json.loads((root / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["class_counts"], {"apple": 2, "orange": 2})

    def test_csv_export_has_one_row_per_detection(self) -> None:
        result, _ = self.detector.detect(self.image)
        rows = list(csv.DictReader(io.StringIO(serialize_csv(result).decode("utf-8"))))
        self.assertEqual(len(rows), len(result.detections))
        self.assertEqual(set(rows[0]), {"label", "score", "x", "y", "width", "height"})

    def test_missing_image_raises_clear_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_image("missing-image.png")

    def test_reference_roi_must_be_inside_image(self) -> None:
        with self.assertRaisesRegex(ValueError, "completely within"):
            self.detector.add_reference("apple", self.image, BoundingBox(390, 220, 20, 20))


if __name__ == "__main__":
    unittest.main()
