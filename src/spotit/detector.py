"""Public reference-based detector API."""

from time import perf_counter

import cv2
import numpy as np

from .config import DetectorConfig
from .features import extract_descriptor
from .matching import non_maximum_suppression, similarity
from .models import BoundingBox, Detection, DetectionResult, Descriptor
from .regions import generate_candidates


class ReferenceDetector:
    """Detect target instances by comparing each proposal with user-provided references."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.references: list[Descriptor] = []

    def add_reference(self, image: np.ndarray, box: BoundingBox | None = None) -> None:
        """Add a reference crop; whole image is used when no box is supplied."""
        if image is None or image.size == 0:
            raise ValueError("Could not read reference image.")
        height, width = image.shape[:2]
        box = box or BoundingBox(0, 0, width, height)
        if box.x < 0 or box.y < 0 or box.x + box.width > width or box.y + box.height > height:
            raise ValueError("Reference box must lie completely within the reference image.")
        self.references.append(extract_descriptor(image, box))

    def detect(self, image: np.ndarray, label: str = "target") -> tuple[DetectionResult, np.ndarray]:
        if not self.references:
            raise RuntimeError("Add at least one reference region before detection.")
        start = perf_counter()
        candidates, mask = generate_candidates(image, self.config)
        scored: list[tuple[float, BoundingBox, Detection]] = []
        for box, contour in candidates:
            descriptor = extract_descriptor(image, box, contour)
            comparisons = [similarity(descriptor, reference, self.config) for reference in self.references]
            score, score_parts = max(comparisons, key=lambda value: value[0])
            if score >= self.config.match_threshold:
                scored.append((score, box, Detection(label, box, score, score_parts, descriptor)))
        selected = non_maximum_suppression(scored, self.config.nms_iou_threshold)
        result = DetectionResult([item[2] for item in selected], len(candidates), (perf_counter() - start) * 1000)
        return result, mask


def load_image(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return image
