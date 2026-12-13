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
        candidate_ms = (perf_counter() - start) * 1000
        scored: list[tuple[float, BoundingBox, Detection]] = []
        descriptor_start = perf_counter()
        described_candidates = [(box, extract_descriptor(image, box, contour)) for box, contour in candidates]
        descriptor_ms = (perf_counter() - descriptor_start) * 1000
        matching_start = perf_counter()
        for box, descriptor in described_candidates:
            comparisons = [similarity(descriptor, reference, self.config) for reference in self.references]
            score, score_parts = max(comparisons, key=lambda value: value[0])
            if score >= self.config.match_threshold:
                scored.append((score, box, Detection(label, box, score, score_parts, descriptor)))
        matching_ms = (perf_counter() - matching_start) * 1000
        nms_start = perf_counter()
        selected = non_maximum_suppression(scored, self.config.nms_iou_threshold)
        nms_ms = (perf_counter() - nms_start) * 1000
        result = DetectionResult([item[2] for item in selected], len(candidates), (perf_counter() - start) * 1000,
                                 {"candidate_generation": candidate_ms, "feature_extraction": descriptor_ms,
                                  "matching": matching_ms, "nms": nms_ms})
        return result, mask


class MultiClassReferenceDetector:
    """Assign each candidate to its best matching user-defined reference class.

    Candidate generation is deliberately class-agnostic and runs once per image;
    references only influence the subsequent, explainable matching decision.
    """

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.references: dict[str, list[Descriptor]] = {}

    def add_reference(self, label: str, image: np.ndarray, box: BoundingBox | None = None) -> None:
        if not label.strip():
            raise ValueError("Reference labels cannot be empty.")
        if image is None or image.size == 0:
            raise ValueError("Could not read reference image.")
        height, width = image.shape[:2]
        box = box or BoundingBox(0, 0, width, height)
        if box.x < 0 or box.y < 0 or box.width <= 0 or box.height <= 0 or box.x + box.width > width or box.y + box.height > height:
            raise ValueError("Reference box must lie completely within the reference image.")
        self.references.setdefault(label, []).append(extract_descriptor(image, box))

    def detect(self, image: np.ndarray) -> tuple[DetectionResult, np.ndarray]:
        if not self.references:
            raise RuntimeError("Add at least one labelled reference region before detection.")
        start = perf_counter()
        candidates, mask = generate_candidates(image, self.config)
        candidate_ms = (perf_counter() - start) * 1000
        descriptor_start = perf_counter()
        described_candidates = [(box, extract_descriptor(image, box, contour)) for box, contour in candidates]
        descriptor_ms = (perf_counter() - descriptor_start) * 1000
        matching_start = perf_counter()
        scored: list[tuple[float, BoundingBox, Detection]] = []
        for box, descriptor in described_candidates:
            best_label, best_score, best_parts = "", -1.0, {}
            for label, references in self.references.items():
                score, parts = max((similarity(descriptor, reference, self.config) for reference in references), key=lambda value: value[0])
                if score > best_score:
                    best_label, best_score, best_parts = label, score, parts
            if best_score >= self.config.match_threshold:
                scored.append((best_score, box, Detection(best_label, box, best_score, best_parts, descriptor)))
        matching_ms = (perf_counter() - matching_start) * 1000
        nms_start = perf_counter()
        selected = non_maximum_suppression(scored, self.config.nms_iou_threshold)
        nms_ms = (perf_counter() - nms_start) * 1000
        return DetectionResult([item[2] for item in selected], len(candidates), (perf_counter() - start) * 1000,
                               {"candidate_generation": candidate_ms, "feature_extraction": descriptor_ms,
                                "matching": matching_ms, "nms": nms_ms}), mask


def load_image(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return image
