"""Explainable similarity calculation and duplicate removal."""

import cv2
import numpy as np

from .config import DetectorConfig
from .models import BoundingBox, Descriptor


def iou(first: BoundingBox, second: BoundingBox) -> float:
    left, top = max(first.x, second.x), max(first.y, second.y)
    right, bottom = min(first.x + first.width, second.x + second.width), min(first.y + first.height, second.y + second.height)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = first.area + second.area - intersection
    return intersection / union if union else 0.0


def similarity(candidate: Descriptor, reference: Descriptor, config: DetectorConfig) -> tuple[float, dict[str, float]]:
    colour = float(cv2.compareHist(candidate.colour_histogram.astype(np.float32), reference.colour_histogram.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))
    colour = 1.0 - min(1.0, colour)
    shape_differences = [abs(candidate.circularity - reference.circularity), abs(candidate.solidity - reference.solidity), min(1.0, abs(np.log((candidate.aspect_ratio + 1e-6) / (reference.aspect_ratio + 1e-6))))]
    shape = max(0.0, 1.0 - float(np.mean(shape_differences)))
    texture = max(0.0, 1.0 - min(1.0, abs(candidate.texture_std - reference.texture_std) / max(reference.texture_std, 20.0)))
    size = max(0.0, 1.0 - min(1.0, abs(np.log((candidate.relative_area + 1e-9) / (reference.relative_area + 1e-9)))))
    parts = {"colour": colour, "shape": shape, "texture": texture, "size": size}
    score = sum(parts[name] * getattr(config, f"{name}_weight") for name in parts)
    return score, parts


def non_maximum_suppression(items: list[tuple[float, BoundingBox, object]], threshold: float) -> list[tuple[float, BoundingBox, object]]:
    kept: list[tuple[float, BoundingBox, object]] = []
    for item in sorted(items, key=lambda value: value[0], reverse=True):
        if all(iou(item[1], selected[1]) < threshold for selected in kept):
            kept.append(item)
    return kept
