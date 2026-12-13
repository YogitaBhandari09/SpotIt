"""Classical foreground proposals from colour, morphology, and contours."""

import cv2
import numpy as np

from .config import DetectorConfig
from .models import BoundingBox


def _split_touching(mask: np.ndarray, image: np.ndarray, min_area: int) -> list[tuple[BoundingBox, np.ndarray]]:
    """Use distance-transform watershed peaks to propose parts of a merged blob."""
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if distance.max() == 0:
        return []
    _, peaks = cv2.threshold(distance, 0.42 * distance.max(), 255, cv2.THRESH_BINARY)
    marker_count, markers = cv2.connectedComponents(peaks.astype(np.uint8))
    if marker_count <= 2:
        return []
    markers = markers + 1
    markers[cv2.subtract(mask, peaks.astype(np.uint8)) > 0] = 0
    markers = cv2.watershed(image.copy(), markers)
    proposals: list[tuple[BoundingBox, np.ndarray]] = []
    for marker in range(2, marker_count + 1):
        component = np.where(markers == marker, 255, 0).astype(np.uint8)
        if cv2.countNonZero(component) < min_area:
            continue
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        x, y, width, height = cv2.boundingRect(contour)
        proposals.append((BoundingBox(int(x), int(y), int(width), int(height)), contour))
    return proposals


def generate_candidates(image: np.ndarray, config: DetectorConfig) -> tuple[list[tuple[BoundingBox, np.ndarray]], np.ndarray]:
    """Return likely object regions from saturation foreground and edge reinforcement.

    This intentionally proposes objects without knowing their class. Matching happens later.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot generate candidates from an empty image.")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    otsu_threshold, _ = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(config.saturation_floor, int(otsu_threshold))
    mask = cv2.inRange(saturation, threshold, 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.morphology_kernel, config.morphology_kernel))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[BoundingBox, np.ndarray]] = []
    image_area = image.shape[0] * image.shape[1]
    for contour in contours:
        if cv2.contourArea(contour) < config.min_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        # A near-frame-size saturated region is normally a cluttered/touching
        # foreground, not one object. Watershed proposes its individual parts.
        box = BoundingBox(int(x), int(y), int(width), int(height))
        if box.area < 0.85 * image_area:
            candidates.append((box, contour))
        else:
            candidates.extend(_split_touching(mask, image, config.min_area))
    return candidates, mask
