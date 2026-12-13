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
    peak_size = min(51, max(15, int(round(distance.max() * 0.2))))
    if peak_size % 2 == 0:
        peak_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_size, peak_size))
    local_maxima = cv2.dilate(distance, kernel)
    peaks = ((distance >= local_maxima - 1e-3) & (distance > 0.25 * distance.max())).astype(np.uint8) * 255
    marker_count, markers = cv2.connectedComponents(peaks)
    if marker_count <= 2:
        return []
    markers = markers + 1
    markers[cv2.subtract(mask, peaks) > 0] = 0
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


def _circle_proposals(image: np.ndarray, mask: np.ndarray, min_area: int) -> list[tuple[BoundingBox, np.ndarray]]:
    """Propose roughly circular instances when segmentation has merged them."""
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5)
    minimum_dimension = min(image.shape[:2])
    minimum_radius = max(5, int(minimum_dimension * 0.07))
    maximum_radius = max(minimum_radius + 1, int(minimum_dimension * 0.25))
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=minimum_radius * 1.6,
        param1=100, param2=28, minRadius=minimum_radius, maxRadius=maximum_radius,
    )
    if circles is None:
        return []
    proposals: list[tuple[BoundingBox, np.ndarray]] = []
    height, width = image.shape[:2]
    for center_x, center_y, radius in circles[0]:
        center_x, center_y, radius = int(center_x), int(center_y), int(radius)
        if not (0 <= center_x < width and 0 <= center_y < height) or mask[center_y, center_x] == 0:
            continue
        left, top = max(0, center_x - radius), max(0, center_y - radius)
        right, bottom = min(width, center_x + radius), min(height, center_y + radius)
        box = BoundingBox(left, top, right - left, bottom - top)
        if box.area < min_area:
            continue
        crop_mask = mask[top:bottom, left:right]
        contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            proposals.append((box, max(contours, key=cv2.contourArea)))
    return proposals


def generate_candidates(image: np.ndarray, config: DetectorConfig) -> tuple[list[tuple[BoundingBox, np.ndarray]], np.ndarray]:
    """Return likely object regions from saturation foreground and edge reinforcement.

    This intentionally proposes objects without knowing their class. Matching happens later.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot generate candidates from an empty image.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Candidate generation requires a 3-channel BGR image.")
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
        candidates.append((BoundingBox(int(x), int(y), int(width), int(height)), contour))
    if any(box.area >= 0.12 * image_area for box, _ in candidates):
        circle_candidates = _circle_proposals(image, mask, config.min_area)
        split_candidates = _split_touching(mask, image, config.min_area)
        if circle_candidates:
            circle_centers = [(box.x + box.width // 2, box.y + box.height // 2) for box, _ in circle_candidates]
            residual_splits = [
                (proposal_box, contour) for proposal_box, contour in split_candidates
                if sum(
                    proposal_box.x <= center_x < proposal_box.x + proposal_box.width
                    and proposal_box.y <= center_y < proposal_box.y + proposal_box.height
                    for center_x, center_y in circle_centers
                ) == 0
            ]
            small_contours = [(box, contour) for box, contour in candidates if box.area < 0.12 * image_area]
            return circle_candidates + residual_splits + small_contours, mask
        if len(split_candidates) > 1:
            return split_candidates, mask
    return candidates, mask
