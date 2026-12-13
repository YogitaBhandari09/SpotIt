"""Classical red-apple/orange proposals for a quick fruit demonstration."""

from time import perf_counter

import cv2
import numpy as np

from .config import DetectorConfig
from .features import extract_descriptor
from .matching import non_maximum_suppression
from .models import BoundingBox, Detection, DetectionResult


def detect_fruit_by_color(
    image: np.ndarray,
    config: DetectorConfig | None = None,
) -> tuple[DetectionResult, np.ndarray]:
    """Propose circular fruit and label red-dominant as apple, orange-hued as orange.

    Labels are a narrow HSV heuristic for red apples and orange oranges. Scores
    describe color dominance and are not calibrated detection probabilities.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot detect fruit in an empty image.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Fruit detection requires a 3-channel BGR image.")
    config = config or DetectorConfig()
    start = perf_counter()
    height, width = image.shape[:2]
    minimum_dimension = min(height, width)
    minimum_radius = max(5, int(minimum_dimension * 0.07))
    maximum_radius = max(minimum_radius + 1, int(minimum_dimension * 0.28))
    minimum_distance = max(minimum_radius * 2.0, minimum_dimension * 0.20)
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=minimum_distance,
        param1=100, param2=27, minRadius=minimum_radius, maxRadius=maximum_radius,
    )
    candidate_ms = (perf_counter() - start) * 1000

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    visible = (saturation >= 45) & (value >= 40)
    red_pixels = ((hue <= 8) | (hue >= 170)) & visible
    orange_pixels = (hue >= 9) & (hue <= 30) & visible
    mask = visible.astype(np.uint8) * 255
    described: list[Detection] = []
    feature_start = perf_counter()

    if circles is not None:
        for center_x, center_y, radius in circles[0]:
            center_x, center_y, radius = int(center_x), int(center_y), int(radius)
            left, top = max(0, center_x - radius), max(0, center_y - radius)
            right, bottom = min(width, center_x + radius + 1), min(height, center_y + radius + 1)
            box = BoundingBox(left, top, right - left, bottom - top)
            if box.area < config.min_area:
                continue

            region_height, region_width = bottom - top, right - left
            circle_mask = np.zeros((region_height, region_width), dtype=np.uint8)
            cv2.circle(circle_mask, (center_x - left, center_y - top), max(1, int(radius * 0.72)), 255, -1)
            red_count = int(cv2.countNonZero(cv2.bitwise_and(
                red_pixels[top:bottom, left:right].astype(np.uint8) * 255, circle_mask)))
            orange_count = int(cv2.countNonZero(cv2.bitwise_and(
                orange_pixels[top:bottom, left:right].astype(np.uint8) * 255, circle_mask)))
            color_count = red_count + orange_count
            if color_count < 1:
                continue
            label = "apple" if red_count >= orange_count else "orange"
            dominance = max(red_count, orange_count) / color_count
            if dominance < 0.58:
                continue
            coverage = color_count / max(1, cv2.countNonZero(circle_mask))
            score = 0.7 * dominance + 0.3 * min(1.0, coverage)
            descriptor = extract_descriptor(image, box)
            described.append(Detection(
                label, box, score,
                {"color_dominance": dominance, "color_coverage": min(1.0, coverage)},
                descriptor,
            ))

    feature_ms = (perf_counter() - feature_start) * 1000
    nms_start = perf_counter()
    selected: list[Detection] = []
    for label in ("apple", "orange"):
        class_items = [(item.score, item.box, item) for item in described if item.label == label]
        selected.extend(item[2] for item in non_maximum_suppression(class_items, config.nms_iou_threshold))
    selected.sort(key=lambda item: (item.label, item.box.y, item.box.x))
    nms_ms = (perf_counter() - nms_start) * 1000
    stage_ms = {"circle_proposals": candidate_ms, "color_descriptors": feature_ms, "nms": nms_ms}
    result = DetectionResult(
        selected, 0 if circles is None else len(circles[0]),
        (perf_counter() - start) * 1000, stage_ms,
    )
    return result, mask