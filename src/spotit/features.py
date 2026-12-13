"""Hand-designed region descriptors; no learned features are used."""

import cv2
import numpy as np

from .models import BoundingBox, Descriptor


def extract_descriptor(image: np.ndarray, box: BoundingBox, contour: np.ndarray | None = None) -> Descriptor:
    """Describe a region with HSV colour, contour shape, texture, and relative size."""
    crop = image[box.y:box.y + box.height, box.x:box.x + box.width]
    if crop.size == 0:
        raise ValueError("Reference or candidate box is outside image bounds.")
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    foreground = cv2.inRange(hsv[:, :, 1], 20, 255)
    # Ignore neutral background pixels. Otherwise a wide reference crop mostly
    # describes the table/background rather than the target product.
    histogram = cv2.calcHist([hsv], [0, 1], foreground, [18, 12], [0, 180, 0, 256])
    histogram = cv2.normalize(histogram, histogram).flatten()
    mean_hsv = tuple(float(value) for value in cv2.mean(hsv, mask=foreground)[:3])
    grayscale = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(grayscale, cv2.CV_64F)
    _, texture_std = cv2.meanStdDev(laplacian, mask=foreground)
    texture_std = float(texture_std[0, 0])
    if contour is None:
        mask = cv2.inRange(hsv[:, :, 1], 1, 255)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea) if contours else None
    circularity, solidity = 0.0, 0.0
    if contour is not None:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        circularity = float(4 * np.pi * area / (perimeter * perimeter)) if perimeter else 0.0
        solidity = float(area / hull_area) if hull_area else 0.0
    return Descriptor(histogram, mean_hsv, circularity, solidity, box.width / box.height,
                      texture_std, box.area / (image.shape[0] * image.shape[1]))
