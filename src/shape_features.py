
import cv2
import numpy as np
import csv
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = PROJECT_ROOT / "data" / "generated" / "fruits.png"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "shape_features.csv"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError("Image not found!")

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# --------------------------------------------------
# 2. COLOUR SEGMENTATION
# --------------------------------------------------

colour_ranges = {
    "apple": {
        "lower": np.array([0, 100, 80]),
        "upper": np.array([10, 255, 255])
    },
    "orange": {
        "lower": np.array([11, 100, 80]),
        "upper": np.array([25, 255, 255])
    }
}

kernel = np.ones((3, 3), np.uint8)

features = []

# --------------------------------------------------
# 3. EXTRACT SHAPE FEATURES
# --------------------------------------------------

for fruit, settings in colour_ranges.items():

    mask = cv2.inRange(
        hsv,
        settings["lower"],
        settings["upper"]
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 100:
            continue

        perimeter = cv2.arcLength(contour, True)

        x, y, width, height = cv2.boundingRect(contour)

        # Circularity
        if perimeter > 0:
            circularity = (
                4 * np.pi * area / (perimeter ** 2)
            )
        else:
            circularity = 0

        # Aspect ratio
        aspect_ratio = (
            width / height if height > 0 else 0
        )

        # Convex hull and solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)

        solidity = (
            area / hull_area if hull_area > 0 else 0
        )

        features.append({
            "class": fruit,
            "area": round(area, 2),
            "perimeter": round(perimeter, 2),
            "circularity": round(circularity, 4),
            "aspect_ratio": round(aspect_ratio, 4),
            "solidity": round(solidity, 4),
            "x": x,
            "y": y,
            "width": width,
            "height": height
        })


# --------------------------------------------------
# 4. DISPLAY FEATURES
# --------------------------------------------------

print("\nSPOTIT - SHAPE FEATURES")
print("=" * 75)

for index, item in enumerate(features, start=1):

    print(f"\nObject {index}: {item['class'].upper()}")

    for key, value in item.items():

        if key != "class":
            print(f"{key}: {value}")


# --------------------------------------------------
# 5. SAVE FEATURES TO CSV
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

if features:

    with open(OUTPUT_PATH, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=features[0].keys()
        )

        writer.writeheader()
        writer.writerows(features)

print(f"\nTotal objects analysed: {len(features)}")
print(f"Features saved to: {OUTPUT_PATH}")
