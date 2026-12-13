
"""SpotIt: Classical computer vision fruit detection."""

import cv2
import numpy as np
import json
from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = PROJECT_ROOT / "data" / "generated" / "fruits.png"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "detections.png"
PREDICTION_PATH = OUTPUT_DIR / "predictions.json"


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

MIN_AREA = 100

kernel = np.ones((3, 3), np.uint8)

colour_ranges = {
    "apple": {
        "lower": np.array([0, 100, 80]),
        "upper": np.array([10, 255, 255]),
        "color": (0, 255, 0)
    },

    "orange": {
        "lower": np.array([11, 100, 80]),
        "upper": np.array([25, 255, 255]),
        "color": (255, 0, 0)
    }
}


# --------------------------------------------------
# 3. LOAD IMAGE
# --------------------------------------------------

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

output = image.copy()

all_predictions = []
detection_counts = {}


# --------------------------------------------------
# 4. SEGMENTATION AND CONTOUR DETECTION
# --------------------------------------------------

for fruit, settings in colour_ranges.items():

    # Create binary mask
    mask = cv2.inRange(
        hsv,
        settings["lower"],
        settings["upper"]
    )

    # Remove small noise
    opening = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    # Fill small gaps
    cleaned_mask = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    # Find external contours
    contours, hierarchy = cv2.findContours(
        cleaned_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = []

    for contour in contours:

        area = cv2.contourArea(contour)

        # Filter small noise
        if area < MIN_AREA:
            continue

        valid_contours.append(contour)

        # Calculate bounding box
        x, y, w, h = cv2.boundingRect(contour)

        # Exclusive maximum coordinates
        bbox = [
            x,
            y,
            x + w,
            y + h
        ]

        # Save prediction
        all_predictions.append({
            "class": fruit,
            "bbox": bbox
        })

        color = settings["color"]

        # Draw bounding box
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        # Draw class label
        cv2.putText(
            output,
            fruit,
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    detection_counts[fruit] = len(valid_contours)


# --------------------------------------------------
# 5. SAVE PREDICTIONS
# --------------------------------------------------

with open(
    PREDICTION_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        all_predictions,
        file,
        indent=4
    )


# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

total_detections = sum(detection_counts.values())

print("\nSPOTIT - DETECTION RESULTS")
print("=" * 55)

for fruit, count in detection_counts.items():

    print(f"{fruit.capitalize()}: {count}")

print("-" * 55)
print(f"Total detections: {total_detections}")

print(f"\nDetection image: {OUTPUT_PATH}")
print(f"Predictions file: {PREDICTION_PATH}")


# --------------------------------------------------
# 7. SAVE VISUALIZATION
# --------------------------------------------------

success = cv2.imwrite(
    str(OUTPUT_PATH),
    output
)

if not success:
    raise OSError("Could not save detection image!")

cv2.imshow(
    "SpotIt - Fruit Detection",
    output
)

cv2.waitKey(0)
cv2.destroyAllWindows()
