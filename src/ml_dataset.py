
import cv2
import json
import numpy as np
import pandas as pd
from pathlib import Path


IMAGE_PATH = Path("data/generated/fruits.png")
ANNOTATION_PATH = Path("data/generated/annotations.json")
OUTPUT_PATH = Path("outputs/ml_dataset.csv")

IOU_THRESHOLD = 0.5


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def extract_features(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if area == 0 or perimeter == 0:
        return None

    x, y, w, h = cv2.boundingRect(contour)

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    circularity = (4 * np.pi * area) / (perimeter ** 2)
    aspect_ratio = w / h if h else 0
    solidity = area / hull_area if hull_area else 0

    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "solidity": solidity
    }


def main():
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {IMAGE_PATH}"
        )

    with open(ANNOTATION_PATH, "r") as file:
        data = json.load(file)

    # Correctly access annotations from the objects key.
    annotations = data["objects"]

    # Create a general foreground mask.
    # No separate apple/orange colour ranges are used.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    _, mask = cv2.threshold(
        saturation,
        40,
        255,
        cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Detect all foreground candidates.
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    records = []
    matched_count = 0
    unmatched_count = 0

    for contour in contours:

        if cv2.contourArea(contour) < 100:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        candidate_box = [
            x,
            y,
            x + w,
            y + h
        ]

        best_match = None
        best_iou = 0

        # Match candidate with the best ground-truth annotation.
        for annotation in annotations:

            gt_box = annotation["bbox"]

            iou = calculate_iou(
                candidate_box,
                gt_box
            )

            if iou > best_iou:
                best_iou = iou
                best_match = annotation

        # Ignore candidates that do not match ground truth.
        if best_match is None or best_iou < IOU_THRESHOLD:
            unmatched_count += 1
            continue

        features = extract_features(contour)

        if features is None:
            continue

        features["label"] = best_match["class"]
        features["iou"] = best_iou

        records.append(features)
        matched_count += 1

    # Create the ML dataset.
    df = pd.DataFrame(records)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Display results.
    print("\nSPOTIT - ML DATASET")
    print("=" * 55)

    print("Total contours detected:", len(contours))
    print("Candidates matched:", matched_count)
    print("Candidates unmatched:", unmatched_count)

    print("Dataset shape:", df.shape)

    if not df.empty:

        print("\nClass distribution:")
        print(df["label"].value_counts())

        print("\nFeature columns:")
        print(list(df.columns))

        print("\nDataset preview:")
        print(df.head())

        print("\nAverage IoU:", round(df["iou"].mean(), 4))

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
