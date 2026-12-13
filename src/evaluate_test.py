
import cv2
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report


IMAGE_PATH = Path("data/generated/test_fruits.png")
ANNOTATION_PATH = Path("data/generated/test_annotations.json")
MODEL_PATH = Path("outputs/spotit_classifier.joblib")

IOU_THRESHOLD = 0.5

FEATURES = [
    "area",
    "perimeter",
    "circularity",
    "aspect_ratio",
    "solidity"
]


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

    return [[
        area,
        perimeter,
        (4 * np.pi * area) / (perimeter ** 2),
        w / h if h else 0,
        area / hull_area if hull_area else 0
    ]]


def main():

    print("\nSPOTIT - UNSEEN IMAGE EVALUATION")
    print("=" * 60)

    # Load model, image and annotations.
    model = joblib.load(MODEL_PATH)

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(IMAGE_PATH)

    with open(ANNOTATION_PATH, "r") as file:
        data = json.load(file)

    ground_truth = data["objects"]

    # General foreground segmentation.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]

    _, mask = cv2.threshold(
        saturation, 40, 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    predictions = []

    # Detect and classify candidates.
    for contour in contours:

        if cv2.contourArea(contour) < 100:
            continue

        features = extract_features(contour)

        if features is None:
            continue

        predicted_class = model.predict(features)[0]

        x, y, w, h = cv2.boundingRect(contour)

        predictions.append({
            "class": predicted_class,
            "bbox": [x, y, x + w, y + h]
        })

    # Calculate all candidate-ground-truth IoUs.
    possible_matches = []

    for pred_index, prediction in enumerate(predictions):
        for gt_index, gt in enumerate(ground_truth):

            iou = calculate_iou(
                prediction["bbox"],
                gt["bbox"]
            )

            if iou >= IOU_THRESHOLD:
                possible_matches.append(
                    (iou, pred_index, gt_index)
                )

    # Greedy one-to-one matching.
    possible_matches.sort(reverse=True)

    matched_predictions = set()
    matched_ground_truth = set()
    matches = []

    for iou, pred_index, gt_index in possible_matches:

        if pred_index in matched_predictions:
            continue

        if gt_index in matched_ground_truth:
            continue

        matched_predictions.add(pred_index)
        matched_ground_truth.add(gt_index)

        matches.append((iou, pred_index, gt_index))

    # Calculate class-wise detection metrics.
    stats = {
        "apple": {"TP": 0, "FP": 0, "FN": 0},
        "orange": {"TP": 0, "FP": 0, "FN": 0}
    }

    y_true = []
    y_pred = []

    for iou, pred_index, gt_index in matches:

        predicted_class = predictions[pred_index]["class"]
        actual_class = ground_truth[gt_index]["class"]

        y_true.append(actual_class)
        y_pred.append(predicted_class)

        if predicted_class == actual_class:
            stats[actual_class]["TP"] += 1
        else:
            stats[predicted_class]["FP"] += 1
            stats[actual_class]["FN"] += 1

    # Unmatched predictions are false positives.
    for index, prediction in enumerate(predictions):

        if index not in matched_predictions:
            stats[prediction["class"]]["FP"] += 1

    # Unmatched ground-truth objects are false negatives.
    for index, gt in enumerate(ground_truth):

        if index not in matched_ground_truth:
            stats[gt["class"]]["FN"] += 1

    # Print detection results.
    print("\nDETECTION RESULTS")
    print("-" * 60)

    print("Ground-truth objects:", len(ground_truth))
    print("Predictions:", len(predictions))
    print("Matched boxes:", len(matches))

    if matches:
        average_iou = np.mean([match[0] for match in matches])
        print("Average matched IoU:", round(average_iou, 4))

    total_tp = sum(s["TP"] for s in stats.values())
    total_fp = sum(s["FP"] for s in stats.values())
    total_fn = sum(s["FN"] for s in stats.values())

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    print("\nOverall precision:", round(precision, 4))
    print("Overall recall:", round(recall, 4))
    print("Overall F1-score:", round(f1, 4))

    print("\nCLASS-WISE RESULTS")
    print("-" * 60)

    for fruit, values in stats.items():

        tp = values["TP"]
        fp = values["FP"]
        fn = values["FN"]

        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        score = 2 * p * r / (p + r) if p + r else 0

        print(f"\n{fruit.upper()}")
        print(f"TP: {tp} | FP: {fp} | FN: {fn}")
        print(f"Precision: {p:.4f}")
        print(f"Recall: {r:.4f}")
        print(f"F1-score: {score:.4f}")

    # Classification metrics for spatially matched objects.
    print("\nCLASSIFICATION REPORT")
    print("-" * 60)

    if matches:
        print(classification_report(
            y_true,
            y_pred,
            labels=["apple", "orange"],
            zero_division=0
        ))

        print("Confusion Matrix:")
        print(confusion_matrix(
            y_true,
            y_pred,
            labels=["apple", "orange"]
        ))

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
