"""Evaluate exported detection boxes against the generated annotations."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GROUND_TRUTH_PATH = PROJECT_ROOT / "data" / "generated" / "annotations.json"
PREDICTION_PATH = PROJECT_ROOT / "outputs" / "predictions.json"
IOU_THRESHOLD = 0.5


def calculate_iou(box_a: list[int], box_b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = max(0, ax2 - ax1) * max(0, ay2 - ay1) + max(0, bx2 - bx1) * max(0, by2 - by1) - intersection
    return intersection / union if union else 0.0


def evaluate_predictions(ground_truth_path: Path = GROUND_TRUTH_PATH, prediction_path: Path = PREDICTION_PATH) -> dict:
    if not ground_truth_path.exists() or not prediction_path.exists():
        raise FileNotFoundError("Annotations or predictions are missing. Run `python main.py` first.")
    with ground_truth_path.open(encoding="utf-8") as file:
        ground_truth = json.load(file)["objects"]
    with prediction_path.open(encoding="utf-8") as file:
        predictions = json.load(file)
    results = {}
    for fruit in ("apple", "orange"):
        actual = [item for item in ground_truth if item["class"] == fruit]
        predicted = [item for item in predictions if item["class"] == fruit]
        unmatched, true_positives = set(range(len(actual))), 0
        for prediction in predicted:
            candidates = [(calculate_iou(prediction["bbox"], actual[index]["bbox"]), index) for index in unmatched]
            if candidates:
                best_iou, index = max(candidates)
                if best_iou >= IOU_THRESHOLD:
                    unmatched.remove(index)
                    true_positives += 1
        false_positives, false_negatives = len(predicted) - true_positives, len(actual) - true_positives
        precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
        recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
        results[fruit] = {"TP": true_positives, "FP": false_positives, "FN": false_negatives, "Precision": precision, "Recall": recall, "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
        print(f"{fruit}: TP={true_positives} FP={false_positives} FN={false_negatives} F1={results[fruit]['F1']:.4f}")
    return results


if __name__ == "__main__":
    evaluate_predictions()
