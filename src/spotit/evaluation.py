"""One-to-one detection metrics for labelled validation images."""

from .matching import iou
from .models import BoundingBox, Detection


def evaluate(detections: list[Detection], ground_truth: list[dict], iou_threshold: float = 0.5) -> dict:
    pairs = []
    for prediction_index, detection in enumerate(detections):
        for truth_index, truth in enumerate(ground_truth):
            bbox = truth["bbox"]
            truth_box = BoundingBox(bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1])
            overlap = iou(detection.box, truth_box)
            if overlap >= iou_threshold:
                pairs.append((overlap, prediction_index, truth_index))
    matched_predictions, matched_truth, true_positive = set(), set(), 0
    for _, prediction_index, truth_index in sorted(pairs, reverse=True):
        if prediction_index in matched_predictions or truth_index in matched_truth:
            continue
        matched_predictions.add(prediction_index)
        matched_truth.add(truth_index)
        if detections[prediction_index].label == ground_truth[truth_index]["class"]:
            true_positive += 1
    false_positive = len(detections) - true_positive
    false_negative = len(ground_truth) - true_positive
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {"ground_truth": len(ground_truth), "detections": len(detections), "true_positive": true_positive,
            "false_positive": false_positive, "false_negative": false_negative, "duplicates": max(0, len(matched_predictions) - true_positive),
            "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
