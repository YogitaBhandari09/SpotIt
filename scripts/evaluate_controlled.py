"""Reproducible controlled synthetic evaluation for the supported SpotIt pipeline."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.spotit.config import DetectorConfig
from src.spotit.detector import ReferenceDetector, load_image
from src.spotit.evaluation import evaluate
from src.spotit.io import save_result
from src.spotit.models import BoundingBox


IMAGE_PATH = ROOT / "data" / "generated" / "fruits.png"
ANNOTATION_PATH = ROOT / "data" / "generated" / "annotations.json"


def main() -> None:
    with ANNOTATION_PATH.open(encoding="utf-8") as handle:
        annotations = json.load(handle)["objects"]
    targets = [item for item in annotations if item["class"] == "apple"]
    if not targets:
        raise RuntimeError("The controlled annotations contain no apples.")
    reference_box = targets[0]["bbox"]
    reference = BoundingBox(reference_box[0], reference_box[1], reference_box[2] - reference_box[0], reference_box[3] - reference_box[1])
    image = load_image(str(IMAGE_PATH))
    detector = ReferenceDetector(DetectorConfig())
    detector.add_reference(image, reference)
    result, _ = detector.detect(image, "apple")
    metrics = evaluate(result.detections, targets)
    output = ROOT / "outputs" / "controlled_evaluation"
    save_result(image, result, output / "annotated.png", output / "report.json")
    print(json.dumps({"metrics": metrics, "processing_ms": round(result.processing_ms, 2)}, indent=2))


if __name__ == "__main__":
    main()
