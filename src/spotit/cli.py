"""Command-line interface for reproducible detection runs."""

import argparse
from pathlib import Path

from .config import DetectorConfig
from .detector import MultiClassReferenceDetector, ReferenceDetector, load_image
from .io import save_result
from .models import BoundingBox


def _box(value: str) -> BoundingBox:
    try:
        x, y, width, height = (int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Boxes use x,y,width,height.") from error
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("Box width and height must be positive.")
    return BoundingBox(x, y, width, height)


def _labelled_box(value: str) -> tuple[str, BoundingBox]:
    try:
        label, coordinates = value.split(":", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Class references use label:x,y,width,height.") from error
    if not label.strip():
        raise argparse.ArgumentTypeError("Class reference label cannot be empty.")
    return label.strip(), _box(coordinates)


def main() -> None:
    parser = argparse.ArgumentParser(description="SpotIt classical, training-free reference detector")
    parser.add_argument("--reference", required=True, help="Reference image path")
    parser.add_argument("--reference-box", action="append", type=_box, help="Target box x,y,width,height; can be supplied more than once")
    parser.add_argument("--image", required=True, help="Scene image path")
    parser.add_argument("--label", default="target")
    parser.add_argument("--class-reference", action="append", type=_labelled_box,
                        help="Multi-class reference as label:x,y,width,height; repeat for every class/reference")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--nms-threshold", type=float, default=0.20,
                        help="IoU threshold for suppressing overlapping duplicate boxes")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reference_detection"))
    args = parser.parse_args()
    reference_image = load_image(args.reference)
    image = load_image(args.image)
    if args.class_reference:
        detector = MultiClassReferenceDetector(DetectorConfig(
            match_threshold=args.threshold, nms_iou_threshold=args.nms_threshold))
        for label, box in args.class_reference:
            detector.add_reference(label, reference_image, box)
        result, _ = detector.detect(image)
        counts = ", ".join(f"{label}={count}" for label, count in sorted(result.class_counts.items())) or "none"
        print(f"Detected {len(result.detections)} instances ({counts}) from {result.candidate_count} candidates in {result.processing_ms:.1f} ms.")
    else:
        detector = ReferenceDetector(DetectorConfig(
            match_threshold=args.threshold, nms_iou_threshold=args.nms_threshold))
        for box in args.reference_box or [None]:
            detector.add_reference(reference_image, box)
        result, _ = detector.detect(image, args.label)
        print(f"Detected {len(result.detections)} {args.label} instance(s) from {result.candidate_count} candidates in {result.processing_ms:.1f} ms.")
    save_result(image, result, args.output_dir / "annotated.png", args.output_dir / "report.json", args.output_dir / "original.png")
    print(f"Annotated image: {args.output_dir / 'annotated.png'}")


if __name__ == "__main__":
    main()
