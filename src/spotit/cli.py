"""Command-line interface for reproducible detection runs."""

import argparse
from pathlib import Path

from .config import DetectorConfig
from .detector import ReferenceDetector, load_image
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


def main() -> None:
    parser = argparse.ArgumentParser(description="SpotIt classical, training-free reference detector")
    parser.add_argument("--reference", required=True, help="Reference image path")
    parser.add_argument("--reference-box", action="append", type=_box, help="Target box x,y,width,height; can be supplied more than once")
    parser.add_argument("--image", required=True, help="Scene image path")
    parser.add_argument("--label", default="target")
    parser.add_argument("--threshold", type=float, default=0.62)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reference_detection"))
    args = parser.parse_args()
    detector = ReferenceDetector(DetectorConfig(match_threshold=args.threshold))
    reference_image = load_image(args.reference)
    for box in args.reference_box or [None]:
        detector.add_reference(reference_image, box)
    image = load_image(args.image)
    result, _ = detector.detect(image, args.label)
    save_result(image, result, args.output_dir / "annotated.png", args.output_dir / "report.json")
    print(f"Detected {len(result.detections)} {args.label} instance(s) from {result.candidate_count} candidates in {result.processing_ms:.1f} ms.")
    print(f"Annotated image: {args.output_dir / 'annotated.png'}")


if __name__ == "__main__":
    main()
