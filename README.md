# SpotIt — Classical, Training-Free Instance Detection

SpotIt finds every instance of a selected product from one or more user-supplied reference regions. It uses only OpenCV and NumPy on the CPU: no neural network, pretrained extractor, cloud API, or training step is involved.

## What it does

1. You provide a reference image and draw/enter one or more boxes around the target product.
2. The system describes each reference with an HSV colour histogram, colour statistics, shape (circularity, solidity, aspect ratio), Laplacian texture variation, and relative size.
3. It finds possible foreground objects in the scene from saturation thresholding, morphology, and contours.
4. It scores each proposal against every reference. The final score is a transparent weighted combination: colour 48%, shape 27%, texture 15%, and relative size 10%.
5. It removes overlapping duplicates with non-maximum suppression and saves an annotated image plus a JSON diagnostics report.

This is suitable for controlled visual-inspection tasks where a reference is available. It is not a general object detector and should not be represented as production-ready without validation on the actual camera, product, lighting, and background.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run from the command line

Use a crop around a known apple in the reference image, then search another image. Coordinates are `x,y,width,height`.

```powershell
python main.py --reference data/generated/fruits.png --reference-box 57,109,87,103 --image data/generated/fruits.png --label apple
```

The run creates `outputs/reference_detection/annotated.png` and `report.json`. Supply `--reference-box` multiple times to represent appearance variation. Without it, the entire reference image is used.

For the included controlled synthetic scene (currently 25 apples and 25 oranges), run:

```powershell
python scripts/evaluate_controlled.py
```

This selects one annotated apple as its reference and reports one-to-one IoU metrics for apples only. It is deliberately separate from real-image testing.

## Optional interface

```powershell
streamlit run app.py
```

Upload a reference and scene, enter the target crop coordinates, choose a threshold, and inspect the annotated result and per-instance score breakdown. The Streamlit interface is optional; the core package has no UI dependency.

## Testing

```powershell
python -m unittest discover -s tests -v
```

The tests cover IoU, duplicate removal, similarity scoring, and a synthetic three-instance integration case.

## Project layout

```text
src/spotit/config.py     Tunable thresholds and score weights
src/spotit/regions.py    Colour/morphology/contour candidate generation
src/spotit/features.py   Hand-designed descriptors
src/spotit/matching.py   Explainable similarity and NMS
src/spotit/detector.py   Public reference-based detector
src/spotit/evaluation.py One-to-one IoU metric helper
src/spotit/cli.py        Reproducible command-line interface
app.py                   Optional Streamlit interface
```

## Validation and limitations

The included generated fruit images are a **controlled synthetic validation**, not a claim of real-world accuracy. Measure precision, recall, missed instances, duplicate boxes, processing time, and false detections on annotated images from the intended camera before deployment. The detector is sensitive to low saturation, major illumination/colour shifts, cluttered backgrounds, and large scale changes. Near-frame merged foreground is split with a distance-transform watershed proposal step, but dense touching objects remain difficult and should be validated and tuned on representative scenes.

Older files in `src/` are retained as learning experiments. The supported implementation is `src/spotit`; the former Logistic Regression scripts are not part of the training-free pipeline.
