# SpotIt: Training-Free Reference-Based Object Detection

SpotIt locates object instances by comparing class-independent image proposals with user-selected reference regions. The pipeline uses CPU-based classical computer vision only: OpenCV, NumPy, color segmentation, morphology, contours, watershed, Hough circles, and hand-designed descriptors. It does not use a trained or pretrained detector, learned feature extractor, remote service, or training step.

## Quick Start

In PowerShell from the project directory:

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`. If that port is occupied:

```powershell
streamlit run app.py --server.port 8502
```

## Dashboard

The dashboard opens in **Apple/orange color labels** mode: upload one scene image and click **Find apples and oranges**. It proposes circular fruit with classical Hough detection, labels red-hued regions as apples and orange-hued regions as oranges, and offers annotated PNG, JSON, and CSV downloads. No reference ROI is required.

This quick fruit mode is a color heuristic, not general semantic recognition: green apples, unusual lighting, and overlapping fruit can be mislabeled or missed. Switch to **Automatic object candidates** for unlabelled boxes, or **Reference class matching** to upload examples and set ROIs for descriptor-based class labels.

Adjust duplicate-overlap IoU and minimum candidate area in the sidebar; reference mode also exposes a similarity threshold. Results show the original and annotated image, class counts, processing time, a detection table, and downloads. Scores are heuristic similarities, not calibrated probabilities.

## Command Line

Use your own reference and scene images. Replace the example paths and ROIs with values from those images:

```powershell
python main.py --reference path\to\reference.jpg --image path\to\scene.jpg --class-reference apple:40,30,270,275 --class-reference orange:320,35,295,270
```

Use `--threshold` and `--nms-threshold` to tune similarity filtering and duplicate suppression. Outputs are written to `outputs/reference_detection/annotated.png` and `report.json`; change the destination with `--output-dir`.

For a single class, repeat `--reference-box x,y,width,height` to add multiple examples:

```powershell
python main.py --reference path\to\reference.jpg --reference-box 40,30,270,275 --image path\to\scene.jpg --label apple --threshold 0.50 --nms-threshold 0.20
```

No sample photos are bundled. Run the dashboard with your own images to generate an annotated result, or use the controlled synthetic evaluation script for a repeatable test.

## Pipeline Architecture

1. `src/spotit/regions.py` produces class-independent proposals with saturation thresholding, morphology, contours, and watershed splitting. Hough-circle proposals are added only when large merged foreground regions are found.
2. `src/spotit/features.py` extracts HSV color histograms, contour circularity and solidity, aspect ratio, Laplacian texture variation, and relative area.
3. `src/spotit/matching.py` compares each candidate with every reference using a weighted, inspectable similarity score, assigns the strongest matching class above threshold, and applies non-maximum suppression.
4. `src/spotit/fruit.py` provides the optional red-apple/orange-hue circle heuristic. `src/spotit/detector.py` exposes single-class and multi-class reference detector APIs plus stage timings. Neither module depends on Streamlit.
5. `src/spotit/cli.py` and `app.py` are separate user interfaces over the same detector package. `src/spotit/io.py` writes annotated images and JSON reports and serializes CSV exports.

The default score weights are color 48%, shape 27%, texture 15%, and relative size 10%. Candidate generation runs once per scene; multiple examples for a class are compared independently and the best reference score is used.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Coverage includes descriptor matching, IoU and duplicate suppression, multiclass assignment and counts, synthetic apple/orange color labeling, touching foreground proposals, invalid image inputs, invalid reference ROIs, and output serialization. The generated synthetic evaluation script is separate from user-provided real-image evaluation:

```powershell
python scripts/evaluate_controlled.py
```

## Limitations and Evaluation

SpotIt is a classical-CV demonstration, not a general-purpose or production-certified detector. Fruit mode assumes red apples and orange-hued oranges, so green apples and color shifts can cause class errors. Circle proposals can miss non-round objects or merge overlapping fruit; NMS may suppress genuinely overlapping instances. Reference matching can also confuse visually similar classes.

No real-image samples or independent ground-truth annotations are bundled. For deployment, create manually annotated ground truth independently of predictions, then evaluate precision, recall, missed instances, false positives, duplicate boxes, and latency on representative camera images.

Older scripts under `src/` are retained as experiments. The supported reference-based implementation is `src/spotit`.