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

The dashboard opens with `image1.png` as the reference for the default apple and orange classes when the included dataset is present. Each class has an editable pixel ROI and a visual box preview. Switch a class to **Upload examples** to provide one or more reference images; add or rename classes with the sidebar controls. A separate scene selector can use an uploaded image or the included `image2.png` primary scene and `image3.png` crowded-scene stress image.

Adjust minimum similarity, duplicate-overlap IoU, and minimum candidate area in the sidebar. Results show the original and annotated image, class counts, candidate and detection totals, processing and stage timings, a detection table, and PNG, JSON, and CSV downloads. Similarity scores are rankings, not calibrated probabilities.

## Command Line

Run the included reference and primary scene with the default ROIs:

```powershell
python main.py --reference data/real_validation/image1.png --image data/real_validation/image2.png --class-reference apple:40,30,270,275 --class-reference orange:320,35,295,270
```

Use `--threshold` and `--nms-threshold` to tune similarity filtering and duplicate suppression. Outputs are written to `outputs/reference_detection/annotated.png` and `report.json`; change the destination with `--output-dir`.

For a single class, repeat `--reference-box x,y,width,height` to add multiple examples:

```powershell
python main.py --reference data/real_validation/image1.png --reference-box 40,30,270,275 --image data/real_validation/image2.png --label apple --threshold 0.50 --nms-threshold 0.20
```

## Example Output

This example run on the supplied primary scene produced eight detections from twelve candidate regions with the sample ROIs and default thresholds. This is a pipeline demonstration only, not a measured accuracy result; no independent ground-truth annotations are supplied for these real images.

![SpotIt annotated primary-scene example](outputs/spotit_sample_check/annotated.png)

To inspect the crowded stress case, choose `image3.png` in the dashboard. Expect more duplicate and mixed-region errors in dense overlap; use a separately annotated evaluation set before making performance claims.

## Pipeline Architecture

1. `src/spotit/regions.py` produces class-independent proposals with saturation thresholding, morphology, contours, and watershed splitting. Hough-circle proposals are added only when large merged foreground regions are found.
2. `src/spotit/features.py` extracts HSV color histograms, contour circularity and solidity, aspect ratio, Laplacian texture variation, and relative area.
3. `src/spotit/matching.py` compares each candidate with every reference using a weighted, inspectable similarity score, assigns the strongest matching class above threshold, and applies non-maximum suppression.
4. `src/spotit/detector.py` exposes single-class and multi-class detector APIs plus stage timings. It has no Streamlit dependency.
5. `src/spotit/cli.py` and `app.py` are separate user interfaces over the same detector package. `src/spotit/io.py` writes annotated images and JSON reports and serializes CSV exports.

The default score weights are color 48%, shape 27%, texture 15%, and relative size 10%. Candidate generation runs once per scene; multiple examples for a class are compared independently and the best reference score is used.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Coverage includes descriptor matching, IoU and duplicate suppression, multiclass assignment and counts, touching foreground proposals, invalid image inputs, invalid reference ROIs, and output serialization. The generated synthetic evaluation script is separate from the real-image samples:

```powershell
python scripts/evaluate_controlled.py
```

## Limitations and Evaluation

SpotIt is a reference-based demonstration, not a general-purpose or production-certified detector. Its performance depends on foreground contrast, lighting, scale, texture, and object separation. Touching instances can form merged proposals; the circular-object fallback is less suitable for rectangular products and can create oversized or duplicate regions in crowded scenes. NMS may suppress genuinely overlapping instances. A single reference can also confuse visually similar classes.

The included `image1.png`, `image2.png`, and `image3.png` images are useful for interactive demonstrations and stress testing, but do not have an independent ground-truth annotation set in this project. The reported sample detection counts are not precision, recall, or accuracy. For deployment, create manually annotated ground truth independently of predictions, then evaluate precision, recall, missed instances, false positives, duplicate boxes, and latency on representative camera images.

Older scripts under `src/` are retained as experiments. The supported reference-based implementation is `src/spotit`.