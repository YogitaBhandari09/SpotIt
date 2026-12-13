"""Streamlit dashboard for the UI-independent classical SpotIt detector."""

import csv
import io
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import streamlit as st

from src.spotit.config import DetectorConfig
from src.spotit.detector import MultiClassReferenceDetector
from src.spotit.fruit import detect_fruit_by_color
from src.spotit.io import serialize_csv
from src.spotit.matching import non_maximum_suppression
from src.spotit.models import BoundingBox
from src.spotit.regions import generate_candidates


def decode(uploaded: Any) -> np.ndarray:
    """Decode an uploaded image as an OpenCV BGR array."""
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read {getattr(uploaded, 'name', 'the uploaded image')}.")
    return image


def encode_png(image: np.ndarray) -> bytes:
    success, data = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Could not encode the annotated image for download.")
    return data.tobytes()


def draw_box(image: np.ndarray, box: BoundingBox, label: str, color: tuple[int, int, int],
             score: float | None = None) -> None:
    x2, y2 = box.x + box.width, box.y + box.height
    cv2.rectangle(image, (box.x, box.y), (x2, y2), color, max(2, image.shape[1] // 700))
    text = f"{label} {score:.2f}" if score is not None else label
    font_scale = max(0.45, image.shape[1] / 1600)
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    top = max(text_height + baseline, box.y)
    cv2.rectangle(image, (box.x, top - text_height - baseline),
                  (box.x + text_width, top), color, cv2.FILLED)
    cv2.putText(image, text, (box.x, top - baseline), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def select_roi(image: np.ndarray, key: str, initial_box: BoundingBox | None = None) -> BoundingBox:
    height, width = image.shape[:2]
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=f"Reference image: {width} x {height} pixels",
             use_container_width=True)
    st.caption("Set the enclosing ROI in source-image pixels. The preview below shows the selected box.")
    initial_x = min(max(0, initial_box.x), width - 1) if initial_box else 0
    initial_y = min(max(0, initial_box.y), height - 1) if initial_box else 0
    initial_width = min(initial_box.width, width - initial_x) if initial_box else width - initial_x
    initial_height = min(initial_box.height, height - initial_y) if initial_box else height - initial_y
    x_column, y_column = st.columns(2)
    left_px = x_column.slider("Left (x)", 0, width - 1, initial_x, key=f"{key}_x")
    top_px = y_column.slider("Top (y)", 0, height - 1, initial_y, key=f"{key}_y")
    width_column, height_column = st.columns(2)
    box_width = width_column.slider("ROI width", 1, width - left_px,
                                    min(initial_width, width - left_px), key=f"{key}_width")
    box_height = height_column.slider("ROI height", 1, height - top_px,
                                      min(initial_height, height - top_px), key=f"{key}_height")
    box = BoundingBox(int(left_px), int(top_px), int(box_width), int(box_height))
    preview = image.copy()
    cv2.rectangle(preview, (box.x, box.y), (box.x + box.width - 1, box.y + box.height - 1), (20, 150, 100), 3)
    st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="Selected reference ROI", use_container_width=True)
    return box


def serialize_proposals_csv(proposals: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    fields = ["candidate_id", "x", "y", "width", "height"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(proposals)
    return buffer.getvalue().encode("utf-8")


st.set_page_config(page_title="SpotIt | Object Finder", page_icon="S", layout="wide")
st.title("SpotIt | Apple and Orange Finder")
st.caption("Upload one scene for training-free red-apple/orange-color proposals, with no reference ROI required.")

mode = st.radio("Detection mode", (
    "Apple/orange color labels", "Automatic object candidates", "Reference class matching",
), horizontal=True)
with st.sidebar:
    st.subheader("Detection controls")
    nms_threshold = st.slider("Duplicate overlap (IoU)", 0.10, 0.80, 0.20, 0.01)
    min_area = st.number_input("Minimum candidate area (pixels)", min_value=1, max_value=100000, value=250, step=50)
    if mode == "Reference class matching":
        threshold = st.slider("Minimum similarity", 0.30, 0.95, 0.50, 0.01)
        st.caption("Reference matching provides class names and similarity scores.")
        if "spotit_classes" not in st.session_state:
            st.session_state.spotit_classes = ["apple", "orange"]
        if st.button("Add class"):
            st.session_state.spotit_classes.append(f"class_{len(st.session_state.spotit_classes) + 1}")

scene_upload = st.file_uploader("Upload one image", type=["png", "jpg", "jpeg"], key="spotit_scene")
scene_image: np.ndarray | None = None
scene_name = "scene"
if scene_upload:
    try:
        scene_image, scene_name = decode(scene_upload), Path(scene_upload.name).stem
        st.image(cv2.cvtColor(scene_image, cv2.COLOR_BGR2RGB), caption=f"Input image: {scene_name}",
                 use_container_width=True)
    except ValueError as error:
        st.error(str(error))

reference_sets: list[tuple[str, np.ndarray, BoundingBox]] = []
if mode == "Reference class matching":
    st.subheader("Optional class references")
    st.caption("Upload examples and set an ROI only when you need semantic class labels such as apple or orange.")
    for index, default_label in enumerate(list(st.session_state.spotit_classes)):
        with st.expander(f"Class {index + 1}: {default_label}", expanded=False):
            label = st.text_input("Class label", default_label, key=f"spotit_label_{index}").strip()
            st.session_state.spotit_classes[index] = label or default_label
            uploads = st.file_uploader("Reference examples", type=["png", "jpg", "jpeg"],
                                       accept_multiple_files=True, key=f"spotit_refs_{index}")
            for file_index, upload in enumerate(uploads or []):
                try:
                    reference_image = decode(upload)
                    roi = select_roi(reference_image, f"spotit_roi_{index}_{file_index}_{upload.name}")
                    reference_sets.append((label or default_label, reference_image, roi))
                except (ValueError, cv2.error) as error:
                    st.error(str(error))

button_labels = {
    "Apple/orange color labels": "Find apples and oranges",
    "Automatic object candidates": "Find object candidates",
    "Reference class matching": "Run reference matching",
}
button_label = button_labels[mode]
run_detection = st.button(button_label, type="primary", use_container_width=True)
if run_detection:
    if scene_image is None:
        st.error("Upload a readable image first.")
    elif mode == "Reference class matching" and not reference_sets:
        st.error("Add at least one class reference and set its ROI, or switch to Automatic object candidates.")
    else:
        try:
            config = DetectorConfig(min_area=int(min_area), nms_iou_threshold=nms_threshold,
                                    match_threshold=threshold if mode == "Reference class matching" else 0.50)
            start = perf_counter()
            if mode == "Automatic object candidates":
                candidates, _ = generate_candidates(scene_image, config)
                candidate_items = [(1.0, box, index) for index, (box, _) in enumerate(candidates)]
                selected = non_maximum_suppression(candidate_items, nms_threshold)
                processing_ms = (perf_counter() - start) * 1000
                annotated = scene_image.copy()
                proposals = []
                for index, (_, box, _) in enumerate(selected, start=1):
                    draw_box(annotated, box, f"object {index}", (20, 120, 220))
                    proposals.append({"candidate_id": index, **box.as_dict()})
                report = {"mode": "class_independent_candidates", "candidate_count": len(candidates),
                          "proposal_count": len(proposals), "processing_ms": round(processing_ms, 2),
                          "proposals": proposals}
                st.info("These are generic foreground candidates. Without reference examples, the system cannot identify fruit classes or provide similarity scores.")
                st.subheader("Results")
                original_col, annotated_col = st.columns(2)
                original_col.image(cv2.cvtColor(scene_image, cv2.COLOR_BGR2RGB), caption="Original",
                                   use_container_width=True)
                annotated_col.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Object candidates",
                                    use_container_width=True)
                metric_cols = st.columns(3)
                metric_cols[0].metric("Candidates", len(candidates))
                metric_cols[1].metric("Proposals after NMS", len(proposals))
                metric_cols[2].metric("Processing", f"{processing_ms:.1f} ms")
                st.dataframe(proposals, hide_index=True, use_container_width=True)
                st.download_button("Download annotated PNG", encode_png(annotated),
                                   f"{scene_name}_spotit.png", "image/png", on_click="ignore")
                st.download_button("Download results JSON", json.dumps(report, indent=2),
                                   f"{scene_name}_candidates.json", "application/json", on_click="ignore")
                st.download_button("Download results CSV", serialize_proposals_csv(proposals),
                                   f"{scene_name}_candidates.csv", "text/csv", on_click="ignore")
            elif mode == "Apple/orange color labels":
                result, _ = detect_fruit_by_color(scene_image, config)
                annotated = scene_image.copy()
                fruit_colors = {"apple": (30, 45, 205), "orange": (0, 135, 245)}
                for detection in result.detections:
                    draw_box(annotated, detection.box, detection.label,
                         fruit_colors[detection.label], detection.score)
                st.info("Apple labels use red hue and orange labels use orange hue inside circular proposals. "
                    "Green apples, unusual lighting, and overlapping fruit can be mislabeled or missed.")
                st.subheader("Results")
                original_col, annotated_col = st.columns(2)
                original_col.image(cv2.cvtColor(scene_image, cv2.COLOR_BGR2RGB), caption="Original",
                           use_container_width=True)
                annotated_col.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Apple and orange labels",
                            use_container_width=True)
                metric_cols = st.columns(4)
                metric_cols[0].metric("Apples", result.class_counts.get("apple", 0))
                metric_cols[1].metric("Oranges", result.class_counts.get("orange", 0))
                metric_cols[2].metric("Circle candidates", result.candidate_count)
                metric_cols[3].metric("Processing", f"{result.processing_ms:.1f} ms")
                st.dataframe([{"Class": item.label, "Color score": round(item.score, 3),
                           **item.box.as_dict()} for item in result.detections],
                         hide_index=True, use_container_width=True)
                st.download_button("Download annotated PNG", encode_png(annotated),
                           f"{scene_name}_spotit.png", "image/png", on_click="ignore")
                st.download_button("Download results JSON", json.dumps(result.as_dict(), indent=2),
                           f"{scene_name}_detections.json", "application/json", on_click="ignore")
                st.download_button("Download results CSV", serialize_csv(result),
                           f"{scene_name}_detections.csv", "text/csv", on_click="ignore")
            else:
                detector = MultiClassReferenceDetector(config)
                for label, reference, box in reference_sets:
                    detector.add_reference(label, reference, box)
                result, _ = detector.detect(scene_image)
                processing_ms = result.processing_ms
                annotated = scene_image.copy()
                palette = [(20, 120, 220), (30, 150, 70), (190, 80, 35), (150, 60, 160), (10, 145, 160)]
                labels = list(detector.references)
                colors = {label: palette[index % len(palette)] for index, label in enumerate(labels)}
                for detection in result.detections:
                    draw_box(annotated, detection.box, detection.label, colors[detection.label], detection.score)

                st.subheader("Results")
                original_col, annotated_col = st.columns(2)
                original_col.image(cv2.cvtColor(scene_image, cv2.COLOR_BGR2RGB), caption="Original",
                                   use_container_width=True)
                annotated_col.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated detections",
                                    use_container_width=True)
                metric_cols = st.columns(3)
                metric_cols[0].metric("Instances", len(result.detections))
                metric_cols[1].metric("Candidates", result.candidate_count)
                metric_cols[2].metric("Processing", f"{processing_ms:.1f} ms")
                st.markdown("**Detections by class**")
                counts = result.class_counts
                count_cols = st.columns(max(1, len(detector.references)))
                for column, label in zip(count_cols, detector.references):
                    column.metric(label, counts.get(label, 0))
                st.dataframe([{"Class": item.label, "Similarity": round(item.score, 4),
                               **item.box.as_dict()} for item in result.detections],
                             hide_index=True, use_container_width=True)
                st.download_button("Download annotated PNG", encode_png(annotated),
                                   f"{scene_name}_spotit.png", "image/png", on_click="ignore")
                st.download_button("Download results JSON", json.dumps(result.as_dict(), indent=2),
                                   f"{scene_name}_detections.json", "application/json", on_click="ignore")
                st.download_button("Download results CSV", serialize_csv(result),
                                   f"{scene_name}_detections.csv", "text/csv", on_click="ignore")
        except (ValueError, RuntimeError, cv2.error) as error:
            st.error(f"Detection could not be completed: {error}")

with st.expander("About this result"):
    st.write("Fruit mode uses classical Hough-circle proposals and HSV color bands to label red-dominant fruit as "
             "apples and orange-hued fruit as oranges. Generic candidate and reference-matching modes are also "
             "available. These are hand-designed heuristics; scores are not calibrated probabilities.")

