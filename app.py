"""Streamlit dashboard for the UI-independent classical SpotIt detector."""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

from src.spotit.config import DetectorConfig
from src.spotit.detector import MultiClassReferenceDetector
from src.spotit.io import serialize_csv
from src.spotit.models import BoundingBox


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


def draw_box(image: np.ndarray, box: BoundingBox, label: str, score: float, color: tuple[int, int, int]) -> None:
    x2, y2 = box.x + box.width, box.y + box.height
    cv2.rectangle(image, (box.x, box.y), (x2, y2), color, max(2, image.shape[1] // 700))
    text = f"{label} {score:.2f}"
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


def sample_images() -> list[Path]:
    return sorted(Path("data/real_validation").glob("image[123].png"))


st.set_page_config(page_title="SpotIt | Reference Inspection", page_icon="S", layout="wide")
st.title("SpotIt | Reference-Based Inspection")
st.caption("Training-free classical computer vision. Candidate regions are matched to your reference examples on CPU.")

if "spotit_classes" not in st.session_state:
    st.session_state.spotit_classes = ["apple", "orange"]
with st.sidebar:
    st.subheader("Detection controls")
    threshold = st.slider("Minimum similarity", 0.30, 0.95, 0.50, 0.01)
    nms_threshold = st.slider("Duplicate overlap (IoU)", 0.10, 0.80, 0.20, 0.01)
    min_area = st.number_input("Minimum candidate area (pixels)", min_value=1, max_value=100000, value=250, step=50)
    st.caption("Higher similarity is stricter. NMS suppresses overlapping duplicate boxes.")
    if st.button("Add class"):
        st.session_state.spotit_classes.append(f"class_{len(st.session_state.spotit_classes) + 1}")

left, right = st.columns([1, 1])
reference_sets: list[tuple[str, np.ndarray, BoundingBox]] = []
with left:
    st.subheader("1. Configure reference classes")
    st.caption("Use the included apple/orange reference or upload one or more examples per class. Set one enclosing ROI per image.")
    for index, default_label in enumerate(list(st.session_state.spotit_classes)):
        with st.expander(f"Class {index + 1}: {default_label}", expanded=True):
            label = st.text_input("Class label", default_label, key=f"spotit_label_{index}").strip()
            st.session_state.spotit_classes[index] = label or default_label
            sample_reference_path = Path("data/real_validation/image1.png")
            reference_sources = ["Upload examples"]
            if sample_reference_path.is_file():
                reference_sources.insert(0, "Included image1.png")
            reference_source = st.radio("Reference source", reference_sources, horizontal=True,
                                        key=f"spotit_reference_source_{index}")
            if reference_source == "Included image1.png":
                try:
                    reference_image = cv2.imread(str(sample_reference_path))
                    if reference_image is None:
                        raise ValueError(f"Could not read {sample_reference_path}.")
                    sample_rois = {
                        "apple": BoundingBox(40, 30, 270, 275),
                        "orange": BoundingBox(320, 35, 295, 270),
                    }
                    roi = select_roi(reference_image, f"spotit_sample_roi_{index}",
                                     sample_rois.get((label or default_label).lower()))
                    reference_sets.append((label or default_label, reference_image, roi))
                except (ValueError, cv2.error) as error:
                    st.error(str(error))
            else:
                uploads = st.file_uploader("Reference examples", type=["png", "jpg", "jpeg"],
                                           accept_multiple_files=True, key=f"spotit_refs_{index}")
                for file_index, upload in enumerate(uploads or []):
                    try:
                        reference_image = decode(upload)
                        roi = select_roi(reference_image, f"spotit_roi_{index}_{file_index}_{upload.name}")
                        reference_sets.append((label or default_label, reference_image, roi))
                    except (ValueError, cv2.error) as error:
                        st.error(str(error))

with right:
    st.subheader("2. Choose a scene")
    scene_source = st.radio("Scene source", ("Upload image", "Included evaluation image"), horizontal=True)
    scene_image: np.ndarray | None = None
    scene_name = "scene"
    if scene_source == "Upload image":
        scene_upload = st.file_uploader("Scene image", type=["png", "jpg", "jpeg"], key="spotit_scene")
        if scene_upload:
            try:
                scene_image, scene_name = decode(scene_upload), Path(scene_upload.name).stem
            except ValueError as error:
                st.error(str(error))
    else:
        samples = sample_images()
        if samples:
            selected_sample = st.selectbox("Evaluation image", samples, format_func=lambda path: path.name)
            scene_image = cv2.imread(str(selected_sample))
            scene_name = selected_sample.stem
        else:
            st.info("No data/real_validation/image[123].png samples were found. Upload a scene instead.")
    if scene_image is not None:
        st.image(cv2.cvtColor(scene_image, cv2.COLOR_BGR2RGB), caption=f"Input scene: {scene_name}", use_container_width=True)

st.divider()
run_detection = st.button("Run reference matching", type="primary", use_container_width=True)
if run_detection:
    if scene_image is None:
        st.error("Choose or upload a readable scene image first.")
    elif not reference_sets:
        st.error("Add at least one class reference and set a valid ROI for it.")
    else:
        try:
            config = DetectorConfig(match_threshold=threshold, nms_iou_threshold=nms_threshold,
                                    min_area=int(min_area))
            detector = MultiClassReferenceDetector(config)
            for label, reference, box in reference_sets:
                detector.add_reference(label, reference, box)
            result, _ = detector.detect(scene_image)
            annotated = scene_image.copy()
            palette = [(20, 120, 220), (30, 150, 70), (190, 80, 35), (150, 60, 160), (10, 145, 160)]
            labels = list(detector.references)
            colors = {label: palette[index % len(palette)] for index, label in enumerate(labels)}
            for detection in result.detections:
                draw_box(annotated, detection.box, detection.label, detection.score, colors[detection.label])

            st.subheader("3. Results")
            original_col, annotated_col = st.columns(2)
            original_col.image(cv2.cvtColor(scene_image, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
            annotated_col.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated detections", use_container_width=True)
            metric_cols = st.columns(4)
            metric_cols[0].metric("Instances", len(result.detections))
            metric_cols[1].metric("Candidates", result.candidate_count)
            metric_cols[2].metric("Processing", f"{result.processing_ms:.1f} ms")
            metric_cols[3].metric("Reference examples", len(reference_sets))
            st.markdown("**Detections by class**")
            counts = result.class_counts
            count_cols = st.columns(max(1, len(detector.references)))
            for column, label in zip(count_cols, detector.references):
                column.metric(label, counts.get(label, 0))
            st.markdown("**Stage timings**")
            st.dataframe([{"Stage": name.replace("_", " ").title(), "Time (ms)": round(ms, 2)}
                          for name, ms in result.stage_ms.items()], hide_index=True, use_container_width=True)
            st.markdown("**Detection table**")
            st.dataframe([{"Class": item.label, "Similarity": round(item.score, 4), **item.box.as_dict()}
                          for item in result.detections], hide_index=True, use_container_width=True)
            st.download_button("Download annotated PNG", encode_png(annotated), f"{scene_name}_spotit.png",
                               "image/png", on_click="ignore")
            st.download_button("Download results JSON", json.dumps(result.as_dict(), indent=2),
                               f"{scene_name}_detections.json", "application/json", on_click="ignore")
            st.download_button("Download results CSV", serialize_csv(result),
                               f"{scene_name}_detections.csv", "text/csv", on_click="ignore")
        except (ValueError, RuntimeError, cv2.error) as error:
            st.error(f"Detection could not be completed: {error}")

with st.expander("About this result"):
    st.write("SpotIt proposes regions with classical color segmentation, morphology, contours, and watershed splitting. "
             "Hand-designed color, shape, texture, and size descriptors score each proposal against your references. "
             "Scores are similarity values, not calibrated probabilities. Performance depends on lighting, background, "
             "object separation, and reference quality; evaluate on independently annotated scenes before deployment.")

