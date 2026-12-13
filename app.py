"""Optional Streamlit interface; the detector itself has no UI dependency."""

import cv2
import numpy as np
import streamlit as st

from src.spotit.config import DetectorConfig
from src.spotit.detector import ReferenceDetector
from src.spotit.models import BoundingBox


def decode(uploaded: object) -> np.ndarray:
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a readable image.")
    return image


st.set_page_config(page_title="SpotIt", page_icon="🔎", layout="wide")
st.title("SpotIt â€” Training-Free Object Instance Detection")
st.caption("Classical OpenCV matching only. No trained or pretrained detector is used.")
reference_upload = st.file_uploader("1. Upload a reference image", type=["jpg", "jpeg", "png"], key="reference")
source = st.radio("2. Test-image source", ("Upload image", "Camera capture"), horizontal=True)
scene_upload = (
    st.file_uploader("Upload the test image", type=["jpg", "jpeg", "png"], key="scene")
    if source == "Upload image"
    else st.camera_input("Capture a test image")
)
label = st.text_input("Target label", "target")
threshold = st.slider("Similarity threshold", 0.30, 0.95, 0.62, 0.01)

if reference_upload:
    reference = decode(reference_upload)
    height, width = reference.shape[:2]
    st.image(cv2.cvtColor(reference, cv2.COLOR_BGR2RGB), caption=f"Reference image ({width} Ã— {height})")
    st.info("Select the target by entering its bounding box. Use the whole reference image only when it contains one target.")
    columns = st.columns(4)
    x = columns[0].number_input("x", 0, width - 1, 0)
    y = columns[1].number_input("y", 0, height - 1, 0)
    box_width = columns[2].number_input("width", 1, width - int(x), width - int(x))
    box_height = columns[3].number_input("height", 1, height - int(y), height - int(y))

if reference_upload and scene_upload and st.button("Run detection", type="primary"):
    try:
        scene = decode(scene_upload)
        detector = ReferenceDetector(DetectorConfig(match_threshold=threshold))
        detector.add_reference(reference, BoundingBox(int(x), int(y), int(box_width), int(box_height)))
        result, _ = detector.detect(scene, label)
        canvas = scene.copy()
        for detection in result.detections:
            box = detection.box
            cv2.rectangle(canvas, (box.x, box.y), (box.x + box.width, box.y + box.height), (0, 190, 0), 2)
            cv2.putText(canvas, f"{label} {detection.score:.2f}", (box.x, max(18, box.y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 0), 2)
        st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), caption="Detection result")
        st.success(f"Found {len(result.detections)} instance(s) from {result.candidate_count} candidates in {result.processing_ms:.1f} ms.")
        st.json(result.as_dict())
    except (ValueError, RuntimeError) as error:
        st.error(str(error))

