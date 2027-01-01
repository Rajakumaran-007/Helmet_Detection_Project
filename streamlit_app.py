from __future__ import annotations

import hashlib
import math
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "weights" / "best.pt"
SAMPLE_IMAGES = {
    "BikesHelmets116.png": PROJECT_DIR / "media" / "BikesHelmets116.png",
    "BikesHelmets80.jpg": (
        PROJECT_DIR
        / "media"
        / "BikesHelmets80_png_jpg.rf.a112f57fed2c1f3d72c2caf4d9c24180.jpg"
    ),
}
SAMPLE_VIDEO = PROJECT_DIR / "media" / "30sec.mp4"

st.set_page_config(
    page_title="Helmet Vision | Safety Detection",
    page_icon="⛑️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #17243b;
        --muted: #64748b;
        --blue: #315efb;
        --line: #e7edf5;
        --surface: #ffffff;
    }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: var(--ink);
    }
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] {
        background: #fff;
        border-right: 1px solid var(--line);
    }
    .block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        background: linear-gradient(115deg, #172b55 0%, #244bc5 64%, #4675ff 100%);
        border-radius: 22px;
        padding: 2rem 2.2rem;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 16px 38px rgba(37, 75, 181, .16);
    }
    .hero-kicker {
        font-size: .76rem; font-weight: 700; letter-spacing: .13em;
        text-transform: uppercase; opacity: .76; margin-bottom: .65rem;
    }
    .hero h1 {
        font-family: Inter, ui-sans-serif, system-ui, sans-serif; font-size: clamp(2rem, 4vw, 2.8rem);
        line-height: 1.13; color: white; margin: 0 0 .65rem 0;
    }
    .hero p { color: #e1e9ff; font-size: 1rem; max-width: 680px; margin: 0; }
    .section-title {
        font-family: Inter, ui-sans-serif, system-ui, sans-serif; font-size: 1.23rem; font-weight: 700;
        color: var(--ink); margin: .25rem 0 .2rem;
    }
    .section-hint { color: var(--muted); font-size: .91rem; margin-bottom: 1rem; }
    .info-card {
        padding: 1rem 1.1rem; background: white; border: 1px solid var(--line);
        border-radius: 14px; min-height: 96px;
    }
    .info-label {
        color: var(--muted); font-size: .78rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: .06em;
    }
    .info-value { font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: var(--ink); font-size: 1.45rem; font-weight: 800; margin-top: .3rem; }
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label {
        color: var(--ink) !important;
    }
    [data-baseweb="select"] > div {
        background: white;
        border-color: var(--line);
    }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid var(--line); padding: 1rem;
        border-radius: 14px;
    }
    .stButton > button[kind="primary"] {
        border-radius: 10px; min-height: 2.8rem; font-weight: 700;
    }
    .legend {
        display: flex; flex-wrap: wrap; gap: 1.2rem; margin: .3rem 0 1rem;
        color: #43516a; font-size: .88rem; font-weight: 600;
    }
    .legend-item { display: inline-flex; align-items: center; gap: .45rem; }
    .legend-dot { width: .68rem; height: .68rem; border-radius: 50%; display: inline-block; }
    .legend-helmet { background: #239b5e; }
    .legend-no-helmet { background: #2f4fdc; }
    .sidebar-note {
        padding: .9rem; border-radius: 12px; background: #f4f7ff;
        color: #4a5d7b; font-size: .84rem; line-height: 1.5;
    }
    @media (max-width: 700px) {
        .hero { padding: 1.45rem; border-radius: 16px; }
        .block-container { padding-top: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading helmet detection model...")
def load_model() -> YOLO:
    return YOLO(str(MODEL_PATH))


def class_label(model: YOLO, class_id: int) -> str:
    names = model.names
    if isinstance(names, dict):
        return str(names.get(class_id, f"Class {class_id}"))
    if 0 <= class_id < len(names):
        return str(names[class_id])
    return f"Class {class_id}"


def label_color(label: str) -> tuple[int, int, int]:
    if "without" in label.casefold():
        return (47, 79, 220)
    return (35, 155, 94)


def detect_frame(
    model: YOLO, frame: np.ndarray, confidence: float, tracking: bool = False
) -> tuple[
    np.ndarray,
    Counter[str],
    list[tuple[str, float]],
    list[tuple[int | None, str, float]],
]:
    if tracking:
        result = model.track(
            frame,
            conf=confidence,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]
    else:
        result = model.predict(frame, conf=confidence, verbose=False)[0]
    counts: Counter[str] = Counter()
    detections: list[tuple[str, float]] = []
    tracked_detections: list[tuple[int | None, str, float]] = []
    if result.boxes is None:
        return frame, counts, detections, tracked_detections

    for box in result.boxes:
        x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
        class_id = int(box.cls[0].item())
        score = float(box.conf[0].item())
        label = class_label(model, class_id)
        track_id = int(box.id[0].item()) if box.id is not None else None
        counts[label] += 1
        detections.append((label, score))
        tracked_detections.append((track_id, label, score))
        color = label_color(label)
        thickness = max(2, round(min(frame.shape[:2]) / 300))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    return frame, counts, detections, tracked_detections


def decode_image(image_bytes: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("This image could not be opened. Try a JPG, PNG, or WEBP file.")
    return image


def process_video(
    video_bytes: bytes,
    filename: str,
    confidence: float,
    progress_bar: st.delta_generator.DeltaGenerator,
    status: st.delta_generator.DeltaGenerator,
) -> tuple[bytes, dict[str, int | float]]:
    suffix = Path(filename).suffix.lower() or ".mp4"
    track_labels: dict[int, Counter[str]] = {}
    track_confidences: dict[int, list[float]] = {}
    processed_frames = 0
    untracked_detections = 0
    tracking_model = YOLO(str(MODEL_PATH))

    with tempfile.TemporaryDirectory(prefix="helmet-vision-") as temp_dir:
        input_path = Path(temp_dir) / f"input{suffix}"
        output_path = Path(temp_dir) / "detected.mp4"
        input_path.write_bytes(video_bytes)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise ValueError("Could not open this video. Try an MP4, MOV, or AVI file.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 24.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError("The video does not contain readable frames.")

        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height)
        )
        if not writer.isOpened():
            writer.release()
            writer = cv2.VideoWriter(
                str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError("Could not create the annotated video on this system.")

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                annotated, _, _, frame_detections = detect_frame(
                    tracking_model, frame, confidence, tracking=True
                )
                for track_id, label, score in frame_detections:
                    if track_id is None:
                        untracked_detections += 1
                        continue
                    track_labels.setdefault(track_id, Counter())[label] += 1
                    track_confidences.setdefault(track_id, []).append(score)
                writer.write(annotated)
                processed_frames += 1
                if frame_count > 0 and processed_frames % 5 == 0:
                    progress_bar.progress(
                        min(processed_frames / frame_count, 1.0),
                        text="Analyzing video frames...",
                    )
                if processed_frames % 30 == 0:
                    status.write(f"Analyzed {processed_frames:,} frames")
        finally:
            capture.release()
            writer.release()

        if processed_frames == 0:
            raise ValueError("No readable frames were found in this video.")
        progress_bar.progress(1.0, text="Detection complete")
        status.write(f"Finished analyzing {processed_frames:,} frames")
        people_by_label = Counter(
            labels.most_common(1)[0][0] for labels in track_labels.values()
        )
        total_people = sum(people_by_label.values())
        total_without_helmet = sum(
            count
            for label, count in people_by_label.items()
            if "without" in label.casefold()
        )
        mean_confidence = (
            sum(
                sum(scores) / len(scores)
                for scores in track_confidences.values()
                if scores
            )
            / total_people
            if total_people
            else 0.0
        )
        return output_path.read_bytes(), {
            "frames": processed_frames,
            "people": total_people,
            "with_helmet": total_people - total_without_helmet,
            "without_helmet": total_without_helmet,
            "untracked_detections": untracked_detections,
            "mean_confidence": mean_confidence,
        }


def render_summary(
    counts: Counter[str], detections: list[tuple[str, float]]
) -> None:
    total = sum(counts.values())
    without_helmet = sum(
        count for label, count in counts.items() if "without" in label.casefold()
    )
    with_helmet = total - without_helmet
    mean_confidence = (
        f"{sum(score for _, score in detections) / len(detections):.1%}"
        if detections
        else "—"
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("People detected", total)
    metric_columns[1].metric("With helmet", with_helmet)
    metric_columns[2].metric("Without helmet", without_helmet)
    metric_columns[3].metric("Mean confidence", mean_confidence)

    if detections:
        st.markdown("#### Confidence by detection")
        st.dataframe(
            [
                {
                    "Detection": index,
                    "Class": label,
                    "Confidence": f"{score:.1%}",
                }
                for index, (label, score) in enumerate(detections, start=1)
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No detections at this threshold. Try lowering the confidence threshold.")


if not MODEL_PATH.is_file():
    st.error(f"Model weights were not found at `{MODEL_PATH}`.")
    st.stop()

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">AI-powered road safety</div>
      <h1>Helmet Vision</h1>
      <p>Upload an image or video to identify riders with and without helmets, with confidence scores for each result.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Detection settings")
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Higher values filter out detections with lower confidence scores.",
    )
    st.markdown(
        '<div class="sidebar-note"><strong>Privacy note</strong><br>'
        "Your uploaded files are processed by this app and are not saved to the project folder."
        "<br><br><strong>Confidence is not accuracy.</strong> It is the model's estimated certainty "
        "for a detection.</div>",
        unsafe_allow_html=True,
    )
    st.caption("Helmet Vision · Safety detection demo")

image_tab, video_tab = st.tabs(["🖼️  Image detection", "🎞️  Video detection"])

with image_tab:
    st.markdown('<div class="section-title">Analyze an image</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-hint">Choose one of the sample images or upload your own to see helmet detections and confidence scores.</div>',
        unsafe_allow_html=True,
    )
    sample_columns = st.columns(2, gap="large")
    for (sample_name, sample_path), column in zip(SAMPLE_IMAGES.items(), sample_columns):
        with column:
            if sample_path.is_file():
                st.image(str(sample_path), caption=f"Sample · {sample_name}", width="stretch")
            else:
                st.error(f"Sample image not found: `{sample_path}`")
    selected_sample = st.selectbox("Sample image to analyze", list(SAMPLE_IMAGES))
    uploaded_image = st.file_uploader(
        "Or upload your own image (overrides the sample)",
        type=["jpg", "jpeg", "png", "webp"],
        key="uploaded_image",
        help="Supported formats: JPG, PNG, WEBP",
    )
    if uploaded_image is not None:
        image_bytes = uploaded_image.getvalue()
        image_name = uploaded_image.name
    else:
        image_name = selected_sample
        sample_path = SAMPLE_IMAGES[selected_sample]
        image_bytes = sample_path.read_bytes() if sample_path.is_file() else b""

    if image_bytes:
        image_signature = hashlib.sha256(image_bytes).hexdigest()
        if st.button("Detect helmets", type="primary", key="detect_image"):
            with st.spinner("Analyzing image..."):
                model = load_model()
                source_image = decode_image(image_bytes)
                detected_image, image_counts, image_detections, _ = detect_frame(
                    model, source_image.copy(), confidence
                )
                st.session_state["image_result"] = {
                    "signature": image_signature,
                    "confidence": confidence,
                    "image": cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB),
                    "counts": dict(image_counts),
                    "detections": image_detections,
                }
        result = st.session_state.get("image_result")
        if (
            result
            and result["signature"] == image_signature
            and result["confidence"] == confidence
        ):
            original = cv2.cvtColor(decode_image(image_bytes), cv2.COLOR_BGR2RGB)
            st.markdown(
                '<div class="legend">'
                '<span class="legend-item"><i class="legend-dot legend-helmet"></i>With helmet</span>'
                '<span class="legend-item"><i class="legend-dot legend-no-helmet"></i>Without helmet</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            source_column, result_column = st.columns(2, gap="large")
            with source_column:
                st.image(original, caption=f"Original · {image_name}", width="stretch")
            with result_column:
                st.image(
                    result["image"],
                    caption="Detection result",
                    width="stretch",
                )
            st.markdown("#### Detection summary")
            render_summary(Counter(result["counts"]), result["detections"])
        else:
                st.info("Select **Detect helmets** to analyze this image.")
    else:
        st.info("Choose an available sample image or upload an image to get started.")

with video_tab:
    st.markdown('<div class="section-title">Analyze a video</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-hint">Preview the included sample video or upload your own for frame-by-frame detection with a confidence summary.</div>',
        unsafe_allow_html=True,
    )
    uploaded_video = st.file_uploader(
        "Or upload your own video (overrides the sample)",
        type=["mp4", "mov", "avi", "mkv"],
        key="uploaded_video",
        help="Supported formats: MP4, MOV, AVI, MKV",
    )
    if uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        video_name = uploaded_video.name
    elif SAMPLE_VIDEO.is_file():
        video_bytes = SAMPLE_VIDEO.read_bytes()
        video_name = SAMPLE_VIDEO.name
        st.video(video_bytes)
    else:
        video_bytes = b""
        video_name = "sample.mp4"
        st.error(f"Sample video not found: `{SAMPLE_VIDEO}`")

    if video_bytes:
        if uploaded_video is not None:
            st.video(video_bytes)
        video_signature = hashlib.sha256(video_bytes).hexdigest()
        result_key = f"{video_signature}:{confidence:.2f}"
        if st.button("Detect helmets in video", type="primary", key="detect_video"):
            progress = st.progress(0.0, text="Preparing video...")
            status = st.empty()
            try:
                with st.spinner("Processing video — longer clips may take a few minutes."):
                    result_video, video_stats = process_video(
                        video_bytes,
                        video_name,
                        confidence,
                        progress,
                        status,
                    )
                st.session_state["video_result"] = {
                    "key": result_key,
                    "video": result_video,
                    "stats": video_stats,
                }
            except (ValueError, RuntimeError) as error:
                st.error(str(error))

        result = st.session_state.get("video_result")
        if result and result["key"] == result_key:
            st.markdown("#### Detection result")
            st.video(result["video"])
            stat_columns = st.columns(5)
            stat_columns[0].metric("Frames analyzed", f'{result["stats"]["frames"]:,}')
            stat_columns[1].metric("Unique riders", f'{result["stats"]["people"]:,}')
            stat_columns[2].metric(
                "With helmet",
                f'{result["stats"]["with_helmet"]:,}',
            )
            stat_columns[3].metric(
                "Without helmet",
                f'{result["stats"]["without_helmet"]:,}',
            )
            stat_columns[4].metric(
                "Mean confidence",
                f'{result["stats"]["mean_confidence"]:.1%}'
                if result["stats"]["people"]
                else "—",
                help="Average per-rider detection confidence, not measured model accuracy.",
            )
            if result["stats"]["untracked_detections"]:
                untracked_count = result["stats"]["untracked_detections"]
                detection_word = "detection" if untracked_count == 1 else "detections"
                st.warning(
                    f"{untracked_count:,} {detection_word} could not be "
                    "assigned a track ID and are not included in the unique-rider totals."
                )
            st.download_button(
                "Download annotated video",
                data=result["video"],
                file_name=f"{Path(video_name).stem}_helmet_detection.mp4",
                mime="video/mp4",
                type="primary",
                key="download_video",
            )
            st.caption(
                "Video counts use object tracking to estimate unique riders; tracking can miss "
                "or split people. The annotated export has no audio."
            )
        elif (
            "video_result" not in st.session_state
            or st.session_state["video_result"]["key"] != result_key
        ):
            st.info("Select **Detect helmets in video** to start analysis.")

st.divider()
st.caption("Helmet Vision uses the project's trained YOLO model. Results are estimates and should not replace human review.")
