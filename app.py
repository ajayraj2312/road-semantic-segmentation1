"""Road Semantic Segmentation in Autonomous Cars — Streamlit dashboard."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.segmentation import classes as C
from src.segmentation.engine import MODEL_LABEL, analyse_image, model_is_loaded
from src.segmentation.video import process_video
from src.segmentation.visualize import (
    class_stats,
    colorize_mask,
    detected_rows_html,
    legend_html,
    overlay_image,
    png_bytes,
    stats_from_counts,
)

ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "Highway dashcam": ROOT / "assets" / "sample_road.jpg",
    "City street": ROOT / "assets" / "sample_city.jpg",
}
IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]
MAX_DISPLAY_SIDE = 1800

st.set_page_config(
    page_title="Road Semantic Segmentation",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap");

html, body, [class*="css"] { font-family: "Inter", system-ui, -apple-system, sans-serif; }

.stApp {
  background:
    radial-gradient(1200px 620px at 8% -12%, rgba(124,108,255,.20), transparent 60%),
    radial-gradient(900px 520px at 95% 0%, rgba(56,189,248,.12), transparent 55%),
    #080b16;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; padding-bottom: 3.5rem; max-width: 1220px; }
h1, h2, h3 { font-family: "Space Grotesk", "Inter", sans-serif; letter-spacing: -.02em; }

.hero {
  border: 1px solid rgba(255,255,255,.08);
  background: linear-gradient(135deg, rgba(124,108,255,.18), rgba(56,189,248,.06) 55%, rgba(255,255,255,.01));
  border-radius: 24px;
  padding: 30px 34px 28px;
  box-shadow: 0 30px 80px -50px rgba(124,108,255,.9);
}
.hero .eyebrow { font-size: .7rem; font-weight: 600; letter-spacing: .2em; text-transform: uppercase; color: #a5b4fc; }
.hero h1 { font-size: clamp(1.75rem, 3.2vw, 2.55rem); line-height: 1.12; margin: .55rem 0 .5rem; color: #f4f6ff; font-weight: 700; }
.hero h1 em { font-style: normal; color: #a78bfa; }
.hero p { margin: 0; max-width: 74ch; color: #aab3cc; font-size: .96rem; line-height: 1.65; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
.chips span {
  font-size: .72rem; padding: 5px 11px; border-radius: 999px; color: #c7d2fe;
  border: 1px solid rgba(167,139,250,.32); background: rgba(124,108,255,.12);
}

.section-label { margin: 22px 0 10px; font-size: .72rem; font-weight: 600; letter-spacing: .16em; text-transform: uppercase; color: #7783a3; }

[data-testid="stMetric"] { background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.07); border-radius: 16px; padding: 14px 18px; }
[data-testid="stMetricLabel"] p { color: #8b96b4; font-size: .76rem !important; }
[data-testid="stMetricValue"] { color: #f2f5ff; font-size: 1.4rem; font-weight: 600; }

.stButton > button { border-radius: 12px; font-weight: 600; border: 1px solid rgba(255,255,255,.12); }
.stButton > button[kind="primary"] { background: linear-gradient(135deg, #7c6cff, #4f8bff); border: 0; }
.stButton > button[kind="primary"]:hover { filter: brightness(1.08); }
.stDownloadButton > button { border-radius: 12px; }

[data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.02); border: 1px dashed rgba(148,163,184,.35); border-radius: 16px; padding: 20px; }
[data-testid="stImage"] img { border-radius: 14px; border: 1px solid rgba(255,255,255,.08); }

.legend-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(168px, 1fr)); gap: 10px; }
.legend-group { border: 1px solid rgba(255,255,255,.07); background: rgba(255,255,255,.02); border-radius: 14px; padding: 12px 14px; }
.legend-group h4 { margin: 0 0 8px; font-size: .66rem; letter-spacing: .12em; text-transform: uppercase; color: #8b96b4; font-weight: 600; }
.legend-item { display: flex; align-items: center; gap: 8px; font-size: .84rem; color: #dce3f5; padding: 3px 0; }
.swatch { width: 13px; height: 13px; border-radius: 4px; flex: none; box-shadow: inset 0 0 0 1px rgba(255,255,255,.22); }

.table-card { border: 1px solid rgba(255,255,255,.07); background: rgba(255,255,255,.02); border-radius: 16px; padding: 4px 16px; }
.cls-row { display: grid; grid-template-columns: 14px 1fr 92px 58px; align-items: center; gap: 10px; padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,.05); font-size: .86rem; }
.cls-row:last-child { border-bottom: 0; }
.cls-name { display: flex; flex-direction: column; color: #e8edfb; font-weight: 500; }
.cls-bar { display: block; height: 3px; margin-top: 5px; border-radius: 999px; background: rgba(255,255,255,.07); overflow: hidden; }
.cls-bar > span { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #7c6cff, #38bdf8); }
.cls-group { color: #7c89a8; font-size: .64rem; text-transform: uppercase; letter-spacing: .07em; }
.cls-pct { text-align: right; color: #c7d2fe; font-weight: 600; font-variant-numeric: tabular-nums; }

.empty-card { margin-top: 18px; border: 1px dashed rgba(148,163,184,.3); border-radius: 18px; padding: 34px; text-align: center; color: #93a0bd; background: rgba(255,255,255,.015); }
.empty-note { color: #93a0bd; padding: 12px; }

.side-brand { font-family: "Space Grotesk", sans-serif; font-size: 1.25rem; font-weight: 700; color: #eef2ff; margin-bottom: 12px; }
.side-brand span { color: #a78bfa; }
.side-card { border: 1px solid rgba(255,255,255,.07); background: rgba(255,255,255,.03); border-radius: 16px; padding: 14px 16px; margin: 4px 0 14px; }
.side-label { font-size: .64rem; letter-spacing: .14em; text-transform: uppercase; color: #7783a3; }
.side-value { font-size: .98rem; font-weight: 600; color: #eef2ff; margin: 4px 0 6px; }
.side-meta { font-size: .77rem; color: #93a0bd; line-height: 1.55; }
.side-legend { display: flex; flex-wrap: wrap; gap: 6px 14px; }
.side-legend .legend-item { font-size: .78rem; }

footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

state = st.session_state
state.setdefault("uploader_nonce", 0)
state.setdefault("image_bytes", None)
state.setdefault("image_name", None)
state.setdefault("analysis", None)
state.setdefault("video_result", None)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def decode_image(data: bytes) -> Image.Image:
    """Decode upload bytes to a display-sized RGB image."""
    image = Image.open(io.BytesIO(data))
    image = ImageOps.exif_transpose(image).convert("RGB")
    if max(image.size) > MAX_DISPLAY_SIDE:
        image.thumbnail((MAX_DISPLAY_SIDE, MAX_DISPLAY_SIDE), Image.LANCZOS)
    return image


def run_analysis(image: Image.Image) -> dict:
    mask, elapsed = analyse_image(image)
    return {"mask": mask, "elapsed": elapsed, "rgb": np.asarray(image), "size": image.size}


def classes_csv(stats: list[dict]) -> str:
    lines = ["class,group,pixels,coverage_percent"]
    for item in stats:
        lines.append(f'{item["name"]},{item["group"]},{item["pixels"]},{item["percent"]:.3f}')
    return "\n".join(lines) + "\n"


def render_stats(stats: list[dict]) -> None:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown('<div class="section-label">Detected classes</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="table-card">{detected_rows_html(stats)}</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-label">Colour legend</div>', unsafe_allow_html=True)
        st.markdown(legend_html([item["id"] for item in stats]), unsafe_allow_html=True)


def render_metrics(analysis: dict, stats: list[dict]) -> None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Processing time", f"{analysis['elapsed']:.2f} s")
    col2.metric("Classes detected", f"{len(stats)}")
    col3.metric("Image size", f"{analysis['size'][0]} × {analysis['size'][1]}")
    col4.metric("Model", "SegFormer-B0")


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="hero">
  <div class="eyebrow">Final year project · Computer vision for autonomous driving</div>
  <h1>Road Semantic Segmentation <em>in Autonomous Cars</em></h1>
  <p>Upload a road or traffic photograph and a pretrained SegFormer network labels every pixel:
     road, lane markings, sidewalks, vehicles, pedestrians, traffic signs, sky and surroundings.
     Each category gets its own colour, with segmentation maps, overlays, coverage statistics and
     processing time shown side by side.</p>
  <div class="chips"><span>PyTorch</span><span>SegFormer-B0 · Cityscapes</span><span>OpenCV</span><span>Streamlit</span><span>CPU inference</span></div>
</div>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown('<div class="side-brand">Road<span>Seg</span></div>', unsafe_allow_html=True)
    st.markdown(
        f"""
<div class="side-card">
  <div class="side-label">Pretrained model</div>
  <div class="side-value">{C.MODEL_ID}</div>
  <div class="side-meta">{C.BACKBONE} · {C.PARAMETERS} parameters<br/>
  Trained on Cityscapes (19 classes)<br/>Input {C.MODEL_INPUT} · PyTorch</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">Overlay strength</div>', unsafe_allow_html=True)
    alpha = st.slider("Overlay opacity", 0.2, 0.9, 0.55, 0.05, label_visibility="collapsed")
    st.caption("Controls how strongly the colour mask covers the photograph.")

    st.markdown('<div class="section-label">Sample images</div>', unsafe_allow_html=True)
    sample_choice = st.selectbox(
        "Sample scene",
        [name for name, path in SAMPLES.items() if path.exists()],
        label_visibility="collapsed",
    )
    if st.button("Load sample image", use_container_width=True):
        sample_path = SAMPLES[sample_choice]
        state.image_bytes = sample_path.read_bytes()
        state.image_name = sample_path.name
        state.analysis = None
        state.uploader_nonce += 1
        st.rerun()

    with st.expander("All supported classes"):
        chips = "".join(
            f'<div class="legend-item"><span class="swatch" style="background:{cls.hex}"></span>'
            f'{cls.name}{" (derived)" if cls.derived else ""}</div>'
            for cls in C.CLASSES
        )
        st.markdown(f'<div class="side-legend">{chips}</div>', unsafe_allow_html=True)
        st.caption(
            "The 19 base classes come from the Cityscapes-trained model. "
            "Lane markings are derived from painted pixels inside the road mask."
        )

    st.caption("Runs entirely on CPU · no GPU or account needed")


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab_image, tab_video = st.tabs(["Image segmentation", "Video segmentation"])

with tab_image:
    st.markdown('<div class="section-label">01 · Upload a road image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload a road or traffic image",
        type=IMAGE_TYPES,
        key=f"uploader_{state.uploader_nonce}",
        label_visibility="collapsed",
    )

    if uploaded is not None:
        data = uploaded.getvalue()
        if data != state.image_bytes:
            state.image_bytes = data
            state.image_name = uploaded.name
            state.analysis = None

    col_a, col_b, col_c = st.columns([1.15, 0.85, 1.6])
    process_clicked = col_a.button(
        "Analyse image",
        type="primary",
        use_container_width=True,
        disabled=state.image_bytes is None,
    )
    reset_clicked = col_b.button("↺ Reset", use_container_width=True)

    if state.image_bytes is None:
        col_c.caption("Upload an image, or load the built-in sample image from the sidebar.")
    else:
        col_c.caption(f"**{state.image_name}** · {len(state.image_bytes) / 1024:,.0f} KB")

    if reset_clicked:
        state.image_bytes = None
        state.image_name = None
        state.analysis = None
        state.video_result = None
        state.uploader_nonce += 1
        st.rerun()

    if process_clicked and state.image_bytes:
        try:
            image = decode_image(state.image_bytes)
            message = (
                "Running SegFormer inference…"
                if model_is_loaded()
                else "First run: downloading model weights (~15 MB) and running SegFormer…"
            )
            with st.spinner(message):
                state.analysis = run_analysis(image)
            st.toast("Segmentation complete", icon="✅")
        except Exception as exc:  # surfaced to the user instead of crashing the app
            st.error(f"Could not process this image: {exc}")

    analysis = state.analysis
    if analysis is None:
        st.markdown(
            '<div class="empty-card">Upload a road image and press <b>Analyse image</b> '
            "to generate the segmentation map.</div>",
            unsafe_allow_html=True,
        )
    else:
        stats = class_stats(analysis["mask"])
        render_metrics(analysis, stats)

        st.markdown('<div class="section-label">02 · Original and segmented output</div>', unsafe_allow_html=True)
        col_original, col_segmented = st.columns(2, gap="large")
        with col_original:
            st.image(analysis["rgb"], caption="Original image", use_container_width=True)
        with col_segmented:
            st.image(colorize_mask(analysis["mask"]), caption="Segmentation map (class colours)", use_container_width=True)

        st.markdown('<div class="section-label">03 · Colour overlay on the original</div>', unsafe_allow_html=True)
        overlay = overlay_image(analysis["rgb"], analysis["mask"], alpha)
        st.image(overlay, caption="Semantic overlay", use_container_width=True)

        st.markdown('<div class="section-label">04 · Detection summary</div>', unsafe_allow_html=True)
        render_stats(stats)

        st.markdown('<div class="section-label">05 · Download results</div>', unsafe_allow_html=True)
        down1, down2, down3 = st.columns(3)
        down1.download_button(
            "Download overlay PNG",
            png_bytes(overlay),
            file_name="road_segmentation_overlay.png",
            mime="image/png",
            use_container_width=True,
        )
        down2.download_button(
            "Download mask PNG",
            png_bytes(colorize_mask(analysis["mask"])),
            file_name="road_segmentation_mask.png",
            mime="image/png",
            use_container_width=True,
        )
        down3.download_button(
            "Download classes CSV",
            classes_csv(stats).encode("utf-8"),
            file_name="detected_classes.csv",
            mime="text/csv",
            use_container_width=True,
        )

with tab_video:
    st.markdown('<div class="section-label">Optional · Road video</div>', unsafe_allow_html=True)
    st.caption(
        "Upload a short road clip (MP4 / MOV / AVI). Frames are sampled instead of processed one by one, "
        "so a few seconds of video stays fast on a free CPU host."
    )

    video_file = st.file_uploader(
        "Upload a road video",
        type=VIDEO_TYPES,
        key="video_uploader",
        label_visibility="collapsed",
    )

    vid_a, vid_b, vid_c = st.columns([1, 1, 1.3])
    max_seconds = vid_a.slider("Clip length (seconds)", 2, 10, 4)
    sample_fps = vid_b.select_slider("Sampled frames per second", options=[2, 3, 4, 5], value=3)
    run_video = vid_c.button(
        "Process video",
        type="primary",
        use_container_width=True,
        disabled=video_file is None,
    )

    if run_video and video_file is not None:
        suffix = Path(video_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(video_file.getvalue())
            temp_path = Path(handle.name)

        progress = st.progress(0.0, text="Starting…")
        try:
            with st.spinner("Segmenting video frames…"):
                state.video_result = process_video(
                    temp_path,
                    analyse_fn=lambda frame: analyse_image(frame, input_size=512),
                    max_seconds=float(max_seconds),
                    fps=int(sample_fps),
                    progress_cb=lambda fraction, text: progress.progress(min(fraction, 1.0), text=text),
                )
            progress.empty()
            st.toast("Video processed", icon="✅")
        except Exception as exc:  # surfaced to the user instead of crashing the app
            progress.empty()
            st.error(f"Could not process this video: {exc}")
        finally:
            temp_path.unlink(missing_ok=True)

    video_result = state.video_result
    if video_result is None:
        st.markdown(
            '<div class="empty-card">Upload a road video to preview frame-by-frame segmentation '
            "as a side-by-side animation.</div>",
            unsafe_allow_html=True,
        )
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Frames segmented", video_result["frames"])
        m2.metric("Processing time", f"{video_result['elapsed']:.1f} s")
        m3.metric("Sampled FPS", video_result["sampled_fps"])
        m4.metric("Time / frame", f"{video_result['elapsed'] / video_result['frames']:.2f} s")

        st.markdown('<div class="section-label">Original vs overlay</div>', unsafe_allow_html=True)
        st.image(
            video_result["gif"],
            caption="Left: original frame · Right: semantic overlay",
            use_container_width=True,
        )

        video_stats = stats_from_counts(video_result["counts"])
        render_stats(video_stats)

        st.download_button(
            "Download preview GIF",
            video_result["gif"],
            file_name="road_segmentation_preview.gif",
            mime="image/gif",
            use_container_width=True,
        )

st.markdown('<div class="section-label">How it works</div>', unsafe_allow_html=True)
with st.expander("Pipeline, model and supported classes"):
    st.markdown(
        """
1. **Upload** — the image is decoded with Pillow, EXIF-corrected and capped to 1800 px for display.
2. **Pre-process** — `SegformerImageProcessor` normalises the image and resizes it to 1024 × 1024.
3. **Segment** — `nvidia/segformer-b0-finetuned-cityscapes-1024-1024`, a SegFormer (MiT-B0) transformer
   trained on Cityscapes, predicts a class for every pixel. Logits are upsampled back to the original size.
4. **Refine** — bright white/yellow paint inside the predicted road is separated as *lane markings*
   (OpenCV HSV thresholding + morphological cleaning), a category Cityscapes does not label directly.
5. **Render** — the 19 Cityscapes classes plus lane markings are colour-coded, blended over the photo and
   summarised as per-class pixel coverage and processing time.
        """
    )
    st.caption(
        "Model: nvidia/segformer-b0-finetuned-cityscapes-1024-1024 (Cityscapes 19-class trainIds). "
        "Weights are downloaded automatically from the Hugging Face Hub on first use."
    )
