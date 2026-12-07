"""Video processing: sample frames, segment them and build an animated preview."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from .visualize import overlay_image

AnalyseFn = Callable[[Image.Image], tuple[np.ndarray, float]]


def process_video(
    video_path: str | Path,
    analyse_fn: AnalyseFn,
    max_seconds: float = 4.0,
    fps: int = 3,
    width: int = 480,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict:
    """Segment a sampled clip and return an animated GIF plus statistics.

    Frames are sampled (never every frame) so a short clip stays fast on a
    free CPU host.  Each output frame is the original frame next to its
    colour-coded overlay.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("Could not open the uploaded video. Try an MP4 (H.264) file.")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / source_fps if frame_count else float(max_seconds)
    usable = max(0.5, min(duration, float(max_seconds)))
    target_frames = max(1, int(round(usable * fps)))
    step = max(1, int(round(source_fps / fps)))

    frames: list[Image.Image] = []
    counts = np.zeros(256, dtype=np.int64)
    started = time.perf_counter()
    index = 0
    saved = 0

    while saved < target_frames:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if index % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, frame_width = rgb.shape[:2]
            scale = width / float(frame_width)
            resized = cv2.resize(
                rgb,
                (width, max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            mask, _ = analyse_fn(Image.fromarray(resized))
            counts += np.bincount(np.asarray(mask, dtype=np.int64).ravel(), minlength=256)

            overlay = overlay_image(resized, mask, 0.55)
            divider = np.full((resized.shape[0], 4, 3), 12, dtype=np.uint8)
            panel = np.concatenate([resized, divider, overlay], axis=1)
            frames.append(
                Image.fromarray(panel).quantize(colors=128, method=Image.Quantize.FASTOCTREE)
            )

            saved += 1
            if progress_cb is not None:
                progress_cb(saved / target_frames, f"Segmented frame {saved} of {target_frames}")
        index += 1

    capture.release()

    if not frames:
        raise ValueError("No frames could be read from this video.")

    buffer = io.BytesIO()
    frames[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=max(40, int(1000 / fps)),
        loop=0,
        optimize=True,
        disposal=2,
    )

    return {
        "gif": buffer.getvalue(),
        "frames": saved,
        "elapsed": time.perf_counter() - started,
        "counts": counts,
        "sampled_fps": fps,
        "source_seconds": duration,
    }
