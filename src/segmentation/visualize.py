"""Rendering helpers: colour maps, overlays, statistics and legend markup."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from . import classes as C


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Map an integer label map to an RGB image using the class palette."""
    lut = C.color_lut()
    return lut[np.clip(np.asarray(mask, dtype=np.int32), 0, 255)]


def overlay_image(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend the colour-coded segmentation over the original image."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    colors = colorize_mask(mask).astype(np.float32)
    base = np.asarray(image_rgb, dtype=np.float32)
    if base.shape != colors.shape:
        raise ValueError("image and mask must have the same height and width")
    blended = base * (1.0 - alpha) + colors * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def stats_from_counts(counts: np.ndarray) -> list[dict]:
    """Build descending coverage statistics from a per-class pixel histogram."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(sum(int(counts[cls.id]) for cls in C.CLASSES if cls.id < counts.size))
    if total <= 0:
        return []

    stats: list[dict] = []
    for cls in C.CLASSES:
        if cls.id >= counts.size:
            continue
        pixels = int(counts[cls.id])
        if pixels <= 0:
            continue
        stats.append(
            {
                "id": cls.id,
                "name": cls.name,
                "group": cls.group,
                "color": cls.color,
                "hex": cls.hex,
                "pixels": pixels,
                "percent": pixels / total * 100.0,
            }
        )
    stats.sort(key=lambda item: item["pixels"], reverse=True)
    return stats


def class_stats(mask: np.ndarray) -> list[dict]:
    """Coverage statistics for one label map."""
    counts = np.bincount(np.asarray(mask, dtype=np.int64).ravel(), minlength=256)
    return stats_from_counts(counts)


def png_bytes(array_rgb: np.ndarray) -> bytes:
    """Encode an RGB array as PNG bytes for previews and downloads."""
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array_rgb, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def legend_html(detected_ids: list[int]) -> str:
    """Colour-coded legend limited to the classes present in the result."""
    detected = set(int(i) for i in detected_ids)
    blocks: list[str] = []
    for group, items in C.groups().items():
        visible = [cls for cls in items if cls.id in detected]
        if not visible:
            continue
        rows = "".join(
            f'<div class="legend-item"><span class="swatch" style="background:{cls.hex}"></span>{cls.name}</div>'
            for cls in visible
        )
        blocks.append(f'<div class="legend-group"><h4>{group}</h4>{rows}</div>')
    return f'<div class="legend-grid">{"".join(blocks)}</div>'


def detected_rows_html(stats: list[dict]) -> str:
    """Table-like markup listing detected classes with coverage bars."""
    if not stats:
        return '<p class="empty-note">No classes detected.</p>'

    top = max(item["percent"] for item in stats) or 1.0
    rows = []
    for item in stats:
        width = max(2.0, item["percent"] / top * 100.0)
        rows.append(
            f'<div class="cls-row">'
            f'<span class="swatch" style="background:{item["hex"]}"></span>'
            f'<span class="cls-name">{item["name"]}'
            f'<span class="cls-bar"><span style="width:{width:.1f}%"></span></span></span>'
            f'<span class="cls-group">{item["group"]}</span>'
            f'<span class="cls-pct">{item["percent"]:.1f}%</span>'
            f"</div>"
        )
    return "".join(rows)
