"""Lane-marking extraction.

Cityscapes annotates the whole asphalt area as *road* and does not label the
painted lane lines separately.  To satisfy the project requirement of
detecting lane markings, we derive them from the road region with a small,
explainable OpenCV heuristic:

* road paint is much brighter than the asphalt around it, so we compare each
  pixel with a median-filtered background estimate (local contrast) instead of
  using a fixed brightness threshold, which would fail on bright concrete;
* white paint is bright and almost colourless, yellow paint has a warm hue;
* candidates must fall inside the predicted road mask;
* tiny speckles and large solid blocks are removed.

No second neural network is needed, so the pipeline stays light.
"""

from __future__ import annotations

import cv2
import numpy as np


def extract_lane_markings(image_rgb: np.ndarray, road_mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask of painted lane markings inside ``road_mask``.

    Args:
        image_rgb: ``H x W x 3`` RGB image.
        road_mask: boolean ``H x W`` mask of pixels predicted as road.

    Returns:
        Boolean ``H x W`` mask with ``True`` where road paint was found.
    """
    if image_rgb is None or road_mask is None:
        raise ValueError("image_rgb and road_mask are required")

    road_mask = np.asarray(road_mask).astype(bool)
    empty = np.zeros(road_mask.shape, dtype=bool)
    if image_rgb.shape[:2] != road_mask.shape or not road_mask.any():
        return empty

    rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = cv2.split(hsv)

    # Local background brightness (median over a window much wider than a line).
    background = cv2.medianBlur(val, 31)
    contrast = val.astype(np.int16) - background.astype(np.int16)

    white_paint = (val >= 160) & (sat <= 50) & (contrast >= 22)
    yellow_paint = (hue >= 15) & (hue <= 42) & (sat >= 85) & (val >= 125) & (contrast >= 12)

    paint = ((white_paint | yellow_paint).astype(np.uint8)) * 255

    # Lane paint is only meaningful on the drivable surface (slightly dilated so
    # lines running along the road boundary are not cut in half).
    road = road_mask.astype(np.uint8) * 255
    road = cv2.dilate(road, np.ones((5, 5), np.uint8), iterations=1)
    paint = cv2.bitwise_and(paint, road)

    # Remove speckle, then bridge anti-aliasing gaps.
    paint = cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    paint = cv2.morphologyEx(paint, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(paint, connectivity=8)
    cleaned = np.zeros_like(paint)
    min_area = max(30, int(0.00002 * paint.size))

    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        width = int(stats[idx, cv2.CC_STAT_WIDTH])
        height = int(stats[idx, cv2.CC_STAT_HEIGHT])
        # Reject solid painted blocks (walls, white boxes): road paint is thin.
        if area > 0.75 * width * height and min(width, height) > 40:
            continue
        cleaned[labels == idx] = 255

    return cleaned > 0
