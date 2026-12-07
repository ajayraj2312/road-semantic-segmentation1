"""Inference engine around the pretrained SegFormer Cityscapes model."""

from __future__ import annotations

import os
import time
from functools import lru_cache

# Keep CPU inference predictable and avoid tokenizer thread warnings.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import (  # noqa: E402
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

from . import classes as C  # noqa: E402
from .lane import extract_lane_markings  # noqa: E402

MODEL_ID = C.MODEL_ID
MODEL_LABEL = C.MODEL_LABEL

torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
_DEVICE = torch.device("cpu")


@lru_cache(maxsize=1)
def load_model() -> tuple[SegformerImageProcessor, SegformerForSemanticSegmentation]:
    """Download (once) and cache the processor and the network."""
    processor = SegformerImageProcessor.from_pretrained(MODEL_ID, do_reduce_labels=False)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
    model.to(_DEVICE)
    model.eval()
    return processor, model


def model_is_loaded() -> bool:
    """True when the weights are already cached in this process."""
    return load_model.cache_info().currsize > 0


def _predict(image: Image.Image, input_size: int | None = None) -> np.ndarray:
    """Return the ``H x W`` uint8 label map for ``image``."""
    processor, model = load_model()
    kwargs = {"size": {"height": input_size, "width": input_size}} if input_size else {}
    inputs = processor(images=image, return_tensors="pt", **kwargs)
    inputs = {key: value.to(_DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits  # (1, 19, H/4, W/4)
        upsampled = torch.nn.functional.interpolate(
            logits,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )
        return upsampled.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()


def analyse_image(
    image: Image.Image,
    input_size: int | None = None,
) -> tuple[np.ndarray, float]:
    """Segment ``image`` and return ``(label_map, processing_seconds)``.
    
    The returned label map contains the 19 model classes plus the derived
    lane-marking class (id 19), which is carved out of the road pixels.
    """
    image = image.convert("RGB")
    rgb = np.asarray(image)
    start = time.perf_counter()

    mask = _predict(image, input_size=input_size)

    lane = extract_lane_markings(rgb, mask == 0)
    if lane.any():
        mask = mask.copy()
        mask[lane] = C.LANE_MARKING_ID

    return mask, time.perf_counter() - start
