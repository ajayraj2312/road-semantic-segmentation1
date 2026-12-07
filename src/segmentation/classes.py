"""Class catalogue for the Cityscapes road-scene segmentation model.

The pretrained model used by this project is
``nvidia/segformer-b0-finetuned-cityscapes-1024-1024``, which predicts the 19
Cityscapes ``trainId`` classes (0-18).  We add one *derived* class, lane
markings (id 19), that is extracted from the road region with a colour
heuristic in :mod:`src.segmentation.lane`.

Every class has its own colour so the segmentation map can be read at a
glance, and every class belongs to a human friendly group used by the legend.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
MODEL_LABEL = "SegFormer-B0 · Cityscapes"
BACKBONE = "SegFormer (MiT-B0)"
PARAMETERS = "3.7 M"
MODEL_INPUT = "1024 × 1024"

LANE_MARKING_ID = 19


@dataclass(frozen=True)
class RoadClass:
    """One semantic category of the model."""

    id: int
    name: str
    group: str
    color: tuple[int, int, int]
    derived: bool = False

    @property
    def hex(self) -> str:
        return "#{:02X}{:02X}{:02X}".format(*self.color)


# Cityscapes trainIds 0-18, in model order, followed by the derived lane class.
CLASSES: tuple[RoadClass, ...] = (
    RoadClass(0, "Road", "Road surface", (99, 102, 241)),
    RoadClass(1, "Sidewalk", "Road surface", (236, 72, 153)),
    RoadClass(2, "Building", "Surroundings", (148, 163, 184)),
    RoadClass(3, "Wall", "Surroundings", (100, 116, 139)),
    RoadClass(4, "Fence", "Surroundings", (180, 168, 150)),
    RoadClass(5, "Pole", "Traffic controls", (125, 133, 148)),
    RoadClass(6, "Traffic light", "Traffic controls", (250, 204, 21)),
    RoadClass(7, "Traffic sign", "Traffic controls", (249, 115, 22)),
    RoadClass(8, "Vegetation", "Surroundings", (34, 197, 94)),
    RoadClass(9, "Terrain", "Surroundings", (132, 204, 22)),
    RoadClass(10, "Sky", "Surroundings", (56, 189, 248)),
    RoadClass(11, "Pedestrian", "Pedestrians", (239, 68, 68)),
    RoadClass(12, "Rider", "Pedestrians", (190, 24, 93)),
    RoadClass(13, "Car", "Vehicles", (13, 148, 136)),
    RoadClass(14, "Truck", "Vehicles", (15, 118, 110)),
    RoadClass(15, "Bus", "Vehicles", (2, 132, 199)),
    RoadClass(16, "Train", "Vehicles", (30, 64, 175)),
    RoadClass(17, "Motorcycle", "Vehicles", (217, 70, 239)),
    RoadClass(18, "Bicycle", "Vehicles", (251, 191, 36)),
    RoadClass(19, "Lane marking", "Road surface", (255, 255, 255), derived=True),
)

BY_ID: dict[int, RoadClass] = {cls.id: cls for cls in CLASSES}

GROUP_ORDER: tuple[str, ...] = (
    "Road surface",
    "Vehicles",
    "Pedestrians",
    "Traffic controls",
    "Surroundings",
)

# Fast id -> RGB lookup table used by :mod:`visualize`.
_COLOR_LUT = np.zeros((256, 3), dtype=np.uint8)
for _cls in CLASSES:
    _COLOR_LUT[_cls.id] = _cls.color


def color_lut() -> np.ndarray:
    """Return the 256-entry RGB lookup table for class ids."""
    return _COLOR_LUT


def groups() -> dict[str, list[RoadClass]]:
    """Return classes grouped for the legend, in display order."""
    grouped: dict[str, list[RoadClass]] = {name: [] for name in GROUP_ORDER}
    for cls in CLASSES:
        grouped.setdefault(cls.group, []).append(cls)
    return grouped


def name_of(class_id: int) -> str:
    """Human readable name for a class id."""
    cls = BY_ID.get(int(class_id))
    return cls.name if cls else f"Class {class_id}"
