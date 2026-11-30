from __future__ import annotations

from typing import Optional

# Fixed 10 RoadLabel ADAS classes (must stay strictly aligned with src/types.ts)
ADAS_CLASSES: tuple[str, ...] = (
    "pedestrian",
    "car",
    "two-wheeler",
    "auto-rickshaw",
    "bus/truck",
    "animal",
    "traffic sign",
    "traffic light",
    "pothole",
    "speed breaker",
)

ADAS_CLASS_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(ADAS_CLASSES)}

# Standard COCO-80 1-indexed class IDs (used by RF-DETR pretrained COCO weights)
# mapped cleanly into the 10-class RoadLabel ADAS taxonomy.
COCO_ID_TO_NAME: dict[int, str] = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
    10: "traffic light",
    13: "stop sign",
    14: "parking meter",
    16: "bird",
    17: "cat",
    18: "dog",
    19: "horse",
    20: "sheep",
    21: "cow",
    22: "elephant",
    23: "bear",
}

COCO_NAME_TO_ADAS: dict[str, str] = {
    "person": "pedestrian",
    "pedestrian": "pedestrian",
    "car": "car",
    "bicycle": "two-wheeler",
    "motorcycle": "two-wheeler",
    "motorbike": "two-wheeler",
    "scooter": "two-wheeler",
    "two-wheeler": "two-wheeler",
    "auto-rickshaw": "auto-rickshaw",
    "auto rickshaw": "auto-rickshaw",
    "autorickshaw": "auto-rickshaw",
    "rickshaw": "auto-rickshaw",
    "tuk-tuk": "auto-rickshaw",
    "bus": "bus/truck",
    "truck": "bus/truck",
    "bus/truck": "bus/truck",
    "cow": "animal",
    "dog": "animal",
    "horse": "animal",
    "sheep": "animal",
    "cat": "animal",
    "elephant": "animal",
    "bear": "animal",
    "bird": "animal",
    "cattle": "animal",
    "animal": "animal",
    "stop sign": "traffic sign",
    "traffic sign": "traffic sign",
    "parking meter": "traffic sign",
    "traffic light": "traffic light",
    "pothole": "pothole",
    "speed breaker": "speed breaker",
    "speed bump": "speed breaker",
}

COCO_MAPPED_ADAS_CLASSES: tuple[str, ...] = (
    "pedestrian",
    "car",
    "two-wheeler",
    "bus/truck",
    "animal",
    "traffic sign",
    "traffic light",
)

CUSTOM_FINETUNE_ONLY_CLASSES: tuple[str, ...] = (
    "auto-rickshaw",
    "pothole",
    "speed breaker",
)


def map_class_id_to_adas(
    class_id: int,
    *,
    is_custom_10class: bool,
    custom_class_names: Optional[dict[int, str]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """
    Maps a detector integer class ID into one of the 10 fixed RoadLabel ADAS classes.
    Returns (adas_class_name, raw_source_label).
    """
    if is_custom_10class:
        if custom_class_names and class_id in custom_class_names:
            raw = custom_class_names[class_id].strip().lower()
            mapped = COCO_NAME_TO_ADAS.get(raw)
            return mapped, raw
        # Support both 0-indexed (0..9) and 1-indexed COCO export (1..10)
        if 0 <= class_id < len(ADAS_CLASSES):
            cls_name = ADAS_CLASSES[class_id]
            return cls_name, cls_name
        if 1 <= class_id <= len(ADAS_CLASSES):
            cls_name = ADAS_CLASSES[class_id - 1]
            return cls_name, cls_name
        return None, None

    # Pretrained COCO RF-DETR weights use COCO category IDs (1..90)
    raw_name = COCO_ID_TO_NAME.get(class_id)
    if not raw_name:
        return None, None
    return COCO_NAME_TO_ADAS.get(raw_name), raw_name
