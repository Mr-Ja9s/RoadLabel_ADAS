from __future__ import annotations

import base64
import hashlib
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import settings


@dataclass(frozen=True)
class PreprocessedImage:
    rgb: np.ndarray  # H x W x 3 uint8 RGB
    bgr: np.ndarray  # H x W x 3 uint8 BGR
    orig_width: int
    orig_height: int
    work_width: int
    work_height: int
    sha256: str
    preprocess_ms: float


def decode_base64_image(image_base64: str) -> bytes:
    """Safely decodes raw base64 or data-URI base64 string with size validation."""
    raw_str = image_base64.strip()
    if "," in raw_str and raw_str[:64].lower().startswith("data:image/"):
        raw_str = raw_str.split(",", 1)[1]

    # Rough decoded byte size check before allocating memory
    estimated_bytes = (len(raw_str) * 3) // 4
    if estimated_bytes > settings.max_image_bytes:
        raise ValueError(
            f"Image exceeds maximum allowed size ({settings.max_image_bytes // (1024 * 1024)} MB)."
        )

    try:
        raw_bytes = base64.b64decode(raw_str, validate=False)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc

    if len(raw_bytes) < 32:
        raise ValueError("Decoded image payload is empty or too small.")
    if len(raw_bytes) > settings.max_image_bytes:
        raise ValueError(
            f"Decoded image exceeds maximum allowed size ({settings.max_image_bytes // (1024 * 1024)} MB)."
        )
    return raw_bytes


def apply_low_light_clahe(bgr: np.ndarray) -> np.ndarray:
    """Applies LAB-space CLAHE contrast normalization for dark/monsoon Indian road scenes."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_image_bytes(
    raw_bytes: bytes,
    *,
    max_edge: int = 1280,
    enhance_low_light: bool = False,
) -> PreprocessedImage:
    """
    Decodes image bytes with OpenCV, computes SHA-256 content digest for caching,
    optionally enhances low-light contrast, and downscales oversized images while
    preserving exact aspect ratio so normalized [0..1] boxes remain pixel-accurate.
    """
    t0 = time.perf_counter()
    digest = hashlib.sha256(raw_bytes).hexdigest()

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("OpenCV could not decode image. Ensure it is a valid JPG, PNG, or WEBP file.")

    orig_h, orig_w = bgr.shape[:2]
    if orig_w < 16 or orig_h < 16:
        raise ValueError(f"Image dimensions ({orig_w}x{orig_h}) are too small for detection.")

    work_bgr = bgr
    longest = max(orig_w, orig_h)
    if longest > max_edge:
        scale = max_edge / float(longest)
        new_w = max(16, int(round(orig_w * scale)))
        new_h = max(16, int(round(orig_h * scale)))
        work_bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if enhance_low_light:
        work_bgr = apply_low_light_clahe(work_bgr)

    rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
    work_h, work_w = rgb.shape[:2]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PreprocessedImage(
        rgb=rgb,
        bgr=work_bgr,
        orig_width=orig_w,
        orig_height=orig_h,
        work_width=work_w,
        work_height=work_h,
        sha256=digest,
        preprocess_ms=round(elapsed_ms, 2),
    )


def prepare_onnx_tensor(rgb: np.ndarray, size: int) -> np.ndarray:
    """
    OpenCV-accelerated resize + ImageNet RGB normalization for RF-DETR ONNX Runtime.
    Returns float32 NCHW tensor of shape (1, 3, size, size).
    """
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    img = resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    chw = np.transpose(img, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)
