from __future__ import annotations

import gc
import importlib.util
import logging
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from .config import settings
from .preprocessing import PreprocessedImage
from .schemas import Sam2RefineBoxInput, Sam2RefinedBox

logger = logging.getLogger("roadlabel.sam2")

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore


class SAM2RefinerEngine:
    """
    Optional Meta SAM 2.1 (Apache-2.0) instance segmentation refiner.
    - Never imported or loaded when SAM2_ENABLED=false.
    - Configurable checkpoint via SAM2_MODEL_ID (default: facebook/sam2.1-hiera-tiny).
    - Supports SAM2_UNLOAD_AFTER_USE=true to release both GPU VRAM and CPU RAM after refining.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._predictor: Any = None
        self._error: Optional[str] = None
        cuda_ok = bool(torch is not None and torch.cuda.is_available())
        self._device = "cuda" if (cuda_ok and settings.device_preference != "cpu") else "cpu"

    @property
    def is_enabled(self) -> bool:
        return settings.sam2_enabled

    @property
    def is_installed(self) -> bool:
        if not settings.sam2_enabled:
            return False
        try:
            return importlib.util.find_spec("sam2") is not None
        except Exception:
            return False

    @property
    def is_ready(self) -> bool:
        return self._predictor is not None

    @property
    def last_error(self) -> Optional[str]:
        return self._error

    @property
    def device(self) -> str:
        return self._device

    def _load(self) -> Any:
        if self._predictor is not None:
            return self._predictor
        if not settings.sam2_enabled:
            raise RuntimeError(
                "SAM 2 segmentation is disabled (SAM2_ENABLED=false). Set SAM2_ENABLED=true and install `sam2` to enable."
            )

        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
        except ImportError as exc:
            self._error = (
                "Optional SAM 2 package (`sam2`) is not installed. Install with: "
                "pip install git+https://github.com/facebookresearch/sam2.git"
            )
            raise RuntimeError(self._error) from exc

        try:
            logger.info("Loading SAM 2 predictor '%s' on %s...", settings.sam2_model_id, self._device)
            self._predictor = SAM2ImagePredictor.from_pretrained(
                settings.sam2_model_id,
                device=self._device,
            )
            self._error = None
            return self._predictor
        except Exception as exc:
            self._error = f"Failed to load SAM 2 checkpoint ({settings.sam2_model_id}): {exc}"
            logger.exception(self._error)
            raise RuntimeError(self._error) from exc

    def _release_if_configured(self) -> None:
        if settings.sam2_unload_after_use:
            self._predictor = None
            if torch is not None and self._device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    def refine_boxes(
        self,
        prep: PreprocessedImage,
        boxes: list[Sam2RefineBoxInput],
    ) -> tuple[list[Sam2RefinedBox], float]:
        t0 = time.perf_counter()
        with self._lock:
            predictor = self._load()
            img_w = float(prep.work_width)
            img_h = float(prep.work_height)
            refined: list[Sam2RefinedBox] = []

            try:
                if torch is not None:
                    with torch.inference_mode():
                        if self._device == "cuda" and settings.use_fp16:
                            amp_dtype = (
                                torch.bfloat16
                                if torch.cuda.is_bf16_supported()
                                else torch.float16
                            )
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                predictor.set_image(prep.rgb)
                                for b in boxes:
                                    refined.append(self._refine_single(predictor, b, img_w, img_h))
                        else:
                            # CPU or FP32 GPU — never run unsupported FP16 on CPU
                            predictor.set_image(prep.rgb)
                            for b in boxes:
                                refined.append(self._refine_single(predictor, b, img_w, img_h))
                else:
                    predictor.set_image(prep.rgb)
                    for b in boxes:
                        refined.append(self._refine_single(predictor, b, img_w, img_h))
            finally:
                self._release_if_configured()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return refined, elapsed_ms

    def _refine_single(
        self,
        predictor: Any,
        b: Sam2RefineBoxInput,
        img_w: float,
        img_h: float,
    ) -> Sam2RefinedBox:
        x1 = max(0.0, b.x * img_w)
        y1 = max(0.0, b.y * img_h)
        x2 = min(img_w, (b.x + b.width) * img_w)
        y2 = min(img_h, (b.y + b.height) * img_h)
        box_prompt = np.array([x1, y1, x2, y2], dtype=np.float32)

        masks, scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box_prompt[None, :],
            multimask_output=False,
        )

        mask = masks[0] > 0.5
        score = float(scores[0]) if len(scores) > 0 else 0.0
        ys, xs = np.where(mask)
        if len(xs) < 8 or len(ys) < 8:
            return Sam2RefinedBox(
                id=b.id,
                x=round(b.x, 5),
                y=round(b.y, 5),
                width=round(b.width, 5),
                height=round(b.height, 5),
                maskScore=round(score, 4),
                polygon=[],
            )

        rx1 = max(0.0, float(xs.min()) / img_w)
        ry1 = max(0.0, float(ys.min()) / img_h)
        rx2 = min(1.0, float(xs.max() + 1) / img_w)
        ry2 = min(1.0, float(ys.max() + 1) / img_h)

        # Extract compact polygon outline via OpenCV for frontend canvas overlay
        polygon: list[list[float]] = []
        mask_u8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            peri = cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, 0.012 * peri, True)
            polygon = [
                [round(float(pt[0][0]) / img_w, 4), round(float(pt[0][1]) / img_h, 4)]
                for pt in approx[:32]
            ]

        return Sam2RefinedBox(
            id=b.id,
            x=round(rx1, 5),
            y=round(ry1, 5),
            width=round(max(0.008, rx2 - rx1), 5),
            height=round(max(0.008, ry2 - ry1), 5),
            maskScore=round(max(0.0, min(1.0, score)), 4),
            polygon=polygon,
        )


sam2_refiner = SAM2RefinerEngine()
