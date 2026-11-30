from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..config import settings
from ..jobs import execute_detection_from_bytes, execute_single_detection
from ..preprocessing import decode_base64_image, preprocess_image_bytes
from ..sam2_refiner import sam2_refiner
from ..schemas import (
    DetectRequest,
    DetectResponse,
    RuntimeMode,
    Sam2RefineRequest,
    Sam2RefineResponse,
)
from ..upload_validation import read_and_validate_upload

logger = logging.getLogger("roadlabel.detection")
router = APIRouter(tags=["detection"])


@router.post("/detect", response_model=DetectResponse)
def detect_image(req: DetectRequest) -> DetectResponse:
    """JSON base64 detection endpoint powered by RF-DETR Nano (PyTorch / ONNX)."""
    try:
        return execute_single_detection(
            image_base64=req.imageBase64,
            confidence_threshold=req.confidenceThreshold,
            runtime=req.runtime,
            use_sam2_refine=req.useSam2Refine,
            enhance_low_light=req.enhanceLowLight,
            bypass_cache=req.bypassCache,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Detection inference error")
        raise HTTPException(status_code=500, detail=f"Detection inference error: {exc}") from exc


@router.post("/detect/upload", response_model=DetectResponse)
async def detect_image_upload(
    file: UploadFile = File(...),
    confidenceThreshold: Optional[float] = Form(None),
    confidence_threshold: Optional[float] = Form(None),
    runtime: Optional[RuntimeMode] = Form(None),
    useSam2Refine: Optional[bool] = Form(None),
    use_sam2_refine: Optional[bool] = Form(None),
    enhanceLowLight: Optional[bool] = Form(None),
    enhance_low_light: Optional[bool] = Form(None),
    bypassCache: Optional[bool] = Form(None),
    bypass_cache: Optional[bool] = Form(None),
) -> DetectResponse:
    """
    Multipart image upload detection endpoint accepting both camelCase and snake_case form fields,
    with strict file validation and guaranteed temporary file cleanup.
    """
    resolved_conf = confidenceThreshold if confidenceThreshold is not None else confidence_threshold
    if resolved_conf is not None and not (0.05 <= resolved_conf <= 0.95):
        raise HTTPException(status_code=400, detail="confidenceThreshold must be between 0.05 and 0.95.")

    resolved_sam2 = bool(useSam2Refine if useSam2Refine is not None else (use_sam2_refine or False))
    resolved_low_light = bool(enhanceLowLight if enhanceLowLight is not None else (enhance_low_light or False))
    resolved_bypass = bool(bypassCache if bypassCache is not None else (bypass_cache or False))

    raw_bytes = await read_and_validate_upload(file)
    try:
        return execute_detection_from_bytes(
            raw_bytes=raw_bytes,
            confidence_threshold=resolved_conf,
            runtime=runtime,
            use_sam2_refine=resolved_sam2,
            enhance_low_light=resolved_low_light,
            bypass_cache=resolved_bypass,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Multipart detection failed")
        raise HTTPException(status_code=500, detail=f"Detection inference error: {exc}") from exc


@router.post("/refine/sam2", response_model=Sam2RefineResponse)
def refine_with_sam2(req: Sam2RefineRequest) -> Sam2RefineResponse:
    if not sam2_refiner.is_enabled:
        raise HTTPException(
            status_code=503,
            detail="SAM 2 segmentation is disabled (SAM2_ENABLED=false).",
        )
    if not sam2_refiner.is_installed:
        raise HTTPException(
            status_code=503,
            detail=(
                "Optional SAM 2 refiner (`sam2`) is not installed. Install Meta SAM 2.1 (Apache-2.0) via "
                "`pip install git+https://github.com/facebookresearch/sam2.git` and restart the AI backend."
            ),
        )
    try:
        raw_bytes = decode_base64_image(req.imageBase64)
        prep = preprocess_image_bytes(raw_bytes, max_edge=1280)
        refined_boxes, elapsed_ms = sam2_refiner.refine_boxes(prep, req.boxes)
        return Sam2RefineResponse(
            boxes=refined_boxes,
            model=settings.sam2_model_id,
            device=sam2_refiner.device,
            inferenceMs=elapsed_ms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("SAM 2 refinement failed")
        raise HTTPException(status_code=500, detail=f"SAM 2 refinement failed: {exc}") from exc
