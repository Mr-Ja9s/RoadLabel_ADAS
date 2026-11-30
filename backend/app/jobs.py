from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal, Optional

from .cache import prediction_cache
from .celery_app import celery_app, count_celery_workers
from .config import settings
from .detector import detector_engine
from .preprocessing import decode_base64_image, preprocess_image_bytes
from .sam2_refiner import sam2_refiner
from .schemas import (
    BatchDetectRequest,
    BatchJobItemResult,
    BatchJobStatusResponse,
    DetectResponse,
    DetectionBox,
    RuntimeMode,
    Sam2RefineBoxInput,
)

logger = logging.getLogger("roadlabel.jobs")
JOB_ID_PATTERN = re.compile(r"^[a-f0-9-]{8,64}$")


def execute_detection_from_bytes(
    *,
    raw_bytes: bytes,
    confidence_threshold: Optional[float] = None,
    runtime: Optional[RuntimeMode] = None,
    use_sam2_refine: bool = False,
    enhance_low_light: bool = False,
    bypass_cache: bool = False,
) -> DetectResponse:
    """
    Shared core detection pipeline for both JSON base64 (/detect) and multipart upload (/detect/upload):
    1. Decode & validate image via OpenCV
    2. Check SHA-256 prediction cache (Redis -> SQLite)
    3. Run RF-DETR Nano (ONNX Runtime or PyTorch)
    4. Optionally refine boxes via SAM 2 (only when SAM2_ENABLED=true & installed)
    5. Store prediction in cache and return structured response
    """
    eff_conf = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else settings.default_confidence
    )
    eff_runtime: RuntimeMode = (
        runtime
        if runtime in ("auto", "onnx", "pytorch")
        else (
            settings.runtime_preference
            if settings.runtime_preference in ("auto", "onnx", "pytorch")
            else "auto"
        )
    )  # type: ignore[assignment]

    prep = preprocess_image_bytes(
        raw_bytes,
        max_edge=1280,
        enhance_low_light=enhance_low_light,
    )

    cache_key = prediction_cache.build_key(
        prep.sha256,
        model_tag=detector_engine.model_tag,
        runtime=eff_runtime,
        confidence_threshold=eff_conf,
        use_sam2=use_sam2_refine,
        enhance_low_light=enhance_low_light,
    )

    if not bypass_cache:
        cached = prediction_cache.get(cache_key)
        if cached is not None:
            cached["cached"] = True
            cached["cacheKey"] = cache_key
            return DetectResponse.model_validate(cached)

    det_res = detector_engine.detect(
        prep,
        confidence_threshold=eff_conf,
        runtime=eff_runtime,
    )

    boxes = det_res.boxes
    sam2_ms = 0.0
    sam2_applied = False
    warnings = list(det_res.warnings)

    if use_sam2_refine and boxes:
        if not sam2_refiner.is_enabled:
            warnings.append(
                "SAM 2 refinement requested, but SAM2_ENABLED=false on the server. Returned RF-DETR boxes."
            )
        elif sam2_refiner.is_installed:
            refine_inputs = [
                Sam2RefineBoxInput(
                    id=str(i),
                    x=b.x,
                    y=b.y,
                    width=b.width,
                    height=b.height,
                )
                for i, b in enumerate(boxes)
            ]
            refined_list, sam2_ms = sam2_refiner.refine_boxes(prep, refine_inputs)
            updated_boxes: list[DetectionBox] = []
            for orig_box, ref_box in zip(boxes, refined_list):
                updated_boxes.append(
                    DetectionBox(
                        **{
                            "class": orig_box.class_name,
                            "x": ref_box.x,
                            "y": ref_box.y,
                            "width": ref_box.width,
                            "height": ref_box.height,
                            "confidence": orig_box.confidence,
                            "raw_label": orig_box.raw_label,
                            "refined_by_sam2": True,
                            "mask_score": ref_box.maskScore,
                            "polygon": ref_box.polygon or None,
                        }
                    )
                )
            boxes = updated_boxes
            sam2_applied = True
        else:
            warnings.append(
                "SAM 2 refinement requested, but `sam2` is not installed in this Python environment. "
                "Returned raw RF-DETR Nano boxes."
            )

    native_classes, finetune_classes = detector_engine.get_class_coverage()
    response = DetectResponse(
        boxes=boxes,
        model=det_res.model_name,
        runtime=det_res.runtime_used,
        device=det_res.device_used,
        weightsMode=det_res.weights_mode,
        nativeClasses=native_classes,
        customFinetuneClasses=finetune_classes,
        inferenceMs=det_res.inference_ms,
        preprocessMs=prep.preprocess_ms,
        sam2Ms=sam2_ms,
        cached=False,
        cacheKey=cache_key,
        imageWidth=prep.orig_width,
        imageHeight=prep.orig_height,
        sam2Applied=sam2_applied,
        warnings=warnings,
    )

    prediction_cache.set(cache_key, response.model_dump(by_alias=True))
    return response


def execute_single_detection(
    *,
    image_base64: str,
    confidence_threshold: Optional[float] = None,
    runtime: Optional[RuntimeMode] = None,
    use_sam2_refine: bool = False,
    enhance_low_light: bool = False,
    bypass_cache: bool = False,
) -> DetectResponse:
    raw_bytes = decode_base64_image(image_base64)
    return execute_detection_from_bytes(
        raw_bytes=raw_bytes,
        confidence_threshold=confidence_threshold,
        runtime=runtime,
        use_sam2_refine=use_sam2_refine,
        enhance_low_light=enhance_low_light,
        bypass_cache=bypass_cache,
    )


@dataclass
class _TrackedJob:
    job_id: str
    queue_backend: Literal["celery_redis", "local_threadpool"]
    max_workers: int
    total: int
    created_at: float
    updated_at: float
    items: list[BatchJobItemResult] = field(default_factory=list)
    celery_task_ids: dict[str, str] = field(default_factory=dict)


class BatchJobManager:
    """
    Manages asynchronous batch detection jobs.
    - Uses Celery + Redis automatically when CELERY_ENABLED=true, REDIS_URL is connected,
      and at least 1 Celery worker is online.
    - Falls back to a local bounded ThreadPoolExecutor with configurable parallel workers
      when Redis/Celery is disabled or unavailable.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, _TrackedJob] = {}

    def submit_batch(self, req: BatchDetectRequest) -> BatchJobStatusResponse:
        job_id = uuid.uuid4().hex
        now = time.time()
        max_workers = max(1, min(8, req.maxWorkers or settings.max_parallel_jobs))

        use_celery = (
            settings.celery_enabled
            and celery_app is not None
            and prediction_cache.is_redis_connected
            and count_celery_workers() > 0
        )

        initial_items = [
            BatchJobItemResult(
                imageId=item.imageId,
                filename=item.filename,
                status="queued",
            )
            for item in req.items
        ]

        job = _TrackedJob(
            job_id=job_id,
            queue_backend="celery_redis" if use_celery else "local_threadpool",
            max_workers=max_workers,
            total=len(req.items),
            created_at=now,
            updated_at=now,
            items=initial_items,
        )

        with self._lock:
            if len(self._jobs) >= 40:
                oldest_key = min(self._jobs.keys(), key=lambda k: self._jobs[k].created_at)
                self._jobs.pop(oldest_key, None)
            self._jobs[job_id] = job

        logger.info(
            "Submitted batch job %s (%d images, backend=%s, max_workers=%d).",
            job_id,
            len(req.items),
            job.queue_backend,
            max_workers,
        )

        if use_celery and celery_app is not None:
            from .celery_app import celery_detect_image_task

            for item in req.items:
                async_res = celery_detect_image_task.delay(
                    image_base64=item.imageBase64,
                    confidence_threshold=req.confidenceThreshold,
                    runtime=req.runtime,
                    use_sam2_refine=req.useSam2Refine,
                    enhance_low_light=req.enhanceLowLight,
                    bypass_cache=req.bypassCache,
                )
                job.celery_task_ids[item.imageId] = async_res.id
        else:
            thread = threading.Thread(
                target=self._run_local_pool,
                args=(job, req, max_workers),
                daemon=True,
            )
            thread.start()

        return self._serialize_job(job)

    def _run_local_pool(
        self,
        job: _TrackedJob,
        req: BatchDetectRequest,
        max_workers: int,
    ) -> None:
        def _process_one(idx: int) -> None:
            item = req.items[idx]
            with self._lock:
                job.items[idx].status = "running"
                job.updated_at = time.time()
            try:
                res = execute_single_detection(
                    image_base64=item.imageBase64,
                    confidence_threshold=req.confidenceThreshold,
                    runtime=req.runtime,
                    use_sam2_refine=req.useSam2Refine,
                    enhance_low_light=req.enhanceLowLight,
                    bypass_cache=req.bypassCache,
                )
                with self._lock:
                    job.items[idx] = BatchJobItemResult(
                        imageId=item.imageId,
                        filename=item.filename,
                        status="completed",
                        boxes=res.boxes,
                        cached=res.cached,
                        inferenceMs=res.inferenceMs,
                    )
                    job.updated_at = time.time()
            except Exception as exc:
                logger.exception("Batch item %s failed: %s", item.filename, exc)
                with self._lock:
                    job.items[idx] = BatchJobItemResult(
                        imageId=item.imageId,
                        filename=item.filename,
                        status="failed",
                        error=str(exc),
                    )
                    job.updated_at = time.time()

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_process_one, idx) for idx in range(len(req.items))]
            for fut in futures:
                fut.result()

    def get_job(self, job_id: str) -> Optional[BatchJobStatusResponse]:
        if not JOB_ID_PATTERN.match(job_id):
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None

        if job.queue_backend == "celery_redis" and celery_app is not None:
            self._sync_celery_job(job)

        return self._serialize_job(job)

    def _sync_celery_job(self, job: _TrackedJob) -> None:
        from celery.result import AsyncResult  # type: ignore

        with self._lock:
            for idx, item in enumerate(job.items):
                if item.status in ("completed", "failed"):
                    continue
                task_id = job.celery_task_ids.get(item.imageId)
                if not task_id:
                    continue
                res = AsyncResult(task_id, app=celery_app)
                if res.state == "STARTED":
                    item.status = "running"
                elif res.state == "SUCCESS":
                    payload = res.result or {}
                    boxes = [DetectionBox.model_validate(b) for b in payload.get("boxes", [])]
                    job.items[idx] = BatchJobItemResult(
                        imageId=item.imageId,
                        filename=item.filename,
                        status="completed",
                        boxes=boxes,
                        cached=bool(payload.get("cached", False)),
                        inferenceMs=float(payload.get("inferenceMs", 0.0)),
                    )
                    job.updated_at = time.time()
                elif res.state == "FAILURE":
                    job.items[idx] = BatchJobItemResult(
                        imageId=item.imageId,
                        filename=item.filename,
                        status="failed",
                        error=str(res.info),
                    )
                    job.updated_at = time.time()

    def _serialize_job(self, job: _TrackedJob) -> BatchJobStatusResponse:
        with self._lock:
            completed = sum(1 for i in job.items if i.status == "completed")
            failed = sum(1 for i in job.items if i.status == "failed")
            running = sum(1 for i in job.items if i.status == "running")
            done = completed + failed
            progress = round((done / max(1, job.total)) * 100.0, 1)

            if done >= job.total:
                if failed == job.total:
                    status: Literal["queued", "running", "completed", "partial_failure", "failed"] = "failed"
                elif failed > 0:
                    status = "partial_failure"
                else:
                    status = "completed"
            elif running > 0 or done > 0:
                status = "running"
            else:
                status = "queued"

            return BatchJobStatusResponse(
                jobId=job.job_id,
                queueBackend=job.queue_backend,
                status=status,
                total=job.total,
                completed=completed,
                failed=failed,
                progressPct=progress,
                maxWorkers=job.max_workers,
                createdAt=job.created_at,
                updatedAt=job.updated_at,
                results=list(job.items),
            )


batch_job_manager = BatchJobManager()
