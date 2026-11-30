from __future__ import annotations

from fastapi import APIRouter

from ..cache import prediction_cache
from ..celery_app import count_celery_workers
from ..config import settings
from ..detector import detector_engine
from ..sam2_refiner import sam2_refiner
from ..schemas import ModelStatusResponse

router = APIRouter(tags=["health-and-models"])


@router.get("/health")
def health():
    """Lightweight Render-compatible health check (<5 ms, never blocks on model downloads)."""
    return {
        "ok": True,
        "service": "roadlabel-adas-ai",
        "detectorInstalled": detector_engine.is_installed,
        "detectorReady": detector_engine.is_ready,
        "device": detector_engine.device,
        "cudaAvailable": detector_engine.cuda_available,
        "fp16Enabled": detector_engine.fp16_active,
        "sam2Enabled": sam2_refiner.is_enabled,
        "celeryEnabled": settings.celery_enabled,
        "redisConnected": prediction_cache.is_redis_connected,
    }


@router.get("/models/status", response_model=ModelStatusResponse)
def get_model_status() -> ModelStatusResponse:
    redis_ok = (
        prediction_cache.refresh_redis_connection()
        if (settings.redis_url and not prediction_cache.is_redis_connected)
        else prediction_cache.is_redis_connected
    )
    celery_workers = count_celery_workers() if (redis_ok and settings.celery_enabled) else 0
    native_classes, finetune_classes = detector_engine.get_class_coverage()

    return ModelStatusResponse(
        ok=detector_engine.is_installed,
        detectorModel=(
            "RF-DETR Nano (Custom 10-Class)"
            if detector_engine.weights_mode == "custom_10class"
            else "RF-DETR Nano (COCO Pretrained)"
        ),
        detectorLicense="Apache-2.0 (Code & Weights)",
        detectorReady=detector_engine.is_ready,
        detectorLoading=detector_engine.is_loading,
        detectorInstalled=detector_engine.is_installed,
        detectorError=detector_engine.load_error,
        weightsMode=detector_engine.weights_mode,
        customWeightsPath=detector_engine.custom_weights_path,
        onnxAvailable=detector_engine.onnx_path is not None and len(detector_engine.onnx_providers) > 0,
        onnxModelPath=detector_engine.onnx_path,
        onnxProviders=detector_engine.onnx_providers,
        activeRuntime=detector_engine.active_runtime_label,
        device=detector_engine.device,
        gpuName=detector_engine.gpu_name,
        gpuVramGb=detector_engine.gpu_vram_gb,
        fp16Enabled=detector_engine.fp16_active,
        sam2Installed=sam2_refiner.is_installed,
        sam2Ready=sam2_refiner.is_ready,
        sam2ModelId=settings.sam2_model_id,
        sam2License="Apache-2.0",
        sam2Error=sam2_refiner.last_error,
        redisConnected=redis_ok,
        celeryWorkersOnline=celery_workers,
        queueBackend="celery_redis" if (redis_ok and celery_workers > 0) else "local_threadpool",
        maxParallelJobs=settings.max_parallel_jobs,
        cacheBackend=prediction_cache.backend_name,
        cacheEntries=prediction_cache.count_entries(),
        nativeClasses=native_classes,
        customFinetuneClasses=finetune_classes,
    )


@router.post("/models/reload")
def reload_models():
    detector_engine.reload_artifacts()
    return {
        "ok": True,
        "weightsMode": detector_engine.weights_mode,
        "customWeightsPath": detector_engine.custom_weights_path,
        "onnxModelPath": detector_engine.onnx_path,
    }


@router.post("/cache/clear")
def clear_prediction_cache():
    cleared = prediction_cache.clear()
    return {"ok": True, "clearedEntries": cleared, "cacheBackend": prediction_cache.backend_name}
