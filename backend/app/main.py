from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .detector import detector_engine
from .routers import detection, health, jobs, training

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("roadlabel.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_dirs()
    logger.info(
        "RoadLabel ADAS AI backend starting (host=%s, port=%d, device=%s, cuda=%s, sam2_enabled=%s, celery_enabled=%s, preload=%s)",
        settings.host,
        settings.port,
        detector_engine.device,
        detector_engine.cuda_available,
        settings.sam2_enabled,
        settings.celery_enabled,
        settings.preload_on_startup,
    )
    # Optional background warmup (off by default on Render to keep startup RAM & health checks instant)
    if settings.preload_on_startup and detector_engine.is_installed:
        threading.Thread(target=detector_engine.warmup, daemon=True).start()
    yield
    logger.info("RoadLabel ADAS AI backend shutting down.")


def create_app() -> FastAPI:
    application = FastAPI(
        title="RoadLabel ADAS Open-Source AI Inference Backend",
        version="2.1.0",
        description=(
            "Modular, independently deployable FastAPI backend powered by "
            "RF-DETR Nano (Apache-2.0), optional SAM 2.1 (Apache-2.0), OpenCV, "
            "PyTorch, ONNX Runtime, and optional Celery + Redis."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    application.include_router(health.router)
    application.include_router(detection.router)
    application.include_router(jobs.router)
    application.include_router(training.router)
    return application


app = create_app()
