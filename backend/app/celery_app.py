from __future__ import annotations

import logging
from typing import Any

from .config import settings

logger = logging.getLogger("roadlabel.celery")

try:
    from celery import Celery  # type: ignore
except ImportError:
    Celery = None  # type: ignore


def _create_celery() -> Any:
    """
    Creates the Celery app ONLY when CELERY_ENABLED=true and REDIS_URL is configured.
    When CELERY_ENABLED=false or REDIS_URL is unset, returns None cleanly so the backend
    operates with zero Redis dependencies.
    """
    if not settings.celery_enabled or not settings.redis_url:
        logger.info("Celery disabled (CELERY_ENABLED=%s, REDIS_URL configured=%s).", settings.celery_enabled, bool(settings.redis_url))
        return None
    if Celery is None:
        logger.warning("CELERY_ENABLED=true but `celery` package is not installed; falling back to local thread pool.")
        return None

    app = Celery(
        "roadlabel_adas",
        broker=settings.redis_url,
        backend=settings.redis_url,
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_track_started=True,
        worker_prefetch_multiplier=1,
        task_acks_late=True,
        result_expires=3600,
        broker_connection_retry_on_startup=False,
    )
    return app


celery_app = _create_celery()


def count_celery_workers(timeout: float = 0.6) -> int:
    """Checks how many live Celery workers are connected to Redis without hanging."""
    if celery_app is None or not settings.celery_enabled or not settings.redis_url:
        return 0
    try:
        inspector = celery_app.control.inspect(timeout=timeout)
        pong = inspector.ping()
        return len(pong) if isinstance(pong, dict) else 0
    except Exception:
        return 0


if celery_app is not None:

    @celery_app.task(name="roadlabel.detect_image", bind=True)
    def celery_detect_image_task(
        self: Any,
        image_base64: str,
        confidence_threshold: float | None = None,
        runtime: str | None = None,
        use_sam2_refine: bool = False,
        enhance_low_light: bool = False,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        """Distributed Celery inference task executed by background workers."""
        from .jobs import execute_single_detection

        resp = execute_single_detection(
            image_base64=image_base64,
            confidence_threshold=confidence_threshold,
            runtime=runtime,  # type: ignore[arg-type]
            use_sam2_refine=use_sam2_refine,
            enhance_low_light=enhance_low_light,
            bypass_cache=bypass_cache,
        )
        return resp.model_dump(by_alias=True)
