"""Production & local entry point for the RoadLabel ADAS FastAPI AI Backend.

Automatically binds to 0.0.0.0 and respects Render's injected PORT environment variable
(falling back to AI_BACKEND_PORT, then 8001).
"""
from __future__ import annotations

import uvicorn

from app.config import settings


def main() -> None:
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        workers=1,  # Single ASGI worker avoids duplicating PyTorch model weights in RAM/VRAM
    )


if __name__ == "__main__":
    main()
