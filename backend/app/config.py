from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT_DIR = BASE_BACKEND_DIR.parent

DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000,"
    "http://127.0.0.1:3000,"
    "http://localhost:5173,"
    "http://127.0.0.1:5173"
)


class Settings(BaseSettings):
    """
    Type-safe RoadLabel ADAS backend configuration powered by Pydantic Settings.

    Loads environment variables automatically from OS / Render runtime first, then
    falls back to `.env` in the repository root or `backend/.env` for local development.
    """

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT_DIR / ".env"), str(BASE_BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        frozen=True,
    )

    # -------------------------------------------------------------------------
    # Network, Server & CORS
    # -------------------------------------------------------------------------
    ai_backend_url: str = Field(
        default="http://127.0.0.1:8001",
        validation_alias="AI_BACKEND_URL",
        description="External or proxy URL pointing to the FastAPI AI backend.",
    )
    host: str = Field(
        default="0.0.0.0",
        validation_alias="AI_BACKEND_HOST",
        description="Host interface Uvicorn binds to (0.0.0.0 for Render/Docker).",
    )
    port: int = Field(
        default=8001,
        ge=80,
        le=65535,
        # Render injects PORT automatically; local setups use AI_BACKEND_PORT.
        validation_alias=AliasChoices("PORT", "AI_BACKEND_PORT"),
        description="TCP port for Uvicorn (Render's PORT takes precedence over AI_BACKEND_PORT).",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        validation_alias="AI_LOG_LEVEL",
        description="Python logging level.",
    )
    cors_origins_raw: str = Field(
        default=DEFAULT_CORS_ORIGINS,
        validation_alias="CORS_ORIGINS",
        description="Comma-separated allowed browser origins for CORS.",
    )
    frontend_url: str = Field(
        default="",
        validation_alias="FRONTEND_URL",
        description="Optional single frontend origin appended to CORS allowlist.",
    )
    render_external_url: str = Field(
        default="",
        validation_alias="RENDER_EXTERNAL_URL",
        description="Optional Render external URL automatically appended to CORS allowlist.",
    )

    # -------------------------------------------------------------------------
    # Storage Paths (strictly confined under backend/ unless overridden)
    # -------------------------------------------------------------------------
    models_dir: Path = Field(
        default=BASE_BACKEND_DIR / "models",
        validation_alias="AI_MODELS_DIR",
    )
    custom_models_dir: Path = Field(
        default=BASE_BACKEND_DIR / "models" / "custom",
        validation_alias="AI_CUSTOM_MODELS_DIR",
    )
    cache_dir: Path = Field(
        default=BASE_BACKEND_DIR / "cache",
        validation_alias="AI_CACHE_DIR",
    )
    datasets_dir: Path = Field(
        default=BASE_BACKEND_DIR / "datasets",
        validation_alias="AI_DATASETS_DIR",
    )
    runs_dir: Path = Field(
        default=BASE_BACKEND_DIR / "runs",
        validation_alias="AI_RUNS_DIR",
    )
    temp_dir: Path = Field(
        default=BASE_BACKEND_DIR / "tmp",
        validation_alias="AI_TEMP_DIR",
    )

    # -------------------------------------------------------------------------
    # RF-DETR Nano Inference & Hardware Tuning
    # -------------------------------------------------------------------------
    device_preference: Literal["auto", "cuda", "cpu", "mps"] = Field(
        default="auto",
        validation_alias="AI_DEVICE",
        description="Target compute device; falls back cleanly to CPU when CUDA is unavailable.",
    )
    runtime_preference: Literal["auto", "pytorch", "onnx"] = Field(
        default="auto",
        validation_alias="AI_RUNTIME",
        description="Inference runtime preference ('auto' prefers ONNX when available, else PyTorch).",
    )
    use_fp16: bool = Field(
        default=True,
        validation_alias="AI_USE_FP16",
        description="Enable FP16 GPU autocast (automatically disabled on CPU).",
    )
    rtx_low_vram_mode: bool = Field(
        default=True,
        validation_alias="AI_LOW_VRAM_MODE",
        description="Aggressive VRAM/RAM hygiene for 4 GB GPUs and low-RAM CPU containers.",
    )
    input_resolution: int = Field(
        default=384,
        ge=256,
        le=1024,
        validation_alias="AI_INPUT_RESOLUTION",
        description="Square input resolution (aligned to multiple of 32 during inference).",
    )
    default_confidence: float = Field(
        default=0.35,
        ge=0.05,
        le=0.95,
        validation_alias="AI_DEFAULT_CONFIDENCE",
        description="Default confidence threshold when omitted by client requests.",
    )
    preload_on_startup: bool = Field(
        default=False,
        validation_alias="AI_PRELOAD_ON_STARTUP",
        description="Keep false on Render so /health responds immediately without startup OOM.",
    )
    max_image_bytes: int = Field(
        default=25 * 1024 * 1024,
        ge=1024 * 1024,
        le=100 * 1024 * 1024,
        validation_alias="AI_MAX_IMAGE_BYTES",
        description="Maximum allowed uploaded/decoded image payload in bytes.",
    )

    # Optional custom fine-tuned / ONNX weights
    custom_rfdetr_weights: str = Field(
        default="",
        validation_alias="RFDETR_CUSTOM_WEIGHTS",
    )
    custom_rfdetr_onnx: str = Field(
        default="",
        validation_alias="RFDETR_ONNX_PATH",
    )

    # -------------------------------------------------------------------------
    # Optional Meta SAM 2.1 Instance Segmentation
    # -------------------------------------------------------------------------
    sam2_enabled: bool = Field(
        default=False,
        validation_alias="SAM2_ENABLED",
    )
    sam2_model_id: str = Field(
        default="facebook/sam2.1-hiera-tiny",
        validation_alias="SAM2_MODEL_ID",
    )
    sam2_unload_after_use: bool = Field(
        default=True,
        validation_alias="SAM2_UNLOAD_AFTER_USE",
    )

    # -------------------------------------------------------------------------
    # Optional Redis + Celery Async Queue & Prediction Cache
    # -------------------------------------------------------------------------
    redis_url: str = Field(
        default="",
        validation_alias="REDIS_URL",
    )
    celery_enabled: bool = Field(
        default=False,
        validation_alias="CELERY_ENABLED",
    )
    max_parallel_jobs: int = Field(
        default=2,
        ge=1,
        le=8,
        validation_alias="AI_MAX_WORKERS",
    )
    cache_ttl_sec: int = Field(
        default=86400 * 7,
        ge=60,
        le=86400 * 365,
        validation_alias="AI_CACHE_TTL_SEC",
    )

    # -------------------------------------------------------------------------
    # Validators (resilient to blank strings in Render / .env dashboards)
    # -------------------------------------------------------------------------
    @field_validator("host", mode="before")
    @classmethod
    def _clean_host(cls, v: Any) -> str:
        if v is None or not str(v).strip():
            return "0.0.0.0"
        return str(v).strip()

    @field_validator("port", mode="before")
    @classmethod
    def _clean_port(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return 8001
        return v

    @field_validator("log_level", mode="before")
    @classmethod
    def _clean_log_level(cls, v: Any) -> str:
        if v is None or not str(v).strip():
            return "INFO"
        return str(v).strip().upper()

    @field_validator("device_preference", mode="before")
    @classmethod
    def _clean_device(cls, v: Any) -> str:
        if v is None or not str(v).strip():
            return "auto"
        return str(v).strip().lower()

    @field_validator("runtime_preference", mode="before")
    @classmethod
    def _clean_runtime(cls, v: Any) -> str:
        if v is None or not str(v).strip():
            return "auto"
        return str(v).strip().lower()

    @field_validator("input_resolution", mode="before")
    @classmethod
    def _clean_resolution(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return 384
        return v

    @field_validator("default_confidence", mode="before")
    @classmethod
    def _clean_confidence(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return 0.35
        return v

    @field_validator("max_parallel_jobs", mode="before")
    @classmethod
    def _clean_workers(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return 2
        return v

    @field_validator("max_image_bytes", mode="before")
    @classmethod
    def _clean_max_bytes(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return 25 * 1024 * 1024
        return v

    @field_validator("cache_ttl_sec", mode="before")
    @classmethod
    def _clean_cache_ttl(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return 86400 * 7
        return v

    @field_validator(
        "use_fp16",
        "rtx_low_vram_mode",
        "preload_on_startup",
        "sam2_enabled",
        "sam2_unload_after_use",
        "celery_enabled",
        mode="before",
    )
    @classmethod
    def _clean_optional_bool(cls, v: Any, info: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return cls.model_fields[info.field_name].default
        return v

    @field_validator(
        "models_dir",
        "custom_models_dir",
        "cache_dir",
        "datasets_dir",
        "runs_dir",
        "temp_dir",
        mode="after",
    )
    @classmethod
    def _resolve_path(cls, v: Path) -> Path:
        return v.expanduser().resolve()

    @field_validator(
        "ai_backend_url",
        "custom_rfdetr_weights",
        "custom_rfdetr_onnx",
        "sam2_model_id",
        "redis_url",
        "frontend_url",
        "render_external_url",
        mode="after",
    )
    @classmethod
    def _strip_strings(cls, v: str) -> str:
        return v.strip()

    @property
    def cors_origins(self) -> list[str]:
        origins: list[str] = []
        raw_source = self.cors_origins_raw.strip() or DEFAULT_CORS_ORIGINS
        for item in raw_source.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
        for extra in (self.frontend_url, self.render_external_url):
            cleaned = extra.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
        return origins

    def ensure_dirs(self) -> None:
        for directory in (
            self.models_dir,
            self.custom_models_dir,
            self.cache_dir,
            self.datasets_dir,
            self.runs_dir,
            self.temp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    cfg = Settings()
    cfg.ensure_dirs()
    return cfg


settings: Settings = get_settings()
