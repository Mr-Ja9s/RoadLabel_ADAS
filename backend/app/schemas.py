from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator
from .taxonomy import ADAS_CLASSES


ADAClassLiteral = Literal[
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
]

RuntimeMode = Literal["auto", "onnx", "pytorch"]


class DetectionBox(BaseModel):
    class_name: ADAClassLiteral = Field(..., alias="class")
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    width: float = Field(..., gt=0.0, le=1.0)
    height: float = Field(..., gt=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    raw_label: Optional[str] = None
    refined_by_sam2: bool = False
    mask_score: Optional[float] = None
    polygon: Optional[list[list[float]]] = None

    model_config = {"populate_by_name": True}


class DetectRequest(BaseModel):
    imageBase64: str = Field(..., min_length=16)
    mimeType: Optional[str] = "image/jpeg"
    confidenceThreshold: Optional[float] = Field(None, ge=0.05, le=0.95)
    runtime: Optional[RuntimeMode] = None
    useSam2Refine: bool = False
    enhanceLowLight: bool = False
    bypassCache: bool = False
    imageId: Optional[str] = None


class DetectResponse(BaseModel):
    boxes: list[DetectionBox]
    model: str
    runtime: str
    device: str
    weightsMode: Literal["coco_pretrained", "custom_10class"]
    nativeClasses: list[str]
    customFinetuneClasses: list[str]
    inferenceMs: float
    preprocessMs: float
    sam2Ms: float = 0.0
    cached: bool = False
    cacheKey: str
    imageWidth: int
    imageHeight: int
    sam2Applied: bool = False
    warnings: list[str] = Field(default_factory=list)


class Sam2RefineBoxInput(BaseModel):
    id: Optional[str] = None
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    width: float = Field(..., gt=0.0, le=1.0)
    height: float = Field(..., gt=0.0, le=1.0)


class Sam2RefineRequest(BaseModel):
    imageBase64: str = Field(..., min_length=16)
    boxes: list[Sam2RefineBoxInput] = Field(..., min_length=1, max_length=64)


class Sam2RefinedBox(BaseModel):
    id: Optional[str] = None
    x: float
    y: float
    width: float
    height: float
    maskScore: float
    polygon: list[list[float]] = Field(default_factory=list)


class Sam2RefineResponse(BaseModel):
    boxes: list[Sam2RefinedBox]
    model: str
    device: str
    inferenceMs: float


class BatchImageItem(BaseModel):
    imageId: str = Field(..., min_length=1, max_length=128)
    filename: str = Field(..., min_length=1, max_length=256)
    imageBase64: str = Field(..., min_length=16)


class BatchDetectRequest(BaseModel):
    items: list[BatchImageItem] = Field(..., min_length=1, max_length=64)
    confidenceThreshold: Optional[float] = Field(None, ge=0.05, le=0.95)
    runtime: Optional[RuntimeMode] = None
    useSam2Refine: bool = False
    enhanceLowLight: bool = False
    bypassCache: bool = False
    maxWorkers: Optional[int] = Field(None, ge=1, le=8)


class BatchJobItemResult(BaseModel):
    imageId: str
    filename: str
    status: Literal["queued", "running", "completed", "failed"]
    boxes: list[DetectionBox] = Field(default_factory=list)
    cached: bool = False
    inferenceMs: float = 0.0
    error: Optional[str] = None


class BatchJobStatusResponse(BaseModel):
    jobId: str
    queueBackend: Literal["celery_redis", "local_threadpool"]
    status: Literal["queued", "running", "completed", "partial_failure", "failed"]
    total: int
    completed: int
    failed: int
    progressPct: float
    maxWorkers: int
    createdAt: float
    updatedAt: float
    results: list[BatchJobItemResult] = Field(default_factory=list)


class TrainingBoxInput(BaseModel):
    classId: ADAClassLiteral
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    width: float = Field(..., gt=0.0, le=1.0)
    height: float = Field(..., gt=0.0, le=1.0)


class TrainingImageInput(BaseModel):
    filename: str = Field(..., min_length=1, max_length=256)
    width: int = Field(..., ge=32, le=8192)
    height: int = Field(..., ge=32, le=8192)
    imageBase64: str = Field(..., min_length=16)
    boxes: list[TrainingBoxInput] = Field(..., min_length=1, max_length=256)


class StartTrainingRequest(BaseModel):
    runName: str = Field("indian_adas_rfdetr_nano", min_length=2, max_length=64)
    epochs: int = Field(15, ge=1, le=150)
    batchSize: int = Field(2, ge=1, le=16)
    gradAccumSteps: int = Field(4, ge=1, le=16)
    learningRate: float = Field(1e-4, ge=1e-6, le=1e-2)
    resolution: int = Field(384, ge=256, le=768)
    exportOnnxAfterTrain: bool = True
    images: list[TrainingImageInput] = Field(..., min_length=2, max_length=500)

    @field_validator("runName")
    @classmethod
    def sanitize_run_name(cls, value: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in value.strip())
        return cleaned[:48] or "indian_adas_run"


class TrainingStatusResponse(BaseModel):
    runId: str
    runName: str
    status: Literal["preparing", "running", "exporting_onnx", "completed", "failed"]
    epochs: int
    currentEpoch: int
    trainImages: int
    valImages: int
    totalBoxes: int
    datasetDir: str
    outputDir: str
    checkpointPath: Optional[str] = None
    onnxPath: Optional[str] = None
    device: str
    logsTail: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    startedAt: float
    updatedAt: float


class ModelStatusResponse(BaseModel):
    ok: bool
    detectorModel: str
    detectorLicense: str
    detectorReady: bool
    detectorLoading: bool
    detectorInstalled: bool
    detectorError: Optional[str] = None
    weightsMode: Literal["coco_pretrained", "custom_10class"]
    customWeightsPath: Optional[str] = None
    onnxAvailable: bool
    onnxModelPath: Optional[str] = None
    onnxProviders: list[str] = Field(default_factory=list)
    activeRuntime: str
    device: str
    gpuName: Optional[str] = None
    gpuVramGb: Optional[float] = None
    fp16Enabled: bool
    sam2Installed: bool
    sam2Ready: bool
    sam2ModelId: str
    sam2License: str
    sam2Error: Optional[str] = None
    redisConnected: bool
    celeryWorkersOnline: int
    queueBackend: Literal["celery_redis", "local_threadpool"]
    maxParallelJobs: int
    cacheBackend: Literal["redis", "sqlite_disk"]
    cacheEntries: int
    nativeClasses: list[str]
    customFinetuneClasses: list[str]
    allClasses: list[str] = Field(default_factory=lambda: list(ADAS_CLASSES))
