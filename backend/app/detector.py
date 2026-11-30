from __future__ import annotations

import gc
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from PIL import Image

from .config import settings
from .preprocessing import PreprocessedImage, prepare_onnx_tensor
from .schemas import DetectionBox, RuntimeMode
from .taxonomy import (
    ADAS_CLASSES,
    COCO_MAPPED_ADAS_CLASSES,
    CUSTOM_FINETUNE_ONLY_CLASSES,
    map_class_id_to_adas,
)

logger = logging.getLogger("roadlabel.detector")

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None  # type: ignore

try:
    from rfdetr import RFDETRNano  # type: ignore
except ImportError:
    RFDETRNano = None  # type: ignore


@dataclass
class DetectorRunResult:
    boxes: list[DetectionBox]
    model_name: str
    runtime_used: str
    device_used: str
    weights_mode: Literal["coco_pretrained", "custom_10class"]
    inference_ms: float
    warnings: list[str]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _detect_compute_device() -> tuple[str, Optional[str], Optional[float], bool]:
    """
    Detects CUDA availability safely. Never claims GPU acceleration or enables FP16 on CPU.
    Returns (device, gpu_name, gpu_vram_gb, cuda_available).
    """
    if torch is None:
        return "cpu", None, None, False

    cuda_avail = False
    try:
        cuda_avail = bool(torch.cuda.is_available())
    except Exception:
        cuda_avail = False

    pref = settings.device_preference
    if pref == "cpu":
        logger.info("AI_DEVICE=cpu configured; running on CPU.")
        return "cpu", None, None, cuda_avail

    if cuda_avail:
        try:
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(props.total_memory / (1024**3), 2)
            logger.info("CUDA GPU detected: %s (%.2f GB VRAM).", props.name, vram_gb)
            return "cuda", str(props.name), vram_gb, True
        except Exception:
            return "cuda", "NVIDIA CUDA GPU", None, True

    if pref == "cuda":
        logger.warning(
            "AI_DEVICE=cuda requested, but CUDA is unavailable in this environment; falling back safely to CPU."
        )
    return "cpu", None, None, False


def _aligned_resolution(res: int) -> int:
    """RF-DETR ViT backbone requires input resolution divisible by 32 (default 384)."""
    clamped = max(256, min(1024, int(res)))
    return max(256, (clamped // 32) * 32)


class RFDETRNanoEngine:
    """
    Local open-source RF-DETR Nano (Apache-2.0) object detector supporting:
    - PyTorch execution (CUDA FP16 on NVIDIA GPUs like RTX 2050 4GB, or FP32 CPU on Render)
    - Optional ONNX Runtime execution (CUDAExecutionProvider / DmlExecutionProvider / CPUExecutionProvider)
    - Pretrained COCO weights or custom 10-class Indian ADAS weights via RFDETR_CUSTOM_WEIGHTS
    - Single lazy initialization & reuse across requests (never re-downloads weights per request)
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pt_model: Any = None
        self._onnx_session: Any = None
        self._onnx_input_size: int = _aligned_resolution(settings.input_resolution)
        self._onnx_path: Optional[Path] = None
        self._custom_weights_path: Optional[Path] = None
        self._custom_class_names: Optional[dict[int, str]] = None
        self._weights_mode: Literal["coco_pretrained", "custom_10class"] = "coco_pretrained"
        self._loading = False
        self._load_error: Optional[str] = None
        self._config_warnings: list[str] = []
        self._device, self._gpu_name, self._gpu_vram_gb, self._cuda_available = _detect_compute_device()

        # Prevent CPU thread-pool RAM bloat in constrained environments (e.g., Render)
        if torch is not None and self._device == "cpu" and settings.rtx_low_vram_mode:
            try:
                torch.set_num_threads(max(1, min(4, settings.max_parallel_jobs * 2)))
            except Exception:
                pass

        self._discover_artifacts()

    def _discover_artifacts(self) -> None:
        """Checks configured and auto-discovered custom 10-class weights and ONNX models."""
        self._custom_weights_path = None
        self._custom_class_names = None
        self._weights_mode = "coco_pretrained"
        self._onnx_path = None
        self._config_warnings = []

        # 1. Explicit RFDETR_CUSTOM_WEIGHTS env var or latest checkpoint in models/custom/
        if settings.custom_rfdetr_weights:
            p = Path(settings.custom_rfdetr_weights).expanduser().resolve()
            if p.is_file():
                self._custom_weights_path = p
                self._weights_mode = "custom_10class"
                logger.info("Using configured RFDETR_CUSTOM_WEIGHTS: %s", p)
            else:
                msg = (
                    f"Configured RFDETR_CUSTOM_WEIGHTS not found at '{settings.custom_rfdetr_weights}'; "
                    "falling back to pretrained COCO RF-DETR Nano."
                )
                logger.warning(msg)
                self._config_warnings.append(msg)
        else:
            custom_candidates = sorted(
                list(settings.custom_models_dir.glob("*.pth"))
                + list(settings.custom_models_dir.glob("*.pt")),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
            if custom_candidates:
                self._custom_weights_path = custom_candidates[0]
                self._weights_mode = "custom_10class"

        if self._custom_weights_path:
            meta_file = self._custom_weights_path.with_suffix(".classes.json")
            if meta_file.is_file():
                try:
                    raw_map = json.loads(meta_file.read_text(encoding="utf-8"))
                    self._custom_class_names = {int(k): str(v) for k, v in raw_map.items()}
                except Exception:
                    self._custom_class_names = None

        # 2. Explicit RFDETR_ONNX_PATH env var or auto-discovered .onnx graph
        if settings.custom_rfdetr_onnx:
            p = Path(settings.custom_rfdetr_onnx).expanduser().resolve()
            if p.is_file():
                self._onnx_path = p
                logger.info("Using configured RFDETR_ONNX_PATH: %s", p)
            else:
                msg = (
                    f"Configured RFDETR_ONNX_PATH not found at '{settings.custom_rfdetr_onnx}'; "
                    "ONNX Runtime disabled until an exported .onnx file is available."
                )
                logger.warning(msg)
                self._config_warnings.append(msg)
        else:
            onnx_search = (
                sorted(
                    settings.custom_models_dir.glob("*.onnx"),
                    key=lambda item: item.stat().st_mtime,
                    reverse=True,
                )
                if self._weights_mode == "custom_10class"
                else sorted(
                    settings.models_dir.glob("*.onnx"),
                    key=lambda item: item.stat().st_mtime,
                    reverse=True,
                )
            )
            if onnx_search:
                self._onnx_path = onnx_search[0]

    def reload_artifacts(self) -> None:
        """Reloads after custom fine-tuning or ONNX export completes."""
        with self._lock:
            self._pt_model = None
            self._onnx_session = None
            self._load_error = None
            self._discover_artifacts()
            if torch is not None and self._cuda_available:
                torch.cuda.empty_cache()
            gc.collect()

    @property
    def is_installed(self) -> bool:
        return RFDETRNano is not None or (ort is not None and self._onnx_path is not None)

    @property
    def is_ready(self) -> bool:
        return self._pt_model is not None or self._onnx_session is not None

    @property
    def is_loading(self) -> bool:
        return self._loading

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def weights_mode(self) -> Literal["coco_pretrained", "custom_10class"]:
        return self._weights_mode

    @property
    def device(self) -> str:
        return self._device

    @property
    def cuda_available(self) -> bool:
        return self._cuda_available

    @property
    def fp16_active(self) -> bool:
        # Never claim or use FP16 on CPU
        return self._device == "cuda" and self._cuda_available and settings.use_fp16

    @property
    def gpu_name(self) -> Optional[str]:
        return self._gpu_name

    @property
    def gpu_vram_gb(self) -> Optional[float]:
        return self._gpu_vram_gb

    @property
    def onnx_providers(self) -> list[str]:
        if ort is None:
            return []
        try:
            return list(ort.get_available_providers())
        except Exception:
            return []

    @property
    def onnx_path(self) -> Optional[str]:
        return str(self._onnx_path) if self._onnx_path else None

    @property
    def custom_weights_path(self) -> Optional[str]:
        return str(self._custom_weights_path) if self._custom_weights_path else None

    @property
    def model_tag(self) -> str:
        res_tag = _aligned_resolution(settings.input_resolution)
        if self._weights_mode == "custom_10class" and self._custom_weights_path:
            return f"rf-detr-nano:custom:{self._custom_weights_path.name}:r{res_tag}"
        return f"rf-detr-nano:coco-pretrained:r{res_tag}"

    @property
    def active_runtime_label(self) -> str:
        if self._onnx_session is not None:
            providers = self._onnx_session.get_providers()
            first = providers[0] if providers else "CPUExecutionProvider"
            return f"onnxruntime ({first})"
        if self._pt_model is not None:
            fp16_tag = " FP16" if self.fp16_active else ""
            return f"pytorch ({self._device}{fp16_tag})"
        if self._onnx_path is not None and ort is not None and settings.runtime_preference in ("auto", "onnx"):
            return "onnxruntime (lazy)"
        if RFDETRNano is not None:
            return f"pytorch ({self._device}, lazy)"
        return "uninstalled"

    def _ensure_onnx_loaded(self) -> Any:
        if self._onnx_session is not None:
            return self._onnx_session
        if ort is None:
            raise RuntimeError("onnxruntime is not installed. Run: pip install onnxruntime")
        if self._onnx_path is None or not self._onnx_path.is_file():
            raise RuntimeError(
                "No exported RF-DETR Nano ONNX model found. Configure RFDETR_ONNX_PATH or run "
                "`python backend/scripts/export_onnx.py` first."
            )

        self._loading = True
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = max(1, min(4, settings.max_parallel_jobs * 2))

            available = set(ort.get_available_providers())
            providers: list[Any] = []
            if self._device == "cuda" and "CUDAExecutionProvider" in available:
                providers.append(
                    (
                        "CUDAExecutionProvider",
                        {
                            "arena_extend_strategy": "kSameAsRequested",
                            "gpu_mem_limit": (
                                2 * 1024 * 1024 * 1024
                                if settings.rtx_low_vram_mode
                                else 3 * 1024 * 1024 * 1024
                            ),
                            "cudnn_conv_algo_search": "HEURISTIC",
                        },
                    )
                )
            elif "DmlExecutionProvider" in available and self._device != "cpu":
                providers.append("DmlExecutionProvider")
            providers.append("CPUExecutionProvider")

            logger.info("Loading RF-DETR ONNX session from %s with providers=%s", self._onnx_path, providers)
            session = ort.InferenceSession(
                str(self._onnx_path),
                sess_options=sess_opts,
                providers=providers,
            )
            in_shape = session.get_inputs()[0].shape
            if len(in_shape) == 4 and isinstance(in_shape[2], int) and in_shape[2] >= 256:
                self._onnx_input_size = int(in_shape[2])
            self._onnx_session = session
            self._load_error = None
            return session
        except Exception as exc:
            self._load_error = f"ONNX Runtime failed to load {self._onnx_path.name}: {exc}"
            logger.exception(self._load_error)
            raise RuntimeError(self._load_error) from exc
        finally:
            self._loading = False

    def _ensure_pytorch_loaded(self) -> Any:
        if self._pt_model is not None:
            return self._pt_model
        if RFDETRNano is None:
            raise RuntimeError(
                "RF-DETR Nano package (`rfdetr`) is not installed. Install with `pip install -r backend/requirements.txt`."
            )

        self._loading = True
        try:
            target_res = _aligned_resolution(settings.input_resolution)
            kwargs: dict[str, Any] = {
                "device": self._device,
                "resolution": target_res,
            }
            if self._weights_mode == "custom_10class" and self._custom_weights_path:
                kwargs["pretrain_weights"] = str(self._custom_weights_path)
            else:
                # Cache pretrained weights inside backend/models so Render persistent disks reuse them
                cached_weight = settings.models_dir / "rf-detr-nano.pth"
                if cached_weight.is_file():
                    kwargs["pretrain_weights"] = str(cached_weight)

            logger.info(
                "Initializing RF-DETR Nano (device=%s, resolution=%d, mode=%s)...",
                self._device,
                target_res,
                self._weights_mode,
            )

            try:
                model = RFDETRNano(**kwargs)
            except TypeError:
                # Graceful fallback across rfdetr minor versions if optional kwargs differ
                kwargs.pop("resolution", None)
                try:
                    model = RFDETRNano(**kwargs)
                except TypeError:
                    kwargs.pop("device", None)
                    model = RFDETRNano(**kwargs)

            # Only optimize with FP16 when CUDA is genuinely active (never on CPU)
            if self.fp16_active and hasattr(model, "optimize_for_inference"):
                try:
                    model.optimize_for_inference(compile=False, batch_size=1, dtype=torch.float16)
                except Exception as opt_exc:
                    logger.warning("FP16 optimize_for_inference skipped: %s", opt_exc)

            self._pt_model = model
            self._load_error = None
            logger.info("RF-DETR Nano initialized and cached in memory.")
            return model
        except Exception as exc:
            self._load_error = f"Failed to load RF-DETR Nano weights: {exc}"
            logger.exception(self._load_error)
            raise RuntimeError(self._load_error) from exc
        finally:
            self._loading = False

    def warmup(self) -> None:
        """Optional background warmup controlled by AI_PRELOAD_ON_STARTUP."""
        with self._lock:
            try:
                if self._onnx_path is not None and ort is not None and settings.runtime_preference in ("auto", "onnx"):
                    self._ensure_onnx_loaded()
                elif RFDETRNano is not None:
                    self._ensure_pytorch_loaded()
            except Exception as exc:
                self._load_error = str(exc)

    def _run_onnx(
        self,
        prep: PreprocessedImage,
        confidence_threshold: float,
    ) -> tuple[list[DetectionBox], float, str]:
        session = self._ensure_onnx_loaded()
        input_name = session.get_inputs()[0].name
        tensor = prepare_onnx_tensor(prep.rgb, self._onnx_input_size)

        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: tensor})
        inf_ms = (time.perf_counter() - t0) * 1000.0

        if len(outputs) < 2:
            raise RuntimeError("Unexpected ONNX output signature from RF-DETR graph.")

        boxes_out = outputs[0]
        logits_out = outputs[1]
        if boxes_out.shape[-1] != 4 and logits_out.shape[-1] == 4:
            boxes_out, logits_out = logits_out, boxes_out

        boxes_np = np.squeeze(boxes_out, axis=0)
        probs_np = _sigmoid(np.squeeze(logits_out, axis=0))

        scores = probs_np.max(axis=-1)
        class_ids = probs_np.argmax(axis=-1)

        keep = np.where(scores >= confidence_threshold)[0]
        detections: list[DetectionBox] = []
        for idx in keep:
            cls_id = int(class_ids[idx])
            adas_cls, raw_label = map_class_id_to_adas(
                cls_id,
                is_custom_10class=(self._weights_mode == "custom_10class"),
                custom_class_names=self._custom_class_names,
            )
            if not adas_cls:
                continue

            cx, cy, bw, bh = [float(v) for v in boxes_np[idx]]
            x = max(0.0, min(0.995, cx - bw / 2.0))
            y = max(0.0, min(0.995, cy - bh / 2.0))
            w = max(0.0, min(1.0 - x, bw))
            h = max(0.0, min(1.0 - y, bh))
            if w < 0.008 or h < 0.008:
                continue

            detections.append(
                DetectionBox(
                    **{
                        "class": adas_cls,
                        "x": round(x, 5),
                        "y": round(y, 5),
                        "width": round(w, 5),
                        "height": round(h, 5),
                        "confidence": round(float(scores[idx]), 4),
                        "raw_label": raw_label,
                    }
                )
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        providers = session.get_providers()
        prov = providers[0] if providers else "CPUExecutionProvider"
        return detections, round(inf_ms, 2), f"onnxruntime ({prov})"

    def _run_pytorch(
        self,
        prep: PreprocessedImage,
        confidence_threshold: float,
    ) -> tuple[list[DetectionBox], float, str]:
        model = self._ensure_pytorch_loaded()
        pil_img = Image.fromarray(prep.rgb)

        t0 = time.perf_counter()
        if torch is not None:
            with torch.inference_mode():
                if self.fp16_active:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        sv_dets = model.predict(pil_img, threshold=confidence_threshold)
                else:
                    sv_dets = model.predict(pil_img, threshold=confidence_threshold)
        else:
            sv_dets = model.predict(pil_img, threshold=confidence_threshold)
        inf_ms = (time.perf_counter() - t0) * 1000.0

        if torch is not None and self._cuda_available and settings.rtx_low_vram_mode:
            torch.cuda.empty_cache()

        detections: list[DetectionBox] = []
        xyxy = getattr(sv_dets, "xyxy", None)
        confs = getattr(sv_dets, "confidence", None)
        cls_ids = getattr(sv_dets, "class_id", None)

        if xyxy is not None and len(xyxy) > 0:
            img_w = float(prep.work_width)
            img_h = float(prep.work_height)
            for i in range(len(xyxy)):
                cid = int(cls_ids[i]) if cls_ids is not None else -1
                adas_cls, raw_label = map_class_id_to_adas(
                    cid,
                    is_custom_10class=(self._weights_mode == "custom_10class"),
                    custom_class_names=self._custom_class_names,
                )
                if not adas_cls:
                    continue

                x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
                x = max(0.0, min(0.995, x1 / img_w))
                y = max(0.0, min(0.995, y1 / img_h))
                w = max(0.0, min(1.0 - x, (x2 - x1) / img_w))
                h = max(0.0, min(1.0 - y, (y2 - y1) / img_h))
                if w < 0.008 or h < 0.008:
                    continue

                conf = float(confs[i]) if confs is not None else 0.5
                detections.append(
                    DetectionBox(
                        **{
                            "class": adas_cls,
                            "x": round(x, 5),
                            "y": round(y, 5),
                            "width": round(w, 5),
                            "height": round(h, 5),
                            "confidence": round(max(0.0, min(1.0, conf)), 4),
                            "raw_label": raw_label,
                        }
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        fp16_tag = " FP16" if self.fp16_active else ""
        return detections, round(inf_ms, 2), f"pytorch ({self._device}{fp16_tag})"

    def detect(
        self,
        prep: PreprocessedImage,
        *,
        confidence_threshold: Optional[float] = None,
        runtime: Optional[RuntimeMode] = None,
    ) -> DetectorRunResult:
        eff_conf = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else settings.default_confidence
        )
        eff_runtime: str = runtime or settings.runtime_preference or "auto"
        warnings = list(self._config_warnings)

        with self._lock:
            use_onnx = False
            if eff_runtime == "onnx":
                if self._onnx_path is None or ort is None:
                    raise RuntimeError(
                        "ONNX Runtime requested, but no exported RF-DETR Nano .onnx file is available. "
                        "Configure RFDETR_ONNX_PATH, run `python backend/scripts/export_onnx.py`, or set AI_RUNTIME=auto."
                    )
                use_onnx = True
            elif eff_runtime == "auto":
                use_onnx = self._onnx_path is not None and ort is not None

            if use_onnx:
                boxes, inf_ms, rt_used = self._run_onnx(prep, eff_conf)
            else:
                boxes, inf_ms, rt_used = self._run_pytorch(prep, eff_conf)

            if self._weights_mode == "coco_pretrained":
                warnings.append(
                    "Running pretrained COCO RF-DETR Nano (7/10 ADAS classes mapped). "
                    "Fine-tune on reviewed Indian road frames or configure RFDETR_CUSTOM_WEIGHTS to detect auto-rickshaw, pothole, and speed breaker natively."
                )

            return DetectorRunResult(
                boxes=boxes,
                model_name=(
                    f"RF-DETR Nano ({self._custom_weights_path.name})"
                    if self._weights_mode == "custom_10class" and self._custom_weights_path
                    else "RF-DETR Nano (Apache-2.0 COCO)"
                ),
                runtime_used=rt_used,
                device_used=self._device,
                weights_mode=self._weights_mode,
                inference_ms=inf_ms,
                warnings=warnings,
            )

    def get_class_coverage(self) -> tuple[list[str], list[str]]:
        if self._weights_mode == "custom_10class":
            return list(ADAS_CLASSES), []
        return list(COCO_MAPPED_ADAS_CLASSES), list(CUSTOM_FINETUNE_ONLY_CLASSES)


detector_engine = RFDETRNanoEngine()
