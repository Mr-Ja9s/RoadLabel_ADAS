# Open-Source License Audit — RoadLabel ADAS AI Pipeline

Every AI model, inference engine, and backend dependency in the RoadLabel ADAS local pipeline uses a verified permissive open-source license suitable for local, academic, and commercial use with zero paid API keys or subscriptions.

| Component | Package / Repository | License | Commercial Use | Notes |
| --- | --- | --- | --- | --- |
| **RF-DETR Nano (Code & Weights)** | `rfdetr` (`roboflow/rf-detr`) | **Apache-2.0** | Yes | Codebase and Nano/Small/Medium/Base/Large pretrained weights are Apache-2.0. Do not switch to "Plus" variants (Atto/Femto/Pico/XL/2XL), which carry a separate platform license. |
| **SAM 2 / SAM 2.1 Hiera Tiny** | `sam2` (`facebookresearch/sam2`) | **Apache-2.0** | Yes | Code and `facebook/sam2.1-hiera-tiny` weights are Apache-2.0. Optional module for box-to-mask annotation tightening. |
| **FastAPI** | `fastapi` (`fastapi/fastapi`) | **MIT** | Yes | High-performance ASGI inference and training API server. |
| **Uvicorn** | `uvicorn` | **BSD-3-Clause** | Yes | ASGI server for FastAPI. |
| **OpenCV** | `opencv-python-headless` (`opencv/opencv`) | **Apache-2.0** | Yes | Image decoding, resizing, CLAHE contrast enhancement, and contour extraction. |
| **PyTorch** | `torch` / `torchvision` (`pytorch/pytorch`) | **BSD-3-Clause** | Yes | GPU/CPU execution (CUDA FP16 on RTX 2050 4GB) and custom 10-class fine-tuning. |
| **ONNX Runtime** | `onnxruntime` / `onnxruntime-gpu` (`microsoft/onnxruntime`) | **MIT** | Yes | Optimized graph execution for low-latency local inference on CUDA/DirectML/CPU. |
| **Celery** | `celery` (`celery/celery`) | **BSD-3-Clause** | Yes | Distributed asynchronous task execution for batch pre-annotation. |
| **Redis (Python client & Server)** | `redis` (`redis/redis-py`) | **MIT** | Yes | Task broker & prediction cache. Note: Redis Server >= 7.4 is dual-licensed (RSALv2/SSPLv1/AGPLv3); for strictly permissive BSD-3-Clause local broker use **Valkey** (`valkey-io/valkey`, BSD-3-Clause) or **Memurai / Redis 7.2** — both are 100% wire-compatible with `redis-py` and Celery. |
| **Supervision** | `supervision` (dependency of `rfdetr`) | **MIT** | Yes | Detection post-processing container used by RF-DETR. |
| **Pillow** | `pillow` | **MIT-CMU** | Yes | Image interoperability for PyTorch/RF-DETR transforms. |

## Important Model Coverage Note

- **Pretrained COCO RF-DETR Nano (`rf-detr-nano.pth`)** natively detects 7 of the 10 RoadLabel ADAS classes via COCO-80 label mapping: `pedestrian`, `car`, `two-wheeler`, `bus/truck`, `animal`, `traffic sign`, and `traffic light`.
- **Indian-specific classes (`auto-rickshaw`, `pothole`, `speed breaker`)** are not present in COCO-80. Use the built-in **Custom Training** workflow in RoadLabel ADAS to fine-tune RF-DETR Nano on your human-reviewed Indian road frames—once trained, all 10 classes are detected natively in both PyTorch and exported ONNX Runtime formats.
