from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import cv2

from .config import BASE_BACKEND_DIR, settings
from .detector import detector_engine
from .preprocessing import decode_base64_image, preprocess_image_bytes
from .schemas import StartTrainingRequest, TrainingStatusResponse
from .taxonomy import ADAS_CLASSES, ADAS_CLASS_TO_INDEX

RUN_ID_PATTERN = re.compile(r"^[a-f0-9]{8,32}$")
EPOCH_LOG_PATTERN = re.compile(r"Epoch\s*(?:\[)?(\d+)", re.IGNORECASE)


def _safe_filename(name: str, fallback_idx: int) -> str:
    base = os.path.basename(name)
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    stem = Path(cleaned).stem[:64] or f"frame_{fallback_idx:04d}"
    return f"{fallback_idx:04d}_{stem}.jpg"


def _assert_inside(target: Path, base: Path) -> Path:
    resolved_target = target.resolve()
    resolved_base = base.resolve()
    if not str(resolved_target).startswith(str(resolved_base) + os.sep) and resolved_target != resolved_base:
        raise ValueError(f"Path traversal blocked: {resolved_target}")
    return resolved_target


@dataclass
class _TrainRunState:
    run_id: str
    run_name: str
    status: Literal["preparing", "running", "exporting_onnx", "completed", "failed"]
    epochs: int
    current_epoch: int
    train_images: int
    val_images: int
    total_boxes: int
    dataset_dir: str
    output_dir: str
    device: str
    checkpoint_path: Optional[str] = None
    onnx_path: Optional[str] = None
    logs: list[str] = field(default_factory=list)
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class CustomTrainingManager:
    """
    Prepares a COCO-format 10-class Indian ADAS dataset from reviewed RoadLabel frames
    and launches local RF-DETR Nano fine-tuning tuned for NVIDIA RTX 2050 4GB VRAM
    (or CPU fallback), followed by optional ONNX export and automatic hot-reload.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, _TrainRunState] = {}

    def start_training(self, req: StartTrainingRequest) -> TrainingStatusResponse:
        with self._lock:
            active = [r for r in self._runs.values() if r.status in ("preparing", "running", "exporting_onnx")]
            if active:
                raise RuntimeError(
                    f"Training run '{active[0].run_name}' ({active[0].run_id}) is already in progress."
                )

        run_id = uuid.uuid4().hex[:12]
        dataset_dir = _assert_inside(settings.datasets_dir / f"{req.runName}_{run_id}", settings.datasets_dir)
        output_dir = _assert_inside(settings.runs_dir / f"{req.runName}_{run_id}", settings.runs_dir)

        total_boxes = sum(len(img.boxes) for img in req.images)
        n_total = len(req.images)
        n_val = max(1, int(round(n_total * 0.2))) if n_total >= 4 else 1
        n_train = max(1, n_total - n_val) if n_total >= 2 else n_total

        state = _TrainRunState(
            run_id=run_id,
            run_name=req.runName,
            status="preparing",
            epochs=req.epochs,
            current_epoch=0,
            train_images=n_train,
            val_images=n_val,
            total_boxes=total_boxes,
            dataset_dir=str(dataset_dir),
            output_dir=str(output_dir),
            device=detector_engine.device,
            logs=[f"Preparing 10-class Indian ADAS COCO dataset ({n_train} train / {n_val} valid frames)..."],
        )

        with self._lock:
            self._runs[run_id] = state

        worker = threading.Thread(
            target=self._execute_training_pipeline,
            args=(state, req, dataset_dir, output_dir),
            daemon=True,
        )
        worker.start()

        return self._to_schema(state)

    def _write_coco_split(
        self,
        split_dir: Path,
        items: list,
    ) -> None:
        split_dir.mkdir(parents=True, exist_ok=True)
        categories = [
            {"id": idx, "name": name, "supercategory": "indian_adas"}
            for idx, name in enumerate(ADAS_CLASSES)
        ]
        coco_images = []
        coco_annotations = []
        ann_id = 1

        for idx, img_item in enumerate(items, start=1):
            raw_bytes = decode_base64_image(img_item.imageBase64)
            prep = preprocess_image_bytes(raw_bytes, max_edge=1280)
            fname = _safe_filename(img_item.filename, idx)
            img_path = _assert_inside(split_dir / fname, split_dir)
            cv2.imwrite(str(img_path), prep.bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            coco_images.append(
                {
                    "id": idx,
                    "file_name": fname,
                    "width": prep.work_width,
                    "height": prep.work_height,
                }
            )
            for b in img_item.boxes:
                cat_id = ADAS_CLASS_TO_INDEX[b.classId]
                px = round(b.x * prep.work_width, 2)
                py = round(b.y * prep.work_height, 2)
                pw = round(b.width * prep.work_width, 2)
                ph = round(b.height * prep.work_height, 2)
                if pw < 2 or ph < 2:
                    continue
                coco_annotations.append(
                    {
                        "id": ann_id,
                        "image_id": idx,
                        "category_id": cat_id,
                        "bbox": [px, py, pw, ph],
                        "area": round(pw * ph, 2),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

        manifest = {
            "info": {"description": "RoadLabel ADAS 10-Class Custom Indian Road Dataset"},
            "licenses": [],
            "categories": categories,
            "images": coco_images,
            "annotations": coco_annotations,
        }
        (split_dir / "_annotations.coco.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

    def _append_log(self, state: _TrainRunState, line: str) -> None:
        with self._lock:
            state.logs.append(line.rstrip())
            if len(state.logs) > 120:
                state.logs = state.logs[-120:]
            m = EPOCH_LOG_PATTERN.search(line)
            if m:
                try:
                    state.current_epoch = min(state.epochs, int(m.group(1)) + 1)
                except ValueError:
                    pass
            state.updated_at = time.time()

    def _execute_training_pipeline(
        self,
        state: _TrainRunState,
        req: StartTrainingRequest,
        dataset_dir: Path,
        output_dir: Path,
    ) -> None:
        try:
            dataset_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)

            n_total = len(req.images)
            n_val = max(1, int(round(n_total * 0.2))) if n_total >= 4 else 1
            val_items = req.images[-n_val:]
            train_items = req.images[:-n_val] if n_total > n_val else req.images

            self._write_coco_split(dataset_dir / "train", train_items)
            self._write_coco_split(dataset_dir / "valid", val_items)
            # RF-DETR also checks test/ in some versions — reuse valid split cleanly
            self._write_coco_split(dataset_dir / "test", val_items)

            with self._lock:
                state.status = "running"
                state.updated_at = time.time()

            train_script = (BASE_BACKEND_DIR / "scripts" / "train_indian_adas.py").resolve()
            cmd = [
                sys.executable,
                str(train_script),
                "--dataset-dir",
                str(dataset_dir),
                "--output-dir",
                str(output_dir),
                "--epochs",
                str(req.epochs),
                "--batch-size",
                str(req.batchSize),
                "--grad-accum-steps",
                str(req.gradAccumSteps),
                "--lr",
                str(req.learningRate),
                "--resolution",
                str(req.resolution),
                "--device",
                detector_engine.device,
            ]
            if req.exportOnnxAfterTrain:
                cmd.append("--export-onnx")

            self._append_log(state, f"Launching local RF-DETR Nano trainer on {detector_engine.device}...")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                shell=False,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                if line.strip():
                    self._append_log(state, line)
            ret = proc.wait()

            if ret != 0:
                raise RuntimeError(f"RF-DETR training subprocess exited with code {ret}.")

            # Locate best checkpoint and install it into backend/models/custom/
            ckpt_candidates = [
                output_dir / "checkpoint_best_total.pth",
                output_dir / "checkpoint_best_ema.pth",
                output_dir / "checkpoint_best_regular.pth",
                output_dir / "checkpoint.pth",
            ]
            best_ckpt = next((p for p in ckpt_candidates if p.is_file()), None)
            if best_ckpt is None:
                pths = sorted(output_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
                best_ckpt = pths[0] if pths else None

            if best_ckpt is not None:
                dest_ckpt = _assert_inside(
                    settings.custom_models_dir / f"{req.runName}_{state.run_id}.pth",
                    settings.custom_models_dir,
                )
                shutil.copy2(best_ckpt, dest_ckpt)
                classes_meta = dest_ckpt.with_suffix(".classes.json")
                classes_meta.write_text(
                    json.dumps({str(i): name for i, name in enumerate(ADAS_CLASSES)}, indent=2),
                    encoding="utf-8",
                )
                state.checkpoint_path = str(dest_ckpt)

            onnx_files = sorted(output_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
            if onnx_files:
                dest_onnx = _assert_inside(
                    settings.custom_models_dir / f"{req.runName}_{state.run_id}.onnx",
                    settings.custom_models_dir,
                )
                shutil.copy2(onnx_files[0], dest_onnx)
                state.onnx_path = str(dest_onnx)

            # Hot-reload detector engine with new custom 10-class weights
            detector_engine.reload_artifacts()

            with self._lock:
                state.status = "completed"
                state.current_epoch = state.epochs
                state.updated_at = time.time()
                state.logs.append("Training complete. Custom 10-class RF-DETR Nano weights activated.")
        except Exception as exc:
            with self._lock:
                state.status = "failed"
                state.error = str(exc)
                state.updated_at = time.time()
                state.logs.append(f"ERROR: {exc}")

    def get_run(self, run_id: str) -> Optional[TrainingStatusResponse]:
        if not RUN_ID_PATTERN.match(run_id):
            return None
        with self._lock:
            state = self._runs.get(run_id)
            return self._to_schema(state) if state else None

    def list_runs(self) -> list[TrainingStatusResponse]:
        with self._lock:
            ordered = sorted(self._runs.values(), key=lambda r: r.started_at, reverse=True)
            return [self._to_schema(r) for r in ordered]

    @staticmethod
    def _to_schema(state: _TrainRunState) -> TrainingStatusResponse:
        return TrainingStatusResponse(
            runId=state.run_id,
            runName=state.run_name,
            status=state.status,
            epochs=state.epochs,
            currentEpoch=state.current_epoch,
            trainImages=state.train_images,
            valImages=state.val_images,
            totalBoxes=state.total_boxes,
            datasetDir=state.dataset_dir,
            outputDir=state.output_dir,
            checkpointPath=state.checkpoint_path,
            onnxPath=state.onnx_path,
            device=state.device,
            logsTail=list(state.logs[-25:]),
            error=state.error,
            startedAt=state.started_at,
            updatedAt=state.updated_at,
        )


training_manager = CustomTrainingManager()
