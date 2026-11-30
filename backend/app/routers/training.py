from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..detector import detector_engine
from ..schemas import StartTrainingRequest, TrainingStatusResponse
from ..trainer import training_manager

router = APIRouter(tags=["training"])


@router.post("/train/start", response_model=TrainingStatusResponse)
def start_custom_training(req: StartTrainingRequest) -> TrainingStatusResponse:
    if not detector_engine.is_installed:
        raise HTTPException(
            status_code=503,
            detail="RF-DETR Nano (`rfdetr`) is not installed. Install backend dependencies before training.",
        )
    try:
        return training_manager.start_training(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/train/runs", response_model=list[TrainingStatusResponse])
def list_training_runs() -> list[TrainingStatusResponse]:
    return training_manager.list_runs()


@router.get("/train/{run_id}", response_model=TrainingStatusResponse)
def get_training_run(run_id: str) -> TrainingStatusResponse:
    run = training_manager.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Training run not found.")
    return run
