from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..detector import detector_engine
from ..jobs import batch_job_manager
from ..schemas import BatchDetectRequest, BatchJobStatusResponse

router = APIRouter(tags=["batch-jobs"])


@router.post("/jobs/batch", response_model=BatchJobStatusResponse)
def create_batch_job(req: BatchDetectRequest) -> BatchJobStatusResponse:
    if not detector_engine.is_installed:
        raise HTTPException(
            status_code=503,
            detail="RF-DETR Nano is not installed. Run `pip install -r backend/requirements.txt` first.",
        )
    return batch_job_manager.submit_batch(req)


@router.get("/jobs/{job_id}", response_model=BatchJobStatusResponse)
def get_batch_job(job_id: str) -> BatchJobStatusResponse:
    job = batch_job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    return job
