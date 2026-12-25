from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel

from app.agents.trainer_agent import TrainerAgent
from app.services.training_service import TrainingService

router = APIRouter(prefix="/api/training", tags=["Training"])


class StartTrainingRequest(BaseModel):
    project_dir: str
    base_model: str = "sdxl-1.0"
    backend: str = "auto"  # auto | builtin | kohya | external
    base_checkpoint: Optional[str] = None
    lora_rank: int = 16
    lora_alpha: int = 16
    epochs: int = 10
    repeats: int = 10
    batch_size: int = 1
    gradient_accumulation: int = 1
    learning_rate: float = 1e-4
    resolution: Optional[int] = None
    mixed_precision: str = "auto"
    optimizer: str = "auto"
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 0
    train_text_encoder: bool = False
    gradient_checkpointing: bool = True
    noise_offset: float = 0.0
    min_snr_gamma: float = 0.0
    caption_dropout: float = 0.0
    shuffle_tags: bool = False
    flip_aug: bool = False
    network_targets: str = "attn+ff"
    max_train_steps: int = 0
    save_every_n_epochs: int = 0
    seed: int = 42
    output_name: Optional[str] = None
    vae_path: Optional[str] = None
    execution_mode: str = "real_gpu"
    framing_mode: str = "bucket"
    class_token: str = ""


@router.get("/capabilities")
def get_training_capabilities(include_models: bool = Query(True), wait: bool = Query(False)):
    """Locally verified trainer/architecture combinations plus discovered base checkpoints.

    Answers immediately; while ``checking`` is true an environment check is still running and the page polls again."""
    return TrainingService.get_training_capabilities(include_models=include_models, wait=wait)


@router.get("/audit")
def audit_dataset(project_dir: str = Query(...)):
    try:
        return TrainerAgent.audit_dataset_readiness(project_dir)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/auto_tune")
def get_auto_tune(project_dir: str = Query(...), base_model: str = Query("sdxl-1.0")):
    from app.services.dataset_service import DatasetService
    from app.services.hardware_service import HardwareService

    ds = DatasetService.get_project_dataset(project_dir, include_dims=False)
    return HardwareService.get_auto_tuned_params(base_model=base_model, dataset_frame_count=max(2, ds.get("total_count", 20)))


@router.get("/presets")
def get_training_presets(project_dir: str = Query(...), base_model: str = Query("sdxl-1.0")):
    """Step-budgeted presets with the exact values each one gives for this GPU, architecture and dataset size."""
    from app.services.dataset_service import DatasetService
    from app.services.hardware_service import HardwareService
    from app.services.training_presets import list_presets, resolve_preset

    images = DatasetService.get_project_dataset(project_dir, include_dims=False).get("total_count", 0)
    tuned = HardwareService.get_auto_tuned_params(base_model=base_model, dataset_frame_count=max(2, images))
    return {"presets": [{**p, "plan": resolve_preset(p["id"], tuned, images)} for p in list_presets()]}


@router.get("/profile")
def get_training_profile(base_model_id: str = Query("sdxl-1.0")):
    return TrainerAgent.get_training_profile(base_model_id)


@router.post("/start")
def start_training(req: StartTrainingRequest):
    try:
        return TrainingService.start_training_pipeline(**req.model_dump())
    except Exception as exc:
        import traceback

        from app.services.diagnostics_service import DiagnosticsService

        tb = traceback.format_exc()
        payload = req.model_dump()
        rec = DiagnosticsService.record_error(endpoint="/api/training/start", method="POST", error=exc, traceback_str=tb, payload=payload, status_code=400)
        raise HTTPException(status_code=400, detail={
            "message": str(exc), "error_type": type(exc).__name__, "detail": f"{type(exc).__name__}: {exc}", "traceback": tb,
            "endpoint": "/api/training/start", "request_payload": payload, "suggestion": rec.get("suggestion", "Check the diagnostics console."),
        })


@router.get("/status")
def get_training_status(project_dir: str = Query(...)):
    return TrainingService.get_job_status(project_dir)


@router.post("/stop")
def stop_training(payload: Dict[str, Any] = Body(...)):
    project_dir = payload.get("project_dir")
    if not project_dir:
        raise HTTPException(status_code=400, detail="project_dir is required")
    return TrainingService.stop_training(project_dir)


@router.get("/manifest")
def get_dataset_manifest(project_dir: str = Query(...)):
    from app.services.dataset_service import DatasetService

    try:
        return DatasetService.get_dataset_manifest(project_dir)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
