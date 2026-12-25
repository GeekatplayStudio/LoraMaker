from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.core.paths import IMAGE_SUFFIXES, PathNotAllowed, ensure_allowed_file
from app.services.dataset_service import DatasetService
from app.services.job_service import JobService
from app.services.vision_service import CAPTION_STYLES, VisionService

router = APIRouter(prefix="/api/captions", tags=["Captions"])


class GenerateCaptionRequest(BaseModel):
    image_path: str
    trigger_token: str = "subject"
    style_token: str = ""
    subject_description: str = ""
    caption_style: str = "natural"
    model_name: Optional[str] = None
    project_dir: Optional[str] = None


class BatchCaptionRequest(BaseModel):
    project_dir: str
    model_name: Optional[str] = None
    force_overwrite: bool = False
    caption_style: str = "natural"
    max_words: int = 60


@router.get("/models")
def get_vision_models():
    """Detected Ollama models; vision-capable ones are flagged via Ollama's capability metadata."""
    all_models = VisionService.list_installed_models()
    best = VisionService.get_best_vision_model()
    return {
        "ollama_online": bool(all_models) or VisionService.ollama_online(),
        "best_vision_model": best,
        "best_llm_model": VisionService.get_best_llm_model(),
        "vision_models": [m for m in all_models if m["is_vision"]],
        "all_installed_models": all_models,
        "caption_styles": list(CAPTION_STYLES),
    }


@router.post("/generate")
def generate_caption(req: GenerateCaptionRequest):
    """Caption one image and write its .txt (only on success)."""
    try:
        image = ensure_allowed_file(req.image_path, IMAGE_SUFFIXES, within_project=True)  # writes a .txt next to the image
    except PathNotAllowed as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Image not found")
    trigger, style, desc, subject_type = req.trigger_token, req.style_token, req.subject_description, ""
    if req.project_dir:
        meta = DatasetService.load_project_meta(req.project_dir) or {}
        trigger = meta.get("trigger_token", trigger)
        style = style or meta.get("style_token", "")
        desc = desc or meta.get("subject_description", "") or meta.get("character_name", "")
        subject_type = meta.get("subject_type", "")
    res = VisionService.generate_caption(image_path=str(image), trigger_token=trigger, style_token=style, model_name=req.model_name,
                                         subject_description=desc, caption_style=req.caption_style, subject_type=subject_type)
    if not res.get("success"):
        raise HTTPException(status_code=502, detail=res.get("error", "Captioning failed"))
    return res


@router.post("/batch")
def batch_caption(req: BatchCaptionRequest):
    """Start a background captioning job for all (uncaptioned) images of a project."""
    if not Path(req.project_dir).exists():
        raise HTTPException(status_code=404, detail="Project directory not found")
    if req.caption_style not in CAPTION_STYLES:
        raise HTTPException(status_code=400, detail=f"caption_style must be one of {CAPTION_STYLES}")
    job = JobService.start(
        "caption_batch",
        lambda h: VisionService.caption_project(req.project_dir, req.model_name, req.force_overwrite, req.caption_style, progress=h, max_words=req.max_words),
        scope=str(Path(req.project_dir).resolve()),
        meta={"project_dir": req.project_dir, "model": req.model_name},
    )
    return {"success": True, "job_id": job["id"], "status": job["status"]}


@router.get("/batch/status")
def batch_status(job_id: Optional[str] = Query(None), project_dir: Optional[str] = Query(None)):
    job = JobService.get(job_id) if job_id else JobService.latest("caption_batch", str(Path(project_dir).resolve()) if project_dir else None)
    if not job:
        return {"status": "idle"}
    return JobService.snapshot(job)


@router.get("/health")
def captioning_health(model_name: Optional[str] = Query(None), warm: bool = Query(False)):
    """Is Ollama reachable, is the model installed, is it loaded, and does it run on the GPU?  warm=true also loads it."""
    return VisionService.check_ready(model_name, warm=warm)


@router.post("/batch/cancel")
def batch_cancel(job_id: str = Query(...)):
    return {"success": JobService.cancel(job_id)}
