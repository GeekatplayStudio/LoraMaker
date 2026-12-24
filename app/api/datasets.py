from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.core.paths import IMAGE_SUFFIXES, MEDIA_TYPES, PathNotAllowed, ensure_allowed_file
from app.services.dataset_service import DatasetService, FRAMING_MODES

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])


class UpdateCaptionRequest(BaseModel):
    image_path: str
    caption: str


class DeleteFrameRequest(BaseModel):
    image_path: str


class ExportKohyaRequest(BaseModel):
    project_dir: str
    repeats: int = 10
    class_token: str = ""
    target_resolution: Optional[int] = None
    framing_mode: str = "bucket"


class ExportComfyUIRequest(BaseModel):
    project_dir: str


def _checked_image(raw_path: str, within_project: bool = False) -> Path:
    try:
        return ensure_allowed_file(raw_path, IMAGE_SUFFIXES, within_project=within_project)
    except PathNotAllowed as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Image not found")


@router.get("/frames")
def list_project_frames(project_dir: str = Query(...)):
    if not Path(project_dir).exists():
        raise HTTPException(status_code=404, detail="Project directory not found")
    return DatasetService.get_project_dataset(project_dir)


@router.get("/audit")
def audit(project_dir: str = Query(...)):
    if not Path(project_dir).exists():
        raise HTTPException(status_code=404, detail="Project directory not found")
    return DatasetService.audit_dataset(project_dir)


@router.get("/image")
def get_frame_image(image_path: str = Query(...)):
    p = _checked_image(image_path)
    return FileResponse(p, media_type=MEDIA_TYPES[p.suffix.lower()])


@router.put("/caption")
def update_caption(req: UpdateCaptionRequest):
    image = _checked_image(req.image_path, within_project=True)
    try:
        return DatasetService.update_frame_caption(str(image), req.caption)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.delete("/frame")
def delete_frame(req: DeleteFrameRequest):
    image = _checked_image(req.image_path, within_project=True)
    try:
        return DatasetService.delete_frame_pair(str(image))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/export/kohya")
def export_kohya(req: ExportKohyaRequest):
    if req.framing_mode not in FRAMING_MODES:
        raise HTTPException(status_code=400, detail=f"framing_mode must be one of {FRAMING_MODES}")
    try:
        meta = DatasetService.load_project_meta(req.project_dir) or {}
        res_target = req.target_resolution or int(meta.get("base_resolution", 1024))
        return DatasetService.export_for_kohya(req.project_dir, repeats=req.repeats, class_token=req.class_token, target_resolution=res_target, framing_mode=req.framing_mode)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/export/comfyui")
def export_comfyui(req: ExportComfyUIRequest):
    try:
        return DatasetService.export_for_comfyui(project_dir=req.project_dir)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
