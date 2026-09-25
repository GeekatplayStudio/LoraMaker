from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.core.config import settings
from app.services.dataset_service import DatasetService

router = APIRouter(prefix="/api/projects", tags=["Projects"])


class ProjectInitRequest(BaseModel):
    project_dir: Optional[str] = None
    project_name: str = "My_Project"
    character_name: str = "Subject"
    trigger_token: Optional[str] = None
    style_description: str = ""
    subject_type: str = "character"  # character | person | product | style | environment | object
    subject_description: str = ""
    base_resolution: int = 1024


class ProjectUpdateRequest(BaseModel):
    project_dir: str
    character_name: Optional[str] = None
    trigger_token: Optional[str] = None
    style_token: Optional[str] = None
    subject_type: Optional[str] = None
    subject_description: Optional[str] = None
    base_resolution: Optional[int] = None


@router.post("/init")
def initialize_project(req: ProjectInitRequest):
    safe_name = "".join(c for c in req.project_name if c.isalnum() or c in ("_", "-", " ")).strip().replace(" ", "_") or "Project"
    p_dir = Path(req.project_dir) if req.project_dir else settings.DEFAULT_PROJECTS_DIR / safe_name
    try:
        meta = DatasetService.initialize_project(project_dir=str(p_dir.resolve()), project_name=req.project_name, character_name=req.character_name,
                                                 style_description=req.style_description, trigger_token=req.trigger_token, subject_type=req.subject_type,
                                                 base_resolution=req.base_resolution)
        if req.subject_description:
            meta = DatasetService.update_project_meta(str(p_dir.resolve()), subject_description=req.subject_description)
        return {"success": True, "project": meta, "project_dir": str(p_dir.resolve())}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/update")
def update_project(req: ProjectUpdateRequest):
    if not Path(req.project_dir).exists():
        raise HTTPException(status_code=404, detail="Project directory not found")
    fields = req.model_dump(exclude={"project_dir"}, exclude_none=True)
    if "trigger_token" in fields:
        fields["trigger_token"] = DatasetService.clean_token(fields["trigger_token"], fallback="subject_token")
    return {"success": True, "project": DatasetService.update_project_meta(req.project_dir, **fields)}


@router.get("/list")
def list_projects():
    projects_dir = settings.DEFAULT_PROJECTS_DIR
    if not projects_dir.exists():
        return {"projects": [], "projects_dir": str(projects_dir)}
    projects = []
    for item in sorted(projects_dir.iterdir()):
        if item.is_dir():
            meta = DatasetService.load_project_meta(str(item))
            if meta:
                summary = DatasetService.get_project_dataset(str(item), include_dims=False)
                projects.append({**meta, "project_dir": str(item.resolve()), "total_frames": summary["total_count"], "captioned_frames": summary["captioned_count"]})
    return {"projects": projects, "projects_dir": str(projects_dir)}


@router.get("/info")
def get_project_info(project_dir: str = Query(...)):
    p_path = Path(project_dir)
    if not p_path.exists():
        raise HTTPException(status_code=404, detail="Project directory not found")
    return {"metadata": DatasetService.load_project_meta(str(p_path)), "dataset": DatasetService.get_project_dataset(str(p_path), include_dims=False)}
