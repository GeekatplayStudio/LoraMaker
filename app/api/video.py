import shutil
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.core.paths import MEDIA_TYPES, PathNotAllowed, ensure_allowed_file, safe_filename
from app.services.dataset_service import DatasetService, FRAMING_MODES
from app.services.job_service import JobService
from app.services.video_service import VIDEO_EXTS, VideoService
from app.services.vision_service import VisionService

router = APIRouter(prefix="/api/video", tags=["Video"])


class CutFrameRequest(BaseModel):
    video_path: str
    frame_index: int
    project_dir: str
    character_token: Optional[str] = None
    style_token: Optional[str] = None
    auto_caption: bool = True
    vision_model: Optional[str] = None
    framing_mode: str = "bucket"
    base_resolution: Optional[int] = None


class AutoExtractRequest(BaseModel):
    video_path: str
    project_dir: str
    count: int = 24
    method: str = "scene"  # scene | even
    framing_mode: str = "bucket"
    base_resolution: Optional[int] = None
    min_sharpness: float = 15.0
    dedupe_distance: int = 6
    start_frame: int = 0
    end_frame: Optional[int] = None
    auto_caption: bool = False
    vision_model: Optional[str] = None
    caption_style: str = "natural"


class ImportImagesRequest(BaseModel):
    project_dir: str
    source_dir: str
    framing_mode: str = "bucket"
    base_resolution: Optional[int] = None
    recursive: bool = True


@router.get("/info")
def get_video_info(video_path: str = Query(..., description="Path to video file")):
    try:
        return VideoService.get_video_info(video_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/list")
def list_videos(project_dir: str = Query(...)):
    return {"videos": VideoService.list_project_videos(project_dir)}


@router.get("/stream")
def stream_video(video_path: str = Query(...)):
    try:
        p = ensure_allowed_file(video_path, VIDEO_EXTS)
    except PathNotAllowed as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Video file not found")
    return FileResponse(p, media_type=MEDIA_TYPES.get(p.suffix.lower(), "video/mp4"), filename=p.name)


@router.get("/frame")
def get_frame(video_path: str = Query(...), frame_index: int = Query(...)):
    data_uri = VideoService.get_frame(video_path, frame_index)
    if not data_uri:
        raise HTTPException(status_code=404, detail="Could not retrieve frame at specified index")
    return {"frame_index": frame_index, "image_data": data_uri}


def _project_defaults(project_dir: str):
    meta = DatasetService.load_project_meta(project_dir) or {}
    return meta, meta.get("trigger_token", "subject"), meta.get("style_token", ""), int(meta.get("base_resolution", 1024))


@router.post("/cut_frame")
def cut_frame(req: CutFrameRequest):
    """Extract one frame (training-ready size) and optionally caption it."""
    p_dir = Path(req.project_dir)
    keyframes_out = p_dir / "Keyframes_Out"
    keyframes_out.mkdir(parents=True, exist_ok=True)
    meta, trigger, style, base_res = _project_defaults(req.project_dir)
    token = req.character_token or trigger
    style_tok = req.style_token if req.style_token is not None else style
    if req.framing_mode not in FRAMING_MODES:
        raise HTTPException(status_code=400, detail=f"framing_mode must be one of {FRAMING_MODES}")
    try:
        saved = VideoService.extract_and_save_frame(req.video_path, req.frame_index, str(keyframes_out.resolve()), token, framing_mode=req.framing_mode, base_resolution=req.base_resolution or base_res)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    caption_result = None
    if req.auto_caption:
        caption_result = VisionService.generate_caption(saved["file_path"], token, style_tok, req.vision_model, subject_description=meta.get("subject_description", "") or meta.get("character_name", ""), subject_type=meta.get("subject_type", ""))
    return {"success": True, "frame": saved, "caption": caption_result}


@router.post("/auto_extract")
def auto_extract(req: AutoExtractRequest):
    """Background job: pick sharp, distinct frames across the video and save them training-ready."""
    if not Path(req.video_path).is_file():
        raise HTTPException(status_code=404, detail="Video file not found")
    if not Path(req.project_dir).is_dir():
        raise HTTPException(status_code=404, detail="Project directory not found")
    if req.method not in ("scene", "even"):
        raise HTTPException(status_code=400, detail="method must be 'scene' or 'even'")
    meta, trigger, style, base_res = _project_defaults(req.project_dir)
    out_dir = str((Path(req.project_dir) / "Keyframes_Out").resolve())

    def work(handle):
        res = VideoService.auto_extract(req.video_path, out_dir, trigger, req.count, req.method, req.framing_mode, req.base_resolution or base_res,
                                        req.min_sharpness, req.dedupe_distance, req.start_frame, req.end_frame, progress=handle)
        if req.auto_caption and res["frames"] and not handle.cancelled:
            handle.restart_progress()   # the caption step counts its own images
            try:
                cap = VisionService.caption_project(req.project_dir, req.vision_model, False, req.caption_style, progress=handle)
            except RuntimeError as exc:
                # the frames are saved and stay; only the caption step is reported as failed
                handle.log(f"Captioning stopped: {exc}")
                n = len(res["frames"])
                cap = {"processed_count": 0, "failed_count": n, "failed": [{"file": "all new frames", "error": str(exc)}], "total_requested": n, "error": str(exc)}
            res["captioning"] = cap
        return res

    job = JobService.start("auto_extract", work, scope=str(Path(req.project_dir).resolve()), meta={"video": req.video_path})
    return {"success": True, "job_id": job["id"], "status": job["status"]}


@router.post("/import_images")
def import_images(req: ImportImagesRequest):
    """Background job: import an existing image folder (with optional .txt captions) into Keyframes_Out."""
    if not Path(req.source_dir).is_dir():
        raise HTTPException(status_code=404, detail="Source folder not found")
    if not Path(req.project_dir).is_dir():
        raise HTTPException(status_code=404, detail="Project directory not found")
    job = JobService.start("import_images", lambda h: DatasetService.import_images(req.project_dir, req.source_dir, None, req.framing_mode, req.base_resolution, req.recursive, progress=h),
                           scope=str(Path(req.project_dir).resolve()), meta={"source": req.source_dir})
    return {"success": True, "job_id": job["id"], "status": job["status"]}


@router.get("/job")
def job_status(job_id: str = Query(...)):
    job = JobService.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobService.snapshot(job)


@router.post("/job/cancel")
def job_cancel(job_id: str = Query(...)):
    return {"success": JobService.cancel(job_id)}


@router.post("/upload")
def upload_video(project_dir: str = Form(...), file: UploadFile = File(...)):
    # not async on purpose: FastAPI then copies multi-gigabyte files in a worker thread instead of freezing the whole app
    p_dir = Path(project_dir).expanduser().resolve()
    if not (p_dir / "project.json").is_file():
        raise HTTPException(status_code=400, detail="project_dir is not a studio project (project.json missing).")
    safe_name = safe_filename(file.filename or "", default="upload.mp4")
    if Path(safe_name).suffix.lower() not in VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported video type '{Path(safe_name).suffix}'.")
    input_video_dir = p_dir / "Input_Video"
    input_video_dir.mkdir(parents=True, exist_ok=True)
    target_path = input_video_dir / safe_name
    with open(target_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    try:
        info = VideoService.get_video_info(str(target_path.resolve()))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Uploaded file is not a readable video: {exc}")
    return {"success": True, "file_name": safe_name, "saved_path": str(target_path.resolve()), "video_info": info}
