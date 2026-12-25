from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

import threading

from app.services.evaluation_service import EvaluationService

_render_lock = threading.Lock()

router = APIRouter(prefix="/api/evaluation", tags=["LoRA Evaluation & Diagnostics"])


class RenderTestRequest(BaseModel):
    project_dir: str
    prompt: str
    negative_prompt: Optional[str] = ""
    lora_scale: Optional[float] = 0.85
    seed: Optional[int] = 42
    steps: Optional[int] = 25
    cfg: Optional[float] = 6.0
    model_filename: Optional[str] = None
    base_checkpoint: Optional[str] = None
    aspect_ratio: Optional[str] = "1:1"
    framing_mode: Optional[str] = "pad"
    resolution: Optional[int] = None


class CompareRequest(BaseModel):
    project_dir: str
    prompt: str
    negative_prompt: Optional[str] = ""
    scales: Optional[List[float]] = None
    seed: Optional[int] = 42
    steps: Optional[int] = 25
    cfg: Optional[float] = 6.0
    model_filename: Optional[str] = None
    base_checkpoint: Optional[str] = None
    aspect_ratio: Optional[str] = "1:1"


class DeployComfyRequest(BaseModel):
    project_dir: str
    model_filename: Optional[str] = None


@router.get("/base_checkpoints")
def list_base_checkpoints(family: Optional[str] = Query(None, description="sd15 | sd2 | sdxl | flux | sd3")):
    try:
        checkpoints = EvaluationService.get_available_base_checkpoints(family)
        return {"success": True, "count": len(checkpoints), "checkpoints": checkpoints}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/models")
def list_models(project_dir: str = Query(...)):
    try:
        models = EvaluationService.list_trained_models(project_dir)
        return {"success": True, "project_dir": project_dir, "count": len(models), "models": models}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/inspect")
def inspect_model(project_dir: str = Query(...), model_filename: Optional[str] = Query(None)):
    try:
        res = EvaluationService.inspect_lora_model(project_dir, model_filename)
        if not res.get("success"):
            raise HTTPException(status_code=400, detail=res.get("error", "Inspection failed"))
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/analytics")
def get_training_analytics(project_dir: str = Query(...), model_filename: Optional[str] = Query(None)):
    try:
        return EvaluationService.get_training_analytics(project_dir, model_filename)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/prompts")
def get_prompts(project_dir: str = Query(...), use_llm: bool = Query(False), model_filename: Optional[str] = Query(None), family: Optional[str] = Query(None)):
    """Test prompts derived from the project's captions, with inference defaults for the LoRA's model family."""
    try:
        return EvaluationService.generate_suggested_prompts(project_dir, use_llm=use_llm, model_filename=model_filename, family=family)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


class ModelCardRequest(BaseModel):
    project_dir: str
    model_filename: str
    regenerate: bool = True


@router.get("/model_card")
def get_model_card(project_dir: str = Query(...), model_filename: str = Query(...)):
    """README (markdown), usage snippets (ComfyUI / A1111 / diffusers) and test-script path for a LoRA. Written on first request."""
    try:
        res = EvaluationService.get_model_card(project_dir, model_filename, regenerate=False)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error", "Model card unavailable"))
    return res


@router.post("/model_card")
def regenerate_model_card(req: ModelCardRequest):
    """(Re)write the README, prompts, ComfyUI workflow and diffusers test script next to the adapter."""
    try:
        res = EvaluationService.get_model_card(req.project_dir, req.model_filename, regenerate=req.regenerate)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error", "Model card unavailable"))
    return res


@router.post("/test_render")
def test_render(req: RenderTestRequest):
    try:
      with _render_lock:  # one model on the card: two renders at once would swap each other's LoRA
        return EvaluationService.render_test_sample(
            project_dir=req.project_dir, prompt=req.prompt, negative_prompt=req.negative_prompt or "", lora_scale=req.lora_scale if req.lora_scale is not None else 0.85,
            seed=req.seed if req.seed is not None else 42, steps=req.steps or 25, model_filename=req.model_filename, base_checkpoint=req.base_checkpoint,
            aspect_ratio=req.aspect_ratio or "1:1", framing_mode=req.framing_mode or "pad", cfg=req.cfg or 6.0, resolution=req.resolution)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/compare")
def compare(req: CompareRequest):
    """Same prompt + seed at several LoRA strengths (0 = untouched base model) with difference metrics."""
    try:
      with _render_lock:
        return EvaluationService.compare_lora(req.project_dir, req.prompt, req.negative_prompt or "", req.scales, req.seed if req.seed is not None else 42, req.steps or 25,
                                             req.model_filename, req.base_checkpoint, req.aspect_ratio or "1:1", cfg=req.cfg or 6.0)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/unload")
def unload_pipeline():
    EvaluationService.unload_pipeline()
    return {"success": True}


@router.post("/deploy_comfyui")
def deploy_to_comfyui(req: DeployComfyRequest):
    try:
        res = EvaluationService.deploy_to_comfyui(req.project_dir, req.model_filename)
        if not res.get("success"):
            raise HTTPException(status_code=400, detail=res.get("error", "Deployment failed"))
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
