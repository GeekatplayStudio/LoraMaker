"""Evaluation of trained LoRAs: inspection, provenance, real test renders,
A/B comparison against the untouched base model, and ComfyUI deployment.

Inference runs through diffusers on whatever base checkpoint the user picks
(SD 1.x / 2.x / SDXL, single-file or diffusers folder).  Architectures the
local inference engine cannot run (FLUX, video) get a ComfyUI workflow instead
of a fake picture.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.architectures import ARCHITECTURES, get_architecture
from app.services.model_registry import ModelRegistry
from app.services.runtime_service import RuntimeService

logger = logging.getLogger(__name__)

INFERENCE_FAMILIES = {"sd15", "sd2", "sdxl"}                 # rendered in-process with diffusers
MUSUBI_INFERENCE_FAMILIES = {"zimage", "qwen_image", "wan"}     # rendered by musubi-tuner's generate scripts (subprocess)
ALLOWED_ENGINES = ("kohya sd-scripts", "built-in diffusers/peft", "diffusers/peft", "musubi-tuner", "external")


class EvaluationService:
    _pipe = None
    _pipe_key: Optional[str] = None
    _pipe_family: Optional[str] = None
    _cached_ckpt_path: Optional[str] = None

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def get_output_dir(cls, project_dir: str) -> Path:
        out_dir = Path(project_dir) / "Training" / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    # ------------------------------------------------------------------ provenance
    @classmethod
    def _verified_metrics(cls, model_file: Path) -> Dict[str, Any]:
        metrics = model_file.with_suffix(".metrics.json")
        if not metrics.is_file():
            return {"verified": False, "reason": "No training provenance file."}
        try:
            data = json.loads(metrics.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"verified": False, "reason": f"Unreadable provenance: {exc}"}
        if data.get("verified") is not True or data.get("exit_code") not in (0, None):
            return {"verified": False, "reason": "Training provenance is incomplete or the trainer did not exit successfully."}
        engine = str(data.get("training_engine", "")).lower()
        if engine and not any(a in engine for a in ALLOWED_ENGINES):
            return {"verified": False, "reason": f"Training engine '{data.get('training_engine')}' is not an allow-listed trainer."}
        if data.get("output_sha256") and cls._sha256(model_file) != data["output_sha256"]:
            return {"verified": False, "reason": "Artifact content does not match its training provenance (file was modified or replaced)."}
        return {"verified": True, "data": data}

    @classmethod
    def _artifact_truth(cls, model_file: Path) -> Dict[str, Any]:
        """Inspect a safetensors file and decide whether it is a usable LoRA and where it came from."""
        if not model_file.is_file():
            return {"verified": False, "reason": "Model file not found."}
        stat = model_file.stat()
        if stat.st_size < 64 * 1024:
            return {"verified": False, "reason": "File is too small to be a LoRA adapter.", "is_stub": True}
        try:
            from safetensors import safe_open

            with safe_open(str(model_file), framework="pt", device="cpu") as handle:
                keys = list(handle.keys())
                metadata = handle.metadata() or {}
        except Exception as exc:
            return {"verified": False, "reason": f"Invalid safetensors artifact: {exc}"}

        pairs = sum(1 for k in keys if k.endswith(".lora_down.weight") or ".lora_A." in k or k.endswith(".lora_down") or ".down." in k)
        if pairs < 4:
            return {"verified": False, "reason": "Artifact lacks LoRA adapter tensor pairs (not a LoRA)."}

        info = ModelRegistry.classify_checkpoint(model_file)
        family = info.get("family", "unknown")
        arch_meta = metadata.get("modelspec.architecture", "") or metadata.get("ss_base_model_version", "")
        arch_id = next((a["id"] for a in ARCHITECTURES if arch_meta and a.get("output_arch_tag", "").split("/")[0] == arch_meta.split("/")[0]), None) \
            or next((a["id"] for a in ARCHITECTURES if family in a["checkpoint_families"]), None)

        prov = cls._verified_metrics(model_file)
        if prov["verified"]:
            data = dict(prov["data"])
            provenance = "verified"
        else:
            nm = metadata.get("ss_network_module", "")
            if "geekatplay" in metadata.get("ss_training_engine", ""):
                engine = "Built-in Diffusers/PEFT"
            elif nm in ("networks.lora_zimage", "networks.lora_qwen_image", "networks.lora_wan", "networks.lora_minimax_h3", "networks.lora_flux_2") or ("ss_sd_scripts_commit_hash" in metadata and family in ("zimage", "qwen_image", "wan", "minimax_h3", "hunyuan_video")):
                engine = "musubi-tuner"
            elif "ss_sd_scripts_commit_hash" in metadata or nm:
                engine = "Kohya sd-scripts"
            else:
                engine = "external / unknown"
            history = []
            try:
                history = json.loads(metadata.get("ss_loss_history", "[]"))
            except Exception:
                pass
            data = {
                "base_model": arch_id or family,
                "architecture": arch_meta or family,
                "training_engine": engine,
                "total_steps": int(metadata["ss_steps"]) if str(metadata.get("ss_steps", "")).isdigit() else None,
                "epochs": int(metadata["ss_num_epochs"]) if str(metadata.get("ss_num_epochs", "")).isdigit() else None,
                "lora_rank": int(metadata["ss_network_dim"]) if str(metadata.get("ss_network_dim", "")).isdigit() else None,
                "lora_alpha": float(metadata["ss_network_alpha"]) if re.fullmatch(r"[0-9.]+", str(metadata.get("ss_network_alpha", ""))) else None,
                "learning_rate": metadata.get("ss_learning_rate"),
                "trigger_token": metadata.get("ss_trigger_token"),
                "loss_history": history,
                "initial_loss": history[0]["loss"] if history else None,
                "final_loss": history[-1]["loss"] if history else None,
                "provenance_note": prov.get("reason"),
            }
            provenance = "metadata_only"

        data.setdefault("family", family)
        data["clean_base_model"] = get_architecture(arch_id)["name"] if arch_id else (data.get("architecture") or "Unknown architecture")
        data["base_model"] = data.get("base_model") or arch_id or family
        return {"verified": True, "provenance": provenance, "data": data, "tensor_count": len(keys), "adapter_pairs": pairs,
                "architecture": arch_meta or data["clean_base_model"], "family": family, "arch_id": arch_id,
                "renderable": family in INFERENCE_FAMILIES or family in MUSUBI_INFERENCE_FAMILIES,
                "render_engine": "diffusers" if family in INFERENCE_FAMILIES else ("musubi" if family in MUSUBI_INFERENCE_FAMILIES else None)}

    @classmethod
    def list_trained_models(cls, project_dir: str) -> List[Dict[str, Any]]:
        out_dir = cls.get_output_dir(project_dir)
        models = []
        for f in sorted(out_dir.glob("*.safetensors"), key=lambda x: x.stat().st_mtime, reverse=True):
            stat = f.stat()
            truth = cls._artifact_truth(f)
            data = truth.get("data", {})
            ok = truth["verified"]
            if ok:
                label = "Verified (trained here)" if truth.get("provenance") == "verified" else "Valid LoRA (external / metadata-only provenance)"
            else:
                label = f"Unusable: {truth.get('reason', 'unknown')}"
            models.append({
                "filename": f.name, "filepath": str(f.resolve()), "size_kb": round(stat.st_size / 1024, 1), "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "is_genuine": ok, "verified": ok, "is_verified": ok, "is_valid_lora": ok, "artifact_valid": ok, "available": ok,
                "provenance": truth.get("provenance", "invalid"), "status_label": label, "verification_status": label,
                "training_engine": data.get("training_engine"), "family": truth.get("family"), "arch_id": truth.get("arch_id"),
                "renderable": truth.get("renderable", False), "base_model_hint": data.get("clean_base_model") or "Unknown",
                "base_checkpoint": data.get("base_checkpoint"), "trigger_token": data.get("trigger_token"),
                "modified_timestamp": stat.st_mtime, "modified_datetime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                "has_metrics": f.with_suffix(".metrics.json").exists(), "total_steps": data.get("total_steps"), "epochs": data.get("epochs"),
                "final_loss": data.get("final_loss"), "learning_rate": data.get("learning_rate"), "lora_rank": data.get("lora_rank"), "is_empty": stat.st_size < 1024,
            })
        return models

    # ------------------------------------------------------------------ inspection
    @classmethod
    def inspect_lora_model(cls, project_dir: str, model_filename: Optional[str] = None) -> Dict[str, Any]:
        out_dir = cls.get_output_dir(project_dir)
        if not model_filename:
            models = [m for m in cls.list_trained_models(project_dir) if m["verified"]]
            if not models:
                return {"success": False, "error": "No usable .safetensors LoRA found in Training/output/."}
            model_file = Path(models[0]["filepath"])
        else:
            model_file = out_dir / model_filename
            if not model_file.exists():
                model_file = Path(model_filename)
            if not model_file.exists():
                return {"success": False, "error": f"Model file '{model_filename}' not found."}

        truth = cls._artifact_truth(model_file)
        if not truth["verified"]:
            return {"success": False, "model_name": model_file.name, "error": truth.get("reason", "Artifact is not a usable LoRA."), "is_verified": False, "artifact_valid": False}

        try:
            import torch
            from safetensors import safe_open

            tensors_info, down_norms, up_norms, pair_deltas = [], [], [], []
            total_params = 0
            inferred_rank, has_nan = None, False
            unet_layers = te_layers = 0
            downs: Dict[str, Any] = {}
            ups: Dict[str, Any] = {}
            alphas: Dict[str, float] = {}
            with safe_open(str(model_file), framework="pt", device="cpu") as f:
                for k in f.keys():
                    t = f.get_tensor(k)
                    numel = t.numel()
                    total_params += numel
                    norm_val = float(torch.norm(t.float()).item()) if numel else 0.0
                    if math.isnan(norm_val) or math.isinf(norm_val):
                        has_nan = True
                    if k.endswith(".alpha"):
                        alphas[k[:-6]] = float(t.float().item()) if numel == 1 else None
                        continue
                    base = k
                    if ".lora_down." in k or ".lora_A." in k:
                        base = k.split(".lora_down.")[0] if ".lora_down." in k else k.split(".lora_A.")[0]
                        downs[base] = t.float()
                        down_norms.append(norm_val)
                        if t.ndim >= 2:
                            inferred_rank = min(t.shape[:2])
                    elif ".lora_up." in k or ".lora_B." in k:
                        base = k.split(".lora_up.")[0] if ".lora_up." in k else k.split(".lora_B.")[0]
                        ups[base] = t.float()
                        up_norms.append(norm_val)
                    if "lora_unet" in k or "transformer" in k or "unet." in k:
                        unet_layers += 1
                    elif "lora_te" in k or "text_encoder" in k:
                        te_layers += 1
                    if len(tensors_info) < 24:
                        tensors_info.append({"key": k, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "parameters": numel, "norm": round(norm_val, 6)})

            data = truth["data"]
            rank = data.get("lora_rank") or inferred_rank or 16
            alpha = data.get("lora_alpha") or (next(iter(a for a in alphas.values() if a), None)) or rank
            scale = float(alpha) / max(1, int(rank))
            for base, w_down in downs.items():
                w_up = ups.get(base)
                if w_up is None:
                    continue
                try:
                    d2 = w_down.reshape(w_down.shape[0], -1)
                    u2 = w_up.reshape(w_up.shape[0], -1)
                    dw = (u2 @ d2) * scale if u2.shape[1] == d2.shape[0] else (d2 @ u2) * scale
                    pair_deltas.append(float(torch.norm(dw).item()))
                except Exception:
                    continue
            avg_delta = round(sum(pair_deltas) / len(pair_deltas), 6) if pair_deltas else 0.0
            if has_nan:
                grade, status = "CORRUPTED", "CRITICAL: NaN/Inf values found in adapter weights."
            elif avg_delta > 1e-5:
                grade, status = "OPTIMAL", f"Adapter carries a real weight update (mean ‖ΔW‖ = {avg_delta:.4f} across {len(pair_deltas)} modules)."
            else:
                grade, status = "LOW_DELTA", "Near-zero weight delta: the adapter barely changes the base model (training too short or LR too low)."

            from app.services.settings_service import SettingsService

            comfy_lora_dir = SettingsService.get_comfyui_lora_dir()
            deployed = bool(comfy_lora_dir and (comfy_lora_dir / model_file.name).exists())
            return {
                "success": True, "model_name": model_file.name, "filepath": str(model_file.resolve()), "file_size_kb": round(model_file.stat().st_size / 1024, 1),
                "format": "safetensors", "rank": rank, "alpha": alpha, "scale": round(scale, 3), "total_parameters": total_params,
                "tensor_count": truth["tensor_count"], "adapter_pairs": truth["adapter_pairs"], "unet_layers": unet_layers, "text_encoder_layers": te_layers,
                "avg_down_norm": round(sum(down_norms) / len(down_norms), 6) if down_norms else 0.0, "avg_up_norm": round(sum(up_norms) / len(up_norms), 6) if up_norms else 0.0,
                "delta_weight_magnitude": avg_delta, "health_status": status, "health_grade": grade,
                "family": truth.get("family"), "arch_id": truth.get("arch_id"), "base_model": data.get("clean_base_model"), "base_checkpoint": data.get("base_checkpoint"),
                "training_engine": data.get("training_engine"), "provenance": truth.get("provenance"), "renderable": truth.get("renderable"),
                "trigger_token": data.get("trigger_token"), "total_steps": data.get("total_steps"),
                "comfyui_ready": True, "comfyui_deployed": deployed, "comfyui_path": str(comfy_lora_dir / model_file.name) if comfy_lora_dir else None,
                "tensors": tensors_info, "is_verified": True, "inspection_verified": True, "artifact_valid": True, "verification_status": "Inspected real LoRA tensors",
            }
        except Exception as exc:
            logger.warning("Failed to inspect %s: %s", model_file, exc)
            return {"success": False, "model_name": model_file.name, "error": f"Inspection failed: {exc}"}

    @classmethod
    def get_training_analytics(cls, project_dir: str, model_filename: Optional[str] = None) -> Dict[str, Any]:
        from app.services.dataset_service import DatasetService
        from app.services.hardware_service import HardwareService

        out_dir = cls.get_output_dir(project_dir)
        p_dir = Path(project_dir)
        ds = DatasetService.get_project_dataset(project_dir, include_dims=False)
        meta = DatasetService.load_project_meta(project_dir) or {}
        base = {"project_name": p_dir.name, "character_name": meta.get("character_name", "subject"), "trigger_token": meta.get("trigger_token", ""),
                "total_dataset_frames": ds["total_count"], "captioned_frames": ds["captioned_count"]}
        hw = HardwareService.get_hardware_profile()
        base["hardware"] = {"device": hw["device_name"], "vram_total_gb": hw["total_vram_gb"]}
        selected = out_dir / model_filename if model_filename else None
        if selected is None or not selected.is_file():
            selected = next((Path(m["filepath"]) for m in cls.list_trained_models(project_dir) if m["verified"]), None)
        truth = cls._artifact_truth(selected) if selected else {"verified": False, "reason": "No LoRA artifact is available."}
        if not truth["verified"]:
            return {"success": False, "metrics_verified": False, "telemetry_verified": False, **base, "error": truth.get("reason", "No telemetry.")}
        data = truth["data"]
        history = data.get("loss_history") or []
        initial, final = data.get("initial_loss"), data.get("final_loss")
        reduction = round((1 - final / max(initial, 1e-6)) * 100, 1) if (initial is not None and final is not None) else None
        summary = data.get("trainer_summary") or {}
        before, after = summary.get("fixed_batch_loss_before"), summary.get("fixed_batch_loss_after")
        learning = None
        if before and after is not None:
            learning = {"loss_before": before, "loss_after": after, "change_percent": round((after / before - 1) * 100, 1), "improved": after < before}
        return {"success": True, "learning_check": learning, "metrics_verified": truth.get("provenance") == "verified", "telemetry_verified": bool(history), **base,
                "model_filename": selected.name, "base_model": data.get("clean_base_model"), "initial_loss": initial, "final_loss": final,
                "loss_reduction_percent": reduction, "epochs": data.get("epochs"), "total_steps": data.get("total_steps"), "loss_history": history[-400:],
                "training_engine": data.get("training_engine"), "provenance": truth.get("provenance"), "artifact_verified": True,
                "convergence_status": "CONVERGED" if reduction is not None and reduction >= 20 else ("TRAINED" if history else "NO_TELEMETRY")}

    # ------------------------------------------------------------------ prompts
    @classmethod
    def generate_suggested_prompts(cls, project_dir: str, use_llm: bool = False, model_filename: Optional[str] = None, family: Optional[str] = None) -> Dict[str, Any]:
        """Dataset-derived, family-aware test prompts (see ``PromptService``).

        ``family`` (or the selected LoRA's family) decides guidance/steps/negative prompt.
        With ``use_llm`` the local Ollama LLM adds three extra ideas, constrained to the
        caption vocabulary so they stay inside the dataset's domain."""
        from app.services.dataset_service import DatasetService
        from app.services.prompt_service import PromptService

        meta = DatasetService.load_project_meta(project_dir) or {}
        name = meta.get("character_name", "the subject")
        if not family and model_filename:
            try:
                truth = cls._artifact_truth(cls._resolve_lora(project_dir, model_filename))
                family = truth.get("family") if truth.get("verified") else None
            except Exception:
                family = None
        if not family:
            fam_hint = next((m.get("family") for m in cls.list_trained_models(project_dir) if m.get("verified")), None)
            family = fam_hint if fam_hint in INFERENCE_FAMILIES or fam_hint in ("flux", "sd3", "dit", "video") else None
        captions = PromptService.read_captions(project_dir)
        result = PromptService.build_prompts(meta, captions, family)
        prompts = result["prompts"]
        trigger, style = result["trigger_token"], result["style_description"]

        if use_llm:
            try:
                from app.services.vision_service import VisionService, ollama_client

                model = VisionService.get_best_llm_model()
                if model:
                    inf = result["inference_defaults"]
                    client = ollama_client(timeout=45)
                    ask = (f"Write 3 diverse, concrete image-generation test prompts for a LoRA of a {result['subject_type']} named '{name}'. Always start the prompt with '{trigger}'. "
                           f"Use only vocabulary consistent with these caption phrases: {'; '.join((result['dataset_descriptors'] + result['dataset_contexts'])[:8]) or 'none'}. "
                           f"Style notes: '{style or 'none'}'. Do not add any art style, medium or era that is not in those phrases. Return a JSON list of objects with keys 'title' and 'prompt'. JSON only.")
                    res = client.generate(model=model, prompt=ask, stream=False, options={"temperature": 0.7})
                    raw = getattr(res, "response", None) or res.get("response", "")
                    m = re.search(r"\[.*\]", raw, re.S)
                    if m:
                        for i, item in enumerate(json.loads(m.group(0))[:3]):
                            pos = str(item.get("prompt", "")).strip()
                            if pos and not pos.lower().startswith(trigger.lower()):
                                pos = f"{trigger}, {pos}"
                            prompts.append({"id": f"llm_{i}", "category": f"LLM idea: {item.get('title', 'variation')}", "description": f"Generated by {model} from the caption vocabulary.",
                                            "positive": pos, "negative": inf.get("negative") or "", "recommended_lora_scale": result["inference_defaults"]["recommended_scale_range"][1],
                                            "cfg": inf["cfg"], "steps": inf["steps"], "source": "llm", "family": family or "unknown"})
            except Exception as exc:
                logger.info("LLM prompt suggestions skipped: %s", exc)

        return {"success": True, "character_name": name, **result, "prompts": prompts}

    # ------------------------------------------------------------------ model card
    @classmethod
    def get_model_card(cls, project_dir: str, model_filename: str, regenerate: bool = False) -> Dict[str, Any]:
        """README + usage snippets + test script for a LoRA; written next to the adapter on first request."""
        from app.services.model_card_service import ModelCardService

        model_file = cls._resolve_lora(project_dir, model_filename)
        truth = cls._artifact_truth(model_file)
        if not truth["verified"]:
            return {"success": False, "error": f"'{model_file.name}' is not a usable LoRA: {truth.get('reason')}"}
        paths = ModelCardService.card_paths(model_file)
        if regenerate or not paths["readme"].is_file():
            workflow = None
            try:
                base_ckpt = truth["data"].get("base_checkpoint")
                base_name = Path(base_ckpt).name if base_ckpt else ""
                family = truth.get("family", "sdxl")
                comps = {}
                if family == "flux":
                    for cname, cspec in get_architecture("flux-1-dev").get("components", {}).items():
                        found = ModelRegistry.find_component(cspec)
                        comps[cname] = found.name if found else None
                if not base_name:
                    cands = ModelRegistry.find_checkpoints(families=[family])
                    base_name = cands[0]["name"] if cands else "model.safetensors"
                workflow = cls.build_comfyui_workflow(project_dir, model_file.name, family, base_name, comps)
            except Exception as exc:
                logger.info("ComfyUI workflow for model card skipped: %s", exc)
            card = ModelCardService.write_card(project_dir, model_file, truth, workflow)
        else:
            card = ModelCardService.build_card(project_dir, model_file, truth)
            card["files"] = {k: str(v.resolve()) for k, v in paths.items() if v.exists()}
            card["markdown"] = paths["readme"].read_text(encoding="utf-8")
        card.pop("workflow", None)
        return {"success": True, "model_name": model_file.name, **card}

    # ------------------------------------------------------------------ inference
    @classmethod
    def get_available_base_checkpoints(cls, family: Optional[str] = None) -> List[Dict[str, Any]]:
        fams = [family] if family else None
        results = []
        musubi = RuntimeService.musubi_status(wait=False) if (family is None or family in MUSUBI_INFERENCE_FAMILIES) else {}
        musubi_ok = bool(musubi.get("available") or musubi.get("checking"))  # rendering does its own blocking check
        for c in ModelRegistry.find_checkpoints(families=fams):
            results.append({**c, "is_sdxl": c["family"] == "sdxl", "renderable": c["family"] in INFERENCE_FAMILIES or (musubi_ok and c["family"] in MUSUBI_INFERENCE_FAMILIES and c.get("trainable", True)),
                            "is_recommended": any(h in c["name"].lower() for h in ("sd_xl_base", "v1-5-pruned")),
                            "category": c.get("family_label", "Checkpoint")})
        return results

    @classmethod
    def unload_pipeline(cls) -> None:
        if cls._pipe is not None:
            try:
                del cls._pipe
            except Exception:
                pass
            cls._pipe = None
            cls._pipe_key = None
            cls._cached_ckpt_path = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @classmethod
    def get_real_diffusion_pipe(cls, ckpt_path: Optional[str] = None, family_hint: Optional[str] = None, *args, **kwargs):
        """Load (and cache) a diffusers pipeline for the chosen base checkpoint."""
        target = ckpt_path if (ckpt_path and os.path.exists(ckpt_path)) else None
        if not target:
            fams = [family_hint] if family_hint in INFERENCE_FAMILIES else list(INFERENCE_FAMILIES)
            avail = cls.get_available_base_checkpoints()
            avail = [a for a in avail if a["family"] in fams] or [a for a in avail if a["renderable"]]
            if not avail:
                raise RuntimeError("No SD1.5 / SD2 / SDXL base checkpoint was found in your model folders. Add one in Settings → model folders.")
            target = avail[0]["path"]
        info = ModelRegistry.classify_checkpoint(Path(target)) if Path(target).is_file() else {"family": family_hint or "sdxl"}
        family = info.get("family", "unknown")
        if family not in INFERENCE_FAMILIES:
            raise RuntimeError(f"'{Path(target).name}' is a {info.get('family_label', family)} model. The built-in test bench renders SD1.5/SD2/SDXL only; use 'Deploy to ComfyUI' for this architecture.")
        key = f"{target}|{family}"
        if cls._pipe is not None and cls._pipe_key == key:
            return cls._pipe

        import torch
        from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

        cls.unload_pipeline()
        if torch.cuda.is_available():
            device, dtype = "cuda", torch.float16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device, dtype = "mps", torch.float16
        else:
            device, dtype = "cpu", torch.float32
        PipeCls = StableDiffusionXLPipeline if family == "sdxl" else StableDiffusionPipeline
        logger.info("Loading %s pipeline from %s on %s", family, target, device)
        t0 = time.time()
        if Path(target).is_dir():
            pipe = PipeCls.from_pretrained(target, torch_dtype=dtype)
        else:
            extra = {} if family == "sdxl" else {"safety_checker": None, "requires_safety_checker": False}
            pipe = PipeCls.from_single_file(target, torch_dtype=dtype, **extra)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 if device == "cuda" else 0
        if device == "cuda" and vram < 10:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(device)
        # SDXL's fp16 VAE is upcast automatically by the pipeline (force_upcast); do not cast it here.
        pipe.set_progress_bar_config(disable=True)
        cls._pipe, cls._pipe_key, cls._pipe_family, cls._cached_ckpt_path = pipe, key, family, target
        logger.info("Pipeline ready in %.1fs", time.time() - t0)
        return pipe

    @classmethod
    def _resolve_lora(cls, project_dir: str, model_filename: Optional[str]) -> Optional[Path]:
        if not model_filename:
            return None
        out_dir = cls.get_output_dir(project_dir)
        cand = out_dir / model_filename
        if not cand.exists():
            cand = Path(model_filename)
        if not cand.exists():
            raise FileNotFoundError(f"Selected LoRA file '{model_filename}' was not found.")
        return cand

    @classmethod
    def _generate(cls, pipe, family: str, prompt: str, negative: str, width: int, height: int, steps: int, cfg: float, seed: int, lora: Optional[Path], scale: float):
        import torch

        device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        try:
            pipe.unload_lora_weights()
        except Exception:
            pass
        applied = False
        if lora is not None and scale > 0.001:
            pipe.load_lora_weights(str(lora.resolve()), adapter_name="active_lora")
            # ``set_adapters`` is the single place the strength is applied (UNet + text encoders).
            # Passing ``cross_attention_kwargs={"scale": s}`` on top would multiply the LoRA a second time (s²).
            pipe.set_adapters(["active_lora"], adapter_weights=[float(scale)])
            applied = True
        kwargs = dict(prompt=prompt, negative_prompt=negative or None, width=width, height=height, num_inference_steps=int(steps), guidance_scale=float(cfg), generator=gen)
        with torch.inference_mode():
            image = pipe(**kwargs).images[0]
        if applied:
            try:
                pipe.unload_lora_weights()
            except Exception:
                pass
        return image, applied

    @staticmethod
    def _image_to_b64(image) -> str:
        import base64
        from io import BytesIO

        buf = BytesIO()
        image.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

    @staticmethod
    def _image_diff(a, b) -> Dict[str, Any]:
        """Simple, honest similarity numbers between two renders (0 = identical)."""
        import numpy as np

        x = np.asarray(a.convert("RGB"), dtype=np.float32)
        y = np.asarray(b.convert("RGB").resize(a.size), dtype=np.float32)
        mad = float(np.abs(x - y).mean() / 255.0)
        ha = np.histogram(x.mean(axis=2), bins=32, range=(0, 255))[0].astype(np.float32)
        hb = np.histogram(y.mean(axis=2), bins=32, range=(0, 255))[0].astype(np.float32)
        ha /= max(1.0, ha.sum())
        hb /= max(1.0, hb.sum())
        hist = float(np.abs(ha - hb).sum() / 2.0)
        return {"mean_abs_pixel_diff": round(mad, 4), "pixel_diff_percent": round(mad * 100, 1), "histogram_distance": round(hist, 4),
                "verdict": "LoRA changes the image strongly" if mad > 0.18 else ("LoRA changes the image moderately" if mad > 0.07 else "LoRA barely changes the image (weak or under-trained)")}

    @classmethod
    def render_test_sample(cls, project_dir: str, prompt: str, negative_prompt: str = "", lora_scale: float = 0.85, seed: int = 42, steps: int = 25,
                           model_filename: Optional[str] = None, base_checkpoint: Optional[str] = None, aspect_ratio: str = "1:1", framing_mode: str = "pad",
                           cfg: float = 6.0, resolution: Optional[int] = None) -> Dict[str, Any]:
        from app.services.dataset_service import DatasetService

        p_dir = Path(project_dir)
        renders_dir = p_dir / "Training" / "test_renders"
        renders_dir.mkdir(parents=True, exist_ok=True)
        meta = DatasetService.load_project_meta(project_dir) or {}
        trigger = meta.get("trigger_token", "subject")

        lora = None
        lora_truth = None
        if lora_scale > 0.001:
            if not model_filename:
                raise ValueError("Select a verified LoRA artifact before rendering with non-zero LoRA scale.")
            lora = cls._resolve_lora(project_dir, model_filename)
            lora_truth = cls._artifact_truth(lora)
            if not lora_truth["verified"]:
                raise ValueError(f"Selected LoRA is not usable: {lora_truth.get('reason')}")
            if not lora_truth.get("renderable"):
                raise ValueError(f"'{lora.name}' targets {lora_truth['data'].get('clean_base_model')}, which the built-in test bench cannot run. Use 'Deploy to ComfyUI'.")
        family_hint = lora_truth.get("family") if lora_truth else None
        if (lora_truth and lora_truth.get("render_engine") == "musubi") or (not lora_truth and base_checkpoint and ModelRegistry.classify_checkpoint(Path(base_checkpoint)).get("family") in MUSUBI_INFERENCE_FAMILIES):
            return cls._render_musubi(project_dir, prompt, negative_prompt, lora_scale, seed, steps, lora, lora_truth, base_checkpoint, aspect_ratio, cfg, resolution, renders_dir, trigger)
        if lora_truth and base_checkpoint:
            ck_fam = ModelRegistry.classify_checkpoint(Path(base_checkpoint)).get("family") if Path(base_checkpoint).is_file() else None
            if ck_fam and ck_fam != lora_truth.get("family"):
                raise ValueError(f"LoRA family '{lora_truth.get('family')}' does not match base checkpoint family '{ck_fam}'. Pick a matching base checkpoint.")

        t0 = time.time()
        pipe = cls.get_real_diffusion_pipe(base_checkpoint, family_hint=family_hint)
        if pipe is None:
            raise RuntimeError("Inference pipeline could not be loaded.")
        family = cls._pipe_family or "sdxl"
        base_res = int(resolution or (1024 if family == "sdxl" else (768 if family == "sd2" else 512)))
        W, H = DatasetService.get_aspect_ratio_resolution(aspect_ratio, base_res)
        neg = negative_prompt or "blurry, low quality, deformed, watermark, text"
        image, applied = cls._generate(pipe, family, prompt, neg, W, H, min(60, max(4, steps)), cfg, seed, lora, lora_scale)
        ckpt_name = Path(cls._cached_ckpt_path).name if cls._cached_ckpt_path else "base"
        fname = f"test_{DatasetService.clean_token(trigger)}_{time.strftime('%Y%m%d_%H%M%S')}_w{int(lora_scale * 100):03d}_s{seed}.png"
        out_path = renders_dir / fname
        image.save(out_path, "PNG")
        return {
            "success": True, "filename": fname, "filepath": str(out_path.resolve()), "render_time_seconds": round(time.time() - t0, 2), "image_base64": cls._image_to_b64(image),
            "prompt": prompt, "negative_prompt": neg, "lora_scale": lora_scale, "seed": seed, "steps": steps, "cfg": cfg, "aspect_ratio": aspect_ratio, "resolution": f"{W}x{H}",
            "base_checkpoint": ckpt_name, "base_checkpoint_path": cls._cached_ckpt_path, "family": family, "inference_engine": f"diffusers {family} pipeline",
            "lora_applied": applied, "lora_file": lora.name if lora else None, "lora_size_mb": round(lora.stat().st_size / 1024 ** 2, 2) if lora else 0.0,
            "is_genuine_lora": bool(lora_truth and lora_truth["verified"]), "lora_status": (f"LoRA {lora.name} @ {lora_scale:.2f}" if applied else f"Pure base model [{ckpt_name}]"),
            "render_verified": True, "real_inference": True,
        }

    @classmethod
    def _render_musubi(cls, project_dir: str, prompt: str, negative_prompt: str, lora_scale: float, seed: int, steps: int, lora: Optional[Path], lora_truth: Optional[Dict[str, Any]],
                       base_checkpoint: Optional[str], aspect_ratio: str, cfg: float, resolution: Optional[int], renders_dir: Path, trigger: str) -> Dict[str, Any]:
        """Real inference through musubi-tuner's generate scripts (Z-Image / Qwen-Image / Wan). Videos get a poster frame for the diff metric."""
        import subprocess
        import tempfile

        from app.services.dataset_service import DatasetService
        from app.services.hardware_service import HardwareService
        from app.services.musubi_service import MusubiService
        from app.services.training_service import TrainingService

        if lora_truth:
            arch_id = lora_truth.get("arch_id")
        else:
            info = ModelRegistry.classify_checkpoint(Path(base_checkpoint))
            arch_id = next((a["id"] for a in ARCHITECTURES if info["family"] in a["checkpoint_families"] and "musubi" in a["backends"] and (not a.get("checkpoint_size") or a["checkpoint_size"] == info.get("size"))), None)
        if not arch_id:
            raise ValueError("Could not map this LoRA/checkpoint to a musubi-tuner architecture.")
        resolved = TrainingService._resolve_backend(arch_id, "musubi", base_checkpoint)
        spec = resolved["spec"]
        hw = HardwareService.get_hardware_profile()
        base_res = int(resolution or spec["resolution"]) if spec["category"] == "image" else None
        W = H = None
        if base_res:
            W, H = DatasetService.get_aspect_ratio_resolution(aspect_ratio, base_res)
        out_dir = Path(tempfile.mkdtemp(prefix="musubi_render_", dir=str(renders_dir)))
        t0 = time.time()
        cmd = MusubiService.build_generate_command(resolved["cwd"], resolved["python"], spec, resolved["checkpoint"], resolved["components"], prompt, negative_prompt,
                                                   out_dir, seed, steps, cfg if cfg else None, lora if lora_scale > 0.001 else None, lora_scale, hw, W, H)
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=resolved["cwd"], timeout=3600)
        produced = MusubiService.newest_output(out_dir)
        if proc.returncode != 0 or produced is None:
            tail = "\n".join((proc.stdout or "").splitlines()[-12:] + (proc.stderr or "").splitlines()[-12:])
            raise RuntimeError(f"musubi-tuner generation failed (exit {proc.returncode}): {tail[-1500:]}")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        tag = f"w{int(lora_scale * 100):03d}_s{seed}"
        from PIL import Image

        video_file = None
        if produced.suffix.lower() in (".mp4", ".webm"):
            video_file = renders_dir / f"test_{DatasetService.clean_token(trigger)}_{stamp}_{tag}{produced.suffix}"
            shutil.move(str(produced), str(video_file))
            import cv2

            cap = cv2.VideoCapture(str(video_file))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                raise RuntimeError("Generated video could not be decoded for a poster frame.")
            image = Image.fromarray(frame[:, :, ::-1])
        else:
            image = Image.open(produced).convert("RGB")
        fname = f"test_{DatasetService.clean_token(trigger)}_{stamp}_{tag}.png"
        out_path = renders_dir / fname
        image.save(out_path, "PNG")
        shutil.rmtree(out_dir, ignore_errors=True)
        ckpt_name = Path(str(resolved["checkpoint"])).name
        applied = lora is not None and lora_scale > 0.001
        return {
            "success": True, "filename": fname, "filepath": str(out_path.resolve()), "render_time_seconds": round(time.time() - t0, 2), "image_base64": cls._image_to_b64(image),
            "video_file": str(video_file.resolve()) if video_file else None, "prompt": prompt, "negative_prompt": negative_prompt, "lora_scale": lora_scale, "seed": seed,
            "steps": steps, "cfg": cfg, "aspect_ratio": aspect_ratio, "resolution": f"{image.size[0]}x{image.size[1]}", "base_checkpoint": ckpt_name,
            "base_checkpoint_path": str(resolved["checkpoint"]), "family": spec["family"], "inference_engine": f"musubi-tuner {spec['musubi']['generate']}",
            "lora_applied": applied, "lora_file": lora.name if lora else None, "lora_size_mb": round(lora.stat().st_size / 1024 ** 2, 2) if lora else 0.0,
            "is_genuine_lora": bool(lora_truth and lora_truth["verified"]), "lora_status": (f"LoRA {lora.name} @ {lora_scale:.2f}" if applied else f"Pure base model [{ckpt_name}]"),
            "render_verified": True, "real_inference": True,
        }

    @classmethod
    def compare_lora(cls, project_dir: str, prompt: str, negative_prompt: str = "", scales: Optional[List[float]] = None, seed: int = 42, steps: int = 25,
                     model_filename: Optional[str] = None, base_checkpoint: Optional[str] = None, aspect_ratio: str = "1:1", cfg: float = 6.0) -> Dict[str, Any]:
        """Render the same seed/prompt at several LoRA strengths (0 = base model) and measure the differences."""
        scales = [float(s) for s in (scales or [0.0, 0.5, 0.85, 1.0])]
        if 0.0 not in scales:
            scales = [0.0] + scales
        renders = []
        base_img = None
        from PIL import Image

        for s in sorted(set(scales)):
            r = cls.render_test_sample(project_dir, prompt, negative_prompt, s, seed, steps, model_filename, base_checkpoint, aspect_ratio, cfg=cfg)
            img = Image.open(r["filepath"])
            if s == 0.0:
                base_img = img
                r["diff_vs_base"] = None
            else:
                r["diff_vs_base"] = cls._image_diff(base_img, img) if base_img is not None else None
            renders.append(r)
        strongest = max((r for r in renders if r.get("diff_vs_base")), key=lambda r: r["diff_vs_base"]["mean_abs_pixel_diff"], default=None)
        return {"success": True, "prompt": prompt, "seed": seed, "steps": steps, "model_filename": model_filename, "renders": renders,
                "summary": (strongest["diff_vs_base"]["verdict"] if strongest else "No LoRA renders"), "real_inference": True}

    # ------------------------------------------------------------------ ComfyUI
    @classmethod
    def build_comfyui_workflow(cls, project_dir: str, lora_name: str, family: str, base_ckpt_name: str, components: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        from app.services.dataset_service import DatasetService

        meta = DatasetService.load_project_meta(project_dir) or {}
        trigger = meta.get("trigger_token", "subject")
        style = (meta.get("style_token") or "").strip()
        pos = f"{trigger}{', ' + style if style else ''}, detailed, sharp focus"
        neg = "blurry, low quality, deformed, watermark, text"
        res = 1024 if family in ("sdxl", "flux", "sd3") else (768 if family == "sd2" else 512)
        comps = components or {}
        if family in ("zimage", "qwen_image", "wan", "minimax_h3", "hunyuan_video"):
            te_type = {"zimage": ("lumina2", comps.get("text_encoder") or "qwen_3_4b.safetensors"), "qwen_image": ("qwen_image", comps.get("text_encoder") or "qwen_2.5_vl_7b.safetensors"),
                       "wan": ("wan", comps.get("t5") or "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), "minimax_h3": ("minimax_h3", comps.get("text_encoder") or "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
                       "hunyuan_video": ("hunyuan_video", comps.get("text_encoder1") or "llava_llama3_fp16.safetensors")}[family]
            vae_name = comps.get("vae") or comps.get("video_vae") or {"zimage": "ae.safetensors", "qwen_image": "qwen_image_vae.safetensors", "wan": "wan_2.1_vae.safetensors", "minimax_h3": "minimax_h3_video_vae_fp16.safetensors", "hunyuan_video": "hunyuan_video_vae_bf16.safetensors"}[family]
            is_video = family in ("wan", "minimax_h3", "hunyuan_video")
            wf = {
                "1": {"inputs": {"unet_name": base_ckpt_name, "weight_dtype": "default"}, "class_type": "UNETLoader"},
                "2": {"inputs": {"clip_name": te_type[1], "type": te_type[0]}, "class_type": "CLIPLoader"},
                "3": {"inputs": {"vae_name": vae_name}, "class_type": "VAELoader"},
                "4": {"inputs": {"lora_name": lora_name, "strength_model": 0.9, "model": ["1", 0]}, "class_type": "LoraLoaderModelOnly"},
                "5": {"inputs": {"text": pos, "clip": ["2", 0]}, "class_type": "CLIPTextEncode"},
                "6": {"inputs": {"text": neg, "clip": ["2", 0]}, "class_type": "CLIPTextEncode"},
                "7": ({"inputs": {"width": 832, "height": 480, "length": 33, "batch_size": 1}, "class_type": "EmptyHunyuanLatentVideo"} if is_video
                      else {"inputs": {"width": res, "height": res, "batch_size": 1}, "class_type": "EmptySD3LatentImage"}),
                "8": {"inputs": {"seed": 42, "steps": 20 if is_video else 28, "cfg": 5.0 if is_video else 4.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0]}, "class_type": "KSampler"},
                "9": {"inputs": {"samples": ["8", 0], "vae": ["3", 0]}, "class_type": "VAEDecode"},
                "10": ({"inputs": {"filename_prefix": f"LoRA_{trigger}", "fps": 16, "images": ["9", 0]}, "class_type": "SaveAnimatedWEBP"} if is_video
                       else {"inputs": {"filename_prefix": f"LoRA_{trigger}", "images": ["9", 0]}, "class_type": "SaveImage"}),
            }
            return wf
        if family == "flux":
            return {
                "1": {"inputs": {"unet_name": base_ckpt_name, "weight_dtype": "default"}, "class_type": "UNETLoader"},
                "2": {"inputs": {"clip_name1": comps.get("t5xxl", "t5xxl_fp16.safetensors"), "clip_name2": comps.get("clip_l", "clip_l.safetensors"), "type": "flux"}, "class_type": "DualCLIPLoader"},
                "3": {"inputs": {"vae_name": comps.get("ae", "ae.safetensors")}, "class_type": "VAELoader"},
                "4": {"inputs": {"lora_name": lora_name, "strength_model": 0.9, "model": ["1", 0]}, "class_type": "LoraLoaderModelOnly"},
                "5": {"inputs": {"text": pos, "clip": ["2", 0]}, "class_type": "CLIPTextEncode"},
                "6": {"inputs": {"guidance": 3.5, "conditioning": ["5", 0]}, "class_type": "FluxGuidance"},
                "7": {"inputs": {"width": res, "height": res, "batch_size": 1}, "class_type": "EmptySD3LatentImage"},
                "8": {"inputs": {"seed": 42, "steps": 20, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["4", 0], "positive": ["6", 0], "negative": ["6", 0], "latent_image": ["7", 0]}, "class_type": "KSampler"},
                "9": {"inputs": {"samples": ["8", 0], "vae": ["3", 0]}, "class_type": "VAEDecode"},
                "10": {"inputs": {"filename_prefix": f"LoRA_{trigger}", "images": ["9", 0]}, "class_type": "SaveImage"},
            }
        return {
            "1": {"inputs": {"ckpt_name": base_ckpt_name}, "class_type": "CheckpointLoaderSimple"},
            "2": {"inputs": {"lora_name": lora_name, "strength_model": 0.85, "strength_clip": 0.85, "model": ["1", 0], "clip": ["1", 1]}, "class_type": "LoraLoader"},
            "3": {"inputs": {"text": pos, "clip": ["2", 1]}, "class_type": "CLIPTextEncode"},
            "4": {"inputs": {"text": neg, "clip": ["2", 1]}, "class_type": "CLIPTextEncode"},
            "5": {"inputs": {"seed": 42, "steps": 28, "cfg": 6.0, "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0, "model": ["2", 0], "positive": ["3", 0], "negative": ["4", 0], "latent_image": ["6", 0]}, "class_type": "KSampler"},
            "6": {"inputs": {"width": res, "height": res, "batch_size": 1}, "class_type": "EmptyLatentImage"},
            "7": {"inputs": {"samples": ["5", 0], "vae": ["1", 2]}, "class_type": "VAEDecode"},
            "8": {"inputs": {"filename_prefix": f"LoRA_{trigger}", "images": ["7", 0]}, "class_type": "SaveImage"},
        }

    @classmethod
    def deploy_to_comfyui(cls, project_dir: str, model_filename: Optional[str] = None) -> Dict[str, Any]:
        from app.services.settings_service import SettingsService

        out_dir = cls.get_output_dir(project_dir)
        comfy_lora_dir = SettingsService.get_comfyui_lora_dir()
        if not comfy_lora_dir:
            return {"success": False, "error": "No ComfyUI 'models/loras' folder found. Set the ComfyUI root or a model folder that contains 'loras' in Settings."}
        if not model_filename:
            valid = [m for m in cls.list_trained_models(project_dir) if m["verified"]]
            if not valid:
                return {"success": False, "error": "No usable LoRA found to deploy."}
            source = Path(valid[0]["filepath"])
        else:
            source = out_dir / model_filename
            if not source.exists():
                source = Path(model_filename)
            if not source.exists():
                return {"success": False, "error": f"Model file '{model_filename}' not found."}
        truth = cls._artifact_truth(source)
        if not truth["verified"]:
            return {"success": False, "error": f"Refusing to deploy an unusable artifact: {truth.get('reason')}"}
        comfy_copy = source.with_name(source.stem + "_comfy.safetensors")
        if truth.get("family") == "zimage" and comfy_copy.is_file():
            source = comfy_copy  # musubi Z-Image keys converted with convert_lora.py --target other
        dest = comfy_lora_dir / source.name
        try:
            shutil.copy2(str(source), str(dest))
            base_ckpt = truth["data"].get("base_checkpoint")
            base_name = Path(base_ckpt).name if base_ckpt else ""
            family = truth.get("family", "sdxl")
            comps = {}
            if family == "flux":
                spec = get_architecture("flux-1-dev")
                for cname, cspec in spec.get("components", {}).items():
                    found = ModelRegistry.find_component(cspec)
                    comps[cname] = found.name if found else None
                if not base_name:
                    cands = ModelRegistry.find_checkpoints(families=["flux"])
                    base_name = cands[0]["name"] if cands else "flux1-dev.safetensors"
            elif family in ("zimage", "qwen_image", "wan", "minimax_h3", "hunyuan_video"):
                arch = truth.get("arch_id") or next((a["id"] for a in ARCHITECTURES if family in a["checkpoint_families"]), None)
                spec = get_architecture(arch) if arch else None
                for cname, cspec in (spec or {}).get("components", {}).items():
                    found = ModelRegistry.find_component(cspec)
                    comps[cname] = found.name if found else None
                if not base_name:
                    cands = ModelRegistry.find_checkpoints(families=[family])
                    base_name = cands[0]["name"] if cands else "model.safetensors"
            elif not base_name:
                cands = ModelRegistry.find_checkpoints(families=[family])
                base_name = cands[0]["name"] if cands else "model.safetensors"
            workflow = cls.build_comfyui_workflow(project_dir, source.name, family, base_name, comps)
            wf_path = Path(project_dir) / "Training" / f"comfyui_test_{source.stem}.json"
            wf_path.write_text(json.dumps(workflow, indent=2), encoding="utf-8")
            return {"success": True, "source_file": str(source.resolve()), "deployed_file": str(dest.resolve()), "file_size_kb": round(dest.stat().st_size / 1024, 1),
                    "comfyui_workflow_file": str(wf_path.resolve()), "message": f"Copied '{source.name}' to {comfy_lora_dir}. API-format workflow saved next to the project."}
        except Exception as exc:
            logger.error("Deploy failed: %s", exc, exc_info=True)
            return {"success": False, "error": f"Copy failed: {exc}"}
