import logging
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.agents.story_agent import StoryAgent
from app.agents.trainer_agent import TrainerAgent
from app.agents.video_agent import VideoAgent
from app.agents.visual_agent import VisualAgent
from app.services.dataset_service import DatasetService
from app.services.training_service import TrainingService
from app.services.vision_service import VisionService, ollama_client

logger = logging.getLogger(__name__)

SUPERVISOR_SYSTEM_PROMPT = """You are the assistant inside "Geekatplay LoRA Maker", a local desktop studio that turns videos or image folders into LoRA training sets and trains LoRAs on the user's own GPU.
The pipeline is: 1) create a project (subject name + unique trigger token + style notes) 2) load a video and auto-extract sharp, distinct frames (or import an image folder) — frames are resized without distortion into training buckets 3) caption every image with a local Ollama vision model, trigger token first 4) audit the dataset 5) train a LoRA (built-in Diffusers/PEFT trainer for SD1.5/SDXL, kohya sd-scripts for FLUX/SD3; video models get a dataset hand-off) 6) test it in the Evaluation tab by comparing 0.0 vs 1.0 LoRA strength on the same seed, then deploy to ComfyUI.
It works for any subject: people, characters, products, art styles, environments, photoreal or illustrated. Give concrete, technical, honest advice. Never claim a model was trained unless the training status says completed."""


class SupervisorAgent:
    """Coordinates the specialist agents and answers user questions about the workflow."""

    @classmethod
    def get_available_models(cls) -> Dict[str, Any]:
        from app.services.hardware_service import HardwareService

        local_ollama = VisionService.list_installed_models()
        best_vision = VisionService.get_best_vision_model()
        hw = HardwareService.get_hardware_profile()
        capabilities = TrainingService.get_training_capabilities(include_models=True, wait=False)
        available_ids = {item["id"] for item in capabilities["architectures"] if item["available"]}
        available_models = [item for item in settings.SUPPORTED_LORA_ARCHITECTURES if item["id"] in available_ids]
        image_pref = ["flux-1-dev", "sdxl-1.0", "sd-1.5", "sd3-medium"]
        return {
            "studio": settings.STUDIO,
            "author": settings.AUTHOR,
            "repository": settings.REPOSITORY,
            "hardware": hw,
            "best_vision_model": best_vision,
            "best_llm_model": VisionService.get_best_llm_model(),
            "installed_ollama_models": local_ollama,
            "supported_lora_architectures": available_models,
            "training_capabilities": capabilities,
            "recommended_image_model": next((m for m in image_pref if m in available_ids), None),
            "recommended_video_model": None,
        }

    @classmethod
    def start_new_project(cls, project_dir: str, project_name: str, character_name: str, style_description: str = "", trigger_token: Optional[str] = None, subject_type: str = "character") -> Dict[str, Any]:
        meta = DatasetService.initialize_project(project_dir=project_dir, project_name=project_name, character_name=character_name, style_description=style_description, trigger_token=trigger_token, subject_type=subject_type)
        explanation = (
            f"Project '{project_name}' created for '{character_name}' (trigger token: {meta['trigger_token']}).\n"
            "Folders:\n"
            "📁 Input_Video – source videos\n"
            "📁 Keyframes_Out – extracted / imported training images + .txt captions\n"
            "📁 Prompts – storyboards and test prompts\n"
            "📁 Assets – generic dataset exports (metadata.jsonl)\n"
            "📁 Training – kohya-style dataset, run manifest, output/*.safetensors, test_renders\n"
            "📁 Output_Video – renders from video models"
        )
        return {"meta": meta, "explanation": explanation}

    @classmethod
    def analyze_input_video(cls, video_path: str) -> Dict[str, Any]:
        return {"video_specs": VideoAgent.analyze_source_video(video_path), "suggested_keyframes": VisualAgent.analyze_video_poses(video_path),
                "recommendation": "Use 'Auto-extract' on the Video tab (scene mode) to pull sharp, distinct frames, then review them in the Dataset tab."}

    @classmethod
    def process_chat_message(cls, user_message: str, project_dir: Optional[str] = None, history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        msg = user_message.lower()

        if any(w in msg for w in ("model", "support", "flux", "sdxl", "ollama", "backend", "trainer")):
            info = cls.get_available_models()
            caps = info["training_capabilities"]
            lines = [f"**Available trainers on this machine** ({caps['device']}, {caps['vram_gb']} GB):", ""]
            for a in caps["architectures"]:
                real = [b for b in a["backends"] if b["available"] and b.get("executes", True)]
                if real:
                    lines.append(f"- ✅ **{a['name']}** via {', '.join(b['name'] for b in real)} — {len(a['base_models'])} base checkpoint(s) found")
                elif a.get("checking"):
                    lines.append(f"- ⏳ {a['name']}: trainer environment is still being checked, ask again in a moment")
                else:
                    why = a["missing_requirements"][0] if a["missing_requirements"] else "no executable backend"
                    lines.append(f"- ⛔ {a['name']}: {why}")
            lines += ["", f"Vision captioner: `{info['best_vision_model'] or 'none installed'}` · Chat LLM: `{info['best_llm_model'] or 'none'}`"]
            return {"reply": "\n".join(lines), "tool_called": "get_available_models", "data": info}

        if any(w in msg for w in ("status", "ready", "dataset", "audit")):
            if not project_dir:
                return {"reply": "Select or create a project first so I can audit its Keyframes_Out folder."}
            audit = TrainerAgent.audit_dataset_readiness(project_dir)
            status = "READY TO TRAIN 🚀" if audit["is_ready_for_training"] else "NOT READY ⏳"
            body = [f"**Dataset audit**: {status}", f"- Images: **{audit['total_frames']}** · captioned: **{audit['captioned_frames']}** · missing captions: **{audit['uncaptioned_frames']}**",
                    f"- Dominant format: {audit['aspect_ratio']} ({audit['native_resolution'][0]}×{audit['native_resolution'][1]})"]
            body += [f"⚠️ {i}" for i in audit["issues"]] + [f"ℹ️ {w}" for w in audit["warnings"]] + [f"💡 {r}" for r in audit["recommendations"]]
            return {"reply": "\n".join(body), "tool_called": "audit_dataset_readiness", "data": audit}

        if any(w in msg for w in ("test", "stat", "metric", "inspect", "eval", "prompt", "validate", "diagnos")):
            if not project_dir:
                return {"reply": "Select a project first so I can inspect its trained LoRAs."}
            from app.services.evaluation_service import EvaluationService

            inspect_res = EvaluationService.inspect_lora_model(project_dir)
            if not inspect_res.get("success"):
                return {"reply": f"No usable LoRA yet: {inspect_res.get('error')}. Train one first, then I can report tensor health and suggest test prompts."}
            analytics = EvaluationService.get_training_analytics(project_dir, inspect_res["model_name"])
            prompts = EvaluationService.generate_suggested_prompts(project_dir)
            sample = prompts["prompts"][0]["positive"] if prompts.get("prompts") else ""
            loss_line = f"- Loss: {analytics.get('initial_loss')} → {analytics.get('final_loss')} ({analytics.get('loss_reduction_percent')}% lower)" if analytics.get("success") and analytics.get("initial_loss") is not None else "- Loss telemetry: not recorded"
            reply = (f"🔬 **LoRA report: `{inspect_res['model_name']}`**\n- Base: {inspect_res.get('base_model')} · engine: {inspect_res.get('training_engine')} · provenance: {inspect_res.get('provenance')}\n"
                     f"- Rank {inspect_res['rank']} / alpha {inspect_res['alpha']} · {inspect_res['adapter_pairs']} LoRA modules · {inspect_res['total_parameters']:,} params\n"
                     f"- Health: {inspect_res['health_status']}\n{loss_line}\n\n🎯 Try this prompt in the Evaluation tab (compare 0.0 vs 1.0):\n> `{sample}`")
            return {"reply": reply, "tool_called": "inspect_lora_model", "data": {"inspection": inspect_res, "analytics": analytics, "suggested_prompts": prompts.get("prompts", [])}}

        if any(w in msg for w in ("script", "story", "scene", "storyboard")):
            char, style = "subject", ""
            if project_dir:
                meta = DatasetService.load_project_meta(project_dir) or {}
                char = meta.get("trigger_token") or meta.get("character_name", char)
                style = meta.get("style_token", "")
            script = StoryAgent.generate_animation_script(character_name=char, premise=user_message, num_scenes=3, style_preset=style)
            if project_dir:
                StoryAgent.save_script_to_project(project_dir, script)
            return {"reply": f"🎬 Storyboard for **{char}** — *{script.get('title')}*: {len(script.get('scenes', []))} scenes with diffusion prompts and camera cues. Saved to `Prompts/animation_script.json`.",
                    "tool_called": "generate_animation_script", "data": script}

        llm = VisionService.get_best_llm_model()
        if llm:
            try:
                client = ollama_client(timeout=60)
                messages = [{"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT}]
                for h in (history or [])[-8:]:
                    if h.get("role") in ("user", "assistant") and h.get("content"):
                        messages.append({"role": h["role"], "content": h["content"]})
                messages.append({"role": "user", "content": user_message})
                res = client.chat(model=llm, messages=messages, options={"temperature": 0.4})
                content = getattr(getattr(res, "message", None), "content", None) or (res.get("message", {}) or {}).get("content", "")
                if content:
                    return {"reply": content, "tool_called": "llm_chat", "model": llm}
            except Exception as exc:
                logger.info("Supervisor LLM chat unavailable: %s", exc)

        return {"reply": ("Welcome to **Geekatplay LoRA Maker**. Workflow: create a project → load a video and auto-extract frames (or import images) → auto-caption with Ollama → "
                          "audit → train → compare base vs LoRA in the Evaluation tab → deploy to ComfyUI.\nAsk me: 'which models are supported', 'audit dataset', 'inspect the LoRA', or 'write a storyboard'.")}
