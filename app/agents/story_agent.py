import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import ollama

from app.core.config import settings

logger = logging.getLogger(__name__)


class StoryAgent:
    """Builds structured shot lists / storyboards (JSON) with diffusion prompts for any style."""

    @classmethod
    def generate_animation_script(cls, character_name: str = "subject", premise: str = "A short introduction scene", num_scenes: int = 3,
                                  style_preset: str = "", model_name: Optional[str] = None) -> Dict[str, Any]:
        llm_model = model_name or cls._get_best_llm_model()
        script = None
        if llm_model:
            try:
                script = cls._call_llm_for_script(llm_model, character_name, premise, num_scenes, style_preset)
            except Exception as exc:
                logger.warning("Ollama story generation failed (%s); using template.", exc)
        if not script:
            script = cls._build_curated_script(character_name, premise, num_scenes, style_preset)
        return script

    @classmethod
    def _get_best_llm_model(cls) -> Optional[str]:
        try:
            from app.services.vision_service import VisionService

            return VisionService.get_best_llm_model()
        except Exception:
            return None

    @classmethod
    def _call_llm_for_script(cls, model: str, character: str, premise: str, num_scenes: int, style: str) -> Optional[Dict[str, Any]]:
        client = ollama.Client(host=settings.OLLAMA_HOST, timeout=45)
        prompt = f"""You are a storyboard writer for image/video diffusion models. Create a {num_scenes}-scene shot list.
Subject token: "{character}" (always use this exact token). Style: "{style or 'unspecified – infer from premise'}".
Output ONLY valid JSON:
{{
  "title": "Short title",
  "character": "{character}",
  "style": "{style}",
  "total_scenes": {num_scenes},
  "scenes": [
    {{"scene_number": 1, "duration_sec": 3.0, "timing_cues": "00:00 - 00:03", "camera_motion": "...", "action_description": "...",
      "diffusion_prompt": "prompt starting with {character}", "negative_prompt": "..."}}
  ]
}}
Premise: {premise}
"""
        response = client.generate(model=model, prompt=prompt, stream=False, options={"temperature": 0.7})
        raw = (getattr(response, "response", None) or response.get("response", "")).strip()
        if "{" in raw and "}" in raw:
            data = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
            if isinstance(data.get("scenes"), list) and data["scenes"]:
                data["scenes"] = data["scenes"][:num_scenes]
                data["total_scenes"] = len(data["scenes"])
                return data
        return None

    @classmethod
    def _build_curated_script(cls, character: str, premise: str, num_scenes: int, style: str) -> Dict[str, Any]:
        style_part = f", {style}" if style else ""
        beats = [
            ("slow establishing push-in", f"{character} is introduced in a setting that matches the premise: {premise}.", f"{character}{style_part}, establishing shot, wide framing, clear silhouette, cinematic lighting"),
            ("medium shot, gentle orbit", f"{character} performs the main action of the premise with readable body language.", f"{character}{style_part}, medium shot, mid-action, expressive pose, detailed"),
            ("close-up, rack focus", f"{character} reacts; emotion carries the beat.", f"{character}{style_part}, close-up, expressive face, shallow depth of field"),
            ("pull back to wide", f"Resolution: {character} in the final pose as the environment settles.", f"{character}{style_part}, wide shot, final pose, balanced composition"),
            ("top-down reveal", f"An unexpected angle on {character} adds variety.", f"{character}{style_part}, high angle, dynamic perspective"),
        ]
        scenes = []
        t = 0.0
        for i in range(max(1, min(num_scenes, len(beats)))):
            cam, act, prm = beats[i]
            dur = 3.0 + 0.5 * i
            scenes.append({"scene_number": i + 1, "duration_sec": dur, "timing_cues": f"{t:05.1f}s - {t + dur:05.1f}s", "camera_motion": cam,
                           "action_description": act, "diffusion_prompt": prm, "negative_prompt": "blurry, low quality, distorted anatomy, jitter, flicker"})
            t += dur
        return {"title": f"{character}: {premise[:40]}", "character": character, "style": style, "premise": premise, "total_scenes": len(scenes), "scenes": scenes}

    @staticmethod
    def save_script_to_project(project_dir: str, script_data: Dict[str, Any]) -> str:
        prompts_dir = Path(project_dir) / "Prompts"
        prompts_dir.mkdir(parents=True, exist_ok=True)
        target = prompts_dir / "animation_script.json"
        target.write_text(json.dumps(script_data, indent=2), encoding="utf-8")
        return str(target.resolve())
