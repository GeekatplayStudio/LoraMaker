from typing import Any, Dict, List, Optional

from app.services.dataset_service import DatasetService
from app.services.video_service import VideoService
from app.services.vision_service import VisionService

STYLE_PRESETS: Dict[str, Dict[str, Any]] = {
    "Photorealistic": {
        "style_tokens": "photograph, natural skin texture, realistic lighting, 85mm lens, shallow depth of field",
        "recommended_base_model": "flux-1-dev", "fallback_base_model": "sdxl-1.0", "lora_rank": 32, "lora_alpha": 16,
        "negative_prompt": "cartoon, illustration, 3d render, painting, blurry, deformed, plastic skin",
    },
    "Anime / Manga": {
        "style_tokens": "anime illustration, clean cel shading, crisp line art, vibrant colours",
        "recommended_base_model": "sdxl-1.0", "fallback_base_model": "sd-1.5", "lora_rank": 16, "lora_alpha": 16,
        "negative_prompt": "photorealistic, 3d render, blurry, bad anatomy, extra fingers, watermark",
    },
    "Stylized 3D": {
        "style_tokens": "stylized 3D render, subsurface scattering, soft three-point lighting, feature animation look",
        "recommended_base_model": "flux-1-dev", "fallback_base_model": "sdxl-1.0", "lora_rank": 32, "lora_alpha": 16,
        "negative_prompt": "photograph, 2d flat, sketch, blurry, low poly artifacts",
    },
    "Vintage Animation": {
        "style_tokens": "vintage cel animation, ink outlines, film grain, limited palette",
        "recommended_base_model": "sdxl-1.0", "fallback_base_model": "sd-1.5", "lora_rank": 16, "lora_alpha": 16,
        "negative_prompt": "modern 3d render, photorealistic, blurry, digital gradient",
    },
    "Concept Art / Environment": {
        "style_tokens": "concept art, matte painting, cinematic composition, atmospheric perspective",
        "recommended_base_model": "flux-1-dev", "fallback_base_model": "sdxl-1.0", "lora_rank": 32, "lora_alpha": 16,
        "negative_prompt": "photograph, low detail, blurry, watermark, text",
    },
    "Product / Commercial": {
        "style_tokens": "studio product photography, softbox lighting, clean backdrop, sharp macro detail",
        "recommended_base_model": "sdxl-1.0", "fallback_base_model": "flux-1-dev", "lora_rank": 16, "lora_alpha": 16,
        "negative_prompt": "cluttered background, blurry, distorted proportions, watermark",
    },
    "Video Motion": {
        "style_tokens": "smooth natural motion, consistent identity across frames, stable camera",
        "recommended_base_model": "wan-2.1-t2v", "fallback_base_model": "hunyuan-video", "lora_rank": 32, "lora_alpha": 32,
        "negative_prompt": "jitter, flicker, morphing, temporal artifacts",
    },
}


class VisualAgent:
    """Visual specialist: style tokens, trigger words and dataset-variety guidance for any subject."""

    @staticmethod
    def get_style_tokens_and_lora_advice(character_name: str, style_preset: str = "Photorealistic", subject_type: str = "character") -> Dict[str, Any]:
        clean_token = DatasetService.clean_token(character_name, fallback="subject_token")
        key = next((k for k in STYLE_PRESETS if k.lower().split(" ")[0] in style_preset.lower()), None)
        if "rubber" in style_preset.lower() or "1930" in style_preset.lower() or "cartoon" in style_preset.lower():
            key = "Vintage Animation"
        selected = STYLE_PRESETS.get(key or "Photorealistic")
        if subject_type in ("style", "environment"):
            guidelines = [
                f"Prepend '{clean_token}' to every caption so the style binds to the token.",
                "Use 30-100 images with varied subjects but consistent technique.",
                "Caption the *content* of each image, not the style, so the LoRA learns the style as what is left over.",
            ]
        else:
            guidelines = [
                f"Prepend '{clean_token}' to every caption and never use the real name elsewhere.",
                "Cover front, 3/4 and profile views plus at least two expressions or poses.",
                "Vary backgrounds and lighting so the LoRA learns the subject, not the scene.",
                "Remove near-duplicate frames; 15-40 distinct images beat 200 similar ones.",
            ]
        return {"character_token": clean_token, "trigger_token": clean_token, "style_preset": key or style_preset, **selected, "guidelines": guidelines, "available_presets": list(STYLE_PRESETS)}

    @staticmethod
    def analyze_video_poses(video_path: str) -> List[Dict[str, Any]]:
        return VideoService.suggest_keyframe_candidates(video_path, max_candidates=8)

    @staticmethod
    def caption_cel_frame(image_path: str, character_token: str, style_token: str, model_name: Optional[str] = None) -> Dict[str, Any]:
        return VisionService.generate_caption(image_path=image_path, trigger_token=character_token, style_token=style_token, model_name=model_name)
