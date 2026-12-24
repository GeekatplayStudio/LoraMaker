"""Local captioning with Ollama vision models.

Captions are written for *any* subject or style: the prompt is built from the
project's trigger token, subject description and style notes.  When the model
call fails nothing is written to disk – a training set must never contain
invented captions.
"""

from __future__ import annotations

import logging
import platform
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import ollama

from app.core.config import settings

logger = logging.getLogger(__name__)

CAPTION_STYLES = ("natural", "tags", "hybrid")
_VISION_HINTS = ("vl", "vision", "llava", "moondream", "minicpm-v", "bakllava", "cogvlm", "gemma3", "granite3.2-vision", "pixtral", "mistral-small3")


def ollama_client(timeout: Optional[float] = None) -> ollama.Client:
    """Client for the configured Ollama server.

    On Windows ``localhost`` is tried as IPv6 first; Ollama listens on IPv4 only, so every call would lose about two
    seconds waiting for that attempt to fail."""
    host = settings.OLLAMA_HOST
    if platform.system() == "Windows":
        host = re.sub(r"^((?:https?://)?)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", host, flags=re.I)
    return ollama.Client(host=host, timeout=timeout)


class VisionService:
    _capability_cache: Dict[str, bool] = {}

    # ------------------------------------------------------------------ discovery
    @classmethod
    def _client(cls, timeout: Optional[float] = None) -> ollama.Client:
        return ollama_client(timeout)

    @classmethod
    def ollama_online(cls) -> bool:
        try:
            cls._client(timeout=3).list()
            return True
        except Exception:
            return False

    @classmethod
    def _has_vision_capability(cls, client: ollama.Client, name: str, digest: str) -> Optional[bool]:
        key = f"{name}|{digest}"
        if key in cls._capability_cache:
            return cls._capability_cache[key]
        try:
            info = client.show(name)
            caps = getattr(info, "capabilities", None)
            if caps is None and isinstance(info, dict):
                caps = info.get("capabilities")
            if caps is not None:
                result = "vision" in [str(c).lower() for c in caps]
                cls._capability_cache[key] = result
                return result
        except Exception:
            pass
        return None

    @classmethod
    def list_installed_models(cls, probe_capabilities: bool = True) -> List[Dict[str, Any]]:
        try:
            client = cls._client(timeout=8)
            res = client.list()
            raw_models = getattr(res, "models", None) or (res.get("models", []) if isinstance(res, dict) else [])
            out = []
            for m in raw_models:
                get = (lambda k, d=None: getattr(m, k, None) if not isinstance(m, dict) else m.get(k, d))
                name = get("model") or get("name")
                if not name:
                    continue
                size = get("size", 0) or 0
                digest = str(get("digest", "") or "")
                is_vision = cls._has_vision_capability(client, name, digest) if probe_capabilities else None
                if is_vision is None:
                    is_vision = cls._is_vision_model(name)
                out.append({"name": name, "size_gb": round(size / (1024 ** 3), 2) if size else 0, "is_vision": bool(is_vision), "modified_at": str(get("modified_at", "") or "")})
            return out
        except Exception as exc:
            logger.warning("Could not connect to Ollama at %s: %s", settings.OLLAMA_HOST, exc)
            return []

    @classmethod
    def _is_vision_model(cls, model_name: str) -> bool:
        n = (model_name or "").lower()
        return any(k in n for k in _VISION_HINTS)

    @classmethod
    def get_best_vision_model(cls) -> Optional[str]:
        installed = cls.list_installed_models()
        names = [m["name"] for m in installed]
        for pref in settings.PREFERRED_VISION_MODELS:
            for inst in names:
                if inst == pref or inst.split(":")[0] == pref.split(":")[0]:
                    return inst
        for m in installed:
            if m["is_vision"]:
                return m["name"]
        return None

    @classmethod
    def get_best_llm_model(cls) -> Optional[str]:
        installed = [m["name"] for m in cls.list_installed_models(probe_capabilities=False)]
        for pref in settings.PREFERRED_LLM_MODELS:
            for inst in installed:
                if inst == pref or inst.split(":")[0] == pref.split(":")[0]:
                    return inst
        return installed[0] if installed else None

    # ------------------------------------------------------------------ prompt
    @staticmethod
    def build_prompt(trigger_token: str, subject_description: str = "", style_token: str = "", caption_style: str = "natural", subject_type: str = "", max_words: int = 60) -> str:
        subject = subject_description.strip() or subject_type.strip() or "the main subject"
        style = style_token.strip()
        base = [
            "You write training captions for a diffusion-model LoRA dataset.",
            f"The main subject of this image is: {subject}. In the caption refer to it ONLY as \"{trigger_token}\" (this exact token, never a different name).",
        ]
        if style:
            base.append(f"Style / medium context: {style}. Mention the style briefly and accurately if it is visible.")
        base.append("Describe what is actually visible: pose, expression, clothing or materials, camera angle, framing (close-up / full body / wide), lighting, background, colours.")
        base.append("Do not guess names, brands or facts that are not visible. Do not describe things that are not in the image.")
        if caption_style == "tags":
            base.append(f"Output ONE line of comma-separated tags (booru style), starting with \"{trigger_token}\", 12-25 tags, no sentences.")
        elif caption_style == "hybrid":
            base.append(f"Output ONE line: start with \"{trigger_token}\", then 6-10 comma-separated tags, then one short descriptive sentence. Max {max_words} words.")
        else:
            base.append(f"Output ONE or TWO plain sentences starting with \"{trigger_token}\", maximum {max_words} words. No lists, no headings, no quotes, no preamble like 'This image shows'.")
        return "\n".join(base)

    @staticmethod
    def clean_caption(raw: str, trigger_token: str) -> str:
        text = (raw or "").strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        text = text.strip("\"'` \n")
        text = re.sub(r"^(here is|here's|here are)( the| a| your)?( training| lora)?( caption| description)?\s*[:\-–]?\s*", "", text, flags=re.I).strip()
        text = re.sub(r"^(caption|training caption|description|output)\s*[:\-–]\s*", "", text, flags=re.I).strip()
        text = text.strip("\"'` \n")
        text = re.sub(r"\s*\n+\s*", " ", text)
        text = re.sub(r"\s{2,}", " ", text)
        text = re.sub(r"^(this|the) (image|picture|photo|frame|illustration) (shows|depicts|features|is of)\s*", "", text, flags=re.I)
        if trigger_token:
            pattern = re.compile(re.escape(trigger_token), re.I)
            occurrences = pattern.findall(text)
            if len(occurrences) > 1:
                first = pattern.search(text)
                head = text[: first.end()]
                tail = pattern.sub("the subject", text[first.end():])
                text = head + tail
            if not text.lower().startswith(trigger_token.lower()):
                text = f"{trigger_token}, {text}" if text else trigger_token
        return text.strip(" ,")

    # ------------------------------------------------------------------ captioning
    @classmethod
    def generate_caption(cls, image_path: str, trigger_token: str = "subject", style_token: str = "", model_name: Optional[str] = None,
                         timeout_seconds: int = 300, subject_description: str = "", caption_style: str = "natural", subject_type: str = "",
                         max_words: int = 60, write_file: bool = True) -> Dict[str, Any]:
        img_p = Path(image_path)
        if not img_p.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        active_model = model_name or cls.get_best_vision_model()
        if not active_model:
            return {"success": False, "error": "No Ollama vision model is installed. Run e.g. `ollama pull qwen2.5vl:7b`.", "image_file": str(img_p)}

        prompt = cls.build_prompt(trigger_token, subject_description, style_token, caption_style, subject_type, max_words)
        try:
            client = cls._client(timeout=timeout_seconds)
            img_bytes = img_p.read_bytes()
            response = client.generate(model=active_model, prompt=prompt, images=[img_bytes], stream=False, options={"temperature": 0.2, "num_predict": 220})
            raw = getattr(response, "response", None) or (response.get("response", "") if isinstance(response, dict) else "")
            caption = cls.clean_caption(raw, trigger_token)
            if len(caption.split()) < 3:
                return {"success": False, "error": f"Model '{active_model}' returned an empty caption.", "model_used": active_model, "image_file": str(img_p), "raw": raw}
            txt_path = cls.save_caption_file(str(img_p), caption) if write_file else None
            return {"success": True, "model_used": active_model, "caption": caption, "caption_file": str(txt_path) if txt_path else None, "image_file": str(img_p)}
        except Exception as exc:
            logger.error("Ollama vision call failed (%s): %s", active_model, exc)
            return {"success": False, "error": f"Ollama vision call failed: {exc}", "model_used": active_model, "image_file": str(img_p)}

    @classmethod
    def caption_project(cls, project_dir: str, model_name: Optional[str] = None, force_overwrite: bool = False, caption_style: str = "natural", progress: Optional[Any] = None, max_words: int = 60) -> Dict[str, Any]:
        """Caption every (uncaptioned) image of a project. Designed to run inside a JobService job."""
        from app.services.dataset_service import DatasetService

        meta = DatasetService.load_project_meta(project_dir) or {}
        trigger = meta.get("trigger_token", "subject")
        style = meta.get("style_token", "")
        subject_desc = meta.get("subject_description", "") or meta.get("character_name", "")
        subject_type = meta.get("subject_type", "")
        frames = DatasetService.get_project_dataset(project_dir, include_dims=False)["frames"]
        todo = frames if force_overwrite else [f for f in frames if not f["has_caption"]]
        model = model_name or cls.get_best_vision_model()
        if not model:
            raise RuntimeError("No Ollama vision model available. Install one with `ollama pull qwen2.5vl:7b`.")
        if progress:
            progress.set_total(len(todo))
            progress.log(f"Captioning {len(todo)} image(s) with {model}…")
        ok, failed = 0, []
        for f in todo:
            if progress and progress.cancelled:
                break
            res = cls.generate_caption(f["file_path"], trigger, style, model, subject_description=subject_desc, caption_style=caption_style, subject_type=subject_type, max_words=max_words)
            if not res.get("success") and "timed out" in str(res.get("error", "")).lower() and not (progress and progress.cancelled):
                if progress:
                    progress.log(f"⏳ {f['file_name']}: timed out, retrying once…")
                res = cls.generate_caption(f["file_path"], trigger, style, model, subject_description=subject_desc, caption_style=caption_style, subject_type=subject_type, max_words=max_words, timeout_seconds=600)
            if res.get("success"):
                ok += 1
                if progress:
                    progress.advance(1, f"✓ {f['file_name']}: {res['caption'][:90]}")
            else:
                failed.append({"file": f["file_name"], "error": res.get("error")})
                if progress:
                    progress.advance(1, f"✗ {f['file_name']}: {res.get('error')}")
        return {"processed_count": ok, "failed_count": len(failed), "failed": failed, "model_used": model, "total_requested": len(todo)}

    # ------------------------------------------------------------------ files
    @staticmethod
    def save_caption_file(image_path: str, caption_text: str) -> Path:
        txt_p = Path(image_path).with_suffix(".txt")
        txt_p.write_text(caption_text.strip(), encoding="utf-8")
        return txt_p

    @staticmethod
    def read_caption_file(image_path: str) -> Optional[str]:
        txt_p = Path(image_path).with_suffix(".txt")
        if txt_p.exists():
            return txt_p.read_text(encoding="utf-8").strip()
        return None
