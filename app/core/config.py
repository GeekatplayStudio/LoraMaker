import os
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel

from app.core.architectures import legacy_catalog


def _env_path(name: str) -> Optional[Path]:
    value = os.getenv(name, "").strip()
    return Path(value) if value else None


class AppSettings(BaseModel):
    APP_NAME: str = "Geekatplay LoRA Maker"
    APP_TAGLINE: str = "Video → dataset → captions → real LoRA training → A/B testing, on your own hardware"
    VERSION: str = "3.1.0"
    AUTHOR: str = "Vladimir Chopine"
    STUDIO: str = "Geekatplay Studio"
    REPOSITORY: str = "https://github.com/GeekatplayStudio/LoraMaker.git"
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "7860"))

    # Base workspace directory (dynamically resolved, no personal paths)
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    DEFAULT_PROJECTS_DIR: Path = Path(os.getenv("PROJECTS_DIR", "")) if os.getenv("PROJECTS_DIR") else BASE_DIR / "projects"

    # Optional local runtime roots.  ``None`` means "not configured"; the
    # SettingsService can auto-detect common installation locations and the
    # user can point these anywhere from the Settings dialog.
    COMFYUI_ROOT: Optional[Path] = _env_path("COMFYUI_ROOT")
    MODELS_DIR: Optional[Path] = _env_path("MODELS_DIR")
    KOHYA_ROOT: Optional[Path] = _env_path("KOHYA_ROOT")
    KOHYA_PYTHON: Optional[Path] = _env_path("KOHYA_PYTHON")

    # Standard project folder structure
    STANDARD_FOLDERS: List[str] = [
        "Input_Video",
        "Keyframes_Out",
        "Prompts",
        "Assets",
        "Training",
        "Output_Video",
    ]

    # Ollama settings
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    # Preferred vision models (rank priority). Anything reporting the "vision"
    # capability in Ollama is accepted even when not listed here.
    PREFERRED_VISION_MODELS: List[str] = [
        "qwen2.5vl:7b",
        "qwen3-vl:8b",
        "qwen3-vl:4b",
        "llama3.2-vision:latest",
        "minicpm-v:latest",
        "llava:latest",
        "moondream:latest",
    ]

    # Preferred text LLMs for the Supervisor and Story agents
    PREFERRED_LLM_MODELS: List[str] = [
        "qwen3:8b",
        "qwen2.5:7b",
        "llama3.1:8b",
        "gemma3:latest",
        "gemma3:4b",
        "llama3.2:3b",
        "qwen2.5-coder:14b",
    ]

    @property
    def SUPPORTED_LORA_ARCHITECTURES(self) -> List[dict]:
        return legacy_catalog()


settings = AppSettings()
