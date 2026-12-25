"""Portable, read-only discovery of optional local training runtimes.

This module never creates directories, downloads models, or claims that a
runtime is usable merely because a path was configured.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from app.core.config import AppSettings, settings
from app.services.env_probe import EnvProbe


class RuntimeService:
    """Inspect configured ComfyUI and kohya roots without platform assumptions."""

    @staticmethod
    def _path_state(path: Path, *, children: Iterable[str] = ()) -> dict[str, Any]:
        resolved = path.expanduser().resolve(strict=False)
        state: dict[str, Any] = {
            "configured_path": str(resolved),
            "exists": resolved.exists(),
            "is_directory": resolved.is_dir(),
        }
        for child in children:
            state[f"{child}_exists"] = (resolved / child).exists()
        return state

    @staticmethod
    def _kohya_script_root(root: Path) -> Path:
        root = root.expanduser().resolve(strict=False)
        if (root / "library").is_dir():
            return root
        return root if root.name.lower() == "sd-scripts" else root / "sd-scripts"

    @classmethod
    def probe_kohya_python(cls, script_root: Path, python_exe: Optional[str], wait: bool = True) -> Dict[str, Any]:
        """Check that an interpreter can import sd-scripts and its hard dependencies (see ``EnvProbe`` for caching)."""
        if not python_exe:
            return {"ok": False, "python": None, "reason": "No kohya Python interpreter configured or found."}
        # find_spec first: an interpreter that simply lacks a package is rejected in milliseconds, before torch is imported
        code = (
            "import sys, importlib.util as u; sys.path.insert(0, sys.argv[1]);"
            "missing = [m for m in ('torch', 'toml', 'voluptuous', 'imagesize', 'accelerate', 'safetensors', 'library') if u.find_spec(m) is None];"
            "missing and sys.exit('Missing Python packages: ' + ', '.join(missing));"
            "import torch, toml, voluptuous, imagesize, accelerate, safetensors;"
            "import library.train_util;"
            "print('OK', torch.__version__, torch.cuda.is_available())"
        )
        return EnvProbe.check("kohya sd-scripts", python_exe, code, [str(script_root)], cwd=str(script_root), watch=[script_root / "library", script_root / ".git" / "HEAD"], wait=wait)

    @classmethod
    def kohya_status(cls, wait: bool = True) -> Dict[str, Any]:
        """Resolve the sd-scripts root + interpreter from user settings and probe them (``wait=False`` never blocks)."""
        from app.services.settings_service import SettingsService

        cfg = SettingsService.get_user_settings()
        root_raw = cfg.get("KOHYA_ROOT") or ""
        if not root_raw:
            return {"available": False, "root": None, "python": None, "reason": "kohya sd-scripts root is not configured (Settings → Kohya sd-scripts)."}
        root = cls._kohya_script_root(Path(root_raw))
        if not (root / "library").is_dir():
            return {"available": False, "root": str(root), "python": None, "reason": f"'{root}' does not contain sd-scripts (missing 'library' package)."}
        py = cfg.get("KOHYA_PYTHON") or SettingsService.find_kohya_python(root)
        candidates = [py] if py else []
        candidates.append(sys.executable)
        last = None
        for cand in candidates:
            if not cand:
                continue
            probe = cls.probe_kohya_python(root, cand, wait=wait)
            if probe.get("checking") or probe.get("timed_out"):
                # not an answer yet: do not fall through to another interpreter or call kohya broken
                return {"available": False, "checking": True, "root": str(root), "python": cand, "reason": probe["reason"]}
            if probe["ok"]:
                return {"available": True, "root": str(root), "python": cand, "reason": probe["reason"],
                        "scripts": {s.name: True for s in root.glob("*_train_network.py")} | ({"train_network.py": (root / "train_network.py").is_file()})}
            last = probe
        return {"available": False, "root": str(root), "python": py, "reason": (last or {}).get("reason", "No working interpreter."),
                "hint": "Run install_kohya.bat / install_kohya.sh to create a dedicated kohya environment, or set KOHYA_PYTHON in Settings."}

    @classmethod
    def musubi_status(cls, wait: bool = True) -> Dict[str, Any]:
        """musubi-tuner root + interpreter (Z-Image / Qwen-Image / Wan / MiniMax-H3 / HunyuanVideo)."""
        from app.services.musubi_service import MusubiService

        return MusubiService.status(wait=wait)

    @classmethod
    def discover(cls, config: Optional[AppSettings] = None) -> dict[str, Any]:
        config = config or settings
        comfy_root = Path(config.COMFYUI_ROOT) if config.COMFYUI_ROOT else None
        kohya_roots = []
        if config.KOHYA_ROOT:
            root = cls._kohya_script_root(Path(config.KOHYA_ROOT))
            state = cls._path_state(root, children=("train_network.py", "sdxl_train_network.py", "flux_train_network.py", "sd3_train_network.py"))
            state["sd_scripts_root"] = state.pop("configured_path")
            kohya_roots.append(state)

        if comfy_root:
            comfy = cls._path_state(comfy_root, children=("models",))
            models = comfy_root.expanduser().resolve(strict=False) / "models"
            comfy.update({
                "checkpoints_path": str(models / "checkpoints"),
                "checkpoints_exists": (models / "checkpoints").is_dir(),
                "loras_path": str(models / "loras"),
                "loras_exists": (models / "loras").is_dir(),
            })
        else:
            comfy = {"configured_path": None, "exists": False, "is_directory": False, "models_exists": False,
                     "checkpoints_path": None, "checkpoints_exists": False, "loras_path": None, "loras_exists": False}
        return {"comfyui": comfy, "kohya": kohya_roots}

    @staticmethod
    def accelerator_profile() -> dict[str, Any]:
        profile: dict[str, Any] = {
            "platform": platform.system(),
            "python": platform.python_version(),
            "backend": "cpu",
            "torch_available": False,
            "cuda_available": False,
            "mps_available": False,
        }
        try:
            import torch

            profile["torch_available"] = True
            profile["torch_version"] = torch.__version__
            profile["cuda_available"] = bool(torch.cuda.is_available())
            mps = getattr(torch.backends, "mps", None)
            profile["mps_available"] = bool(mps and mps.is_available())
            if profile["cuda_available"]:
                profile["backend"] = "cuda"
            elif profile["mps_available"]:
                profile["backend"] = "mps"
        except Exception as exc:
            profile["torch_error"] = type(exc).__name__
        return profile

    @classmethod
    def runtime_profile(cls, config: Optional[AppSettings] = None) -> dict[str, Any]:
        return {
            "runtime": {"platform": platform.platform(), "python_executable": sys.executable},
            "accelerator": cls.accelerator_profile(),
            "installations": cls.discover(config),
        }
