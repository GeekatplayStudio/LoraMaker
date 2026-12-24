"""User configuration & storage management.

Persists user-chosen paths (model folders, ComfyUI root, kohya sd-scripts root,
Ollama host) in ``user_settings.json`` next to the application.  Nothing in
this module assumes a particular drive letter or operating system; when
nothing is configured the studio falls back to ``<repo>/models`` and tries to
auto-detect common ComfyUI / kohya installations.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import string
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

MODEL_SUBFOLDERS = ("checkpoints", "unet", "diffusion_models", "clip", "text_encoders", "vae", "loras")
MODEL_EXTENSIONS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft")


class SettingsService:
    SETTINGS_FILE = settings.BASE_DIR / "user_settings.json"

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _norm(p: Optional[str | Path]) -> str:
        if not p:
            return ""
        path = Path(str(p).strip())
        try:
            return str(path.resolve()) if path.exists() else str(path)
        except Exception:
            return str(path)

    @classmethod
    def _read_file(cls) -> Dict[str, Any]:
        if cls.SETTINGS_FILE.exists():
            try:
                return json.loads(cls.SETTINGS_FILE.read_text(encoding="utf-8-sig"))  # tolerate a BOM written by PowerShell
            except Exception as exc:
                logger.warning("Failed to read %s: %s", cls.SETTINGS_FILE, exc)
        return {}

    @staticmethod
    def _candidate_roots() -> List[Path]:
        """Places where people commonly install ComfyUI / kohya on any OS."""
        roots: List[Path] = [Path.home(), Path.home() / "Documents", Path.home() / "Desktop", settings.BASE_DIR.parent]
        if platform.system() == "Windows":
            for letter in string.ascii_uppercase:
                drive = Path(f"{letter}:/")
                if drive.exists():
                    roots.append(drive)
                    roots.append(drive / "AI")
                    roots.append(drive / "Projects")
        else:
            roots.extend([Path("/opt"), Path("/srv"), Path("/workspace"), Path("/data")])
        return [r for r in roots if r.exists()]

    @classmethod
    def autodetect(cls) -> Dict[str, Any]:
        """Best-effort discovery of a ComfyUI models folder and a kohya sd-scripts checkout."""
        found: Dict[str, Any] = {"comfyui_root": None, "models_dir": None, "kohya_root": None, "kohya_python": None, "musubi_root": None, "musubi_python": None}
        from app.services.musubi_service import MusubiService

        for mroot in (settings.BASE_DIR / "external" / "musubi-tuner", settings.BASE_DIR.parent / "musubi-tuner", Path.home() / "musubi-tuner"):
            if (mroot / "src" / "musubi_tuner").is_dir():
                found["musubi_root"] = str(mroot.resolve())
                found["musubi_python"] = MusubiService.find_python(mroot)
                break
        comfy_names = ("ComfyUI", "ComfyUI_windows_portable/ComfyUI", "comfyui", "StabilityMatrix/Packages/ComfyUI")
        kohya_names = ("kohya_ss/sd-scripts", "sd-scripts", "kohya_ss", "fluxgym/sd-scripts", "lora-training/fluxgym/sd-scripts", "ComfyUI/lora-training/fluxgym/sd-scripts")
        for root in cls._candidate_roots():
            if not found["comfyui_root"]:
                for name in comfy_names:
                    cand = root / name
                    if (cand / "models" / "checkpoints").is_dir():
                        found["comfyui_root"] = str(cand.resolve())
                        found["models_dir"] = str((cand / "models").resolve())
                        break
            if not found["kohya_root"]:
                for name in kohya_names:
                    cand = root / name
                    if cand.is_dir():
                        script_root = cand if (cand / "library").is_dir() else cand / "sd-scripts"
                        if (script_root / "library").is_dir():
                            found["kohya_root"] = str(script_root.resolve())
                            found["kohya_python"] = cls.find_kohya_python(script_root)
                            break
            if found["comfyui_root"] and found["kohya_root"]:
                break
        return found

    @staticmethod
    def find_kohya_python(script_root: Path) -> Optional[str]:
        """Look for a virtual environment next to a kohya checkout that can import sd-scripts."""
        exe = "python.exe" if platform.system() == "Windows" else "python"
        sub = "Scripts" if platform.system() == "Windows" else "bin"
        candidates = []
        for base in (script_root, script_root.parent, script_root.parent.parent):
            for venv_name in ("venv", "env", ".venv", "kohya_venv"):
                candidates.append(base / venv_name / sub / exe)
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        return None

    # ------------------------------------------------------------------ public
    @classmethod
    def get_user_settings(cls) -> Dict[str, Any]:
        data = cls._read_file()

        comfy_root_raw = data.get("COMFYUI_ROOT") or (str(settings.COMFYUI_ROOT) if settings.COMFYUI_ROOT else "")
        models_dir_raw = data.get("MODELS_DIR") or (str(settings.MODELS_DIR) if settings.MODELS_DIR else "")
        if not models_dir_raw:
            if comfy_root_raw and (Path(comfy_root_raw) / "models").is_dir():
                models_dir_raw = str(Path(comfy_root_raw) / "models")
            else:
                models_dir_raw = str(settings.BASE_DIR / "models")
        download_dir_raw = data.get("DOWNLOAD_DIR") or models_dir_raw
        kohya_root_raw = data.get("KOHYA_ROOT") or (str(settings.KOHYA_ROOT) if settings.KOHYA_ROOT else "")
        kohya_python_raw = data.get("KOHYA_PYTHON") or (str(settings.KOHYA_PYTHON) if settings.KOHYA_PYTHON else "")
        musubi_root_raw = data.get("MUSUBI_ROOT") or ""
        musubi_python_raw = data.get("MUSUBI_PYTHON") or ""
        ollama_host = data.get("OLLAMA_HOST") or settings.OLLAMA_HOST

        comfy_root = cls._norm(comfy_root_raw)
        models_dir = cls._norm(models_dir_raw)
        download_dir = cls._norm(download_dir_raw)
        kohya_root = cls._norm(kohya_root_raw)
        kohya_python = cls._norm(kohya_python_raw)
        musubi_root = cls._norm(musubi_root_raw)
        musubi_python = cls._norm(musubi_python_raw)

        extra_paths: List[str] = []
        for ep in data.get("EXTRA_MODEL_PATHS", []) or []:
            if isinstance(ep, str) and ep.strip():
                val = cls._norm(ep)
                if val.lower() != models_dir.lower() and val not in extra_paths:
                    extra_paths.append(val)

        all_model_paths = [models_dir] + [p for p in extra_paths if p != models_dir]

        probe = [Path(models_dir), Path(download_dir), settings.BASE_DIR] + [Path(p) for p in extra_paths]
        return {
            "success": True,
            "COMFYUI_ROOT": comfy_root,
            "MODELS_DIR": models_dir,
            "EXTRA_MODEL_PATHS": extra_paths,
            "ALL_MODEL_PATHS": all_model_paths,
            "DOWNLOAD_DIR": download_dir,
            "KOHYA_ROOT": kohya_root,
            "KOHYA_PYTHON": kohya_python,
            "MUSUBI_ROOT": musubi_root,
            "MUSUBI_PYTHON": musubi_python,
            "OLLAMA_HOST": ollama_host,
            "PROJECTS_DIR": str(settings.DEFAULT_PROJECTS_DIR),
            "paths_status": {
                "comfyui_exists": bool(comfy_root) and Path(comfy_root).is_dir(),
                "models_dir_exists": Path(models_dir).is_dir(),
                "download_dir_exists": Path(download_dir).is_dir(),
                "kohya_root_exists": bool(kohya_root) and (Path(kohya_root) / "library").is_dir(),
                "kohya_python_exists": bool(kohya_python) and Path(kohya_python).is_file(),
                "musubi_root_exists": bool(musubi_root) and (Path(musubi_root) / "src" / "musubi_tuner").is_dir(),
                "musubi_python_exists": bool(musubi_python) and Path(musubi_python).is_file(),
            },
            "drives": cls._get_drives_space(probe),
            "is_customized": cls.SETTINGS_FILE.exists(),
            "platform": platform.system(),
        }

    @classmethod
    def get_all_model_directories(cls) -> List[Path]:
        """All configured model roots that exist on disk (primary first)."""
        current = cls.get_user_settings()
        roots: List[Path] = []
        seen = set()
        for c in current.get("ALL_MODEL_PATHS", []) + [current["DOWNLOAD_DIR"]]:
            if not c:
                continue
            p = Path(c)
            if p.is_dir():
                key = str(p.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    roots.append(p.resolve())
        return roots

    @classmethod
    def get_comfyui_lora_dir(cls) -> Optional[Path]:
        current = cls.get_user_settings()
        candidates = []
        if current["COMFYUI_ROOT"]:
            candidates.append(Path(current["COMFYUI_ROOT"]) / "models" / "loras")
        for root in cls.get_all_model_directories():
            candidates.append(root / "loras")
        for c in candidates:
            if c.is_dir():
                return c
        return None

    @classmethod
    def add_model_path(cls, path_to_add: str) -> Dict[str, Any]:
        val = cls._norm(path_to_add)
        current = cls.get_user_settings()
        extras = list(current.get("EXTRA_MODEL_PATHS", []))
        if val and val.lower() != current["MODELS_DIR"].lower() and val not in extras:
            extras.append(val)
        return cls.save_user_settings({"EXTRA_MODEL_PATHS": extras})

    @classmethod
    def remove_model_path(cls, path_to_remove: str) -> Dict[str, Any]:
        target = cls._norm(path_to_remove).lower()
        current = cls.get_user_settings()
        extras = [ep for ep in current.get("EXTRA_MODEL_PATHS", []) if ep.lower() != target and ep.lower() != path_to_remove.strip().lower()]
        return cls.save_user_settings({"EXTRA_MODEL_PATHS": extras})

    @classmethod
    def save_user_settings(cls, new_settings: Dict[str, Any]) -> Dict[str, Any]:
        current = cls.get_user_settings()

        extra_paths = new_settings.get("EXTRA_MODEL_PATHS", current.get("EXTRA_MODEL_PATHS", []))
        clean_extra: List[str] = []
        if isinstance(extra_paths, list):
            for ep in extra_paths:
                if isinstance(ep, str) and ep.strip():
                    val = cls._norm(ep)
                    if val not in clean_extra:
                        clean_extra.append(val)

        def pick(key: str) -> str:
            if key in new_settings and new_settings[key] is not None:
                return cls._norm(new_settings[key])
            return current.get(key, "") or ""

        updated = {
            "COMFYUI_ROOT": pick("COMFYUI_ROOT"),
            "MODELS_DIR": pick("MODELS_DIR") or str(settings.BASE_DIR / "models"),
            "EXTRA_MODEL_PATHS": clean_extra,
            "DOWNLOAD_DIR": pick("DOWNLOAD_DIR") or pick("MODELS_DIR") or str(settings.BASE_DIR / "models"),
            "KOHYA_ROOT": pick("KOHYA_ROOT"),
            "KOHYA_PYTHON": pick("KOHYA_PYTHON"),
            "MUSUBI_ROOT": pick("MUSUBI_ROOT"),
            "MUSUBI_PYTHON": pick("MUSUBI_PYTHON"),
            "OLLAMA_HOST": str(new_settings.get("OLLAMA_HOST") or current["OLLAMA_HOST"]).strip(),
        }

        # Kohya root may be given as the kohya_ss checkout; normalise to sd-scripts.
        if updated["KOHYA_ROOT"]:
            kr = Path(updated["KOHYA_ROOT"])
            if not (kr / "library").is_dir() and (kr / "sd-scripts" / "library").is_dir():
                updated["KOHYA_ROOT"] = str((kr / "sd-scripts").resolve())
            if not updated["KOHYA_PYTHON"]:
                updated["KOHYA_PYTHON"] = cls.find_kohya_python(Path(updated["KOHYA_ROOT"])) or ""

        dl_path = Path(updated["DOWNLOAD_DIR"])
        try:
            dl_path.mkdir(parents=True, exist_ok=True)
            (dl_path / "huggingface" / "hub").mkdir(parents=True, exist_ok=True)
            (dl_path / "torch").mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(dl_path / "huggingface")
            os.environ["HUGGINGFACE_HUB_CACHE"] = str(dl_path / "huggingface" / "hub")
            os.environ["TORCH_HOME"] = str(dl_path / "torch")
        except Exception as exc:
            logger.warning("Could not prepare download dir %s: %s", dl_path, exc)

        settings.COMFYUI_ROOT = Path(updated["COMFYUI_ROOT"]) if updated["COMFYUI_ROOT"] else None
        settings.MODELS_DIR = Path(updated["MODELS_DIR"])
        settings.KOHYA_ROOT = Path(updated["KOHYA_ROOT"]) if updated["KOHYA_ROOT"] else None
        settings.KOHYA_PYTHON = Path(updated["KOHYA_PYTHON"]) if updated["KOHYA_PYTHON"] else None
        settings.OLLAMA_HOST = updated["OLLAMA_HOST"]

        cls.SETTINGS_FILE.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        logger.info("User settings persisted to %s", cls.SETTINGS_FILE)
        return cls.get_user_settings()

    save_settings = save_user_settings

    @classmethod
    def apply_env_from_settings(cls) -> None:
        """Called at startup so HF/torch caches follow the configured download dir."""
        current = cls.get_user_settings()
        settings.OLLAMA_HOST = current["OLLAMA_HOST"]  # otherwise a custom server address is forgotten on restart
        dl = Path(current["DOWNLOAD_DIR"])
        if dl.is_dir():
            os.environ.setdefault("HF_HOME", str(dl / "huggingface"))
            os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(dl / "huggingface" / "hub"))
            os.environ.setdefault("TORCH_HOME", str(dl / "torch"))

    # ------------------------------------------------------------------ scanning
    @classmethod
    def scan_models_directory(cls, custom_dir: Optional[str] = None, classify: bool = True) -> Dict[str, Any]:
        """Inventory of model files across all configured locations (or one folder)."""
        from app.services.model_registry import ModelRegistry

        scan_dirs = [Path(custom_dir)] if custom_dir else cls.get_all_model_directories()
        if not scan_dirs:
            scan_dirs = [Path(cls.get_user_settings()["MODELS_DIR"])]

        categories: Dict[str, List[Dict[str, Any]]] = {cat: [] for cat in MODEL_SUBFOLDERS}
        total_bytes = 0
        seen = set()
        locations = []

        def add(cat: str, f: Path, base: Path):
            nonlocal total_bytes
            key = str(f.resolve()).lower()
            if key in seen:
                return 0
            seen.add(key)
            sz = f.stat().st_size
            total_bytes += sz
            entry = {
                "name": f.name,
                "path": str(f.resolve()),
                "size_mb": round(sz / (1024 * 1024), 1),
                "size_gb": round(sz / (1024 ** 3), 2),
                "location": str(base.resolve()),
                "category": cat,
            }
            if classify and cat in ("checkpoints", "unet", "diffusion_models"):
                entry.update(ModelRegistry.classify_checkpoint(f))
            categories[cat].append(entry)
            return sz

        for base in scan_dirs:
            if not base.is_dir():
                locations.append({"path": str(base), "exists": False, "models_count": 0, "size_gb": 0.0})
                continue
            loc_bytes = 0
            loc_count = 0
            for cat in MODEL_SUBFOLDERS:
                cat_dir = base / cat
                if cat_dir.is_dir():
                    for f in sorted(cat_dir.rglob("*")):
                        if f.is_file() and f.suffix.lower() in MODEL_EXTENSIONS and f.stat().st_size > 512:
                            b = add(cat, f, base)
                            if b:
                                loc_bytes += b
                                loc_count += 1
            for f in sorted(base.glob("*")):
                if f.is_file() and f.suffix.lower() in MODEL_EXTENSIONS and f.stat().st_size > 512:
                    b = add("checkpoints", f, base)
                    if b:
                        loc_bytes += b
                        loc_count += 1
            locations.append({"path": str(base.resolve()), "exists": True, "models_count": loc_count, "size_gb": round(loc_bytes / (1024 ** 3), 2)})

        return {
            "success": True,
            "models_dir": str(scan_dirs[0]) if scan_dirs else "",
            "total_models": sum(len(v) for v in categories.values()),
            "total_size_gb": round(total_bytes / (1024 ** 3), 2),
            "locations_scanned": locations,
            "categories": {k: {"count": len(v), "models": v} for k, v in categories.items()},
        }

    @staticmethod
    def _get_drives_space(paths: List[Path]) -> Dict[str, Dict[str, Any]]:
        drives: Dict[str, Dict[str, Any]] = {}
        seen = set()
        for p in paths:
            try:
                root = p.resolve().anchor or "/"
                if root in seen:
                    continue
                seen.add(root)
                total, used, free = shutil.disk_usage(root)
                drives[root] = {
                    "root": root,
                    "total_gb": round(total / (1024 ** 3), 1),
                    "used_gb": round(used / (1024 ** 3), 1),
                    "free_gb": round(free / (1024 ** 3), 1),
                    "percent_free": round((free / max(1, total)) * 100, 1),
                    "is_low_space": (free / max(1, total)) < 0.10,
                }
            except Exception:
                continue
        return drives

    # ------------------------------------------------------------------ browser
    @classmethod
    def browse_filesystem(cls, target_path: Optional[str] = None) -> Dict[str, Any]:
        """Interactive directory navigator that works on Windows and POSIX."""
        clean_target = (target_path or "").strip()

        if not clean_target or clean_target.upper() in ("ROOT", "DRIVES", "\\"):
            drives = []
            if platform.system() == "Windows":
                for letter in string.ascii_uppercase:
                    d = f"{letter}:\\"
                    if os.path.exists(d):
                        try:
                            u = shutil.disk_usage(d)
                            drives.append({"name": f"{letter}: Drive", "path": d, "is_drive": True,
                                           "free_gb": round(u.free / (1024 ** 3), 1), "total_gb": round(u.total / (1024 ** 3), 1),
                                           "percent_free": round((u.free / max(1, u.total)) * 100, 1)})
                        except Exception:
                            drives.append({"name": f"{letter}: Drive", "path": d, "is_drive": True, "free_gb": 0.0, "total_gb": 0.0, "percent_free": 0.0})
            else:
                for d in ("/", str(Path.home()), "/mnt", "/media", "/Volumes"):
                    if os.path.isdir(d):
                        try:
                            u = shutil.disk_usage(d)
                            drives.append({"name": d, "path": d, "is_drive": True,
                                           "free_gb": round(u.free / (1024 ** 3), 1), "total_gb": round(u.total / (1024 ** 3), 1),
                                           "percent_free": round((u.free / max(1, u.total)) * 100, 1)})
                        except Exception:
                            continue
            return {"success": True, "is_root": True, "current_path": "", "parent_path": None, "breadcrumbs": [], "items": drives, "total_items": len(drives)}

        if clean_target == "/" and platform.system() == "Windows":
            return cls.browse_filesystem(None)

        p = Path(clean_target).resolve()
        if not p.is_dir():
            if p.parent.is_dir() and p.parent != p:
                p = p.parent
            else:
                return cls.browse_filesystem(None)

        parts = p.parts
        breadcrumbs = []
        if parts:
            curr = Path(parts[0])
            breadcrumbs.append({"name": parts[0], "path": str(curr)})
            for part in parts[1:]:
                curr = curr / part
                breadcrumbs.append({"name": part, "path": str(curr)})
        parent_path = str(p.parent) if p.parent != p else ""

        items = []
        known_model_dirs = set(MODEL_SUBFOLDERS) | {"models"}
        try:
            with os.scandir(str(p)) as it:
                for entry in it:
                    try:
                        if entry.name.startswith(("$", ".")) or entry.name in ("System Volume Information", "$RECYCLE.BIN"):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            items.append({"name": entry.name, "path": entry.path, "is_dir": True, "is_drive": False,
                                          "is_model_dir": entry.name.lower() in known_model_dirs})
                    except (PermissionError, OSError):
                        continue
        except (PermissionError, OSError) as exc:
            return {"success": False, "error": f"Access denied or error reading directory: {exc}", "is_root": False,
                    "current_path": str(p), "parent_path": parent_path, "breadcrumbs": breadcrumbs, "items": []}

        items.sort(key=lambda x: x["name"].lower())
        return {"success": True, "is_root": False, "current_path": str(p), "parent_path": parent_path,
                "breadcrumbs": breadcrumbs, "items": items, "total_items": len(items)}
