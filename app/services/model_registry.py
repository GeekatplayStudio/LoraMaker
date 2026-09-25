"""Fast, header-only classification of local diffusion checkpoints.

Reading the safetensors header (a JSON blob at the start of the file) tells us
which architecture a checkpoint belongs to without loading gigabytes of
weights.  Results are cached by (path, size, mtime).
"""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.architectures import ARCHITECTURES, FAMILY_LABELS, get_architecture

logger = logging.getLogger(__name__)


class ModelRegistry:
    _cache: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------ header
    @staticmethod
    def read_safetensors_header(path: Path, max_bytes: int = 64 * 1024 * 1024) -> Optional[Dict[str, Any]]:
        try:
            with path.open("rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                if n <= 0 or n > max_bytes:
                    return None
                return json.loads(fh.read(n).decode("utf-8"))
        except Exception:
            return None

    @classmethod
    def classify_checkpoint(cls, path: Path) -> Dict[str, Any]:
        """Return ``{"family": ..., "family_label": ..., "kind": ..., "is_lora": ...}``."""
        path = Path(path)
        try:
            st = path.stat()
        except OSError:
            return {"family": "unknown", "family_label": "Unknown", "kind": "missing", "is_lora": False}
        key = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}"
        if key in cls._cache:
            return cls._cache[key]

        result: Dict[str, Any] = {"family": "unknown", "family_label": "Unknown", "kind": "unknown", "is_lora": False, "has_text_encoders": False, "has_vae": False}
        name = path.name.lower()
        header = cls.read_safetensors_header(path) if path.suffix.lower() in (".safetensors", ".sft") else None

        if header:
            keys = [k for k in header.keys() if k != "__metadata__"]
            meta = header.get("__metadata__") or {}
            arch_meta = str(meta.get("modelspec.architecture", "")).lower()
            ks = set(keys)
            any_key = lambda *frags: any(all(f in k for f in frags) for k in keys)  # noqa: E731

            is_lora = any(k.endswith(".lora_down.weight") or ".lora_A." in k or k.endswith("lora_up.weight") for k in keys[:5000])
            result["is_lora"] = is_lora

            if is_lora:
                result["kind"] = "lora"
                if "xl" in arch_meta or any_key("lora_te2") or any_key("lora_unet_input_blocks") and any_key("lora_te2"):
                    result["family"] = "sdxl"
                elif "flux" in arch_meta or any_key("double_blocks") or any_key("single_blocks"):
                    result["family"] = "flux"
                elif "stable-diffusion-v1" in arch_meta or any_key("lora_te_text_model"):
                    result["family"] = "sd15"
            else:
                has_te2 = "conditioner.embedders.1.model.ln_final.weight" in ks or any_key("conditioner.embedders.1")
                has_te1 = any_key("conditioner.embedders.0") or any_key("cond_stage_model.transformer")
                has_vae = any_key("first_stage_model.") or any_key("vae.decoder") or "decoder.conv_in.weight" in ks
                result["has_vae"] = has_vae
                if any_key("double_blocks.0.img_attn.qkv.weight") or any_key("model.diffusion_model.double_blocks.0"):
                    result["family"] = "flux"
                    result["kind"] = "checkpoint" if (any_key("text_encoders") or any_key("vae.")) else "transformer"
                    result["has_text_encoders"] = any_key("text_encoders")
                elif any_key("joint_blocks.0") or any_key("model.diffusion_model.joint_blocks"):
                    result["family"] = "sd3"
                    result["kind"] = "checkpoint"
                    result["has_text_encoders"] = any_key("text_encoders")
                elif has_te2 or any_key("conditioner.embedders.1"):
                    result["family"] = "sdxl"
                    result["kind"] = "checkpoint"
                    result["has_text_encoders"] = True
                elif any_key("model.diffusion_model.input_blocks.0.0.weight") or any_key("cond_stage_model.transformer"):
                    # SD1.x vs SD2.x: SD2 uses OpenCLIP with 1024-dim context
                    ctx = header.get("model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", {})
                    shape = ctx.get("shape", []) if isinstance(ctx, dict) else []
                    result["family"] = "sd2" if (shape and shape[-1] == 1024) else "sd15"
                    result["kind"] = "checkpoint"
                    result["has_text_encoders"] = has_te1
                elif any_key("blocks.0.self_attn.q.weight") and any_key("head.modulation"):
                    result["family"] = "video"
                    result["kind"] = "transformer"
                elif any_key("transformer_blocks.0.attn.to_q.weight") and any_key("time_text_embed"):
                    result["family"] = "dit"
                    result["kind"] = "transformer"
                elif any_key("encoder.down.0") and any_key("decoder.up.0") and len(keys) < 400:
                    result["kind"] = "vae"
                elif any_key("text_model.encoder.layers.0") and len(keys) < 800:
                    result["kind"] = "text_encoder"
                elif any_key("encoder.block.0.layer.0.SelfAttention"):
                    result["kind"] = "text_encoder"
                    result["family"] = "t5"
        else:
            # ckpt / non-safetensors: fall back to file name + size heuristics
            size_gb = st.st_size / (1024 ** 3)
            if path.suffix.lower() in (".ckpt", ".pt", ".pth", ".bin"):
                result["kind"] = "checkpoint"
                if "xl" in name:
                    result["family"] = "sdxl"
                elif size_gb < 5.5:
                    result["family"] = "sd15"

        # Name hints when the header did not settle it
        if result["family"] == "unknown" and (header is None or result["kind"] == "checkpoint"):
            if "flux" in name:
                result["family"] = "flux"
            elif "sdxl" in name or "sd_xl" in name or "xl" in name.replace("xlarge", ""):
                result["family"] = "sdxl"
            elif "sd3" in name or "sd3.5" in name:
                result["family"] = "sd3"
            elif "v1-5" in name or "sd15" in name or "sd-v1" in name:
                result["family"] = "sd15"
            elif any(v in name for v in ("wan", "hunyuan", "ltx", "cogvideo")):
                result["family"] = "video"

        result["family_label"] = FAMILY_LABELS.get(result["family"], "Unknown")
        cls._cache[key] = result
        return result

    # ------------------------------------------------------------------ search
    @classmethod
    def find_checkpoints(cls, families: Optional[List[str]] = None, kinds: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """All base checkpoints across configured model roots, optionally filtered by family."""
        from app.services.settings_service import SettingsService

        seen = set()
        found: List[Dict[str, Any]] = []
        for root in SettingsService.get_all_model_directories():
            for sub in ("checkpoints", "unet", "diffusion_models", "."):
                d = (root / sub) if sub != "." else root
                if not d.is_dir():
                    continue
                for f in sorted(d.rglob("*") if sub != "." else d.glob("*")):
                    if not f.is_file() or f.suffix.lower() not in (".safetensors", ".ckpt", ".sft"):
                        continue
                    if f.stat().st_size < 100 * 1024 * 1024:
                        continue
                    key = str(f.resolve()).lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    info = cls.classify_checkpoint(f)
                    if info["is_lora"] or info["kind"] in ("vae", "text_encoder"):
                        continue
                    if families and info["family"] not in families:
                        continue
                    if kinds and info["kind"] not in kinds:
                        continue
                    found.append({
                        "name": f.name,
                        "path": str(f.resolve()),
                        "size_gb": round(f.stat().st_size / (1024 ** 3), 2),
                        "folder": sub if sub != "." else "",
                        **info,
                    })
        # Prefer full checkpoints (with text encoders) and known base names first
        def rank(item):
            n = item["name"].lower()
            base_hint = any(h in n for h in ("sd_xl_base", "v1-5-pruned", "flux1-dev", "sd3.5", "base"))
            return (0 if item.get("has_text_encoders") else 1, 0 if base_hint else 1, n)
        found.sort(key=rank)
        return found

    @classmethod
    def find_component(cls, spec: Dict[str, Any]) -> Optional[Path]:
        """Find an auxiliary model (clip_l, t5xxl, ae ...) by filename pattern inside standard folders."""
        from app.services.settings_service import SettingsService

        patterns = [p.lower() for p in spec.get("patterns", [])]
        folders = spec.get("folders", [])
        for root in SettingsService.get_all_model_directories():
            for folder in folders:
                d = root / folder
                if not d.is_dir():
                    continue
                for f in sorted(d.rglob("*.safetensors")):
                    n = f.name.lower()
                    if any(p in n for p in patterns):
                        return f
        return None

    @classmethod
    def find_diffusers_snapshot(cls, repo_id: str) -> Optional[Path]:
        """Locate a HuggingFace hub snapshot folder for ``org/name`` in any configured cache."""
        import os
        from app.services.settings_service import SettingsService

        hf_name = "models--" + repo_id.replace("/", "--")
        hubs = [Path(os.environ.get("HUGGINGFACE_HUB_CACHE", "")), Path.home() / ".cache" / "huggingface" / "hub"]
        for root in SettingsService.get_all_model_directories():
            hubs.append(root / "huggingface" / "hub")
            hubs.append(root / "diffusers")
        for hub in hubs:
            if not hub or not hub.is_dir():
                continue
            snaps = hub / hf_name / "snapshots"
            if snaps.is_dir():
                for snap in sorted(snaps.iterdir(), reverse=True):
                    if (snap / "model_index.json").is_file():
                        return snap
            direct = hub / repo_id.split("/")[-1]
            if (direct / "model_index.json").is_file():
                return direct
        return None

    @classmethod
    def resolve_base_for_architecture(cls, arch_id: str, preferred: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Pick a base model for an architecture: explicit path, else best local match."""
        arch = get_architecture(arch_id)
        if preferred:
            p = Path(preferred)
            if p.is_file():
                info = cls.classify_checkpoint(p)
                return {"path": str(p.resolve()), "name": p.name, "source": "explicit", **info}
            if p.is_dir() and (p / "model_index.json").is_file():
                return {"path": str(p.resolve()), "name": p.name, "source": "diffusers_dir", "family": arch["family"], "kind": "diffusers"}
        for cand in cls.find_checkpoints(families=arch["checkpoint_families"]):
            return {"source": "scan", **cand}
        for repo in arch.get("hf_repos", []):
            snap = cls.find_diffusers_snapshot(repo)
            if snap:
                return {"path": str(snap), "name": repo, "source": "hf_cache", "family": arch["family"], "kind": "diffusers"}
        return None

    @classmethod
    def architectures_for_checkpoint(cls, path: Path) -> List[str]:
        info = cls.classify_checkpoint(Path(path))
        return [a["id"] for a in ARCHITECTURES if info["family"] in a["checkpoint_families"]]
