"""Fast, header-only classification of local diffusion checkpoints.

Reading the safetensors header (a JSON blob at the start of the file) tells us
which architecture a checkpoint belongs to and how it is quantised without
loading gigabytes of weights.  Results are cached by (path, size, mtime).

Families recognised: sd15, sd2, sdxl, sd3, flux, flux2, zimage, qwen_image,
qwen_image_2_1, wan, minimax_h3, hunyuan_video, ltx2, plus generic
video / dit fallbacks.  ``quantization`` is one of bf16/fp16/fp32 (or ``mixed``),
fp8, fp8_scaled, int8_convrot, nvfp4, all_in_one (checkpoint bundling text
encoders + VAE); trainers reject the quantised kinds they cannot use.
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

    @staticmethod
    def detect_quantization(header: Dict[str, Any], keys: List[str]) -> str:
        """How the tensors are stored.  ComfyUI conventions: ``*.scale_weight`` = fp8_scaled, INT8 + ``weight_scale`` = ConvRot INT8,
        ``weight_scale_2`` = NVFP4."""
        dtypes = set()
        has_scale_weight = has_weight_scale = has_ws2 = False
        for k in keys:
            v = header.get(k)
            if isinstance(v, dict):
                dtypes.add(str(v.get("dtype", "")))
            if k.endswith(".scale_weight") or k.endswith(".scale_input"):
                has_scale_weight = True
            elif k.endswith(".weight_scale_2"):
                has_ws2 = True
            elif k.endswith(".weight_scale"):
                has_weight_scale = True
        if has_ws2:
            return "nvfp4"
        if ("I8" in dtypes or "U8" in dtypes) and has_weight_scale:
            return "int8_convrot"
        if has_scale_weight and any(d.startswith("F8") for d in dtypes):
            return "fp8_scaled"
        if any(d.startswith("F8") for d in dtypes):
            return "fp8"
        if "F4" in dtypes:
            return "fp4"
        main = {d for d in dtypes if d in ("BF16", "F16", "F32")}
        if len(main) == 1:
            return {"BF16": "bf16", "F16": "fp16", "F32": "fp32"}[main.pop()]
        return "mixed" if main else "unknown"

    @classmethod
    def classify_checkpoint(cls, path: Path) -> Dict[str, Any]:
        """Return ``{"family", "family_label", "kind", "is_lora", "quantization", "variant", ...}``."""
        path = Path(path)
        try:
            st = path.stat()
        except OSError:
            return {"family": "unknown", "family_label": "Unknown", "kind": "missing", "is_lora": False, "quantization": "unknown"}
        key = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}"
        if key in cls._cache:
            return cls._cache[key]

        result: Dict[str, Any] = {"family": "unknown", "family_label": "Unknown", "kind": "unknown", "is_lora": False, "has_text_encoders": False, "has_vae": False,
                                  "quantization": "unknown", "variant": ""}
        name = path.name.lower()
        header = cls.read_safetensors_header(path) if path.suffix.lower() in (".safetensors", ".sft") else None

        if header:
            keys = [k for k in header.keys() if k != "__metadata__"]
            meta = header.get("__metadata__") or {}
            arch_meta = str(meta.get("modelspec.architecture", "")).lower()
            ks = set(keys)
            any_key = lambda *frags: any(all(f in k for f in frags) for k in keys)  # noqa: E731
            result["quantization"] = cls.detect_quantization(header, keys)
            result["tensor_count"] = len(keys)

            is_lora = any(k.endswith(".lora_down.weight") or ".lora_A." in k or k.endswith("lora_up.weight") or k.endswith(".lora_A.weight") for k in keys[:5000])
            result["is_lora"] = is_lora

            if is_lora:
                result["kind"] = "lora"
                fam_by_meta = {"xl": "sdxl", "z-image": "zimage", "qwen-image": "qwen_image", "wan": "wan", "minimax": "minimax_h3", "hunyuan": "hunyuan_video",
                               "flux-2": "flux2", "flux": "flux", "ltx": "ltx2", "stable-diffusion-v1": "sd15", "v3": "sd3"}
                for frag, fam in fam_by_meta.items():
                    if frag in arch_meta:
                        result["family"] = fam
                        break
                if result["family"] == "unknown":
                    if any_key("lora_te2") or any_key("lora_unet_input_blocks") and any_key("lora_te2"):
                        result["family"] = "sdxl"
                    elif any_key("double_blocks") or any_key("single_blocks"):
                        result["family"] = "flux"
                    elif any_key("lora_te_text_model"):
                        result["family"] = "sd15"
                    elif any_key("lora_unet_layers_") and any_key("cap_embedder"):
                        result["family"] = "zimage"
                    elif any_key("lora_unet_blocks_", "cross_attn"):
                        result["family"] = "wan"
                    elif any_key("lora_unet_transformer_blocks_", "img_mod") or any_key("img_mlp"):
                        result["family"] = "qwen_image"
                    # diffusers / ComfyUI-style keys (diffusion_model.<module>.lora_A / .alpha)
                    elif any_key("diffusion_model.layers.", "adaln_modulation") or any_key("diffusion_model.layers.", "adaLN_modulation"):
                        result["family"] = "zimage"
                    elif any_key("diffusion_model.blocks.", "cross_attn"):
                        result["family"] = "wan"
                    elif any_key("diffusion_model.blocks.", "qkv_proj"):
                        result["family"] = "minimax_h3"
                    elif any_key("diffusion_model.transformer_blocks.", "attn1") and any_key("audio") or any_key("diffusion_model.transformer_blocks.", "attn1.to_k"):
                        result["family"] = "ltx2"
                    elif any_key("diffusion_model.transformer_blocks.", "img_mod") or any_key("transformer.transformer_blocks.", "img_mod"):
                        result["family"] = "qwen_image"
            else:
                has_te2 = "conditioner.embedders.1.model.ln_final.weight" in ks or any_key("conditioner.embedders.1")
                has_te1 = any_key("conditioner.embedders.0") or any_key("cond_stage_model.transformer")
                has_vae = any_key("first_stage_model.") or any_key("vae.decoder") or "decoder.conv_in.weight" in ks
                result["has_vae"] = has_vae
                bundled_te = any_key("text_encoders.")
                if any_key("audio_patch_proj") and any_key("blocks.0.attn"):
                    result.update(family="minimax_h3", kind="transformer", variant=("ref2va" if "ref2va" in name else "fl2va") + (" pruned" if "pruned" in name else ""))
                elif any_key("audio_scale_shift_table") or "avtransformer3dmodel" in str(meta.get("config", "")).lower() or (any_key("model.diffusion_model.transformer_blocks.0") and any_key("vocoder")):
                    result.update(family="ltx2", kind="checkpoint" if any_key("vae.") else "transformer", has_vae=any_key("vae."), variant=str(meta.get("model_version", "")))
                elif any_key("cap_embedder") and any_key("layers.0.attention") or (any_key("cap_embedder") and any_key("layers.0.")):
                    result.update(family="zimage", kind="transformer", variant="turbo" if "turbo" in name else "base")
                elif any_key("transformer_blocks.0.img_mod") or (any_key("img_in") and any_key("txt_in") and any_key("transformer_blocks.0.attn.to_q")):
                    n_per_block = sum(1 for k in keys if k.startswith("transformer_blocks.0.") or k.startswith("model.diffusion_model.transformer_blocks.0."))
                    # Qwen-Image (2025): 32 tensors per block; Qwen-Image 2.1 (2026) fuses projections: 8 per block, different trainer contract
                    result.update(family="qwen_image" if n_per_block >= 16 else "qwen_image_2_1", kind="transformer",
                                  variant="edit" if "edit" in name else ("2512" if "2512" in name else ""))
                elif any_key("blocks.0.cross_attn.k.weight") and any_key("patch_embedding.weight"):
                    pe = header.get("patch_embedding.weight") or header.get("model.diffusion_model.patch_embedding.weight") or {}
                    shape = pe.get("shape", []) if isinstance(pe, dict) else []
                    dim = shape[0] if shape else 0
                    size = "1.3B" if dim and dim <= 1536 else ("5B" if dim and dim <= 3072 else "14B")
                    if len(shape) > 1 and shape[1] != 16:
                        # text-to-video takes 16 latent channels; I2V, Animate, SCAIL and the like take more and cannot stand in for it
                        size += f" image- or pose-conditioned ({shape[1]} input channels)"
                    variant = "wan2.2" if "wan2.2" in name or "wan2_2" in name else "wan2.1"
                    if "high_noise" in name:
                        variant += " high_noise"
                    elif "low_noise" in name:
                        variant += " low_noise"
                    result.update(family="wan", kind="transformer", size=size, variant=variant)
                elif any_key("double_blocks.0.img_attn.qkv.weight") or any_key("model.diffusion_model.double_blocks.0"):
                    n_double = len({k.split(".")[1] for k in keys if k.startswith("double_blocks.")})
                    fam = "flux2" if (n_double and n_double <= 8 and not any_key("guidance_in")) or "flux2" in name or "flux-2" in name else "flux"
                    result.update(family=fam, kind="checkpoint" if (bundled_te or any_key("vae.")) else "transformer", has_text_encoders=bundled_te,
                                  variant="schnell" if "schnell" in name else ("dev" if "dev" in name else ("klein" if "klein" in name else "")))
                    if bundled_te:
                        result["quantization"] = "all_in_one"
                elif any_key("double_blocks.0.img_attn_qkv") or any_key("double_blocks.0.img_attn_q"):
                    result.update(family="hunyuan_video", kind="transformer")
                elif any_key("joint_blocks.0") or any_key("model.diffusion_model.joint_blocks"):
                    result.update(family="sd3", kind="checkpoint", has_text_encoders=bundled_te)
                elif has_te2 or any_key("conditioner.embedders.1"):
                    result.update(family="sdxl", kind="checkpoint", has_text_encoders=True)
                elif any_key("model.diffusion_model.input_blocks.0.0.weight") or any_key("cond_stage_model.transformer"):
                    ctx = header.get("model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", {})
                    shape = ctx.get("shape", []) if isinstance(ctx, dict) else []
                    result.update(family="sd2" if (shape and shape[-1] == 1024) else "sd15", kind="checkpoint", has_text_encoders=has_te1)
                elif any_key("blocks.0.self_attn.q.weight") and any_key("head.modulation"):
                    result.update(family="video", kind="transformer")
                elif any_key("transformer_blocks.0.attn.to_q.weight") and any_key("time_text_embed"):
                    result.update(family="dit", kind="transformer")
                elif any_key("encoder.down.0") and any_key("decoder.up.0") and len(keys) < 400:
                    result["kind"] = "vae"
                elif (any_key("encoder.downsamples") and any_key("decoder.upsamples")) or any_key("encoder.down_blocks") and any_key("decoder.up_blocks") and len(keys) < 600:
                    result["kind"] = "vae"
                elif any_key("latents_mean") and any_key("decoder.") and any_key("encoder."):
                    result["kind"] = "vae"
                elif any_key("blocks.0.attn.k.weight") and (any_key("blocks.0.ffn") or any_key("token_embedding")) and not any_key("patch_embedding"):
                    result.update(kind="text_encoder", family="t5")  # ComfyUI-repackaged umt5-xxl encoder
                elif any_key("text_model.encoder.layers.0") and len(keys) < 800:
                    result["kind"] = "text_encoder"
                elif any_key("encoder.block.0.layer.0.SelfAttention"):
                    result.update(kind="text_encoder", family="t5")
                elif any_key("model.layers.0.self_attn.q_proj") or any_key("visual.blocks.0"):
                    result.update(kind="text_encoder", family="llm")
        else:
            size_gb = st.st_size / (1024 ** 3)
            if path.suffix.lower() in (".ckpt", ".pt", ".pth", ".bin"):
                result["kind"] = "checkpoint"
                if "xl" in name:
                    result["family"] = "sdxl"
                elif size_gb < 5.5:
                    result["family"] = "sd15"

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
    def find_checkpoints(cls, families: Optional[List[str]] = None, kinds: Optional[List[str]] = None, reject_quant: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """All base checkpoints across configured model roots, optionally filtered by family / quantisation."""
        from app.services.settings_service import SettingsService

        seen = set()
        found: List[Dict[str, Any]] = []
        for root in SettingsService.get_all_model_directories():
            for sub in ("checkpoints", "unet", "diffusion_models", "_downloads_loramaker", "."):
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
                    entry = {"name": f.name, "path": str(f.resolve()), "size_gb": round(f.stat().st_size / (1024 ** 3), 2), "folder": sub if sub != "." else "", **info}
                    entry["trainable"] = not (reject_quant and info.get("quantization") in reject_quant)
                    found.append(entry)

        def rank(item):
            n = item["name"].lower()
            base_hint = any(h in n for h in ("sd_xl_base", "v1-5-pruned", "flux1-dev", "sd3.5", "base", "_bf16", "_fp16"))
            return (0 if item.get("trainable", True) else 1, 0 if item.get("has_text_encoders") else 1, 0 if base_hint else 1, n)
        found.sort(key=rank)
        return found

    @classmethod
    def find_component(cls, spec: Dict[str, Any]) -> Optional[Path]:
        """Find an auxiliary model (clip_l, t5xxl, ae, qwen_3_4b, ...) by filename pattern inside standard folders, skipping rejected quantisations."""
        from app.services.settings_service import SettingsService

        patterns = [p.lower() for p in spec.get("patterns", [])]
        folders = list(spec.get("folders", [])) + ["_downloads_loramaker"]
        reject = set(spec.get("reject", []))
        candidates: List[Path] = []
        def matches(pattern: str, filename: str) -> bool:
            # a pattern that names a whole file is an exact match ("ae.safetensors" must not match "ace_1.5_vae.safetensors");
            # dots elsewhere ("qwen_2.5_vl_7b") are ordinary substrings
            return filename == pattern if pattern.endswith(".safetensors") else pattern in filename

        for root in SettingsService.get_all_model_directories():
            for folder in folders:
                d = root / folder
                if not d.is_dir():
                    continue
                for f in sorted(d.rglob("*.safetensors")):
                    n = f.name.lower()
                    if any(matches(p, n) for p in patterns):
                        candidates.append(f)
        # keep the pattern order (first pattern = preferred file), then reject quantised files the trainer cannot use
        def order(f: Path):
            n = f.name.lower()
            return next((i for i, p in enumerate(patterns) if matches(p, n)), 99)
        for f in sorted(candidates, key=order):
            if reject:
                q = cls.classify_checkpoint(f).get("quantization", "unknown")
                if q in reject or any(r in f.name.lower() for r in reject):
                    continue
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
    def candidates_for_architecture(cls, arch_id: str) -> List[Dict[str, Any]]:
        """Checkpoints of the right family, flagged ``trainable`` when their quantisation/size suits the architecture, preferred names first."""
        arch = get_architecture(arch_id)
        reject = arch.get("checkpoint_reject", [])
        prefer = [p.lower() for p in arch.get("checkpoint_prefer", [])]
        size = arch.get("checkpoint_size")
        out = []
        for cand in cls.find_checkpoints(families=arch["checkpoint_families"], reject_quant=reject):
            if size and cand.get("size") and cand["size"] != size:
                continue
            n = cand["name"].lower()
            if any(r in n for r in ("high_noise",)) and "dit_high_noise" in arch.get("components", {}):
                continue  # the high-noise expert is a companion, not the base
            cand["preferred"] = any(p in n for p in prefer)
            cand["trainable"] = bool(cand.get("trainable", True)) and not any(r in n for r in reject)
            out.append(cand)
        out.sort(key=lambda c: (0 if c["trainable"] else 1, 0 if c["preferred"] else 1, c["name"].lower()))
        return out

    @classmethod
    def resolve_base_for_architecture(cls, arch_id: str, preferred: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Pick a base model for an architecture: explicit path, else best trainable local match, else HF snapshot."""
        arch = get_architecture(arch_id)
        if preferred:
            p = Path(preferred)
            if p.is_file():
                info = cls.classify_checkpoint(p)
                info["trainable"] = info.get("quantization") not in set(arch.get("checkpoint_reject", []))
                return {"path": str(p.resolve()), "name": p.name, "source": "explicit", **info}
            if p.is_dir() and (p / "model_index.json").is_file():
                return {"path": str(p.resolve()), "name": p.name, "source": "diffusers_dir", "family": arch["family"], "kind": "diffusers", "trainable": True}
        for cand in cls.candidates_for_architecture(arch_id):
            if cand["trainable"]:
                return {"source": "scan", **cand}
        for repo in arch.get("hf_repos", []):
            snap = cls.find_diffusers_snapshot(repo)
            if snap and arch["family"] in ("sd15", "sd2", "sdxl"):
                return {"path": str(snap), "name": repo, "source": "hf_cache", "family": arch["family"], "kind": "diffusers", "trainable": True}
        return None

    @classmethod
    def architectures_for_checkpoint(cls, path: Path) -> List[str]:
        info = cls.classify_checkpoint(Path(path))
        return [a["id"] for a in ARCHITECTURES if info["family"] in a["checkpoint_families"]]
