"""Honest local LoRA training orchestration.

A completed job means a real trainer process (the built-in Diffusers/PEFT
worker or kohya sd-scripts) exited successfully and produced a verified
safetensors adapter.  Nothing here fabricates weights, loss values or a
successful completion.  Architectures without a verified local trainer get a
dataset export plus a hand-off manifest, clearly marked as *not executed*.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.architectures import ARCHITECTURES, get_architecture
from app.services.dataset_service import DatasetService, IMAGE_EXTS
from app.services.env_probe import EnvProbe
from app.services.model_registry import ModelRegistry
from app.services.musubi_service import MusubiService
from app.services.runtime_service import RuntimeService

logger = logging.getLogger(__name__)

BUILTIN_FAMILIES = {"sd15", "sd2", "sdxl"}
WORKER_PATH = Path(__file__).resolve().parent / "lora_trainer_worker.py"
ENGINE_BUILTIN = "Built-in Diffusers/PEFT"
ENGINE_KOHYA = "Kohya sd-scripts"
ENGINE_MUSUBI = "musubi-tuner"
EXECUTING_BACKENDS = ("builtin", "kohya", "musubi")
# metadata fragments accepted per family when verifying a trainer's output
FAMILY_ARCH_EXPECT = {"sdxl": ("xl",), "sd15": ("stable-diffusion-v1", "sd_v1"), "sd2": ("v2", "sd_v2"), "flux": ("flux",), "sd3": ("sd3", "v3", "stable-diffusion-3"),
                      "zimage": ("z-image",), "qwen_image": ("qwen-image",), "wan": ("wan",), "minimax_h3": ("minimax",), "hunyuan_video": ("hunyuan",)}


class TrainingService:
    _active_jobs: Dict[str, Dict[str, Any]] = {}
    _active_procs: Dict[str, Any] = {}
    _start_lock = threading.Lock()
    _preparing: set = set()

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _sha256(path: Path) -> str:
        p = Path(path)
        if not p.exists():
            return "not_found"
        if p.is_dir():
            idx = p / "model_index.json"
            return TrainingService._sha256(idx) if idx.is_file() else hashlib.sha256(str(p.resolve()).encode("utf-8")).hexdigest()
        digest = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def builtin_status(cls, wait: bool = True) -> Dict[str, Any]:
        mods = ("torch", "diffusers", "peft", "safetensors", "accelerate")
        missing = [m for m in mods if importlib.util.find_spec(m) is None]
        if missing:
            return {"available": False, "reason": f"Python packages missing in this environment: {', '.join(missing)} (pip install -r requirements.txt)"}
        probe = EnvProbe.check("built-in trainer", sys.executable, f"import {', '.join(mods)}; from diffusers import UNet2DConditionModel; from peft import LoraConfig; print('OK', torch.__version__)", wait=wait)
        if not probe["ok"]:
            pending = bool(probe.get("checking") or probe.get("timed_out"))
            return {"available": False, "checking": pending, "reason": probe["reason"] if pending else f"The built-in trainer's packages do not import: {probe['reason']}"}
        if not WORKER_PATH.is_file():
            return {"available": False, "reason": f"Worker script not found: {WORKER_PATH}"}
        from app.services.hardware_service import HardwareService

        hw = HardwareService.get_hardware_profile()
        note = "CUDA GPU" if hw["cuda_available"] else ("Apple MPS (slow)" if hw["backend"] == "mps" else "CPU only (very slow; 512px, small rank)")
        return {"available": True, "reason": f"Ready on {note}", "device": hw["device_name"], "families": sorted(BUILTIN_FAMILIES)}

    # ------------------------------------------------------------------ capabilities
    @classmethod
    def get_training_capabilities(cls, include_models: bool = True, wait: bool = True) -> Dict[str, Any]:
        """What can be trained here.  ``wait=False`` never blocks on environment checks: unfinished ones are flagged ``checking``."""
        from app.services.hardware_service import HardwareService

        hw = HardwareService.get_hardware_profile()
        builtin = cls.builtin_status(wait=wait)
        kohya = RuntimeService.kohya_status(wait=wait)
        musubi = RuntimeService.musubi_status(wait=wait)
        checking = {name for name, st in (("builtin", builtin), ("kohya", kohya), ("musubi", musubi)) if st.get("checking")}
        archs, unavailable = [], []

        for spec in ARCHITECTURES:
            backends = []
            all_models = ModelRegistry.candidates_for_architecture(spec["id"]) if include_models else []
            base_models = [m for m in all_models if m.get("trainable", True)]
            untrainable = [m for m in all_models if not m.get("trainable", True)]
            components: Dict[str, Any] = {}
            missing_components = []
            for cname, cspec in spec.get("components", {}).items():
                found = ModelRegistry.find_component(cspec)
                components[cname] = str(found) if found else None
                if not found:
                    missing_components.append(cname)
            has_base = bool(base_models)
            base_reason = (f"No trainable {spec['name']} weights found in your model folders"
                           + (f" ({len(untrainable)} file(s) skipped: {', '.join(sorted({m.get('quantization', '?') for m in untrainable}))} quantisation is rejected by the trainer; use bf16/fp16)." if untrainable else " (Settings → model folders)."))

            if "builtin" in spec["backends"]:
                ok = builtin["available"] and has_base
                reason = builtin["reason"] if builtin["available"] else builtin["reason"]
                if builtin["available"] and not has_base:
                    reason = f"No {spec['name']} checkpoint found in your model folders (Settings → model folders)."
                backends.append({"id": "builtin", "name": ENGINE_BUILTIN, "available": ok, "reason": reason})
            if "kohya" in spec["backends"]:
                script_ok = bool(kohya.get("available")) and (Path(kohya["root"]) / spec["kohya_script"]).is_file()
                ok = script_ok and has_base and not missing_components
                if not kohya.get("available"):
                    reason = kohya.get("reason", "kohya not available")
                elif not script_ok:
                    reason = f"{spec['kohya_script']} not found in {kohya['root']} (update sd-scripts / use the sd3 branch)."
                elif not has_base:
                    reason = base_reason
                elif missing_components:
                    reason = f"Missing companion models: {', '.join(missing_components)} (put them in clip/, text_encoders/ or vae/)."
                else:
                    reason = f"kohya ready ({Path(kohya['python']).name})"
                backends.append({"id": "kohya", "name": ENGINE_KOHYA, "available": ok, "reason": reason})
            if "musubi" in spec["backends"]:
                prefix = spec["musubi"]["prefix"]
                script_ok = bool(musubi.get("available")) and (Path(musubi["root"]) / "src" / "musubi_tuner" / f"{prefix}_train_network.py").is_file()
                ok = script_ok and has_base and not missing_components
                if not musubi.get("available"):
                    reason = musubi.get("reason", "musubi-tuner not available")
                elif not script_ok:
                    reason = f"{prefix}_train_network.py not found in {musubi['root']} (git pull musubi-tuner)."
                elif not has_base:
                    reason = base_reason
                elif missing_components:
                    reason = f"Missing companion models: {', '.join(missing_components)} (expected in text_encoders/, clip/ or vae/; fp8_scaled / nvfp4 files are skipped)."
                else:
                    reason = f"musubi-tuner ready ({Path(musubi['python']).name})"
                backends.append({"id": "musubi", "name": ENGINE_MUSUBI, "available": ok, "reason": reason})
            if "external" in spec["backends"]:
                backends.append({"id": "external", "name": "External trainer hand-off", "available": True, "executes": False,
                                 "reason": "No verified in-app trainer. The studio exports the dataset and writes a hand-off manifest for: " + ", ".join(spec.get("external_trainers", []))})

            for b in backends:
                b["checking"] = b["id"] in checking
            real = [b for b in backends if b["available"] and b.get("executes", True)]
            entry = {
                "id": spec["id"], "name": spec["name"], "family": spec["family"], "category": spec["category"], "is_turbo": spec["is_turbo"],
                "description": spec["description"], "resolution": spec["resolution"], "min_vram_gb": spec["min_vram_gb"],
                "defaults": {"rank": spec["default_rank"], "alpha": spec["default_alpha"], "learning_rate": spec["default_lr"], "epochs": spec["default_epochs"]},
                "backends": backends,
                "available": bool(real),
                "checking": not real and any(b["checking"] for b in backends),
                "recommended_backend": real[0]["id"] if real else ("external" if any(b["id"] == "external" for b in backends) else None),
                "base_models": [{"name": m["name"], "path": m["path"], "size_gb": m["size_gb"], "kind": m["kind"], "has_text_encoders": m.get("has_text_encoders", False),
                                 "quantization": m.get("quantization"), "variant": m.get("variant", ""), "preferred": m.get("preferred", False)} for m in base_models],
                "untrainable_models": [{"name": m["name"], "quantization": m.get("quantization")} for m in untrainable],
                "components": components,
                "musubi": MusubiService.describe(spec) if "musubi" in spec["backends"] else None,
                "missing_requirements": [b["reason"] for b in backends if not b["available"]],
                "hardware_ok": hw["total_vram_gb"] >= spec["min_vram_gb"] or not hw["cuda_available"],
            }
            archs.append(entry)
            if not entry["available"]:
                unavailable.append({"id": spec["id"], "available": False, "reason": "; ".join(entry["missing_requirements"]) or "no executable backend"})

        return {
            "success": True,
            "checking": bool(checking),
            "cuda_available": hw["cuda_available"],
            "backend": hw["backend"],
            "device": hw["device_name"],
            "vram_gb": hw["total_vram_gb"],
            "tier_name": hw["tier_name"],
            "builtin": builtin,
            "kohya": kohya,
            "musubi": musubi,
            "architectures": archs,
            "unavailable_architectures": unavailable,
        }

    # ------------------------------------------------------------------ backend resolution
    @classmethod
    def _resolve_backend(cls, base_model: str, backend: str = "auto", base_checkpoint: Optional[str] = None) -> Dict[str, Any]:
        spec = get_architecture(base_model)
        base = ModelRegistry.resolve_base_for_architecture(base_model, base_checkpoint)
        if base_checkpoint and (not base or base.get("source") not in ("explicit", "diffusers_dir")):
            raise ValueError(f"Base checkpoint '{base_checkpoint}' was not found.")
        if base and base.get("family") not in (None, "unknown") and base["family"] not in spec["checkpoint_families"]:
            raise ValueError(f"'{base['name']}' is a {base.get('family_label', base['family'])} checkpoint and cannot train a {spec['name']} LoRA.")
        if base and base.get("trainable") is False:
            raise ValueError(f"'{base['name']}' is stored as {base.get('quantization')} which {spec['name']}'s trainer rejects; use a bf16/fp16 file "
                             f"(e.g. {', '.join(spec.get('checkpoint_prefer', [])[:2]) or 'the original weights'}).")
        if base and spec.get("checkpoint_size") and base.get("size") and base["size"] != spec["checkpoint_size"]:
            raise ValueError(f"'{base['name']}' is a {base['size']} model; {spec['name']} needs the {spec['checkpoint_size']} weights.")

        wanted = [backend] if backend != "auto" else spec["backends"]
        errors = []
        for b in wanted:
            if b not in spec["backends"]:
                errors.append(f"{b}: not supported for {spec['name']}")
                continue
            if b == "builtin":
                st = cls.builtin_status()
                if not st["available"]:
                    errors.append(f"builtin: {st['reason']}")
                    continue
                if not base:
                    errors.append(f"builtin: no {spec['name']} checkpoint found in configured model folders")
                    continue
                return {"backend": "builtin", "engine": ENGINE_BUILTIN, "spec": spec, "checkpoint": Path(base["path"]), "checkpoint_info": base,
                        "python": sys.executable, "script": WORKER_PATH, "cwd": str(WORKER_PATH.parent.parent.parent), "components": {}}
            if b == "kohya":
                st = RuntimeService.kohya_status()
                if not st.get("available"):
                    errors.append(f"kohya: {st.get('reason')}")
                    continue
                script = Path(st["root"]) / spec["kohya_script"]
                if not script.is_file():
                    errors.append(f"kohya: {spec['kohya_script']} missing in {st['root']}")
                    continue
                if not base:
                    errors.append(f"kohya: no {spec['name']} base weights found in configured model folders")
                    continue
                comps = {}
                missing = []
                for cname, cspec in spec.get("components", {}).items():
                    found = ModelRegistry.find_component(cspec)
                    if found:
                        comps[cname] = found
                    else:
                        missing.append(cname)
                if missing:
                    errors.append(f"kohya: missing companion models {', '.join(missing)}")
                    continue
                return {"backend": "kohya", "engine": ENGINE_KOHYA, "spec": spec, "checkpoint": Path(base["path"]), "checkpoint_info": base,
                        "python": st["python"], "script": script, "cwd": st["root"], "components": comps}
            if b == "musubi":
                st = RuntimeService.musubi_status()
                if not st.get("available"):
                    errors.append(f"musubi: {st.get('reason')}")
                    continue
                script = Path(st["root"]) / "src" / "musubi_tuner" / f"{spec['musubi']['prefix']}_train_network.py"
                if not script.is_file():
                    errors.append(f"musubi: {script.name} missing in {st['root']}")
                    continue
                if not base:
                    errors.append(f"musubi: no trainable {spec['name']} weights found in configured model folders (bf16/fp16 required)")
                    continue
                comps = {}
                missing = []
                for cname, cspec in spec.get("components", {}).items():
                    found = ModelRegistry.find_component(cspec)
                    if found:
                        comps[cname] = found
                    else:
                        missing.append(cname)
                if missing:
                    errors.append(f"musubi: missing companion models {', '.join(missing)}")
                    continue
                return {"backend": "musubi", "engine": ENGINE_MUSUBI, "spec": spec, "checkpoint": Path(base["path"]), "checkpoint_info": base,
                        "python": st["python"], "script": script, "cwd": st["root"], "components": comps}
            if b == "external":
                return {"backend": "external", "engine": "external", "spec": spec, "checkpoint": Path(base["path"]) if base else None, "checkpoint_info": base, "components": {}}
        raise ValueError("Cannot start real training: " + "; ".join(errors))

    # ------------------------------------------------------------------ command
    @classmethod
    def _command(cls, backend: Dict[str, Any], image_dir: Path, output_dir: Path, output_name: str, cfg: Dict[str, Any]) -> List[str]:
        spec = backend["spec"]
        res = int(cfg["resolution"])
        if backend["backend"] == "builtin":
            cmd = [
                backend["python"], str(backend["script"]),
                f"--pretrained_model_name_or_path={backend['checkpoint']}",
                f"--train_data_dir={image_dir}", f"--output_dir={output_dir}", f"--output_name={output_name}",
                "--caption_extension=.txt", f"--resolution={res}",
                f"--network_dim={cfg['lora_rank']}", f"--network_alpha={cfg['lora_alpha']}", f"--network_targets={cfg['network_targets']}",
                f"--learning_rate={cfg['learning_rate']}", f"--max_train_epochs={cfg['epochs']}", f"--train_batch_size={cfg['batch_size']}",
                f"--gradient_accumulation_steps={cfg['gradient_accumulation']}", f"--mixed_precision={cfg['mixed_precision']}",
                f"--optimizer_type={cfg['optimizer']}", f"--lr_scheduler={cfg['lr_scheduler']}", f"--lr_warmup_steps={cfg['lr_warmup_steps']}",
                f"--noise_offset={cfg['noise_offset']}", f"--min_snr_gamma={cfg['min_snr_gamma']}", f"--caption_dropout={cfg['caption_dropout']}",
                f"--seed={cfg['seed']}", f"--save_every_n_epochs={cfg['save_every_n_epochs']}", f"--max_train_steps={cfg['max_train_steps']}",
                f"--metadata_json={json.dumps({'ss_trigger_token': cfg.get('trigger_token', ''), 'ss_project': cfg.get('project_name', '')})}",
            ]
            if cfg["gradient_checkpointing"]:
                cmd.append("--gradient_checkpointing")
            if cfg["train_text_encoder"]:
                cmd.append("--train_text_encoder")
            if cfg["shuffle_tags"]:
                cmd.append("--shuffle_tags")
            if cfg["flip_aug"]:
                cmd.append("--flip_aug")
            if cfg.get("vae_path"):
                cmd.append(f"--vae_path={cfg['vae_path']}")
            return cmd

        # kohya sd-scripts
        from app.services.hardware_service import HardwareService
        from app.services.training_presets import run_length_flag

        hw = HardwareService.get_hardware_profile()
        mp = cfg["mixed_precision"]
        if mp == "auto":
            mp = "bf16" if hw.get("supports_bf16") else "fp16"
        opt = cfg["optimizer"]
        if opt == "auto":
            opt = "AdamW8bit"
        opt_map = {"adamw": "AdamW", "adamw8bit": "AdamW8bit", "prodigy": "Prodigy", "adafactor": "Adafactor"}
        opt = opt_map.get(opt.lower(), opt)
        cmd = [
            backend["python"], str(backend["script"]),
            f"--pretrained_model_name_or_path={backend['checkpoint']}",
            f"--train_data_dir={image_dir}", f"--output_dir={output_dir}", f"--output_name={output_name}",
            "--caption_extension=.txt", f"--resolution={res},{res}", "--enable_bucket", f"--min_bucket_reso={max(256, res // 2)}", f"--max_bucket_reso={res * 2}", "--bucket_reso_steps=64",
            f"--network_dim={cfg['lora_rank']}", f"--network_alpha={cfg['lora_alpha']}", f"--network_module={spec['kohya_network_module']}",
            f"--learning_rate={cfg['learning_rate']}", f"--optimizer_type={opt}", f"--lr_scheduler={cfg['lr_scheduler']}", f"--lr_warmup_steps={cfg['lr_warmup_steps']}",
            f"--mixed_precision={mp}", f"--save_precision={mp if mp != 'no' else 'fp16'}", "--save_model_as=safetensors",
            run_length_flag(cfg), f"--train_batch_size={cfg['batch_size']}", f"--gradient_accumulation_steps={cfg['gradient_accumulation']}",
            "--max_data_loader_n_workers=0", f"--seed={cfg['seed']}", "--sdpa", "--cache_latents",
            f"--noise_offset={cfg['noise_offset']}", f"--min_snr_gamma={cfg['min_snr_gamma']}", f"--caption_dropout_rate={cfg['caption_dropout']}",
        ]
        if cfg["gradient_checkpointing"]:
            cmd.append("--gradient_checkpointing")
        if not cfg["train_text_encoder"]:
            cmd.append("--network_train_unet_only")
        if cfg["shuffle_tags"]:
            cmd += ["--shuffle_caption", "--keep_tokens=1"]
        if cfg["flip_aug"]:
            cmd.append("--flip_aug")
        if cfg["save_every_n_epochs"]:
            cmd.append(f"--save_every_n_epochs={cfg['save_every_n_epochs']}")
        if cfg.get("vae_path"):
            cmd.append(f"--vae={cfg['vae_path']}")
        fam = spec["family"]
        if fam == "flux":
            comps = backend["components"]
            cmd += [f"--clip_l={comps['clip_l']}", f"--t5xxl={comps['t5xxl']}", f"--ae={comps['ae']}",
                    "--cache_text_encoder_outputs", "--cache_text_encoder_outputs_to_disk", "--cache_latents_to_disk",
                    "--timestep_sampling=shift", "--discrete_flow_shift=3.1582", "--model_prediction_type=raw", "--guidance_scale=1.0", "--loss_type=l2", "--fp8_base"]
            vram = hw.get("total_vram_gb", 0)
            if vram and vram < 23:
                cmd.append(f"--blocks_to_swap={18 if vram >= 16 else 28}")
                if cfg["gradient_checkpointing"]:
                    cmd.append("--block_swap_h2d_only")  # faster one-way block streaming; needs gradient checkpointing
            else:
                cmd.append("--highvram")
        elif fam == "sd3":
            comps = backend["components"]
            cmd += [f"--clip_l={comps['clip_l']}", f"--clip_g={comps['clip_g']}", f"--t5xxl={comps['t5xxl']}", "--cache_text_encoder_outputs", "--cache_text_encoder_outputs_to_disk", "--fp8_base"]
        elif fam == "sdxl":
            cmd.append("--no_half_vae")
        return cmd

    # ------------------------------------------------------------------ manifests
    @classmethod
    def write_run_manifest(cls, project_dir: str, base_model: str, cfg: Dict[str, Any], backend: Optional[Dict[str, Any]] = None) -> str:
        p = Path(project_dir)
        meta = DatasetService.load_project_meta(project_dir) or {}
        output = p / "Training" / "output"
        output.mkdir(parents=True, exist_ok=True)
        spec = get_architecture(base_model)
        manifest = {
            "format": "lora-maker-run-manifest-v2",
            "base_model": base_model,
            "architecture": spec["name"],
            "backend": backend["backend"] if backend else None,
            "engine": backend["engine"] if backend else None,
            "base_checkpoint": str(backend["checkpoint"]) if backend and backend.get("checkpoint") else None,
            "trainer_supported": bool(backend and backend["backend"] in EXECUTING_BACKENDS),
            "dataset_dir": str((p / "Training" / "img").resolve()),
            "output_dir": str(output.resolve()),
            "output_name": cfg.get("output_name") or f"{DatasetService.clean_token(meta.get('character_name', 'subject'))}_{base_model}_lora",
            "trigger_token": meta.get("trigger_token"),
            **{k: v for k, v in cfg.items() if k not in ("output_name",)},
        }
        path = p / "Training" / "training_run_manifest.json"
        path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        return str(path.resolve())

    @classmethod
    def write_external_handoff(cls, project_dir: str, base_model: str, cfg: Dict[str, Any], dataset: Dict[str, Any]) -> str:
        spec = get_architecture(base_model)
        p = Path(project_dir)
        meta = DatasetService.load_project_meta(project_dir) or {}
        trigger = meta.get("trigger_token", "")
        lines = [
            f"# External trainer hand-off — {spec['name']}",
            "",
            "This architecture has **no verified in-app trainer**. Nothing was trained. The dataset below is ready for one of these trainers:",
            "",
            *[f"- {t}" for t in spec.get("external_trainers", [])],
            "",
            "## Prepared dataset",
            f"- kohya-style folder (images + .txt captions, {dataset.get('exported_frames')} images, {dataset.get('repeats')} repeats): `{dataset.get('destination_dir')}`",
            f"- imagefolder / metadata.jsonl copy: `{(p / 'Assets' / 'ComfyUI_Dataset').resolve()}`",
            f"- trigger token: `{trigger}`",
            f"- suggested settings: rank {cfg['lora_rank']}, alpha {cfg['lora_alpha']}, lr {cfg['learning_rate']}, epochs {cfg['epochs']}, resolution {cfg['resolution']}",
            "",
            "## musubi-tuner example (Wan / HunyuanVideo / Qwen-Image)",
            "```toml",
            "[general]",
            f"resolution = [{cfg['resolution']}, {cfg['resolution']}]",
            "caption_extension = \".txt\"",
            "batch_size = 1",
            "enable_bucket = true",
            "bucket_no_upscale = false",
            "",
            "[[datasets]]",
            f"image_directory = \"{dataset.get('destination_dir')}\"".replace("\\", "/"),
            f"num_repeats = {dataset.get('repeats')}",
            "```",
            "",
            "When the external trainer finishes, copy the resulting `.safetensors` into `Training/output/` of this project and the Evaluation tab will list it (it will be marked as *external provenance*).",
        ]
        path = p / "Training" / "EXTERNAL_TRAINER_HANDOFF.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path.resolve())

    # ------------------------------------------------------------------ verification
    @staticmethod
    def check_trained(model: Path) -> int:
        """Number of LoRA modules that learned something.  Up matrices start at zero and only gradient descent changes them."""
        import torch
        from safetensors import safe_open

        trained = 0
        with safe_open(str(model), framework="pt", device="cpu") as f:
            ups = [k for k in f.keys() if k.endswith(".lora_up.weight") or ".lora_B." in k]
            for k in ups:
                t = f.get_tensor(k)
                if not torch.isfinite(t).all():
                    raise RuntimeError(f"The LoRA contains NaN or infinite weights ({k}). Lower the learning rate.")
                trained += bool(t.any())
        if trained < max(1, len(ups) // 2):
            raise RuntimeError(f"The LoRA was not trained: only {trained} of {len(ups)} modules differ from their zero start.")
        return trained

    @classmethod
    def verify_artifact(cls, model: Path, base_model: str) -> Dict[str, Any]:
        if not model.is_file() or model.stat().st_size < 256 * 1024:
            raise RuntimeError("Trainer did not produce a substantial safetensors LoRA.")
        from safetensors import safe_open

        with safe_open(str(model), framework="pt", device="cpu") as f:
            keys, metadata = list(f.keys()), (f.metadata() or {})
        pairs = sum(1 for k in keys if k.endswith(".lora_down.weight") or ".lora_A." in k)
        if pairs < 4:
            raise RuntimeError("Output lacks LoRA tensor pairs.")
        spec = get_architecture(base_model)
        arch = (metadata.get("modelspec.architecture", "") + " " + metadata.get("ss_base_model_version", "")).lower()
        fam = spec["family"]
        expect = FAMILY_ARCH_EXPECT.get(fam, ())
        if expect and arch and not any(e in arch for e in expect):
            raise RuntimeError(f"Output metadata '{arch.strip()}' does not match {spec['name']}.")
        return {"tensor_count": len(keys), "adapter_pairs": pairs, "trained_modules": cls.check_trained(model), "architecture": metadata.get("modelspec.architecture", ""), "metadata_keys": len(metadata)}

    # ------------------------------------------------------------------ start
    @staticmethod
    def _failure_reason(lines: List[str]) -> str:
        """The trainer's own error.  ``accelerate launch`` adds a second traceback about the exit code, which says nothing."""
        wrapper = ("calledprocesserror", "traceback (most recent call last)")
        errors = [l for l in lines if any(k in l.lower() for k in ("error", "exception", "failed", "out of memory")) and not any(w in l.lower() for w in wrapper)]
        return errors[-1] if errors else (lines[-1] if lines else "")

    @staticmethod
    def _drop_unsupported_options(backend: str, spec: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
        """Switch off options the chosen trainer cannot apply and return their names, so the log and manifest state what really ran."""
        off: Dict[str, Any] = {}
        if backend == "kohya" and spec["family"] in ("flux", "sd3"):
            # these runs cache text-encoder outputs; sd-scripts aborts when captions are also varied per step
            off = {"shuffle_tags": False, "caption_dropout": 0.0}
        elif backend == "musubi":
            # musubi-tuner trains the transformer only, from pre-cached latents and captions
            off = {"shuffle_tags": False, "caption_dropout": 0.0, "flip_aug": False, "noise_offset": 0.0, "min_snr_gamma": 0.0, "train_text_encoder": False}
        dropped = [name for name, neutral in off.items() if cfg.get(name) and cfg[name] != neutral]
        cfg.update({name: off[name] for name in dropped})
        return dropped

    @classmethod
    def start_training_pipeline(cls, project_dir: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Validate, export the dataset and launch the trainer.  One start per project at a time (see ``_start`` for the options)."""
        key = str(Path(project_dir).resolve())
        with cls._start_lock:
            if key in cls._preparing or (cls._active_jobs.get(key) or {}).get("status") == "running":
                raise ValueError("A training run is already in progress for this project. Stop it first.")
            if kwargs.get("execution_mode", "real_gpu") == "real_gpu":
                busy = [k for k, j in cls._active_jobs.items() if k != key and j.get("status") == "running" and j.get("execution_mode") == "real_gpu"]
                if busy or cls._preparing:
                    raise ValueError(f"Another project is training ({Path(busy[0]).name if busy else 'starting'}). One run at a time shares the graphics card; stop it or wait.")
            cls._preparing.add(key)
        try:
            return cls._start(project_dir, *args, **kwargs)
        finally:
            with cls._start_lock:
                cls._preparing.discard(key)

    @classmethod
    def _start(cls, project_dir: str, base_model: str = "sdxl-1.0", lora_rank: int = 16, lora_alpha: int = 16, epochs: int = 10, repeats: int = 10,
                                batch_size: int = 1, learning_rate: float = 1e-4, execution_mode: str = "real_gpu", framing_mode: str = "bucket",
                                backend: str = "auto", base_checkpoint: Optional[str] = None, resolution: Optional[int] = None, mixed_precision: str = "auto",
                                optimizer: str = "auto", train_text_encoder: bool = False, gradient_checkpointing: bool = True, gradient_accumulation: int = 1,
                                noise_offset: float = 0.0, min_snr_gamma: float = 0.0, caption_dropout: float = 0.0, shuffle_tags: bool = False, flip_aug: bool = False,
                                max_train_steps: int = 0, save_every_n_epochs: int = 0, network_targets: str = "attn+ff", seed: int = 42, lr_scheduler: str = "cosine",
                                lr_warmup_steps: int = 0, output_name: Optional[str] = None, vae_path: Optional[str] = None, class_token: str = "") -> Dict[str, Any]:
        if execution_mode not in {"real_gpu", "validate_only", "dry_run"}:
            raise ValueError("execution_mode must be 'real_gpu', 'validate_only' or 'dry_run' (alias of validate_only)")
        if min(lora_rank, lora_alpha, epochs, repeats, batch_size) < 1 or learning_rate <= 0:
            raise ValueError("training parameters must be positive")
        if execution_mode == "real_gpu":
            try:  # a test image rendered earlier keeps its model on the graphics card
                from app.services.evaluation_service import EvaluationService

                EvaluationService.unload_pipeline()
            except Exception:
                pass
        p = Path(project_dir).resolve()
        if not p.exists():
            raise ValueError(f"Project directory '{project_dir}' does not exist. Select an existing project or create a new one.")
        key = str(p)

        spec = get_architecture(base_model)
        meta = DatasetService.load_project_meta(str(p)) or {}
        resolution = int(resolution or meta.get("base_resolution") or spec["resolution"])

        dataset = DatasetService.get_project_dataset(str(p), include_dims=False)
        if dataset["total_count"] == 0:
            raise ValueError(f"Project '{p.name}' has no images in Keyframes_Out. Real training requires at least two valid, fully captioned keyframes.")
        if dataset["total_count"] < 2:
            raise ValueError(f"Project '{p.name}' only has {dataset['total_count']} keyframe. Real training requires at least two valid, fully captioned keyframes.")
        if dataset["captioned_count"] < dataset["total_count"]:
            missing = dataset["total_count"] - dataset["captioned_count"]
            raise ValueError(f"Project '{p.name}' has {missing} uncaptioned keyframe(s) out of {dataset['total_count']}. Real training requires at least two valid, fully captioned keyframes.")
        from PIL import Image

        valid = 0
        for image in (p / "Keyframes_Out").iterdir():
            if image.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                with Image.open(image) as opened:
                    opened.verify()
                valid += 1
            except Exception:
                continue
        if valid < 2:
            raise ValueError("Corrupted or unreadable images detected. Real training requires at least two valid, fully captioned keyframes.")

        resolved = cls._resolve_backend(base_model, backend, base_checkpoint)
        exported = DatasetService.export_for_kohya(str(p), repeats=repeats, class_token=class_token, target_resolution=resolution, framing_mode=framing_mode)
        if exported["exported_frames"] < 2:
            raise ValueError("Dataset export did not produce two usable image/caption pairs.")

        name = DatasetService.clean_token(output_name or f"{meta.get('character_name', 'subject')}_{base_model}_lora", fallback="lora")
        output_dir = p / "Training" / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / f"{name}.safetensors"
        cfg = {
            "output_name": name, "lora_rank": lora_rank, "lora_alpha": lora_alpha, "epochs": epochs, "repeats": repeats, "batch_size": batch_size,
            "learning_rate": learning_rate, "resolution": resolution, "framing_mode": framing_mode, "mixed_precision": mixed_precision, "optimizer": optimizer,
            "train_text_encoder": train_text_encoder, "gradient_checkpointing": gradient_checkpointing, "gradient_accumulation": max(1, gradient_accumulation),
            "noise_offset": noise_offset, "min_snr_gamma": min_snr_gamma, "caption_dropout": caption_dropout, "shuffle_tags": shuffle_tags, "flip_aug": flip_aug,
            "max_train_steps": max(0, max_train_steps), "save_every_n_epochs": max(0, save_every_n_epochs), "network_targets": network_targets, "seed": seed,
            "lr_scheduler": lr_scheduler, "lr_warmup_steps": max(0, lr_warmup_steps), "vae_path": vae_path or "", "trigger_token": meta.get("trigger_token", ""),
            "project_name": meta.get("project_name", p.name), "dataset_images": exported["exported_frames"], "estimated_steps": exported["total_steps_estimate"] * epochs // max(1, batch_size * max(1, gradient_accumulation)),
        }
        dropped = cls._drop_unsupported_options(resolved["backend"], spec, cfg)
        manifest = cls.write_run_manifest(str(p), base_model, cfg, resolved)

        if resolved["backend"] == "external":
            DatasetService.export_for_comfyui(str(p))
            handoff = cls.write_external_handoff(str(p), base_model, cfg, exported)
            cls._active_jobs[key] = {"status": "handoff", "execution_mode": "handoff", "base_model": base_model, "backend": "external", "progress_percent": 100.0,
                                     "current_step": 0, "total_steps": 0, "current_loss": None, "loss_history": [],
                                     "log": [f"{spec['name']} has no verified in-app trainer. Dataset exported and hand-off written to {handoff}."]}
            return {"status": "handoff", "execution_mode": "handoff", "project_dir": key, "base_model": base_model, "backend": "external",
                    "dataset": exported, "handoff_file": handoff, "run_manifest": manifest,
                    "message": f"No verified local trainer for {spec['name']}. Dataset is ready; see the hand-off file for external trainer instructions."}

        if resolved["backend"] == "musubi":
            from app.services.hardware_service import HardwareService

            concept_dir = Path(exported["destination_dir"])
            dataset_toml = MusubiService.write_dataset_toml(str(p), spec, concept_dir, repeats, resolution, clips_dir=p / "Training" / "clips")
            steps = MusubiService.build_steps(resolved["cwd"], resolved["python"], spec, resolved["checkpoint"], resolved["components"], dataset_toml, output_dir, name, cfg,
                                              HardwareService.get_hardware_profile())
            cfg["musubi_dataset_toml"] = str(dataset_toml["toml"])
            cfg["musubi_video_clips"] = dataset_toml["videos"]
            command = steps[-1]["command"]
        else:
            command = cls._command(resolved, p / "Training" / "img", output_dir, name, cfg)
            steps = [{"name": "training", "command": command, "cwd": resolved["cwd"]}]
        command_file = p / "Training" / "real_training_command.json"
        command_file.write_text(json.dumps({"command": command, "steps": steps, "cwd": resolved["cwd"], "backend": resolved["backend"], "generated_at": time.time()}, indent=2, default=str), encoding="utf-8")

        job = cls._active_jobs[key] = {
            "status": "running", "execution_mode": "validate_only" if execution_mode != "real_gpu" else "real_gpu",
            "base_model": base_model, "backend": resolved["backend"], "engine": resolved["engine"],
            "trainer_script": str(resolved["script"]), "base_checkpoint": str(resolved["checkpoint"]), "target_model_file": str(target),
            "command_file": str(command_file), "run_manifest": manifest, "progress_percent": 0.0, "current_step": 0, "total_steps": cfg["estimated_steps"],
            "current_loss": None, "loss_history": [], "started_at": time.time(), "elapsed_seconds": 0.0, "phase": "starting",
            "log": [f"Preflight passed: {resolved['engine']} | base {Path(str(resolved['checkpoint'])).name} | {exported['exported_frames']} images × {repeats} repeats | buckets {exported['buckets']}"],
        }
        if dropped:
            job["log"].append(f"Switched off for this run, {resolved['engine']} cannot apply them to {spec['name']}: {', '.join(dropped)}.")
        if execution_mode != "real_gpu":
            job.update({"status": "validated", "progress_percent": 100.0, "phase": "validated"})
            job["log"].append("Validation complete; no model weights were created.")
            return {"status": "validated", "execution_mode": "validate_only", "project_dir": key, "base_model": base_model, "backend": resolved["backend"],
                    "engine": resolved["engine"], "run_manifest": manifest, "training_command": str(command_file), "target_output": str(target), "dataset": exported}

        job["steps"] = [s["name"] for s in steps]
        threading.Thread(target=cls._run_worker, args=(key, p, job, steps, resolved, target, command_file, cfg, base_model), daemon=True, name=f"train-{p.name}").start()
        return {"status": "started", "execution_mode": "real_gpu", "project_dir": key, "base_model": base_model, "backend": resolved["backend"], "engine": resolved["engine"],
                "run_manifest": manifest, "training_command": str(command_file), "target_output": str(target), "dataset": exported}

    # ------------------------------------------------------------------ worker thread
    @staticmethod
    def _stream(pipe):
        """Yield stdout lines split on both \\n and \\r so tqdm progress bars arrive as lines."""
        buf = ""
        raw = getattr(pipe, "buffer", None)
        if raw is not None and hasattr(raw, "read1"):
            # read(n) on a text pipe waits until n characters arrived, so a trainer printing one short line per step showed up in bursts
            import codecs
            dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

            def read() -> str:
                while True:
                    data = raw.read1(8192)
                    if not data:
                        return dec.decode(b"", final=True)
                    text = dec.decode(data)
                    if text:
                        return text
        else:
            def read() -> str:
                return pipe.read(256)
        while True:
            chunk = read()
            if not chunk:
                if buf.strip():
                    yield buf.strip()
                break
            buf += chunk
            while "\r" in buf or "\n" in buf:
                ir, inl = buf.find("\r"), buf.find("\n")
                idx = ir if (ir != -1 and (inl == -1 or ir < inl)) else inl
                line, buf = buf[:idx].strip(), buf[idx + 1:]
                if line:
                    yield line

    @classmethod
    def _run_worker(cls, key: str, p: Path, job: Dict[str, Any], steps: List[Dict[str, Any]], resolved: Dict[str, Any], target: Path, command_file: Path, cfg: Dict[str, Any], base_model: str) -> None:
        """Run every step (cache latents / cache text encoder / train, or just train) as a subprocess and stream its output into the job."""
        started = time.time()
        all_lines: List[str] = []
        result_summary: Optional[Dict[str, Any]] = None
        try:
            env = os.environ.copy()
            env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "TF_ENABLE_ONEDNN_OPTS": "0", "PYTHONUNBUFFERED": "1", "TQDM_MININTERVAL": "1"})
            if resolved["backend"] == "builtin":
                env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
            step_re = re.compile(r"(\d+)/(\d+).*?(?:avr_loss|loss)[=:\s]+([0-9.]+)", re.I)
            plan_re = re.compile(r"PLAN total_steps=(\d+)")
            cache_re = re.compile(r"CACHE (\d+)/(\d+)")
            extra_re = {"lr": re.compile(r"\blr=([0-9.e+-]+)"), "t": re.compile(r"\bt=([0-9.]+)"), "gn": re.compile(r"\bgn=([0-9.e+-]+)")}
            train_started = started

            for idx, step in enumerate(steps):
                if job.get("status") == "stopped":
                    return
                job["phase"] = step["name"] if step["name"] != "training" else "loading"
                job["step_index"] = idx
                job["log"].append(f"--- step {idx + 1}/{len(steps)}: {step['name']} ---")
                proc = subprocess.Popen(step["command"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=step.get("cwd") or resolved["cwd"], env=env)
                cls._active_procs[key] = proc
                job["pid"] = proc.pid
                if job.get("status") == "stopped":  # Stop was pressed while this step was being launched
                    cls._kill_process_tree(proc)
                    return
                is_train = step["name"] == "training"
                if is_train:
                    train_started = time.time()
                for line in cls._stream(proc.stdout):
                    all_lines.append(line)
                    job["elapsed_seconds"] = round(time.time() - started, 1)
                    if line.startswith("TRAINER_RESULT "):
                        try:
                            result_summary = json.loads(line[len("TRAINER_RESULT "):])
                        except Exception:
                            pass
                        continue
                    if line.startswith("LAYERS "):  # how far each part of the network has moved, from the built-in trainer
                        try:
                            snap = json.loads(line[len("LAYERS "):])
                            if snap.get("names"):
                                job["layer_names"] = snap["names"]
                            job.setdefault("layer_history", []).append({"step": int(snap["step"]), "norms": snap["norms"]})
                            if len(job["layer_history"]) > 240:
                                job["layer_history"] = job["layer_history"][::2]
                        except Exception:
                            pass
                        continue
                    if is_train:
                        m_plan = plan_re.search(line)
                        if m_plan:
                            job["total_steps"] = int(m_plan.group(1))
                            job["phase"] = "training"
                        if cache_re.search(line):
                            job["phase"] = "caching latents"
                        m = step_re.search(line)
                        if m and "CACHE" not in line:
                            try:
                                st_, total, loss = int(m.group(1)), int(m.group(2)), float(m.group(3))
                            except ValueError:  # "loss=..." in a progress bar is not a number
                                total = 0
                            if total > 0:
                                job.update({"current_step": st_, "total_steps": total, "current_loss": loss, "progress_percent": round(100 * st_ / max(total, 1), 1), "phase": "training"})
                                point = {"step": st_, "loss": loss}
                                for name, rx in extra_re.items():  # the built-in trainer also reports learning rate, noise level and gradient size
                                    mx = rx.search(line)
                                    if mx:
                                        try:
                                            point[name] = float(mx.group(1))
                                        except ValueError:
                                            pass
                                job["loss_history"].append(point)
                                if len(job["loss_history"]) > 5000:
                                    job["loss_history"] = job["loss_history"][::2]
                                if st_ > 0:
                                    job["eta_seconds"] = round(max(0, (total - st_) * (time.time() - train_started) / st_), 0)
                    if len(line) < 600:
                        job["log"].append(line)
                        if len(job["log"]) > 400:
                            job["log"] = job["log"][-400:]
                proc.wait()
                if proc.returncode != 0:
                    if job.get("status") == "stopped":
                        return
                    detail = cls._failure_reason(all_lines) or f"Exited with code {proc.returncode}"
                    raise RuntimeError(f"Step '{step['name']}' exited with code {proc.returncode}: {detail}")
            if job.get("status") == "stopped":
                return
            proc_returncode = 0
            if target.exists() and target.stat().st_mtime < started - 5:
                raise RuntimeError(f"The trainer finished without writing {target.name}; the file there is from an earlier run.")
            verification = cls.verify_artifact(target, base_model)
            history = (result_summary or {}).get("loss_history") or job["loss_history"]
            metrics = {
                "schema": "lora-maker-training-metrics-v2",
                "verified": True,
                "base_model": base_model,
                "architecture": get_architecture(base_model)["name"],
                "family": get_architecture(base_model)["family"],
                "base_checkpoint": str(resolved["checkpoint"]),
                "base_checkpoint_sha256": cls._sha256(resolved["checkpoint"]) if Path(str(resolved["checkpoint"])).stat().st_size < 3 * 1024 ** 3 else "skipped (>3GB)",
                "trainer_script": str(resolved["script"]),
                "training_engine": resolved["engine"],
                "backend": resolved["backend"],
                "command_file": str(command_file),
                "command_sha256": cls._sha256(command_file),
                "exit_code": proc_returncode,
                "steps": [s["name"] for s in steps],
                "output_sha256": cls._sha256(target),
                "total_steps": (result_summary or {}).get("steps") or job["current_step"],
                "epochs": cfg["epochs"],
                "lora_rank": cfg["lora_rank"],
                "lora_alpha": cfg["lora_alpha"],
                "learning_rate": cfg["learning_rate"],
                "resolution": cfg["resolution"],
                "dataset_images": cfg["dataset_images"],
                "repeats": cfg["repeats"],
                "trigger_token": cfg.get("trigger_token"),
                "loss_history": history,
                "initial_loss": history[0]["loss"] if history else None,
                "final_loss": (result_summary or {}).get("final_loss") or job["current_loss"],
                "duration_seconds": round(time.time() - started, 1),
                "output_size_mb": round(target.stat().st_size / 1024 ** 2, 2),
                "verification": verification,
                "trainer_summary": {k: v for k, v in (result_summary or {}).items() if k != "loss_history"},
            }
            target.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            job.update({"status": "completed", "progress_percent": 100.0, "artifact_verified": True, "verification": verification, "phase": "completed",
                        "output_file": str(target), "metrics_file": str(target.with_suffix(".metrics.json")), "final_loss": metrics["final_loss"]})
            job["log"].append(f"Completed: {target.name} ({metrics['output_size_mb']} MB, {verification['adapter_pairs']} LoRA modules) passed verification.")
            if resolved["backend"] == "musubi":
                try:
                    conv = MusubiService.convert_lora_for_comfy(resolved["cwd"], resolved["python"], resolved["spec"], target)
                    if conv:
                        job["comfyui_file"] = str(conv)
                        job["log"].append(f"ComfyUI-format copy written: {conv.name}")
                except Exception as exc:
                    job["log"].append(f"ComfyUI key conversion skipped: {exc}")
            # Model card + usage snippets + runnable test script next to the adapter (never blocks completion).
            try:
                from app.services.evaluation_service import EvaluationService

                card = EvaluationService.get_model_card(key, target.name, regenerate=True)
                if card.get("success"):
                    job["model_card"] = card.get("files", {})
                    job["log"].append(f"Model card written: {card['files'].get('readme')}")
            except Exception as exc:
                logger.warning("Model card generation failed for %s: %s", target, exc)
                job["log"].append(f"Model card could not be written: {exc}")
        except Exception as exc:
            if job.get("status") == "stopped":
                return
            logger.exception("LoRA training failed")
            live = cls._active_procs.get(key)
            if live is not None and live.poll() is None:  # never leave a trainer holding the graphics card after we stopped listening
                cls._kill_process_tree(live)
            job.update({"status": "failed", "error": str(exc), "phase": "failed"})
            job["log"].append(f"Training failed: {exc}")
            try:
                from app.services.diagnostics_service import DiagnosticsService

                DiagnosticsService.record_error(endpoint=f"/api/training/status?project_dir={p.name}", method="WORKER", error=exc,
                                                traceback_str="\n".join(all_lines[-40:]) if all_lines else str(exc),
                                                payload={"project_dir": key, "base_model": base_model, "output_model": str(target), "backend": resolved["backend"]}, status_code=500)
            except Exception:
                pass
        finally:
            cls._active_procs.pop(key, None)
            job["elapsed_seconds"] = round(time.time() - started, 1)

    # ------------------------------------------------------------------ status / stop
    @classmethod
    def get_job_status(cls, project_dir: str) -> Dict[str, Any]:
        job = cls._active_jobs.get(str(Path(project_dir).resolve()))
        if not job:
            return {"status": "idle", "progress_percent": 0.0, "current_step": 0, "total_steps": 0, "current_loss": None, "loss_history": [], "log": [], "phase": "idle"}
        out = dict(job)
        out["telemetry_verified"] = job.get("backend") in EXECUTING_BACKENDS
        hist = job["loss_history"]
        out["loss_history"] = hist if len(hist) <= 1500 else hist[::len(hist) // 1500 + 1][-1499:] + hist[-1:]
        out["layer_history"] = job.get("layer_history", [])[-120:]
        return out

    @staticmethod
    def _kill_process_tree(proc: Any) -> None:
        """End a trainer and everything it started.

        ``terminate()`` only reaches the direct child.  That is the venv launcher or ``accelerate launch``; the process
        holding the GPU is a grandchild and would keep training."""
        import psutil

        for _ in range(3):  # repeat: a parent may spawn between the snapshot and the kill
            try:
                root = psutil.Process(proc.pid)
                tree = root.children(recursive=True) + [root]
            except psutil.NoSuchProcess:
                break
            for member in tree:
                try:
                    member.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            _, alive = psutil.wait_procs(tree, timeout=5)
            if not alive:
                break
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.error("Trainer process %s could not be stopped", proc.pid)

    @classmethod
    def stop_training(cls, project_dir: str) -> Dict[str, Any]:
        key = str(Path(project_dir).resolve())
        proc = cls._active_procs.get(key)
        job = cls._active_jobs.get(key)
        if job:
            job.update({"status": "stopped", "phase": "stopped"})
            job["log"].append("Training manually stopped by user request.")
        if proc and proc.poll() is None:
            cls._kill_process_tree(proc)
        cls._active_procs.pop(key, None)
        return {"status": "stopped", "project_dir": key}
