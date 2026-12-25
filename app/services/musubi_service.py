"""musubi-tuner backend: Z-Image, Qwen-Image, Wan 2.1/2.2, MiniMax-H3, HunyuanVideo.

musubi-tuner (kohya-ss) is driven as three subprocess steps that all read one
dataset TOML: latent caching, text-encoder output caching, then training with
``accelerate launch``.  Every command is built here from the architecture
registry (``spec["musubi"]``) and the resolved component files; nothing is
executed in this module except the read-only interpreter probe.

Contract with upstream (musubi-tuner 0.3.x, 2026-09):
  src/musubi_tuner/<prefix>_cache_latents.py             --dataset_config --vae|--video_vae/--audio_vae [--model_version] [--task] [--one_frame]
  src/musubi_tuner/<prefix>_cache_text_encoder_outputs.py --dataset_config --text_encoder|--t5|--text_encoder1/2 [--batch_size] [--task] [--one_frame] [--uncond_output]
  src/musubi_tuner/<prefix>_train_network.py             --dit --dataset_config --network_module ... (shared parser in training/parser_common.py)
  src/musubi_tuner/<prefix>_generate_*.py                --dit --vae --text_encoder --prompt --save_path [--lora_weight --lora_multiplier]
LoRA output uses kohya ``lora_unet_*.lora_down/lora_up/alpha`` keys plus ``ss_*`` metadata;
``--metadata_arch`` writes ``modelspec.architecture`` so the studio's verification works unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.architectures import get_architecture
from app.services.env_probe import EnvProbe
from app.services.training_presets import run_length_flag

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
# Image training resolution ([W, H]) per musubi prefix/task; buckets keep the aspect ratio inside this area.
IMAGE_RESOLUTION = {"zimage": [1024, 1024], "qwen_image": [1024, 1024], "wan:t2v-1.3B": [832, 480], "wan:t2v-14B": [1280, 720], "wan:t2v-A14B": [1280, 720],
                    "minimax_h3": [1024, 1024], "hv": [960, 544]}


class MusubiService:
    # ------------------------------------------------------------------ discovery
    @staticmethod
    def default_root() -> Path:
        from app.core.config import settings

        return settings.BASE_DIR / "external" / "musubi-tuner"

    @classmethod
    def find_python(cls, root: Path) -> Optional[str]:
        import platform

        exe = "python.exe" if platform.system() == "Windows" else "python"
        sub = "Scripts" if platform.system() == "Windows" else "bin"
        for base in (root.parent / "musubi_venv", root / "venv", root / ".venv", root.parent / "venv"):
            cand = base / sub / exe
            if cand.is_file():
                return str(cand)
        return None

    @classmethod
    def probe(cls, root: Path, python_exe: Optional[str], wait: bool = True) -> Dict[str, Any]:
        """Check that the interpreter imports musubi_tuner + accelerate + torch (see ``EnvProbe`` for caching)."""
        if not python_exe:
            return {"ok": False, "python": None, "reason": "No musubi Python interpreter configured or found (run install_musubi.ps1)."}
        code = "import torch, accelerate, safetensors, toml, musubi_tuner; print('OK', torch.__version__, torch.cuda.is_available())"
        return EnvProbe.check("musubi-tuner", python_exe, code, cwd=str(root), watch=[root / "src" / "musubi_tuner", root / ".git" / "HEAD"], wait=wait)

    @classmethod
    def status(cls, wait: bool = True) -> Dict[str, Any]:
        from app.services.settings_service import SettingsService

        cfg = SettingsService.get_user_settings()
        root_raw = cfg.get("MUSUBI_ROOT") or ""
        root = Path(root_raw) if root_raw else cls.default_root()
        scripts = root / "src" / "musubi_tuner"
        if not (scripts / "zimage_train_network.py").is_file():
            return {"available": False, "root": str(root), "python": None,
                    "reason": f"musubi-tuner is not installed at '{root}' (run install_musubi.ps1 / install_musubi.sh or set MUSUBI_ROOT in Settings).",
                    "hint": "install_musubi.ps1 clones kohya-ss/musubi-tuner into external/ with its own virtual environment."}
        py = cfg.get("MUSUBI_PYTHON") or cls.find_python(root)
        probe = cls.probe(root, py, wait=wait)
        if probe.get("checking") or probe.get("timed_out"):
            return {"available": False, "checking": True, "root": str(root), "python": py, "reason": probe["reason"]}
        if not probe["ok"]:
            return {"available": False, "root": str(root), "python": py, "reason": probe["reason"], "hint": "Run install_musubi.ps1 or set MUSUBI_PYTHON to the interpreter of the musubi virtual environment."}
        return {"available": True, "root": str(root), "python": py, "reason": probe["reason"],
                "scripts": sorted(p.name for p in scripts.glob("*_train_network.py"))}

    # ------------------------------------------------------------------ dataset TOML
    @classmethod
    def image_resolution(cls, spec: Dict[str, Any], requested: Optional[int] = None) -> List[int]:
        m = spec["musubi"]
        key = f"{m['prefix']}:{m['task']}" if m.get("task") else m["prefix"]
        res = list(IMAGE_RESOLUTION.get(key, IMAGE_RESOLUTION.get(m["prefix"], [1024, 1024])))
        if requested and spec["category"] == "image":
            res = [int(requested), int(requested)]
        return res

    @classmethod
    def write_dataset_toml(cls, project_dir: str, spec: Dict[str, Any], image_dir: Path, repeats: int, resolution: Optional[int] = None,
                           clips_dir: Optional[Path] = None, target_frames: Optional[List[int]] = None) -> Dict[str, Any]:
        """``Training/musubi_dataset.toml`` with an image dataset and, when clips exist, a video dataset (separate caches)."""
        p = Path(project_dir)
        cache_root = p / "Training" / "musubi_cache" / spec["id"]
        img_cache = cache_root / "images"
        # the cache scripts skip files that exist, so a changed caption or image would silently train on the old one
        digest = hashlib.sha1()
        for f in sorted(x for d in (image_dir, clips_dir) if d and Path(d).exists() for x in Path(d).rglob("*") if x.is_file()):
            digest.update(f.name.encode("utf-8", "replace"))
            digest.update(f.read_bytes() if f.stat().st_size < 64 * 1024 ** 2 else f"{f.stat().st_size}:{f.stat().st_mtime_ns}".encode())
        digest.update(json.dumps([resolution, target_frames, spec["id"]]).encode())
        stamp = cache_root / "dataset.sha1"
        if cache_root.exists() and (not stamp.exists() or stamp.read_text(encoding="utf-8").strip() != digest.hexdigest()):
            shutil.rmtree(cache_root, ignore_errors=True)
        img_cache.mkdir(parents=True, exist_ok=True)
        stamp.write_text(digest.hexdigest(), encoding="utf-8")
        res = cls.image_resolution(spec, resolution)
        one_frame = bool(spec["musubi"].get("one_frame_images"))

        def q(v: str) -> str:
            return '"' + str(v).replace("\\", "/") + '"'

        lines = ["[general]", f"resolution = [{res[0]}, {res[1]}]", 'caption_extension = ".txt"', "batch_size = 1", "enable_bucket = true", "bucket_no_upscale = false", "",
                 "[[datasets]]", f"image_directory = {q(image_dir.resolve())}", f"cache_directory = {q(img_cache.resolve())}", f"num_repeats = {int(repeats)}"]
        videos: List[Path] = []
        if clips_dir and clips_dir.is_dir() and spec["category"] == "video" and not one_frame:
            videos = sorted(f for f in clips_dir.iterdir() if f.suffix.lower() in VIDEO_EXTS)
        if videos:
            vid_cache = cache_root / "videos"
            vid_cache.mkdir(parents=True, exist_ok=True)
            frames = target_frames or [int(spec["musubi"].get("video_length", 33))]
            lines += ["", "[[datasets]]", f"video_directory = {q(clips_dir.resolve())}", f"cache_directory = {q(vid_cache.resolve())}",
                      f"target_frames = [{', '.join(str(int(f)) for f in frames)}]", 'frame_extraction = "head"', f"num_repeats = {int(repeats)}"]
        toml_path = p / "Training" / "musubi_dataset.toml"
        toml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"toml": toml_path, "cache_root": cache_root, "resolution": res, "videos": len(videos), "one_frame": one_frame}

    # ------------------------------------------------------------------ commands
    @staticmethod
    def _script(root: str, name: str) -> str:
        return str(Path(root) / "src" / "musubi_tuner" / name)

    @classmethod
    def _model_flags(cls, spec: Dict[str, Any], checkpoint: Path, comps: Dict[str, Path], *, for_train: bool) -> List[str]:
        m = spec["musubi"]
        flags = [f"--dit={checkpoint}"]
        if m["prefix"] == "minimax_h3":
            if not for_train:
                flags += [f"--video_vae={comps['video_vae']}", f"--audio_vae={comps['audio_vae']}"]
        else:
            flags.append(f"--vae={comps['vae']}")
        if m["prefix"] == "wan":
            flags.append(f"--t5={comps['t5']}")
            if "dit_high_noise" in comps:
                flags.append(f"--dit_high_noise={comps['dit_high_noise']}")
        elif m["prefix"] == "hv":
            flags += [f"--text_encoder1={comps['text_encoder1']}", f"--text_encoder2={comps['text_encoder2']}"]
        elif m["prefix"] in ("zimage", "qwen_image"):
            flags.append(f"--text_encoder={comps['text_encoder']}")
        if m.get("model_version"):
            flags.append(f"--model_version={m['model_version']}")
        if m.get("task"):
            flags.append(f"--task={m['task']}")
        return flags

    @classmethod
    def build_steps(cls, root: str, python: str, spec: Dict[str, Any], checkpoint: Path, comps: Dict[str, Path], dataset: Dict[str, Any],
                    output_dir: Path, output_name: str, cfg: Dict[str, Any], hw: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Three steps: cache latents -> cache text-encoder outputs -> train.  Each is a plain argv list."""
        m = spec["musubi"]
        prefix = m["prefix"]
        toml = str(dataset["toml"])
        cache_prefix = "" if prefix == "hv" else f"{prefix}_"  # HunyuanVideo's cache scripts carry no prefix upstream
        vram = float(hw.get("total_vram_gb") or 0)
        one_frame = ["--one_frame"] if dataset.get("one_frame") else []
        task = [f"--task={m['task']}"] if m.get("task") else []
        version = [f"--model_version={m['model_version']}"] if m.get("model_version") else []
        low_vram_te = vram and vram < 16

        # 1. latents
        cache_lat = [python, cls._script(root, f"{cache_prefix}cache_latents.py"), f"--dataset_config={toml}", "--skip_existing"]
        if prefix == "minimax_h3":
            cache_lat += [f"--video_vae={comps['video_vae']}", f"--audio_vae={comps['audio_vae']}", "--cache_seed=42", *task, *one_frame]
        else:
            cache_lat += [f"--vae={comps['vae']}", *version]
        if prefix == "wan" and vram < 16:
            cache_lat.append("--vae_cache_cpu")  # saves graphics memory, slower

        # 2. text encoder outputs
        cache_te = [python, cls._script(root, f"{cache_prefix}cache_text_encoder_outputs.py"), f"--dataset_config={toml}", "--skip_existing"]
        te_flag = m.get("cache_te_flag", "--text_encoder")
        uncond_cache = None
        if prefix == "minimax_h3":
            uncond_cache = Path(dataset["cache_root"]) / "uncond.safetensors"
            cache_te += [f"--text_encoder={comps['text_encoder']}", "--text_cache_dtype=bf16", *task, *one_frame, f"--uncond_output={uncond_cache}"]
            if m.get("text_encoder_blocks_to_swap"):
                cache_te.append(f"--text_encoder_blocks_to_swap={m['text_encoder_blocks_to_swap']}")
        elif prefix == "hv":
            cache_te += [f"--text_encoder1={comps['text_encoder1']}", f"--text_encoder2={comps['text_encoder2']}", "--batch_size=8"]
        else:
            cache_te += [f"{te_flag}={comps['t5'] if prefix == 'wan' else comps['text_encoder']}", "--batch_size=1" if prefix == "qwen_image" else "--batch_size=8", *version]
            if low_vram_te and m.get("fp8_te_flag"):
                cache_te.append(m["fp8_te_flag"])

        # 3. train  (musubi optimizer names: adamw / adamw8bit / adafactor / prodigy / lion ...; the studio's "auto" is resolved here)
        opt = str(cfg.get("optimizer", "auto")).lower()
        if opt == "auto":
            opt = "adamw8bit" if hw.get("cuda_available", True) else "adamw"
        train = [python, "-m", "accelerate.commands.launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16", "--num_processes", "1", "--num_machines", "1", "--dynamo_backend", "no",
                 cls._script(root, f"{prefix}_train_network.py"), f"--dataset_config={toml}", *cls._model_flags(spec, checkpoint, comps, for_train=True),
                 "--sdpa", "--mixed_precision=bf16", f"--timestep_sampling={m.get('timestep_sampling', 'shift')}", "--weighting_scheme=none", f"--discrete_flow_shift={m.get('discrete_flow_shift', 3.0)}",
                 f"--optimizer_type={opt}", f"--learning_rate={cfg['learning_rate']}", f"--lr_scheduler={cfg['lr_scheduler']}", f"--lr_warmup_steps={cfg['lr_warmup_steps']}",
                 f"--gradient_accumulation_steps={cfg['gradient_accumulation']}", "--max_data_loader_n_workers=2", "--persistent_data_loader_workers",
                 f"--network_module={m['network_module']}", f"--network_dim={cfg['lora_rank']}", f"--network_alpha={cfg['lora_alpha']}",
                 run_length_flag(cfg), f"--seed={cfg['seed']}", f"--output_dir={output_dir}", f"--output_name={output_name}",
                 f"--metadata_arch={spec['output_arch_tag']}", f"--metadata_title={output_name}", "--save_precision=bf16"]
        if cfg.get("save_every_n_epochs"):
            train.append(f"--save_every_n_epochs={cfg['save_every_n_epochs']}")
        if cfg.get("network_dropout"):
            train.append(f"--network_dropout={cfg['network_dropout']}")
        if m.get("timestep_boundary") and "dit_high_noise" in comps:
            train.append(f"--timestep_boundary={m['timestep_boundary']}")
        # memory: fp8 base + block swap sized to the card
        blocks = cls.swap_for(spec, hw)
        if m.get("timestep_boundary") and "dit_high_noise" in comps and m.get("offload_inactive_dit") and not blocks:
            train.append("--offload_inactive_dit")  # the trainer refuses this together with block swap
        if cfg.get("gradient_checkpointing", True) or prefix == "minimax_h3" or blocks:  # H3 does not fit without it; the fast offloader requires it
            train.append("--gradient_checkpointing")
        if prefix in ("zimage", "qwen_image") and (m.get("fp8_base") or vram < 40):
            train += ["--fp8_base", "--fp8_scaled"]
        elif prefix in ("wan", "hv") and (m.get("fp8_base") or vram < 24):
            train += ["--fp8_base"] + (["--fp8_scaled"] if prefix == "wan" else [])  # upstream: scaled fp8 keeps more quality; HunyuanVideo has no such option
        if blocks:
            # one-way streaming of swapped blocks: upstream measures about 25 % faster for LoRA training, same result
            train += [f"--blocks_to_swap={blocks}", "--block_swap_h2d_only"]
        if prefix == "minimax_h3":
            train += one_frame  # --task is already part of the model flags
            if not dataset.get("videos"):
                train.append("--video_only")  # images carry no sound; upstream recommends saying so
            if m.get("guidance_loss") and uncond_cache:
                train += ["--h3_guidance_loss_scale=4.0", "--h3_guidance_loss_sigma_min=0.15", f"--h3_guidance_loss_uncond_cache={uncond_cache}"]
        steps = [{"name": "caching latents", "command": cache_lat}, {"name": "caching text encoder", "command": cache_te}, {"name": "training", "command": train}]
        for s in steps:
            s["cwd"] = root
        return steps

    @classmethod
    def swap_for(cls, spec: Dict[str, Any], hw: Dict[str, Any]) -> int:
        """Block swap for the memory that is free now, not just the size of the card.

        When another program (a video editor, a loaded LLM) holds several GB, Windows silently spills the rest of the model
        into system memory and training crawls.  Swapping more blocks is much faster than that."""
        total = float(hw.get("total_vram_gb") or 0)
        free = float(hw.get("free_vram_gb") or total)
        lacking = total - free - 2.5  # the table already allows for a normal desktop
        normal = cls.blocks_to_swap(spec, total)
        if lacking <= 0:
            return normal
        return min(cls.blocks_to_swap(spec, total - lacking), normal + math.ceil(lacking / 0.3))  # an fp8 block is about 0.3 GB

    @staticmethod
    def blocks_to_swap(spec: Dict[str, Any], vram_gb: float) -> int:
        """Conservative block-swap count from the documented VRAM tables."""
        m = spec["musubi"]
        mx = int(m.get("max_blocks_to_swap", 0))
        if not mx or not vram_gb:
            return 0
        prefix = m["prefix"]
        if prefix == "qwen_image":
            return 0 if vram_gb >= 32 else (16 if vram_gb >= 24 else mx)
        if prefix == "zimage":
            return 0 if vram_gb >= 20 else (10 if vram_gb >= 14 else mx)
        if prefix == "wan":
            big = spec.get("checkpoint_size") == "14B"
            if not big:
                return 0 if vram_gb >= 12 else 10
            return 0 if vram_gb >= 48 else (20 if vram_gb >= 24 else mx)
        if prefix == "minimax_h3":
            return mx if vram_gb < 40 else 24
        if prefix == "hv":
            return 0 if vram_gb >= 40 else (20 if vram_gb >= 24 else mx)
        return 0

    # ------------------------------------------------------------------ inference
    @classmethod
    def build_generate_command(cls, root: str, python: str, spec: Dict[str, Any], checkpoint: Path, comps: Dict[str, Path], prompt: str, negative: str,
                               save_dir: Path, seed: int, steps: Optional[int], guidance: Optional[float], lora: Optional[Path], scale: float, hw: Dict[str, Any],
                               width: Optional[int] = None, height: Optional[int] = None) -> List[str]:
        m = spec["musubi"]
        prefix = m["prefix"]
        vram = float(hw.get("total_vram_gb") or 0)
        cmd = [python, cls._script(root, m["generate"]), *cls._model_flags(spec, checkpoint, comps, for_train=False),
               f"--prompt={prompt}", f"--save_path={save_dir}", f"--seed={int(seed)}", f"--infer_steps={int(steps or m.get('infer_steps', 20))}"]
        g = m.get("guidance_scale", 4.0) if guidance is None else guidance
        if m["generate_kind"] == "image":
            w = int(width or spec["resolution"]); h = int(height or spec["resolution"])
            cmd += [f"--image_size={h}", f"{w}", f"--guidance_scale={g}"]
            if negative and prefix in ("zimage", "qwen_image"):
                cmd.append(f"--negative_prompt={negative}")
            if vram < 32:
                cmd.append("--fp8_scaled")
                if prefix == "qwen_image":
                    cmd += ["--fp8_vl", f"--blocks_to_swap={cls.swap_for(spec, hw)}"]
        else:
            vs = m.get("video_size", [480, 832])
            cmd += ["--video_size", str(vs[0]), str(vs[1]), f"--video_length={int(m.get('video_length', 33))}", "--output_type=both"]
            if prefix == "wan" and vram < 40:
                cmd.append("--fp8")
                if spec.get("checkpoint_size") == "14B":
                    cmd.append(f"--blocks_to_swap={cls.swap_for(spec, hw)}")
        if lora is not None and scale > 0.001:
            cmd += [f"--lora_weight={lora}", f"--lora_multiplier={float(scale)}"]
        # ``--image_size`` takes two positional ints; argparse needs them as separate argv entries
        out: List[str] = []
        for c in cmd:
            if c.startswith("--image_size="):
                out += ["--image_size", c.split("=", 1)[1]]
            else:
                out.append(c)
        return out

    @classmethod
    def convert_lora_for_comfy(cls, root: str, python: str, spec: Dict[str, Any], lora: Path) -> Optional[Path]:
        """Z-Image LoRAs need key conversion for ComfyUI (musubi's convert_lora.py --target other); others load as-is."""
        if spec["family"] != "zimage":
            return None
        out = lora.with_name(lora.stem + "_comfy.safetensors")
        script = Path(root) / "src" / "musubi_tuner" / "networks" / "convert_lora.py"
        if not script.is_file():
            return None
        proc = subprocess.run([python, str(script), "--input", str(lora), "--output", str(out), "--target", "other"], capture_output=True, text=True, cwd=root, timeout=600)
        return out if proc.returncode == 0 and out.is_file() else None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def newest_output(save_dir: Path, kinds: tuple = (".png", ".jpg", ".mp4", ".webm")) -> Optional[Path]:
        files = [f for f in save_dir.glob("*") if f.suffix.lower() in kinds]
        return max(files, key=lambda f: f.stat().st_mtime) if files else None

    @staticmethod
    def describe(spec: Dict[str, Any]) -> Dict[str, Any]:
        m = spec.get("musubi", {})
        return {"prefix": m.get("prefix"), "task": m.get("task"), "model_version": m.get("model_version"), "network_module": m.get("network_module"),
                "generate_kind": m.get("generate_kind"), "one_frame_images": bool(m.get("one_frame_images"))}
