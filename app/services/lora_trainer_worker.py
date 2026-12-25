#!/usr/bin/env python3
"""Built-in LoRA trainer for Stable Diffusion 1.x / 2.x / SDXL.

Standalone script (no imports from the web app) launched as a subprocess by
``TrainingService``.  It performs *real* gradient descent on the base model's
UNet (and optionally the text encoders) using PEFT LoRA adapters and writes a
Kohya/ComfyUI/A1111-compatible ``.safetensors`` adapter.

Telemetry is printed to stdout, one line per optimizer step::

    {step}/{total} loss=0.1234 avr_loss=0.1200 lr=1.00e-04 t=512 gn=0.0312 epoch=1/5

and a final machine-readable summary line::

    TRAINER_RESULT {"output": "...", "steps": 120, ...}

Usage (see ``parse_args`` for the full list)::

    python lora_trainer_worker.py --pretrained_model_name_or_path model.safetensors \
        --train_data_dir Training/img --output_dir Training/output --output_name my_lora
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("lora_trainer")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
UNET_TARGETS = {
    "attn": ["to_k", "to_q", "to_v", "to_out.0"],
    "attn+ff": ["to_k", "to_q", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"],
    "full": ["to_k", "to_q", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2", "proj_in", "proj_out"],
}
TE_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]


# --------------------------------------------------------------------------- args
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Built-in Diffusers/PEFT LoRA trainer")
    p.add_argument("--pretrained_model_name_or_path", required=True)
    p.add_argument("--arch", default="auto", choices=["auto", "sd15", "sd2", "sdxl"])
    p.add_argument("--vae_path", default=None, help="Optional external VAE (.safetensors or diffusers folder)")
    p.add_argument("--train_data_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--output_name", required=True)
    p.add_argument("--caption_extension", default=".txt")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--network_dim", type=int, default=16)
    p.add_argument("--network_alpha", type=float, default=16)
    p.add_argument("--network_targets", default="attn+ff", choices=list(UNET_TARGETS))
    p.add_argument("--network_dropout", type=float, default=0.0)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--text_encoder_lr", type=float, default=None)
    p.add_argument("--train_text_encoder", action="store_true")
    p.add_argument("--max_train_epochs", type=int, default=10)
    p.add_argument("--max_train_steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = no cap)")
    p.add_argument("--train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--mixed_precision", default="auto", choices=["auto", "fp16", "bf16", "no"])
    p.add_argument("--save_precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--optimizer_type", default="auto", help="auto | adamw | adamw8bit | prodigy")
    p.add_argument("--lr_scheduler", default="cosine", choices=["constant", "constant_with_warmup", "cosine", "linear", "cosine_with_restarts"])
    p.add_argument("--lr_warmup_steps", type=int, default=0)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--noise_offset", type=float, default=0.0)
    p.add_argument("--min_snr_gamma", type=float, default=0.0)
    p.add_argument("--caption_dropout", type=float, default=0.0)
    p.add_argument("--shuffle_tags", action="store_true", help="Shuffle comma separated tags after the first (trigger) token")
    p.add_argument("--flip_aug", action="store_true")
    p.add_argument("--save_every_n_epochs", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_data_loader_n_workers", type=int, default=0)  # accepted for CLI compatibility
    p.add_argument("--metadata_json", default="{}", help="Extra ss_* metadata as a JSON object")
    return p.parse_known_args()[0]


# --------------------------------------------------------------------------- helpers
def read_safetensors_header(path: Path) -> Dict[str, Any]:
    try:
        with path.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            return json.loads(fh.read(n).decode("utf-8"))
    except Exception:
        return {}


def detect_arch(model_path: str) -> str:
    p = Path(model_path)
    if p.is_dir():
        idx = p / "model_index.json"
        if idx.is_file():
            data = json.loads(idx.read_text(encoding="utf-8"))
            cls = data.get("_class_name", "")
            if "XL" in cls:
                return "sdxl"
            cfg = p / "text_encoder" / "config.json"
            if cfg.is_file():
                hidden = json.loads(cfg.read_text(encoding="utf-8")).get("hidden_size", 768)
                return "sd2" if hidden == 1024 else "sd15"
            return "sd15"
    header = read_safetensors_header(p) if p.suffix.lower() in (".safetensors", ".sft") else {}
    keys = list(header.keys())
    if any(k.startswith("conditioner.embedders.1") for k in keys):
        return "sdxl"
    if any("double_blocks" in k for k in keys[:2000]):
        raise SystemExit("This checkpoint is a FLUX model. The built-in trainer supports SD1.x/SD2.x/SDXL; use the kohya backend for FLUX.")
    ctx = header.get("model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", {})
    shape = ctx.get("shape", []) if isinstance(ctx, dict) else []
    if shape and shape[-1] == 1024:
        return "sd2"
    if shape and shape[-1] == 2048:
        return "sdxl"
    name = p.name.lower()
    if "xl" in name:
        return "sdxl"
    return "sd15"


def compute_bucket(width: int, height: int, base_resolution: int, step: int = 64, min_side: int = 256) -> Tuple[int, int]:
    """Multiple-of-``step`` box closest to the source aspect ratio with area <= base² (+2%)."""
    area = float(base_resolution * base_resolution)
    aspect = width / height
    raw_w, raw_h = math.sqrt(area * aspect), math.sqrt(area / aspect)
    candidates = []
    for w_opt in (math.floor(raw_w / step) * step, math.ceil(raw_w / step) * step):
        for h_opt in (math.floor(raw_h / step) * step, math.ceil(raw_h / step) * step):
            bw, bh = max(min_side, int(w_opt)), max(min_side, int(h_opt))
            if bw * bh <= area * 1.02:
                candidates.append((abs(math.log((bw / bh) / aspect)), -(bw * bh), bw, bh))
    if not candidates:
        return max(min_side, int(math.floor(raw_w / step) * step)), max(min_side, int(math.floor(raw_h / step) * step))
    candidates.sort()
    return candidates[0][2], candidates[0][3]


def fit_cover(image, bw: int, bh: int):
    """Uniformly scale to cover ``bw x bh`` and centre-crop; returns ``(image, (crop_left, crop_top))``.

    The crop offsets are reported so SDXL can receive honest ``crop_coords_top_left``
    micro-conditioning (the same convention kohya uses)."""
    from PIL import Image

    w, h = image.size
    scale = max(bw / w, bh / h)
    nw, nh = max(bw, round(w * scale)), max(bh, round(h * scale))
    resized = image.resize((nw, nh), Image.Resampling.LANCZOS)
    left, top = (nw - bw) // 2, (nh - bh) // 2
    return resized.crop((left, top, left + bw, top + bh)), (left, top)


def load_samples(root: Path, caption_ext: str) -> List[Dict[str, Any]]:
    """Walk kohya-style ``N_concept`` folders (repeats from the prefix) or a flat folder."""
    samples: List[Dict[str, Any]] = []
    if not root.is_dir():
        return samples
    for item in sorted(root.rglob("*")):
        if not item.is_file() or item.suffix.lower() not in IMAGE_EXTS:
            continue
        cap_file = item.with_suffix(caption_ext)
        caption = cap_file.read_text(encoding="utf-8", errors="replace").strip() if cap_file.is_file() else ""
        repeats = 1
        rel = item.relative_to(root)
        if len(rel.parts) > 1:
            head = rel.parts[0].split("_", 1)[0]
            if head.isdigit():
                repeats = max(1, int(head))
        samples.append({"path": item, "caption": caption, "repeats": repeats})
    return samples


def shuffle_caption(caption: str) -> str:
    parts = [c.strip() for c in caption.split(",") if c.strip()]
    if len(parts) <= 2:
        return caption
    head, tail = parts[0], parts[1:]
    random.shuffle(tail)
    return ", ".join([head] + tail)


# --------------------------------------------------------------------------- text encoding
def encode_prompt_sd(text_encoder, tokenizer, prompts: List[str], device):
    import torch

    ids = tokenizer(prompts, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
    out = text_encoder(ids, output_hidden_states=False)
    return out[0], None


def encode_prompt_sdxl(text_encoders, tokenizers, prompts: List[str], device):
    import torch

    embeds = []
    pooled = None
    for i, (tok, te) in enumerate(zip(tokenizers, text_encoders)):
        ids = tok(prompts, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
        out = te(ids, output_hidden_states=True)
        if i == 1:
            pooled = out[0]  # CLIPTextModelWithProjection -> projected pooled embeds
        embeds.append(out.hidden_states[-2])
    return torch.cat(embeds, dim=-1), pooled


# --------------------------------------------------------------------------- kohya export
def peft_to_kohya(state_dict: Dict[str, Any], prefix: str, alpha: float, dtype) -> Dict[str, Any]:
    """Convert a PEFT state dict (``...lora_A.weight``) into kohya naming."""
    import torch

    out: Dict[str, Any] = {}
    seen = set()
    for key, tensor in state_dict.items():
        if ".lora_A." in key:
            base, kind = key.split(".lora_A.")[0], "lora_down"
        elif ".lora_B." in key:
            base, kind = key.split(".lora_B.")[0], "lora_up"
        else:
            continue
        base = base.replace(".default", "")
        kohya_base = prefix + base.replace(".", "_")
        out[f"{kohya_base}.{kind}.weight"] = tensor.detach().to("cpu", dtype=dtype).contiguous()
        if kohya_base not in seen:
            out[f"{kohya_base}.alpha"] = torch.tensor(float(alpha), dtype=torch.float32)
            seen.add(kohya_base)
    return out


# --------------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    t0 = time.time()
    random.seed(args.seed)

    try:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from PIL import Image
        from safetensors.torch import save_file
        from diffusers import DDPMScheduler
        from diffusers.optimization import get_scheduler
        from diffusers.training_utils import cast_training_params, compute_snr
        from peft import LoraConfig
        from peft.utils import get_peft_model_state_dict
    except ImportError as exc:
        logger.error("Missing dependency: %s. Run: pip install -r requirements.txt", exc)
        sys.exit(2)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---------------------------------------------------------------- device / precision
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        props = torch.cuda.get_device_properties(0)
        logger.info("Device: %s (%.1f GB VRAM)", props.name, props.total_memory / 1024 ** 3)
        supports_bf16 = props.major >= 8
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
        supports_bf16 = False
        logger.info("Device: Apple Silicon (MPS). Training will be slow; consider 512-768 px.")
    else:
        device = torch.device("cpu")
        supports_bf16 = False
        logger.warning("No GPU detected: training on CPU. This is very slow; use 512 px, rank 4-8 and few steps.")

    mp = args.mixed_precision
    if mp == "auto":
        mp = ("bf16" if supports_bf16 else "fp16") if device.type == "cuda" else "no"
    if device.type != "cuda" and mp != "no":
        logger.info("Mixed precision '%s' is only used on CUDA; falling back to fp32.", mp)
        mp = "no"
    weight_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "no": torch.float32}[mp]
    logger.info("Precision: %s (weights %s)", mp, weight_dtype)

    # ---------------------------------------------------------------- data
    data_root = Path(args.train_data_dir)
    samples = load_samples(data_root, args.caption_extension)
    samples = [s for s in samples if s["caption"]]
    if len(samples) < 2:
        logger.error("Need at least 2 captioned images in %s (found %d).", data_root, len(samples))
        sys.exit(1)
    logger.info("Dataset: %d images, %d effective samples per epoch (with repeats)", len(samples), sum(s["repeats"] for s in samples))

    # ---------------------------------------------------------------- model
    arch = args.arch if args.arch != "auto" else detect_arch(args.pretrained_model_name_or_path)
    is_sdxl = arch == "sdxl"
    logger.info("Architecture: %s | base: %s", arch, args.pretrained_model_name_or_path)

    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    PipeCls = StableDiffusionXLPipeline if is_sdxl else StableDiffusionPipeline
    # Loading directly in the training dtype halves load time and RAM; the VAE is upcast below for encoding.
    load_kwargs: Dict[str, Any] = {"torch_dtype": weight_dtype if mp != "no" else torch.float32}
    model_path = Path(args.pretrained_model_name_or_path)
    logger.info("Loading base model… (first load of a 6 GB checkpoint can take a minute)")
    if model_path.is_dir():
        pipe = PipeCls.from_pretrained(str(model_path), **load_kwargs)
    else:
        if not is_sdxl:
            load_kwargs.update({"safety_checker": None, "requires_safety_checker": False})
        pipe = PipeCls.from_single_file(str(model_path), **load_kwargs)
    if args.vae_path:
        from diffusers import AutoencoderKL

        vp = Path(args.vae_path)
        pipe.vae = AutoencoderKL.from_pretrained(str(vp)) if vp.is_dir() else AutoencoderKL.from_single_file(str(vp))
        logger.info("Using external VAE: %s", args.vae_path)

    unet, vae = pipe.unet, pipe.vae
    tokenizers = [pipe.tokenizer] + ([pipe.tokenizer_2] if is_sdxl else [])
    text_encoders = [pipe.text_encoder] + ([pipe.text_encoder_2] if is_sdxl else [])
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    prediction_type = noise_scheduler.config.prediction_type
    logger.info("Noise schedule: %s, prediction_type=%s", noise_scheduler.__class__.__name__, prediction_type)

    for m in [unet, vae] + text_encoders:
        m.requires_grad_(False)

    # ---------------------------------------------------------------- cache latents
    vae_dtype = torch.float32 if (is_sdxl or device.type != "cuda") else weight_dtype
    vae.to(device, dtype=vae_dtype)
    vae.eval()
    scaling = float(vae.config.scaling_factor)

    buckets: Dict[Tuple[int, int], List[int]] = {}
    cached: List[Dict[str, Any]] = []
    logger.info("Encoding %d images to latents at %d px buckets…", len(samples), args.resolution)
    with torch.no_grad():
        for i, s in enumerate(samples):
            with Image.open(s["path"]) as im:
                im = im.convert("RGB")
                w, h = im.size
                bw, bh = compute_bucket(w, h, args.resolution)
                crop = (0, 0)
                if (w, h) != (bw, bh):
                    im, crop = fit_cover(im, bw, bh)
                variants = [im] + ([im.transpose(Image.FLIP_LEFT_RIGHT)] if args.flip_aug else [])
                for v in variants:
                    arr = torch.from_numpy(np.asarray(v, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
                    lat = vae.encode(arr.to(device, dtype=vae_dtype)).latent_dist.sample() * scaling
                    if torch.isnan(lat).any():
                        raise RuntimeError(f"VAE produced NaN latents for {s['path'].name}; try --vae_path with an fp16-fixed VAE.")
                    entry = {"latents": lat.squeeze(0).to("cpu", dtype=torch.float16), "caption": s["caption"], "repeats": s["repeats"], "size": (bw, bh),
                             "orig": (w, h), "crop": crop, "name": s["path"].name}
                    buckets.setdefault((bw, bh), []).append(len(cached))
                    cached.append(entry)
            if (i + 1) % 10 == 0 or i + 1 == len(samples):
                print(f"CACHE {i + 1}/{len(samples)} latents encoded", flush=True)
    vae.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info("Buckets: %s", ", ".join(f"{k[0]}x{k[1]}:{len(v)}" for k, v in buckets.items()))

    # ---------------------------------------------------------------- text encoders
    for te in text_encoders:
        te.to(device, dtype=weight_dtype if not args.train_text_encoder else torch.float32)
        te.eval()

    def encode(prompts: List[str]):
        if is_sdxl:
            return encode_prompt_sdxl(text_encoders, tokenizers, prompts, device)
        return encode_prompt_sd(text_encoders[0], tokenizers[0], prompts, device)

    text_cache: Dict[str, Tuple[Any, Any]] = {}
    if not args.train_text_encoder:
        logger.info("Caching text embeddings…")
        with torch.no_grad():
            uniq = sorted({c["caption"] for c in cached} | ({""} if args.caption_dropout > 0 else set()))
            if args.shuffle_tags:
                logger.info("--shuffle_tags requested: embeddings are computed live per step for shuffled captions.")
            for cap in uniq:
                emb, pooled = encode([cap])
                text_cache[cap] = (emb.to("cpu"), pooled.to("cpu") if pooled is not None else None)
        if not args.shuffle_tags:
            for te in text_encoders:
                te.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---------------------------------------------------------------- LoRA adapters
    unet.to(device, dtype=weight_dtype)
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    unet_cfg = LoraConfig(r=args.network_dim, lora_alpha=args.network_alpha, init_lora_weights="gaussian", target_modules=UNET_TARGETS[args.network_targets], lora_dropout=args.network_dropout)
    unet.add_adapter(unet_cfg)
    params_unet = [p for p in unet.parameters() if p.requires_grad]
    param_groups = [{"params": params_unet, "lr": args.learning_rate}]
    if args.train_text_encoder:
        te_cfg = LoraConfig(r=args.network_dim, lora_alpha=args.network_alpha, init_lora_weights="gaussian", target_modules=TE_TARGETS)
        params_te = []
        for te in text_encoders:
            te.add_adapter(te_cfg)
            if args.gradient_checkpointing and hasattr(te, "gradient_checkpointing_enable"):
                te.gradient_checkpointing_enable()
            params_te += [p for p in te.parameters() if p.requires_grad]
        param_groups.append({"params": params_te, "lr": args.text_encoder_lr or args.learning_rate * 0.5})
    if mp != "no":
        cast_training_params([unet] + (text_encoders if args.train_text_encoder else []), dtype=torch.float32)
    n_params = sum(p.numel() for g in param_groups for p in g["params"])
    logger.info("Trainable LoRA parameters: %s (rank %d, alpha %s, targets %s)", f"{n_params:,}", args.network_dim, args.network_alpha, args.network_targets)

    # ---------------------------------------------------------------- optimizer
    opt_name = args.optimizer_type.lower()
    if opt_name == "auto":
        opt_name = "adamw"  # a LoRA has few weights, so 8-bit optimizer state saves almost nothing
    optimizer = None
    if opt_name == "adamw8bit":
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(param_groups, weight_decay=args.weight_decay)
        except Exception as exc:
            logger.warning("bitsandbytes AdamW8bit unavailable (%s); using torch AdamW.", exc)
            opt_name = "adamw"
    if opt_name == "prodigy":
        try:
            from prodigyopt import Prodigy

            for g in param_groups:
                g["lr"] = 1.0
            optimizer = Prodigy(param_groups, weight_decay=args.weight_decay, use_bias_correction=True, safeguard_warmup=True)
        except Exception as exc:
            logger.warning("prodigyopt unavailable (%s); using torch AdamW.", exc)
            opt_name = "adamw"
    if optimizer is None:
        try:
            optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, fused=device.type == "cuda")
        except Exception:
            optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    logger.info("Optimizer: %s | LR %.2e | scheduler %s", opt_name, args.learning_rate, args.lr_scheduler)

    # ---------------------------------------------------------------- schedule
    def build_epoch() -> List[List[int]]:
        batches: List[List[int]] = []
        for key, idxs in buckets.items():
            expanded = [i for i in idxs for _ in range(cached[i]["repeats"])]
            random.shuffle(expanded)
            for b in range(0, len(expanded), args.train_batch_size):
                batches.append(expanded[b:b + args.train_batch_size])
        random.shuffle(batches)
        return batches

    batches_per_epoch = len(build_epoch())
    steps_per_epoch = math.ceil(batches_per_epoch / args.gradient_accumulation_steps)
    total_steps = steps_per_epoch * args.max_train_epochs
    if args.max_train_steps > 0:
        total_steps = min(total_steps, args.max_train_steps)
    lr_scheduler = get_scheduler(args.lr_scheduler, optimizer=optimizer, num_warmup_steps=args.lr_warmup_steps, num_training_steps=total_steps)
    # fp16 needs loss scaling; bf16/fp32 do not.  torch.amp.GradScaler is the non-deprecated API (torch >= 2.3).
    scaler = torch.amp.GradScaler("cuda") if (mp == "fp16" and device.type == "cuda") else None
    logger.info("Plan: %d epochs × %d steps = %d optimizer steps (batch %d, accumulation %d)", args.max_train_epochs, steps_per_epoch, total_steps, args.train_batch_size, args.gradient_accumulation_steps)
    print(f"PLAN total_steps={total_steps} steps_per_epoch={steps_per_epoch} epochs={args.max_train_epochs}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def save_adapter(path: Path, step: int, epoch: int, loss_history: List[Dict[str, float]]) -> Dict[str, Any]:
        save_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.save_precision]
        tensors = peft_to_kohya(get_peft_model_state_dict(unet), "lora_unet_", args.network_alpha, save_dtype)
        if args.train_text_encoder:
            prefixes = ["lora_te1_", "lora_te2_"] if is_sdxl else ["lora_te_"]
            for te, pref in zip(text_encoders, prefixes):
                tensors.update(peft_to_kohya(get_peft_model_state_dict(te), pref, args.network_alpha, save_dtype))
        arch_tag = {"sdxl": "stable-diffusion-xl-v1-base/lora", "sd2": "stable-diffusion-v2-768/lora", "sd15": "stable-diffusion-v1/lora"}[arch]
        base_version = {"sdxl": "sdxl_base_v1-0", "sd2": "sd_v2", "sd15": "sd_v1"}[arch]
        extra = {}
        try:
            extra = json.loads(args.metadata_json or "{}")
        except Exception:
            pass
        meta = {
            "modelspec.sai_model_spec": "1.0.0",
            "modelspec.architecture": arch_tag,
            "modelspec.implementation": "diffusers",
            "modelspec.title": args.output_name,
            "modelspec.resolution": f"{args.resolution}x{args.resolution}",
            "modelspec.date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "modelspec.description": "LoRA trained with Geekatplay LoRA Maker (built-in Diffusers/PEFT trainer)",
            "ss_base_model_version": base_version,
            "ss_sd_model_name": Path(args.pretrained_model_name_or_path).name,
            "ss_network_module": "networks.lora",
            "ss_network_dim": str(args.network_dim),
            "ss_network_alpha": str(args.network_alpha),
            "ss_learning_rate": str(args.learning_rate),
            "ss_num_epochs": str(args.max_train_epochs),
            "ss_epoch": str(epoch),
            "ss_steps": str(step),
            "ss_max_train_steps": str(total_steps),
            "ss_batch_size_per_device": str(args.train_batch_size),
            "ss_gradient_accumulation_steps": str(args.gradient_accumulation_steps),
            "ss_resolution": f"({args.resolution}, {args.resolution})",
            "ss_optimizer": opt_name,
            "ss_lr_scheduler": args.lr_scheduler,
            "ss_mixed_precision": mp,
            "ss_noise_offset": str(args.noise_offset),
            "ss_min_snr_gamma": str(args.min_snr_gamma),
            "ss_num_train_images": str(len(samples)),
            "ss_training_engine": "geekatplay-builtin-diffusers-peft",
            "ss_loss_history": json.dumps(loss_history[-200:]),
            **{k: str(v) for k, v in extra.items()},
        }
        save_file(tensors, str(path), metadata=meta)
        return {"path": str(path), "tensors": len(tensors), "size_mb": round(path.stat().st_size / 1024 ** 2, 2)}

    # ---------------------------------------------------------------- learning check
    # The same images, noise and timesteps before and after training.  Per-step losses jump with the random
    # timestep, so only a fixed batch shows whether the adapter learned.  Own generator: training stays reproducible.
    eval_gen = torch.Generator().manual_seed(args.seed)
    eval_items = []
    for k in range(8):
        item = cached[(k * len(cached)) // 8]
        eval_items.append((item, torch.randn(item["latents"].shape, generator=eval_gen), int(noise_scheduler.config.num_train_timesteps * (k + 0.5) / 8)))

    def fixed_batch_loss() -> float:
        trained = [unet] + (text_encoders if args.train_text_encoder else [])
        for m in trained:
            m.eval()
        total = 0.0
        with torch.no_grad():
            for item, noise_cpu, step_t in eval_items:
                lat = item["latents"].unsqueeze(0).to(device, dtype=weight_dtype)
                nz = noise_cpu.unsqueeze(0).to(device, dtype=weight_dtype)
                ts = torch.tensor([step_t], device=device).long()
                with torch.autocast(device_type=device.type, dtype=weight_dtype, enabled=(mp != "no" and device.type == "cuda")):
                    emb, pool = encode([item["caption"]]) if args.train_text_encoder else text_cache[item["caption"]]
                    cond = None
                    if is_sdxl:
                        ids = [item["orig"][1], item["orig"][0], item["crop"][1], item["crop"][0], item["size"][1], item["size"][0]]
                        cond = {"text_embeds": pool.to(device, dtype=weight_dtype), "time_ids": torch.tensor([ids], device=device, dtype=weight_dtype)}
                    out = unet(noise_scheduler.add_noise(lat, nz, ts), ts, encoder_hidden_states=emb.to(device, dtype=weight_dtype), added_cond_kwargs=cond).sample
                goal = noise_scheduler.get_velocity(lat, nz, ts) if prediction_type == "v_prediction" else nz
                total += float(F.mse_loss(out.float(), goal.float()))
        for m in trained:
            m.train()
        return total / len(eval_items)

    loss_before = fixed_batch_loss()

    # ---------------------------------------------------------------- train
    unet.train()
    if args.train_text_encoder:
        for te in text_encoders:
            te.train()
    # How far each part of the network has moved: size of the weight change B·A per block, reported while training.
    lora_pairs: Dict[str, Dict[str, Any]] = {}
    for pname, param in unet.named_parameters():
        for kind in ("lora_A", "lora_B"):
            if f".{kind}." in pname and param.requires_grad:
                lora_pairs.setdefault(pname.split(f".{kind}.")[0], {})[kind] = param
    layer_groups: Dict[str, List[Dict[str, Any]]] = {}
    for mod, pair in lora_pairs.items():
        if len(pair) == 2:
            parts = mod.split(".")
            block = "mid" if parts[0] == "mid_block" else f"{parts[0].replace('_blocks', '')}{parts[1]}" if len(parts) > 1 else parts[0]
            role = "self-attn" if ".attn1." in mod else "cross-attn" if ".attn2." in mod else "feed-forward" if ".ff." in mod else "proj"
            layer_groups.setdefault(f"{block} {role}", []).append(pair)
    order = {"down": 0, "mid": 1, "up": 2}
    layer_names = sorted(layer_groups, key=lambda n: (order.get(n.rstrip("0123456789 ").split(" ")[0].rstrip("0123456789"), 3), n.split(" ")[0], ["self-attn", "cross-attn", "feed-forward", "proj"].index(n.split(" ", 1)[1])))
    lora_scale = float(args.network_alpha) / max(1, args.network_dim)
    layers_every = max(1, total_steps // 48)

    def report_layers(step: int, with_names: bool = False) -> None:
        norms = []
        with torch.no_grad():
            for name in layer_names:
                sq = 0.0
                for pair in layer_groups[name]:
                    a, b = pair["lora_A"].float().flatten(1), pair["lora_B"].float().flatten(1)
                    sq += float(((b.T @ b) * (a @ a.T)).sum().clamp_min(0))  # ‖B·A‖² without forming the full matrix
                norms.append(round(lora_scale * (sq / len(layer_groups[name])) ** 0.5, 6))
        print("LAYERS " + json.dumps({"step": step, "norms": norms, **({"names": layer_names} if with_names else {})}), flush=True)

    if layer_names:
        report_layers(0, with_names=True)
    global_step = 0
    ema_loss: Optional[float] = None
    loss_history: List[Dict[str, float]] = []
    autocast_ctx = torch.autocast(device_type=device.type, dtype=weight_dtype, enabled=(mp != "no" and device.type == "cuda"))
    done = False
    epoch = 0

    for epoch in range(1, args.max_train_epochs + 1):
        if done:
            break
        batches = build_epoch()
        micro = 0
        for batch_idx in batches:
            entries = [cached[i] for i in batch_idx]
            latents = torch.stack([e["latents"] for e in entries]).to(device, dtype=weight_dtype)
            bw, bh = entries[0]["size"]
            captions = []
            for e in entries:
                cap = e["caption"]
                if args.caption_dropout > 0 and random.random() < args.caption_dropout:
                    cap = ""
                elif args.shuffle_tags:
                    cap = shuffle_caption(cap)
                captions.append(cap)

            if args.train_text_encoder or args.shuffle_tags:
                ctx = torch.enable_grad() if args.train_text_encoder else torch.no_grad()
                with ctx, autocast_ctx:
                    prompt_embeds, pooled = encode(captions)
            else:
                embs = [text_cache[c] for c in captions]
                prompt_embeds = torch.cat([e[0] for e in embs]).to(device, dtype=weight_dtype)
                pooled = torch.cat([e[1] for e in embs]).to(device, dtype=weight_dtype) if embs[0][1] is not None else None

            noise = torch.randn_like(latents)
            if args.noise_offset > 0:
                noise = noise + args.noise_offset * torch.randn(latents.shape[0], latents.shape[1], 1, 1, device=device, dtype=latents.dtype)
            bsz = latents.shape[0]
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
            noisy = noise_scheduler.add_noise(latents, noise, timesteps)
            if prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                target = noise

            added = None
            if is_sdxl:
                # SDXL micro-conditioning: (original_h, original_w, crop_top, crop_left, target_h, target_w) per sample.
                time_ids = torch.tensor([[e["orig"][1], e["orig"][0], e["crop"][1], e["crop"][0], bh, bw] for e in entries], device=device, dtype=weight_dtype)
                added = {"text_embeds": pooled.to(dtype=weight_dtype), "time_ids": time_ids}

            with autocast_ctx:
                pred = unet(noisy, timesteps, encoder_hidden_states=prompt_embeds.to(dtype=weight_dtype), added_cond_kwargs=added).sample
            loss = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=list(range(1, pred.ndim)))
            if args.min_snr_gamma > 0:
                snr = compute_snr(noise_scheduler, timesteps)
                weights = torch.stack([snr, args.min_snr_gamma * torch.ones_like(timesteps)], dim=1).min(dim=1)[0]
                weights = weights / snr if prediction_type != "v_prediction" else weights / (snr + 1)
                loss = loss * weights
            loss = loss.mean() / args.gradient_accumulation_steps
            if not torch.isfinite(loss):
                raise RuntimeError("Loss became NaN/Inf. Lower the learning rate or use bf16/fp32.")
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            micro += 1

            if micro % args.gradient_accumulation_steps == 0 or micro == len(batches):
                all_params = [p for g in param_groups for p in g["params"]]
                if scaler:
                    scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, args.max_grad_norm))  # size before clipping
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_loss = float(loss.item() * args.gradient_accumulation_steps)
                ema_loss = step_loss if ema_loss is None else 0.9 * ema_loss + 0.1 * step_loss
                lr_now = lr_scheduler.get_last_lr()[0]
                t_mean = float(timesteps.float().mean())
                loss_history.append({"step": global_step, "loss": round(step_loss, 5), "lr": lr_now, "t": round(t_mean, 1), "gn": round(grad_norm, 5)})
                print(f"{global_step}/{total_steps} loss={step_loss:.4f} avr_loss={ema_loss:.4f} lr={lr_now:.2e} t={t_mean:.0f} gn={grad_norm:.4f} epoch={epoch}/{args.max_train_epochs}", flush=True)
                if layer_names and (global_step % layers_every == 0 or global_step == total_steps):
                    report_layers(global_step)
                if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                    done = True
                    break

        if args.save_every_n_epochs and epoch % args.save_every_n_epochs == 0 and epoch < args.max_train_epochs and not done:
            ck = out_dir / f"{args.output_name}-{epoch:06d}.safetensors"
            info = save_adapter(ck, global_step, epoch, loss_history)
            print(f"CHECKPOINT epoch={epoch} file={ck} size_mb={info['size_mb']}", flush=True)

    # ---------------------------------------------------------------- save
    loss_after = fixed_batch_loss()
    logger.info("Loss on a fixed batch: %.5f before training, %.5f after", loss_before, loss_after)
    unet.eval()
    final = out_dir / f"{args.output_name}.safetensors"
    info = save_adapter(final, global_step, epoch, loss_history)
    elapsed = round(time.time() - t0, 1)
    logger.info("Saved LoRA: %s (%.2f MB, %d tensors) in %.1fs", final, info["size_mb"], info["tensors"], elapsed)
    summary = {
        "output": str(final.resolve()),
        "arch": arch,
        "steps": global_step,
        "epochs": epoch,
        "images": len(samples),
        "initial_loss": loss_history[0]["loss"] if loss_history else None,
        "final_loss": ema_loss,
        "fixed_batch_loss_before": round(loss_before, 6),
        "fixed_batch_loss_after": round(loss_after, 6),
        "loss_history": loss_history,
        "trainable_params": n_params,
        "optimizer": opt_name,
        "mixed_precision": mp,
        "device": str(device),
        "duration_seconds": elapsed,
        "size_mb": info["size_mb"],
        "tensor_count": info["tensors"],
    }
    print("TRAINER_RESULT " + json.dumps(summary), flush=True)
    del unet, vae, text_encoders, pipe
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
