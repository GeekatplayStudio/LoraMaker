"""Hardware Auto-Detection & Adaptive Scaling Service
Geekatplay Studio - Vladimir Chopine
Repository: https://github.com/GeekatplayStudio/LoraMaker.git

Dynamically detects user GPU hardware, computes VRAM constraints,
and recommends optimal training & inference configurations across hardware tiers:
- Ultra Tier (24GB+): FLUX.1 Dev, SDXL Full, Hunyuan/Wan Video, rank 32-64, batch size 2-4
- High Tier (16GB - 23GB): FLUX.1 Schnell, SDXL, Wan Video, rank 16-32, batch size 1-2
- Mid Tier (10GB - 15GB): SDXL Optimized, rank 16, batch size 1, fp16 + gradient checkpointing
- Entry Tier (6GB - 9GB): SDXL Low-VRAM / SD1.5, rank 8, 8-bit AdamW, CPU offloading
- CPU / MPS Fallback: Minimal memory profile with advisory telemetry
"""

import subprocess
import os
import psutil
import torch
from typing import Dict, Any, Optional

class HardwareService:
    @staticmethod
    def _driver_free_gb(uuid: str) -> Optional[float]:
        """Free memory according to the NVIDIA driver.  On Windows PyTorch leaves out most of what other programs hold."""
        gpu = ["-i", uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"] if uuid else ["-i", "0"]
        try:
            res = subprocess.run(["nvidia-smi", *gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return round(float(res.stdout.strip().splitlines()[0]) / 1024, 2)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    @staticmethod
    def get_hardware_profile() -> Dict[str, Any]:
        """Detect and return complete system hardware profile with intelligent tuning recommendations."""
        cuda_available = torch.cuda.is_available()
        mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        
        # System RAM
        vm = psutil.virtual_memory()
        total_ram_gb = round(vm.total / (1024 ** 3), 2)
        available_ram_gb = round(vm.available / (1024 ** 3), 2)
        cpu_count = psutil.cpu_count(logical=True)
        cpu_physical = psutil.cpu_count(logical=False) or cpu_count

        if cuda_available:
            dev_idx = 0
            gpu_name = torch.cuda.get_device_name(dev_idx)
            props = torch.cuda.get_device_properties(dev_idx)
            total_vram_bytes = props.total_memory
            total_vram_gb = round(total_vram_bytes / (1024 ** 3), 2)
            
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(dev_idx)
                free_vram_gb = round(free_bytes / (1024 ** 3), 2)
                driver_free = HardwareService._driver_free_gb(str(getattr(props, "uuid", "") or ""))
                if driver_free is not None:
                    free_vram_gb = min(free_vram_gb, driver_free)
            except Exception:
                free_vram_gb = total_vram_gb

            compute_capability = f"{props.major}.{props.minor}"
            supports_bf16 = props.major >= 8  # Ampere (30xx), Ada (40xx), Hopper (H100)
            gpu_count = torch.cuda.device_count()
            backend = "cuda"
        elif mps_available:
            gpu_name = "Apple Silicon (MPS GPU)"
            total_vram_gb = round(total_ram_gb * 0.75, 2)  # Unified memory estimation
            free_vram_gb = round(available_ram_gb * 0.75, 2)
            compute_capability = "Apple Metal"
            supports_bf16 = True
            gpu_count = 1
            backend = "mps"
        else:
            gpu_name = "CPU Only (No discrete GPU detected)"
            total_vram_gb = 0.0
            free_vram_gb = 0.0
            compute_capability = "N/A"
            supports_bf16 = False
            gpu_count = 0
            backend = "cpu"

        # Determine Tier
        if total_vram_gb >= 23.0:
            tier_id = "ultra"
            tier_name = "Ultra Studio Tier (24GB+)"
            badge_color = "#10b981"  # Emerald
            recommended_models = ["flux-1-dev", "sdxl-1.0", "sd-1.5", "sd3-medium", "wan-2.1-t2v", "hunyuan-video"]
            rec_batch_size = 2 if total_vram_gb >= 24.0 else 1
            rec_grad_accum = 1
            rec_rank = 32
            rec_optimizer = "AdamW"
            rec_mixed_precision = "bf16" if supports_bf16 else "fp16"
            rec_gradient_checkpointing = False
            rec_resolution = 1024
            can_train_flux = True
            can_train_video = True
            can_train_sdxl = True
        elif total_vram_gb >= 15.0:
            tier_id = "high"
            tier_name = "High Performance Tier (16GB - 23GB)"
            badge_color = "#3b82f6"  # Blue
            recommended_models = ["sdxl-1.0", "flux-1-dev", "sd-1.5", "ltx-video"]
            rec_batch_size = 1
            rec_grad_accum = 2
            rec_rank = 16
            rec_optimizer = "AdamW8bit" if not supports_bf16 else "AdamW"
            rec_mixed_precision = "bf16" if supports_bf16 else "fp16"
            rec_gradient_checkpointing = True
            rec_resolution = 1024
            can_train_flux = True
            can_train_video = True
            can_train_sdxl = True
        elif total_vram_gb >= 9.5:
            tier_id = "mid"
            tier_name = "Mid-Range Tier (10GB - 15GB)"
            badge_color = "#f59e0b"  # Amber
            recommended_models = ["sdxl-1.0", "sd-1.5"]
            rec_batch_size = 1
            rec_grad_accum = 4
            rec_rank = 16
            rec_optimizer = "AdamW8bit"
            rec_mixed_precision = "fp16"
            rec_gradient_checkpointing = True
            rec_resolution = 1024
            can_train_flux = False  # requires extreme quantization
            can_train_video = False
            can_train_sdxl = True
        elif total_vram_gb >= 5.5:
            tier_id = "entry"
            tier_name = "Entry / Low-VRAM Tier (6GB - 9GB)"
            badge_color = "#ec4899"  # Pink
            recommended_models = ["sd-1.5", "sdxl-1.0"]
            rec_batch_size = 1
            rec_grad_accum = 4
            rec_rank = 8
            rec_optimizer = "AdamW8bit"
            rec_mixed_precision = "fp16"
            rec_gradient_checkpointing = True
            rec_resolution = 768
            can_train_flux = False
            can_train_video = False
            can_train_sdxl = True
        else:
            tier_id = "cpu_fallback"
            tier_name = "CPU / Minimal Memory Fallback (<6GB)"
            badge_color = "#ef4444"  # Red
            recommended_models = ["sd-1.5"]
            rec_batch_size = 1
            rec_grad_accum = 8
            rec_rank = 4
            rec_optimizer = "AdamW"
            rec_mixed_precision = "no"
            rec_gradient_checkpointing = True
            rec_resolution = 512
            can_train_flux = False
            can_train_video = False
            can_train_sdxl = False

        return {
            "backend": backend,
            "cuda_available": cuda_available,
            "device_name": gpu_name,
            "total_vram_gb": total_vram_gb,
            "free_vram_gb": free_vram_gb,
            "compute_capability": compute_capability,
            "supports_bf16": supports_bf16,
            "gpu_count": gpu_count,
            "system_ram_gb": total_ram_gb,
            "available_ram_gb": available_ram_gb,
            "cpu_cores_logical": cpu_count,
            "cpu_cores_physical": cpu_physical,
            "tier_id": tier_id,
            "tier_name": tier_name,
            "badge_color": badge_color,
            "recommendations": {
                "batch_size": rec_batch_size,
                "gradient_accumulation_steps": rec_grad_accum,
                "lora_rank": rec_rank,
                "optimizer": rec_optimizer,
                "mixed_precision": rec_mixed_precision,
                "gradient_checkpointing": rec_gradient_checkpointing,
                "resolution": rec_resolution,
                "recommended_models": recommended_models,
                "can_train_flux": can_train_flux,
                "can_train_video": can_train_video,
                "can_train_sdxl": can_train_sdxl
            }
        }

    @classmethod
    def get_auto_tuned_params(
        cls,
        base_model: str,
        dataset_frame_count: int = 50,
        desired_epochs: Optional[int] = None
    ) -> Dict[str, Any]:
        """Hardware- and architecture-aware defaults (batch, precision, optimizer, repeats/epochs)."""
        from app.core.architectures import ARCHITECTURE_BY_ID

        hw = cls.get_hardware_profile()
        vram = hw.get("total_vram_gb", 0.0)
        cuda = hw.get("cuda_available", False)
        is_ampere_plus = hw.get("supports_bf16", False)
        spec = ARCHITECTURE_BY_ID.get(base_model, ARCHITECTURE_BY_ID["sdxl-1.0"])
        family = spec["family"]

        resolution = spec["resolution"]
        rank, alpha, lr = spec["default_rank"], spec["default_alpha"], spec["default_lr"]
        mixed_prec = ("bf16" if is_ampere_plus else "fp16") if cuda else "no"
        optimizer = "adamw8bit" if cuda else "adamw"
        grad_ckpt = True
        if family == "flux":
            batch_size = 1
            grad_accum = 1 if vram >= 23 else (2 if vram >= 16 else 4)
        elif family in ("zimage", "qwen_image", "flux2"):
            batch_size = 1
            grad_accum = 1 if vram >= 16 else 2
        elif family in ("wan", "minimax_h3", "hunyuan_video", "ltx2", "video", "dit"):
            batch_size = 1
            grad_accum = 1 if vram >= 23 else 2
        elif family == "sdxl":
            batch_size = 2 if vram >= 20 else 1
            grad_accum = 1 if vram >= 12 else (2 if vram >= 8 else 4)
            if cuda and vram < 8:
                resolution = 768
            if not cuda:
                resolution, rank, alpha = 512, 8, 8
        else:  # sd15 / sd2 / sd3
            batch_size = 4 if vram >= 20 else (2 if vram >= 10 else 1)
            grad_accum = 1 if vram >= 8 else 2
            if not cuda:
                resolution, rank, alpha, batch_size = 512, 8, 8, 1

        if cuda and family in ("sdxl", "sd15", "sd2"):
            # Measured on SDXL at 1024 px: without gradient checkpointing a step takes 31 % less time and gives the same numbers,
            # but needs about 14 GB instead of 7.  Use it only when that much is really free.
            need = (16 + 7 * (batch_size - 1)) if family == "sdxl" else (6 + 2 * (batch_size - 1))
            grad_ckpt = float(hw.get("free_vram_gb") or 0) < need
            optimizer = "adamw"  # a LoRA has few weights, so 8-bit optimizer state saves almost nothing
        target_steps = 1200 if family in ("sdxl", "flux", "zimage", "qwen_image", "flux2") else (800 if family in ("wan", "minimax_h3", "hunyuan_video", "ltx2") else 1500)
        images = max(1, dataset_frame_count)
        repeats = max(1, min(20, round(target_steps / (images * 10))))
        epochs = desired_epochs or max(2, min(20, round(target_steps / max(1, images * repeats))))
        est_steps = images * repeats * epochs // max(1, batch_size * grad_accum)
        return {
            "base_model": base_model,
            "family": family,
            "resolution": resolution,
            "batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "lora_rank": rank,
            "lora_alpha": alpha,
            "learning_rate": lr,
            "optimizer_type": optimizer,
            "mixed_precision": mixed_prec,
            "gradient_checkpointing": grad_ckpt,
            "recommended_repeats": repeats,
            "recommended_epochs": epochs,
            "target_total_steps": est_steps,
            "vram_tier": hw.get("tier_name"),
            "device_name": hw.get("device_name"),
            "notes": ("CPU-only: expect hours per epoch; keep resolution 512 and rank 8." if not cuda else
                      ("Low VRAM: 8-bit AdamW + gradient checkpointing enabled." if vram < 12 else "GPU tier allows full defaults.")),
        }
