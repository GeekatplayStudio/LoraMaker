"""Architecture registry for LoRA training targets.

Every entry describes *what* a base architecture is and *how* it can be trained
locally.  Nothing here asserts that a trainer is installed; the
TrainingService resolves availability at runtime by probing the filesystem.

Backends
--------
- ``builtin``  : the bundled PyTorch/Diffusers/PEFT trainer shipped with this
                 repository (``app/services/lora_trainer_worker.py``).  Needs
                 only the project's own virtual environment.  SD1.x/SD2.x/SDXL.
- ``kohya``    : kohya-ss ``sd-scripts`` launched as a subprocess.  Needs a
                 configured ``KOHYA_ROOT`` and a Python interpreter that can
                 import the sd-scripts ``library`` package.  FLUX.1 / SD3.
- ``musubi``   : kohya-ss ``musubi-tuner`` launched as a subprocess (its own
                 virtual environment, ``MUSUBI_ROOT`` / ``MUSUBI_PYTHON``).
                 Z-Image, Qwen-Image, Wan 2.1/2.2, MiniMax-H3, HunyuanVideo.
                 Three steps per run: latent cache, text-encoder cache, train.
- ``external`` : no verified local integration.  The studio still prepares
                 the dataset and writes a hand-off manifest with instructions.

Component specs (``components``) name the companion files a backend needs and
where they usually live inside a ComfyUI-style model folder.  ``reject`` lists
quantisation kinds the trainer refuses (musubi rejects ComfyUI fp8_scaled
files, for example) so the registry never offers a file that cannot train.
"""

from __future__ import annotations

from typing import Any, Dict, List

FAMILY_LABELS = {
    "sd15": "Stable Diffusion 1.x",
    "sd2": "Stable Diffusion 2.x",
    "sdxl": "Stable Diffusion XL",
    "sd3": "Stable Diffusion 3.x",
    "flux": "FLUX.1",
    "flux2": "FLUX.2",
    "zimage": "Z-Image",
    "qwen_image": "Qwen-Image",
    "qwen_image_2_1": "Qwen-Image 2.1",
    "wan": "Wan 2.x video",
    "minimax_h3": "MiniMax-H3 (Hailuo 3)",
    "hunyuan_video": "HunyuanVideo",
    "ltx2": "LTX-2 video",
    "video": "Video diffusion",
    "dit": "Diffusion transformer",
}

# Companion model lookups (patterns are matched against lower-cased file names inside the listed folders).
_CLIP_L = {"patterns": ["clip_l"], "folders": ["clip", "text_encoders"]}
_T5XXL = {"patterns": ["t5xxl", "t5-xxl", "t5_xxl"], "folders": ["clip", "text_encoders"]}
_FLUX_AE = {"patterns": ["ae.safetensors", "flux_vae", "flux1-vae"], "folders": ["vae"]}
_QWEN25_VL = {"patterns": ["qwen_2.5_vl_7b"], "folders": ["text_encoders", "clip"], "reject": ["fp8_scaled"]}
_QWEN_IMAGE_VAE = {"patterns": ["qwen_image_vae"], "folders": ["vae"]}
_QWEN3_4B = {"patterns": ["qwen_3_4b"], "folders": ["text_encoders", "clip"], "reject": ["fp8_scaled", "fp8", "fp4"]}
_UMT5 = {"patterns": ["umt5-xxl-enc-bf16", "umt5_xxl_fp16", "umt5-xxl", "umt5_xxl"], "folders": ["text_encoders", "clip"], "reject": ["fp8_scaled"]}
_WAN_VAE = {"patterns": ["wan_2.1_vae", "wan2_1_vae", "wan2.1_vae"], "folders": ["vae"]}
_H3_VIDEO_VAE = {"patterns": ["minimax_h3_video_vae"], "folders": ["vae"]}
_H3_AUDIO_VAE = {"patterns": ["minimax_h3_audio_vae"], "folders": ["vae"]}
_H3_TE = {"patterns": ["qwen3vl_32b_minimax_h3_int8_convrot", "qwen3vl_32b_minimax_h3_bf16"], "folders": ["text_encoders", "clip"], "reject": ["nvfp4"]}
_HV_TE1 = {"patterns": ["llava_llama3_fp16", "llava_llama3"], "folders": ["text_encoders", "clip"]}
_HV_VAE = {"patterns": ["hunyuan_video_vae"], "folders": ["vae"]}

ARCHITECTURES: List[Dict[str, Any]] = [
    # ------------------------------------------------------------------ Z-Image (musubi)
    {
        "id": "z-image-base",
        "name": "Z-Image (base)",
        "family": "zimage",
        "category": "image",
        "is_turbo": False,
        "description": "6B single-stream DiT (Tongyi). Trains in musubi-tuner on 12-16 GB with fp8 + block swap. Use the base model for training; LoRAs load on Turbo too.",
        "resolution": 1024,
        "default_rank": 32, "default_alpha": 32, "default_lr": 1e-4, "default_epochs": 10,
        "backends": ["musubi"],
        "checkpoint_families": ["zimage"],
        "checkpoint_reject": ["fp8", "fp8_scaled", "int8_convrot", "nvfp4"],
        "checkpoint_prefer": ["z_image_bf16", "z-image-base", "zimage_base"],
        "components": {"vae": _FLUX_AE, "text_encoder": _QWEN3_4B},
        "musubi": {"prefix": "zimage", "network_module": "networks.lora_zimage", "timestep_sampling": "shift", "discrete_flow_shift": 2.0, "max_blocks_to_swap": 28,
                   "cache_te_flag": "--text_encoder", "fp8_te_flag": "--fp8_llm", "generate": "zimage_generate_image.py", "generate_kind": "image", "guidance_scale": 4.0, "infer_steps": 28},
        "hf_repos": ["Tongyi-MAI/Z-Image"],
        "min_vram_gb": 12,
        "output_arch_tag": "z-image/lora",
    },
    {
        "id": "z-image-turbo",
        "name": "Z-Image Turbo",
        "family": "zimage",
        "category": "image",
        "is_turbo": True,
        "description": "8-step distilled Z-Image. Training directly on Turbo works but the base model is recommended; a Turbo LoRA renders with guidance 0.",
        "resolution": 1024,
        "default_rank": 32, "default_alpha": 32, "default_lr": 1e-4, "default_epochs": 10,
        "backends": ["musubi"],
        "checkpoint_families": ["zimage"],
        "checkpoint_reject": ["fp8", "fp8_scaled", "int8_convrot", "nvfp4"],
        "checkpoint_prefer": ["z_image_turbo", "zimageturbo", "z-image-turbo"],
        "components": {"vae": _FLUX_AE, "text_encoder": _QWEN3_4B},
        "musubi": {"prefix": "zimage", "network_module": "networks.lora_zimage", "timestep_sampling": "shift", "discrete_flow_shift": 2.0, "max_blocks_to_swap": 28,
                   "cache_te_flag": "--text_encoder", "fp8_te_flag": "--fp8_llm", "generate": "zimage_generate_image.py", "generate_kind": "image", "guidance_scale": 0.0, "infer_steps": 8},
        "hf_repos": ["Tongyi-MAI/Z-Image-Turbo"],
        "min_vram_gb": 12,
        "output_arch_tag": "z-image-turbo/lora",
    },
    # ------------------------------------------------------------------ Qwen-Image (musubi)
    {
        "id": "qwen-image",
        "name": "Qwen-Image",
        "family": "qwen_image",
        "category": "image",
        "is_turbo": False,
        "description": "20B MMDiT with the Qwen2.5-VL text encoder. musubi-tuner: fp8 + block swap fits 24 GB (16 blocks) or 12 GB (45 blocks). Needs the bf16 transformer (Comfy-Org qwen_image_bf16); fp8 files are rejected by the trainer.",
        "resolution": 1024,
        "default_rank": 16, "default_alpha": 16, "default_lr": 5e-5, "default_epochs": 10,
        "backends": ["musubi"],
        "checkpoint_families": ["qwen_image"],
        "checkpoint_reject": ["fp8", "fp8_scaled", "int8_convrot", "nvfp4", "fp8_hq", "fp8mixed"],
        "checkpoint_prefer": ["qwen_image_bf16", "qwen_image_2512_bf16"],
        "components": {"vae": _QWEN_IMAGE_VAE, "text_encoder": _QWEN25_VL},
        "musubi": {"prefix": "qwen_image", "network_module": "networks.lora_qwen_image", "model_version": "original", "timestep_sampling": "shift", "discrete_flow_shift": 2.2,
                   "max_blocks_to_swap": 45, "cache_te_flag": "--text_encoder", "fp8_te_flag": "--fp8_vl", "generate": "qwen_image_generate_image.py", "generate_kind": "image", "guidance_scale": 4.0, "infer_steps": 25},
        "hf_repos": ["Qwen/Qwen-Image"],
        "min_vram_gb": 12,
        "output_arch_tag": "qwen-image/lora",
    },
    # ------------------------------------------------------------------ Wan (musubi)
    {
        "id": "wan-2.1-t2v-1.3b",
        "name": "Wan 2.1 T2V 1.3B (video)",
        "family": "wan",
        "category": "video",
        "is_turbo": False,
        "description": "Small Wan 2.1 text-to-video model (480p). Fast to train on 8-12 GB; ideal to validate a video dataset before the 14B run. Trains on still images and/or clips.",
        "resolution": 480,
        "default_rank": 32, "default_alpha": 32, "default_lr": 2e-4, "default_epochs": 10,
        "backends": ["musubi"],
        "checkpoint_families": ["wan"],
        "checkpoint_reject": ["fp8", "fp8_scaled", "int8_convrot", "nvfp4"],
        "checkpoint_prefer": ["wan2.1_t2v_1.3b"],
        "checkpoint_size": "1.3B",
        "components": {"t5": _UMT5, "vae": _WAN_VAE},
        "musubi": {"prefix": "wan", "task": "t2v-1.3B", "network_module": "networks.lora_wan", "timestep_sampling": "shift", "discrete_flow_shift": 3.0, "max_blocks_to_swap": 29,
                   "cache_te_flag": "--t5", "fp8_te_flag": "--fp8_t5", "generate": "wan_generate_video.py", "generate_kind": "video", "video_size": [480, 832], "video_length": 33, "infer_steps": 20, "guidance_scale": 5.0},
        "hf_repos": ["Wan-AI/Wan2.1-T2V-1.3B"],
        "min_vram_gb": 8,
        "output_arch_tag": "wan-2.1-t2v-1.3b/lora",
    },
    {
        "id": "wan-2.1-t2v-14b",
        "name": "Wan 2.1 T2V 14B (video)",
        "family": "wan",
        "category": "video",
        "is_turbo": False,
        "description": "Wan 2.1 14B text-to-video (720p). musubi-tuner with fp8 + block swap trains on 24 GB. Needs the fp16/bf16 transformer (fp8_scaled files are rejected).",
        "resolution": 720,
        "default_rank": 32, "default_alpha": 32, "default_lr": 2e-4, "default_epochs": 8,
        "backends": ["musubi"],
        "checkpoint_families": ["wan"],
        "checkpoint_reject": ["fp8", "fp8_scaled", "int8_convrot", "nvfp4"],
        "checkpoint_prefer": ["wan2.1_t2v_14b"],
        "checkpoint_size": "14B",
        "components": {"t5": _UMT5, "vae": _WAN_VAE},
        "musubi": {"prefix": "wan", "task": "t2v-14B", "network_module": "networks.lora_wan", "timestep_sampling": "shift", "discrete_flow_shift": 3.0, "max_blocks_to_swap": 39, "fp8_base": True,
                   "cache_te_flag": "--t5", "fp8_te_flag": "--fp8_t5", "generate": "wan_generate_video.py", "generate_kind": "video", "video_size": [480, 832], "video_length": 33, "infer_steps": 20, "guidance_scale": 5.0},
        "hf_repos": ["Wan-AI/Wan2.1-T2V-14B"],
        "min_vram_gb": 16,
        "output_arch_tag": "wan-2.1-t2v-14b/lora",
    },
    {
        "id": "wan-2.2-t2v-a14b",
        "name": "Wan 2.2 T2V A14B (video, dual DiT)",
        "family": "wan",
        "category": "video",
        "is_turbo": False,
        "description": "Wan 2.2 mixture-of-experts: low-noise + high-noise 14B transformers trained together (timestep boundary 0.875). Needs both fp16 files (Comfy-Org wan2.2_t2v_{low,high}_noise_14B_fp16) and ~64 GB RAM.",
        "resolution": 720,
        "default_rank": 32, "default_alpha": 32, "default_lr": 2e-4, "default_epochs": 8,
        "backends": ["musubi"],
        "checkpoint_families": ["wan"],
        "checkpoint_reject": ["fp8", "fp8_scaled", "int8_convrot", "nvfp4"],
        "checkpoint_prefer": ["wan2.2_t2v_low_noise_14b"],
        "checkpoint_size": "14B",
        "components": {"t5": _UMT5, "vae": _WAN_VAE, "dit_high_noise": {"patterns": ["wan2.2_t2v_high_noise_14b_fp16", "wan2.2_t2v_high_noise_14b_bf16"], "folders": ["diffusion_models", "unet", "checkpoints"], "reject": ["fp8_scaled"]}},
        "musubi": {"prefix": "wan", "task": "t2v-A14B", "network_module": "networks.lora_wan", "timestep_sampling": "shift", "discrete_flow_shift": 3.0, "max_blocks_to_swap": 39, "fp8_base": True,
                   "timestep_boundary": 0.875, "offload_inactive_dit": True, "cache_te_flag": "--t5", "fp8_te_flag": "--fp8_t5",
                   "generate": "wan_generate_video.py", "generate_kind": "video", "video_size": [480, 832], "video_length": 33, "infer_steps": 20, "guidance_scale": 4.0},
        "hf_repos": ["Wan-AI/Wan2.2-T2V-A14B"],
        "min_vram_gb": 24,
        "output_arch_tag": "wan-2.2-t2v-a14b/lora",
    },
    # ------------------------------------------------------------------ MiniMax-H3 (musubi)
    {
        "id": "minimax-h3",
        "name": "MiniMax-H3 / Hailuo 3 (video + audio)",
        "family": "minimax_h3",
        "category": "video",
        "is_turbo": False,
        "description": "33B omni-modal video+audio transformer (open weights, Aug 2026). musubi-tuner accepts the ConvRot INT8 pruned transformer (~21 GB) with 48/50 blocks swapped and the INT8 text encoder streamed from CPU. Image LoRAs train in one-frame mode; needs ~64 GB RAM. Experimental on 24 GB.",
        "resolution": 768,
        "default_rank": 16, "default_alpha": 16, "default_lr": 1e-4, "default_epochs": 8,
        "backends": ["musubi"],
        "checkpoint_families": ["minimax_h3"],
        "checkpoint_reject": ["fp8", "fp8_scaled", "nvfp4"],
        "checkpoint_prefer": ["minimax_h3_fl2va_pruned_int8_convrot", "minimax_h3_fl2va"],
        "components": {"video_vae": _H3_VIDEO_VAE, "audio_vae": _H3_AUDIO_VAE, "text_encoder": _H3_TE},
        "musubi": {"prefix": "minimax_h3", "task": "t2va", "one_frame_images": True, "network_module": "networks.lora_minimax_h3", "timestep_sampling": "uniform", "discrete_flow_shift": 1.0,
                   "max_blocks_to_swap": 48, "text_encoder_blocks_to_swap": 50, "guidance_loss": True, "cache_te_flag": "--text_encoder",
                   "generate": "minimax_h3_generate_video.py", "generate_kind": "video", "video_size": [768, 1344], "video_length": 1, "infer_steps": 30, "guidance_scale": 5.0},
        "hf_repos": ["MiniMaxAI/MiniMax-H3"],
        "min_vram_gb": 24,
        "output_arch_tag": "minimax-h3/lora",
    },
    # ------------------------------------------------------------------ HunyuanVideo (musubi)
    {
        "id": "hunyuan-video",
        "name": "HunyuanVideo",
        "family": "hunyuan_video",
        "category": "video",
        "is_turbo": False,
        "description": "13B video diffusion. musubi-tuner (hv_*): needs the transformer, HunyuanVideo VAE, LLaVA-LLaMA3 text encoder and CLIP-L.",
        "resolution": 720,
        "default_rank": 32, "default_alpha": 32, "default_lr": 2e-4, "default_epochs": 8,
        "backends": ["musubi"],
        "checkpoint_families": ["hunyuan_video"],
        "checkpoint_reject": ["fp8_scaled", "int8_convrot", "nvfp4"],
        "components": {"vae": _HV_VAE, "text_encoder1": _HV_TE1, "text_encoder2": _CLIP_L},
        "musubi": {"prefix": "hv", "network_module": "networks.lora", "timestep_sampling": "shift", "discrete_flow_shift": 7.0, "max_blocks_to_swap": 36, "fp8_base": True,
                   "cache_te_flag": "--text_encoder1", "generate": "hv_generate_video.py", "generate_kind": "video", "video_size": [544, 960], "video_length": 25, "infer_steps": 20, "guidance_scale": 6.0},
        "hf_repos": ["tencent/HunyuanVideo"],
        "min_vram_gb": 16,
        "output_arch_tag": "hunyuan-video/lora",
    },
    # ------------------------------------------------------------------ FLUX.1 (kohya sd-scripts)
    {
        "id": "flux-1-dev",
        "name": "FLUX.1 [dev]",
        "family": "flux",
        "category": "image",
        "is_turbo": False,
        "description": "12B rectified-flow transformer. kohya sd-scripts (sd3 branch) with fp8 base and block swap: 16-24 GB. Needs the bf16 transformer plus clip_l, t5xxl and ae.",
        "resolution": 1024,
        "default_rank": 16, "default_alpha": 16, "default_lr": 1e-4, "default_epochs": 8,
        "backends": ["kohya"],
        "kohya_script": "flux_train_network.py",
        "kohya_network_module": "networks.lora_flux",
        "checkpoint_families": ["flux"],
        "checkpoint_reject": ["fp8_scaled", "int8_convrot", "nvfp4", "all_in_one"],
        "checkpoint_prefer": ["flux1-dev"],
        "components": {"clip_l": _CLIP_L, "t5xxl": _T5XXL, "ae": _FLUX_AE},
        "hf_repos": ["black-forest-labs/FLUX.1-dev"],
        "min_vram_gb": 16,
        "output_arch_tag": "flux-1-dev/lora",
    },
    {
        "id": "flux-1-schnell",
        "name": "FLUX.1 [schnell] (turbo)",
        "family": "flux",
        "category": "image",
        "is_turbo": True,
        "description": "4-step distilled FLUX (Apache-2.0). Same kohya requirements as FLUX.1 [dev]; LoRAs trained on schnell render in 4 steps at guidance 1.",
        "resolution": 1024,
        "default_rank": 16, "default_alpha": 16, "default_lr": 1e-4, "default_epochs": 8,
        "backends": ["kohya"],
        "kohya_script": "flux_train_network.py",
        "kohya_network_module": "networks.lora_flux",
        "checkpoint_families": ["flux"],
        "checkpoint_reject": ["fp8_scaled", "int8_convrot", "nvfp4", "all_in_one"],
        "checkpoint_prefer": ["flux1-schnell"],
        "components": {"clip_l": _CLIP_L, "t5xxl": _T5XXL, "ae": _FLUX_AE},
        "hf_repos": ["black-forest-labs/FLUX.1-schnell"],
        "min_vram_gb": 16,
        "output_arch_tag": "flux-1-schnell/lora",
    },
    # ------------------------------------------------------------------ SD family (built-in / kohya)
    {
        "id": "sdxl-1.0",
        "name": "Stable Diffusion XL 1.0",
        "family": "sdxl",
        "category": "image",
        "is_turbo": False,
        "description": "1024px UNet model with two text encoders. Widest ecosystem of fine-tunes. Trains on 8 GB+ GPUs with the built-in trainer.",
        "resolution": 1024,
        "default_rank": 16, "default_alpha": 16, "default_lr": 1e-4, "default_epochs": 10,
        "backends": ["builtin", "kohya"],
        "kohya_script": "sdxl_train_network.py",
        "kohya_network_module": "networks.lora",
        "checkpoint_families": ["sdxl"],
        "hf_repos": ["stabilityai/stable-diffusion-xl-base-1.0"],
        "min_vram_gb": 8,
        "output_arch_tag": "stable-diffusion-xl-v1-base/lora",
    },
    {
        "id": "sd-1.5",
        "name": "Stable Diffusion 1.5",
        "family": "sd15",
        "category": "image",
        "is_turbo": False,
        "description": "512px UNet model. Fastest to train and runs on 4-6 GB GPUs.",
        "resolution": 512,
        "default_rank": 16, "default_alpha": 16, "default_lr": 1e-4, "default_epochs": 10,
        "backends": ["builtin", "kohya"],
        "kohya_script": "train_network.py",
        "kohya_network_module": "networks.lora",
        "checkpoint_families": ["sd15"],
        "hf_repos": ["stable-diffusion-v1-5/stable-diffusion-v1-5", "runwayml/stable-diffusion-v1-5"],
        "min_vram_gb": 4,
        "output_arch_tag": "stable-diffusion-v1/lora",
    },
    {
        "id": "sd3-medium",
        "name": "Stable Diffusion 3.x Medium",
        "family": "sd3",
        "category": "image",
        "is_turbo": False,
        "description": "MMDiT model with three text encoders. Requires kohya sd-scripts (sd3 branch).",
        "resolution": 1024,
        "default_rank": 16, "default_alpha": 16, "default_lr": 1e-4, "default_epochs": 8,
        "backends": ["kohya"],
        "kohya_script": "sd3_train_network.py",
        "kohya_network_module": "networks.lora_sd3",
        "checkpoint_families": ["sd3"],
        "components": {"clip_l": _CLIP_L, "clip_g": {"patterns": ["clip_g"], "folders": ["clip", "text_encoders"]}, "t5xxl": _T5XXL},
        "hf_repos": ["stabilityai/stable-diffusion-3.5-medium"],
        "min_vram_gb": 12,
        "output_arch_tag": "stable-diffusion-v3-medium/lora",
    },
    # ------------------------------------------------------------------ hand-off only
    {
        "id": "ltx-2",
        "name": "LTX-2 / 2.3 (video + audio)",
        "family": "ltx2",
        "category": "video",
        "is_turbo": False,
        "description": "Lightricks 19B/22B audio-video model. The official ltx-trainer is Linux-only and needs 32-80 GB VRAM; ai-toolkit trains it on Linux/WSL. This studio exports the dataset and writes a hand-off.",
        "resolution": 768,
        "default_rank": 32, "default_alpha": 32, "default_lr": 1e-4, "default_epochs": 8,
        "backends": ["external"],
        "external_trainers": ["Lightricks/LTX-2 packages/ltx-trainer (Linux, 32 GB+ VRAM)", "ostris/ai-toolkit (LTX-2 configs)"],
        "checkpoint_families": ["ltx2"],
        "min_vram_gb": 32,
        "output_arch_tag": "ltx-2/lora",
    },
    {
        "id": "flux-2-klein",
        "name": "FLUX.2 klein (4B / 9B)",
        "family": "flux2",
        "category": "image",
        "is_turbo": True,
        "description": "FLUX.2 klein distilled models. musubi-tuner trains the *base* variants with reference (control) images; plain image-only training is not documented, so this is a hand-off for now.",
        "resolution": 1024,
        "default_rank": 32, "default_alpha": 32, "default_lr": 1e-4, "default_epochs": 8,
        "backends": ["external"],
        "external_trainers": ["musubi-tuner flux_2_train_network.py (flux.2-klein-base-4b / 9b with control images)", "ostris/ai-toolkit"],
        "checkpoint_families": ["flux2"],
        "min_vram_gb": 16,
        "output_arch_tag": "flux-2-klein/lora",
    },
]

ARCHITECTURE_BY_ID: Dict[str, Dict[str, Any]] = {a["id"]: a for a in ARCHITECTURES}


def get_architecture(arch_id: str) -> Dict[str, Any]:
    if arch_id not in ARCHITECTURE_BY_ID:
        raise ValueError(
            f"'{arch_id}' is not a registered architecture. Known: {', '.join(ARCHITECTURE_BY_ID)}"
        )
    return ARCHITECTURE_BY_ID[arch_id]


def legacy_catalog() -> List[Dict[str, Any]]:
    """Shape used by older API consumers (``settings.SUPPORTED_LORA_ARCHITECTURES``)."""
    out = []
    for a in ARCHITECTURES:
        out.append({
            "id": a["id"],
            "name": a["name"],
            "category": a["category"],
            "is_turbo": a["is_turbo"],
            "description": a["description"],
            "default_dim": a["default_rank"],
            "default_alpha": a["default_alpha"],
            "resolution": a["resolution"],
            "trainer_support": list(a["backends"]),
        })
    return out
