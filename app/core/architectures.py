"""Architecture registry for LoRA training targets.

Every entry describes *what* a base architecture is and *how* it can be trained
locally.  Nothing here asserts that a trainer is installed; the
TrainingService resolves availability at runtime by probing the filesystem.

Backends
--------
- ``builtin``  : the bundled PyTorch/Diffusers/PEFT trainer shipped with this
                 repository (``app/services/lora_trainer_worker.py``).  Needs
                 only the project's own virtual environment.
- ``kohya``    : kohya-ss ``sd-scripts`` launched as a subprocess.  Needs a
                 configured ``KOHYA_ROOT`` and a Python interpreter that can
                 import the sd-scripts ``library`` package.
- ``external`` : no verified local integration.  The studio still prepares
                 the dataset and writes a hand-off manifest with instructions.
"""

from __future__ import annotations

from typing import Any, Dict, List

# family -> how a checkpoint header is recognised (see model_registry.classify_checkpoint)
FAMILY_LABELS = {
    "sd15": "Stable Diffusion 1.x",
    "sd2": "Stable Diffusion 2.x",
    "sdxl": "Stable Diffusion XL",
    "sd3": "Stable Diffusion 3.x",
    "flux": "FLUX.1",
    "video": "Video diffusion",
    "dit": "Diffusion transformer",
}

ARCHITECTURES: List[Dict[str, Any]] = [
    {
        "id": "sdxl-1.0",
        "name": "Stable Diffusion XL 1.0",
        "family": "sdxl",
        "category": "image",
        "is_turbo": False,
        "description": "1024px UNet model with two text encoders. Widest ecosystem of fine-tunes (Juggernaut, RealVis, Pony, anime mixes). Trains on 8 GB+ GPUs.",
        "resolution": 1024,
        "default_rank": 16,
        "default_alpha": 16,
        "default_lr": 1e-4,
        "default_epochs": 10,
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
        "description": "512px UNet model. Fastest to train and runs on 4-6 GB GPUs. Huge library of community checkpoints (DreamShaper, RealisticVision, Anything).",
        "resolution": 512,
        "default_rank": 16,
        "default_alpha": 16,
        "default_lr": 1e-4,
        "default_epochs": 10,
        "backends": ["builtin", "kohya"],
        "kohya_script": "train_network.py",
        "kohya_network_module": "networks.lora",
        "checkpoint_families": ["sd15"],
        "hf_repos": ["stable-diffusion-v1-5/stable-diffusion-v1-5", "runwayml/stable-diffusion-v1-5"],
        "min_vram_gb": 4,
        "output_arch_tag": "stable-diffusion-v1/lora",
    },
    {
        "id": "flux-1-dev",
        "name": "FLUX.1 [dev]",
        "family": "flux",
        "category": "image",
        "is_turbo": False,
        "description": "12B rectified-flow transformer. Best prompt adherence and detail. Requires kohya sd-scripts (sd3 branch) and 16-24 GB VRAM with block swapping.",
        "resolution": 1024,
        "default_rank": 16,
        "default_alpha": 16,
        "default_lr": 1e-4,
        "default_epochs": 8,
        "backends": ["kohya"],
        "kohya_script": "flux_train_network.py",
        "kohya_network_module": "networks.lora_flux",
        "checkpoint_families": ["flux"],
        "components": {
            "clip_l": {"patterns": ["clip_l"], "folders": ["clip", "text_encoders"]},
            "t5xxl": {"patterns": ["t5xxl", "t5-xxl", "t5_xxl"], "folders": ["clip", "text_encoders"]},
            "ae": {"patterns": ["ae.safetensors", "flux_vae", "flux1-vae"], "folders": ["vae"]},
        },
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
        "description": "4-step distilled FLUX. Same trainer requirements as FLUX.1 [dev].",
        "resolution": 1024,
        "default_rank": 16,
        "default_alpha": 16,
        "default_lr": 1e-4,
        "default_epochs": 8,
        "backends": ["kohya"],
        "kohya_script": "flux_train_network.py",
        "kohya_network_module": "networks.lora_flux",
        "checkpoint_families": ["flux"],
        "components": {
            "clip_l": {"patterns": ["clip_l"], "folders": ["clip", "text_encoders"]},
            "t5xxl": {"patterns": ["t5xxl", "t5-xxl", "t5_xxl"], "folders": ["clip", "text_encoders"]},
            "ae": {"patterns": ["ae.safetensors", "flux_vae", "flux1-vae"], "folders": ["vae"]},
        },
        "hf_repos": ["black-forest-labs/FLUX.1-schnell"],
        "min_vram_gb": 16,
        "output_arch_tag": "flux-1-schnell/lora",
    },
    {
        "id": "sd3-medium",
        "name": "Stable Diffusion 3.x Medium",
        "family": "sd3",
        "category": "image",
        "is_turbo": False,
        "description": "MMDiT model with three text encoders. Requires kohya sd-scripts (sd3 branch).",
        "resolution": 1024,
        "default_rank": 16,
        "default_alpha": 16,
        "default_lr": 1e-4,
        "default_epochs": 8,
        "backends": ["kohya"],
        "kohya_script": "sd3_train_network.py",
        "kohya_network_module": "networks.lora_sd3",
        "checkpoint_families": ["sd3"],
        "components": {
            "clip_l": {"patterns": ["clip_l"], "folders": ["clip", "text_encoders"]},
            "clip_g": {"patterns": ["clip_g"], "folders": ["clip", "text_encoders"]},
            "t5xxl": {"patterns": ["t5xxl", "t5-xxl", "t5_xxl"], "folders": ["clip", "text_encoders"]},
        },
        "hf_repos": ["stabilityai/stable-diffusion-3.5-medium"],
        "min_vram_gb": 12,
        "output_arch_tag": "stable-diffusion-v3-medium/lora",
    },
    {
        "id": "qwen-image",
        "name": "Qwen-Image (DiT)",
        "family": "dit",
        "category": "image",
        "is_turbo": False,
        "description": "20B diffusion transformer. No verified in-app trainer; dataset export + hand-off to musubi-tuner or ai-toolkit.",
        "resolution": 1024,
        "default_rank": 16,
        "default_alpha": 16,
        "default_lr": 1e-4,
        "default_epochs": 8,
        "backends": ["external"],
        "external_trainers": ["musubi-tuner (qwen_image_train_network.py)", "ai-toolkit"],
        "checkpoint_families": ["dit"],
        "min_vram_gb": 24,
        "output_arch_tag": "qwen-image/lora",
    },
    {
        "id": "wan-2.1-t2v",
        "name": "Wan 2.1 / 2.2 (video)",
        "family": "video",
        "category": "video",
        "is_turbo": False,
        "description": "Text/image-to-video DiT. No verified in-app trainer; dataset export + hand-off to musubi-tuner or diffusion-pipe.",
        "resolution": 720,
        "default_rank": 32,
        "default_alpha": 32,
        "default_lr": 5e-5,
        "default_epochs": 8,
        "backends": ["external"],
        "external_trainers": ["musubi-tuner (wan_train_network.py)", "diffusion-pipe"],
        "checkpoint_families": ["video"],
        "min_vram_gb": 24,
        "output_arch_tag": "wan-2.1/lora",
    },
    {
        "id": "hunyuan-video",
        "name": "HunyuanVideo",
        "family": "video",
        "category": "video",
        "is_turbo": False,
        "description": "13B video diffusion. No verified in-app trainer; dataset export + hand-off to musubi-tuner or diffusion-pipe.",
        "resolution": 720,
        "default_rank": 32,
        "default_alpha": 32,
        "default_lr": 5e-5,
        "default_epochs": 8,
        "backends": ["external"],
        "external_trainers": ["musubi-tuner (hv_train_network.py)", "diffusion-pipe"],
        "checkpoint_families": ["video"],
        "min_vram_gb": 24,
        "output_arch_tag": "hunyuan-video/lora",
    },
    {
        "id": "ltx-video",
        "name": "LTX-Video",
        "family": "video",
        "category": "video",
        "is_turbo": True,
        "description": "Real-time video diffusion. No verified in-app trainer; dataset export + hand-off to LTX-Video-Trainer.",
        "resolution": 768,
        "default_rank": 16,
        "default_alpha": 16,
        "default_lr": 1e-4,
        "default_epochs": 8,
        "backends": ["external"],
        "external_trainers": ["Lightricks/LTX-Video-Trainer", "diffusion-pipe"],
        "checkpoint_families": ["video"],
        "min_vram_gb": 16,
        "output_arch_tag": "ltx-video/lora",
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
