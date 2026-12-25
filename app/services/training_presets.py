"""Step-budgeted training presets.

A preset fixes the number of optimizer steps up-front, so a run stays about as long
whether a project has 10 images or 200.  It is resolved against the hardware-aware
defaults of the chosen architecture (``HardwareService.get_auto_tuned_params``) and
returns the exact values the training form is filled with; the user can still change
any of them.  No run times are promised: the live ETA comes from the measured step rate.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

MAX_REPEATS = 50
MAX_RANK = 64

# rank_factor / lr_factor scale the architecture's own defaults.
PRESETS: Dict[str, Dict[str, Any]] = {
    "smoke_test": {"name": "Smoke test (20 steps)", "steps": 20, "epochs": 1, "max_resolution": 512, "rank": 4, "lr_factor": 1.0,
                   "description": "A few real optimizer steps that prove the trainer works on this machine. The LoRA loads, but it is not useful."},
    "fast": {"name": "Fast (400 steps)", "steps": 400, "epochs": 4, "max_resolution": 768, "rank_factor": 0.5, "lr_factor": 1.5,
             "description": "A quick first version at up to 768 px, to judge the dataset before a longer run."},
    "balanced": {"name": "Balanced (900 steps)", "steps": 900, "epochs": 6, "max_resolution": 1024, "rank_factor": 1.0, "lr_factor": 1.0,
                 "description": "The architecture's own defaults with a fixed step budget."},
    "quality": {"name": "Quality (1600 steps)", "steps": 1600, "epochs": 8, "max_resolution": 1024, "rank_factor": 2.0, "lr_factor": 0.8,
                "description": "Higher rank and a lower learning rate, for detailed styles and larger datasets."},
}


def run_length_flag(cfg: Dict[str, Any]) -> str:
    """The one flag that sets how long sd-scripts and musubi-tuner train.

    Both ignore ``--max_train_steps`` as soon as ``--max_train_epochs`` is present, so only the shorter of the two is passed."""
    cap, epochs = cfg.get("max_train_steps") or 0, cfg["epochs"]
    items = ((cfg.get("dataset_images") or 0) + (cfg.get("musubi_video_clips") or 0)) * (cfg.get("repeats") or 1)
    per_step = max(1, cfg["batch_size"]) * max(1, cfg["gradient_accumulation"])
    if cap and (not items or cap < math.ceil(items / per_step) * epochs):
        return f"--max_train_steps={cap}"
    return f"--max_train_epochs={epochs}"


def list_presets() -> List[Dict[str, Any]]:
    return [{"id": pid, "name": p["name"], "description": p["description"], "steps": p["steps"]} for pid, p in PRESETS.items()]


def resolve_preset(preset_id: str, tuned: Dict[str, Any], dataset_images: int) -> Dict[str, Any]:
    """Concrete training values for ``preset_id``; ``tuned`` is the result of ``get_auto_tuned_params``."""
    if preset_id not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_id}'. Choose one of: {', '.join(PRESETS)}")
    p = PRESETS[preset_id]
    images = max(1, int(dataset_images))
    per_step = max(1, tuned["batch_size"]) * max(1, tuned["gradient_accumulation_steps"])
    samples = p["steps"] * per_step
    epochs = p["epochs"]
    repeats = max(1, math.ceil(samples / (images * epochs)))
    if repeats > MAX_REPEATS:  # tiny dataset: more epochs instead, so the step budget is still reached
        repeats = MAX_REPEATS
        epochs = math.ceil(samples / (images * repeats))

    default_rank = tuned["lora_rank"]
    rank = p.get("rank") or max(4, min(MAX_RANK, round(default_rank * p["rank_factor"])))
    alpha = max(1, round(rank * tuned["lora_alpha"] / max(1, default_rank)))
    # Only the UNet models tolerate a raised rate; the transformer models keep theirs as the ceiling.
    lr_factor = p["lr_factor"] if tuned["family"] in ("sdxl", "sd15", "sd2") else min(1.0, p["lr_factor"])
    return {
        "preset": preset_id, "preset_name": p["name"], "max_train_steps": p["steps"], "epochs": epochs, "repeats": repeats,
        "resolution": min(p["max_resolution"], tuned["resolution"]), "lora_rank": rank, "lora_alpha": alpha,
        "learning_rate": float(f"{tuned['learning_rate'] * lr_factor:.3g}"), "batch_size": tuned["batch_size"],
        "gradient_accumulation_steps": tuned["gradient_accumulation_steps"], "mixed_precision": tuned["mixed_precision"],
        "dataset_images": images,
    }
