from typing import Dict, Any

from app.core.architectures import ARCHITECTURE_BY_ID, ARCHITECTURES, legacy_catalog
from app.services.dataset_service import DatasetService


class TrainerAgent:
    """Trainer specialist: dataset readiness audit and per-architecture hyper-parameter profiles."""

    @staticmethod
    def audit_dataset_readiness(project_dir: str) -> Dict[str, Any]:
        audit = DatasetService.audit_dataset(project_dir)
        if audit["is_ready_for_training"]:
            audit["recommendations"].append("Tip: start with the auto-tuned defaults, train, then compare 0.0 vs 1.0 LoRA strength in the Evaluation tab.")
        return audit

    @staticmethod
    def get_training_profile(base_model_id: str) -> Dict[str, Any]:
        spec = ARCHITECTURE_BY_ID.get(base_model_id) or ARCHITECTURES[0]
        matching = next(m for m in legacy_catalog() if m["id"] == spec["id"])
        trainer = {"builtin": "built-in Diffusers/PEFT trainer", "kohya": "kohya sd-scripts", "external": "external trainer hand-off"}
        return {
            "model_info": matching,
            "recommended_parameters": {
                "rank": spec["default_rank"],
                "alpha": spec["default_alpha"],
                "lr": spec["default_lr"],
                "epochs": spec["default_epochs"],
                "resolution": spec["resolution"],
                "optimizer": "AdamW8bit",
                "recommended_trainer": " or ".join(trainer[b] for b in spec["backends"]),
                "min_vram_gb": spec["min_vram_gb"],
            },
        }
