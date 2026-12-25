"""Step-budgeted presets, and the proof that a finished adapter was really trained."""
import json

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from app.core.architectures import ARCHITECTURES
from app.main import app
from app.services.hardware_service import HardwareService
from app.services.training_presets import MAX_REPEATS, PRESETS, list_presets, resolve_preset, run_length_flag
from app.services.training_service import TrainingService


def _tuned(**kw):
    base = {"family": "sdxl", "resolution": 1024, "batch_size": 2, "gradient_accumulation_steps": 1, "lora_rank": 16, "lora_alpha": 16,
            "learning_rate": 1e-4, "mixed_precision": "bf16"}
    return {**base, **kw}


def test_presets_are_ordered_by_step_budget():
    assert [p["id"] for p in list_presets()] == ["smoke_test", "fast", "balanced", "quality"]
    steps = [p["steps"] for p in list_presets()]
    assert steps == sorted(steps) and steps[0] <= 30


@pytest.mark.parametrize("preset", list(PRESETS))
@pytest.mark.parametrize("images", [1, 3, 20, 500])
@pytest.mark.parametrize("batch,accum", [(1, 1), (2, 1), (1, 4)])
def test_the_planned_samples_always_cover_the_step_budget(preset, images, batch, accum):
    plan = resolve_preset(preset, _tuned(batch_size=batch, gradient_accumulation_steps=accum), images)
    assert images * plan["repeats"] * plan["epochs"] >= plan["max_train_steps"] * batch * accum
    assert 1 <= plan["repeats"] <= MAX_REPEATS


def test_a_preset_never_exceeds_what_the_hardware_defaults_allow():
    assert resolve_preset("quality", _tuned(resolution=768), 20)["resolution"] == 768
    assert resolve_preset("smoke_test", _tuned(resolution=480), 20)["resolution"] == 480
    assert resolve_preset("quality", _tuned(lora_rank=32, lora_alpha=32), 20)["lora_rank"] == 64


def test_only_unet_models_get_a_raised_learning_rate():
    assert resolve_preset("fast", _tuned(), 20)["learning_rate"] == pytest.approx(1.5e-4)
    assert resolve_preset("fast", _tuned(family="qwen_image", learning_rate=5e-5), 20)["learning_rate"] == pytest.approx(5e-5)


def test_unknown_preset_is_an_error():
    with pytest.raises(ValueError, match="Unknown preset"):
        resolve_preset("turbo", _tuned(), 10)


@pytest.mark.parametrize("arch", [a["id"] for a in ARCHITECTURES])
def test_every_architecture_resolves_every_preset(arch):
    tuned = HardwareService.get_auto_tuned_params(arch, 12)
    for pid in PRESETS:
        plan = resolve_preset(pid, tuned, 12)
        assert plan["learning_rate"] > 0 and plan["lora_alpha"] >= 1 and plan["resolution"] <= tuned["resolution"]


def test_presets_endpoint_returns_a_plan_for_each_preset(temp_project_dir):
    from app.services.dataset_service import DatasetService

    DatasetService.initialize_project(temp_project_dir, "P", "Zorb")
    res = TestClient(app).get("/api/training/presets", params={"project_dir": temp_project_dir, "base_model": "sdxl-1.0"})
    assert res.status_code == 200
    items = res.json()["presets"]
    assert [i["id"] for i in items] == list(PRESETS) and all(i["plan"]["max_train_steps"] == i["steps"] for i in items)


@pytest.mark.parametrize("cap,clips,expected", [
    (0, 0, "--max_train_epochs=3"),    # no cap
    (8, 0, "--max_train_steps=8"),     # 4 images x 1 repeat x 3 epochs = 12 steps, capped
    (50, 0, "--max_train_epochs=3"),   # the cap is a maximum, not a target
    (15, 2, "--max_train_steps=15"),   # two video clips make it 18 steps
])
def test_external_trainers_get_only_the_shorter_run_length(cap, clips, expected):
    """sd-scripts and musubi-tuner ignore the step cap when an epoch count is passed as well."""
    cfg = {"epochs": 3, "repeats": 1, "batch_size": 1, "gradient_accumulation": 1, "dataset_images": 4, "musubi_video_clips": clips, "max_train_steps": cap}
    assert run_length_flag(cfg) == expected


def _adapter(path, up):
    tensors = {}
    for i in range(6):
        tensors[f"lora_unet_block_{i}.lora_down.weight"] = torch.randn(8, 4096)
        tensors[f"lora_unet_block_{i}.lora_up.weight"] = up(4096, 8)
    save_file(tensors, str(path), metadata={"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"})
    return path


def test_an_untrained_adapter_is_rejected(tmp_path):
    """The up matrices start at zero and only gradient descent changes them, so all-zero means nothing was learned."""
    with pytest.raises(RuntimeError, match="not trained"):
        TrainingService.verify_artifact(_adapter(tmp_path / "zero.safetensors", torch.zeros), "sdxl-1.0")
    with pytest.raises(RuntimeError, match="NaN"):
        TrainingService.verify_artifact(_adapter(tmp_path / "nan.safetensors", lambda a, b: torch.full((a, b), float("nan"))), "sdxl-1.0")
    assert TrainingService.verify_artifact(_adapter(tmp_path / "ok.safetensors", torch.randn), "sdxl-1.0")["trained_modules"] == 6


def test_analytics_report_the_fixed_batch_comparison(temp_project_dir):
    from app.services.dataset_service import DatasetService
    from app.services.evaluation_service import EvaluationService

    DatasetService.initialize_project(temp_project_dir, "P", "Zorb")
    lora = _adapter(EvaluationService.get_output_dir(temp_project_dir) / "a.safetensors", torch.randn)
    metrics = {"verified": True, "exit_code": 0, "output_sha256": TrainingService._sha256(lora), "base_model": "sdxl-1.0", "loss_history": [{"step": 1, "loss": 0.1}],
               "initial_loss": 0.1, "final_loss": 0.2, "trainer_summary": {"fixed_batch_loss_before": 0.2, "fixed_batch_loss_after": 0.15}}
    lora.with_suffix(".metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    data = EvaluationService.get_training_analytics(temp_project_dir, "a.safetensors")
    assert data["learning_check"] == {"loss_before": 0.2, "loss_after": 0.15, "change_percent": -25.0, "improved": True}
