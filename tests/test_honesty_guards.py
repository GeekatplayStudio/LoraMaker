"""Regression tests for the honesty rules (the mutation runner targets these).

A LoRA is only 'verified' with matching provenance; junk is never a LoRA; a LoRA
is never offered as a base checkpoint; training refuses insufficient data."""
import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from app.services.dataset_service import DatasetService
from app.services.evaluation_service import EvaluationService
from app.services.model_registry import ModelRegistry
from app.services.training_service import TrainingService


def _lora(path: Path, pairs: int = 6):
    tensors = {}
    for i in range(pairs):
        tensors[f"lora_unet_block_{i}.lora_down.weight"] = torch.randn(8, 640)
        tensors[f"lora_unet_block_{i}.lora_up.weight"] = torch.randn(640, 8) * 0.01
        tensors[f"lora_unet_block_{i}.alpha"] = torch.tensor(8.0)
    tensors["lora_unet_pad.lora_down.weight"] = torch.randn(64, 2048)
    tensors["lora_unet_pad.lora_up.weight"] = torch.randn(2048, 64) * 0.01
    save_file(tensors, str(path), metadata={"modelspec.architecture": "stable-diffusion-xl-v1-base/lora", "ss_network_dim": "8", "ss_network_alpha": "8"})


def _metrics(model: Path, **overrides):
    data = {"schema": "lora-maker-training-metrics-v2", "verified": True, "exit_code": 0, "training_engine": "Built-in Diffusers/PEFT", "base_model": "sdxl-1.0",
            "output_sha256": hashlib.sha256(model.read_bytes()).hexdigest(), "loss_history": [{"step": 1, "loss": 0.2}, {"step": 2, "loss": 0.1}], "initial_loss": 0.2, "final_loss": 0.1,
            "total_steps": 2, "epochs": 1, "lora_rank": 8, "lora_alpha": 8, "learning_rate": 1e-4, "resolution": 1024, "dataset_images": 2, "repeats": 1}
    data.update(overrides)
    model.with_suffix(".metrics.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def project(tmp_path):
    p = str(tmp_path / "Guard")
    DatasetService.initialize_project(p, "Guard", "S", trigger_token="s_v1")
    out = Path(p) / "Training" / "output"
    out.mkdir(parents=True)
    return p, out


def test_modified_artifact_loses_verified_provenance(project):
    p, out = project
    model = out / "good.safetensors"
    _lora(model)
    _metrics(model)
    assert EvaluationService.list_trained_models(p)[0]["provenance"] == "verified"
    # replace the adapter with a different (still valid) LoRA: hash no longer matches the provenance
    _lora(model, pairs=7)
    m = EvaluationService.list_trained_models(p)[0]
    assert m["verified"] is True and m["provenance"] == "metadata_only"
    assert EvaluationService.get_training_analytics(p, "good.safetensors")["metrics_verified"] is False


def test_failed_run_provenance_is_not_verified(project):
    p, out = project
    model = out / "failed.safetensors"
    _lora(model)
    _metrics(model, exit_code=1)
    assert EvaluationService.list_trained_models(p)[0]["provenance"] == "metadata_only"
    _metrics(model, verified=False)
    assert EvaluationService.list_trained_models(p)[0]["provenance"] == "metadata_only"
    _metrics(model, training_engine="hand-written")
    assert EvaluationService.list_trained_models(p)[0]["provenance"] == "metadata_only"


def test_verify_artifact_rejects_non_lora(tmp_path):
    f = tmp_path / "weights.safetensors"
    save_file({"model.diffusion_model.big.weight": torch.randn(512, 512)}, str(f), metadata={"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"})
    with pytest.raises(RuntimeError, match="lacks LoRA tensor pairs"):
        TrainingService.verify_artifact(f, "sdxl-1.0")
    with pytest.raises(RuntimeError, match="substantial"):
        TrainingService.verify_artifact(tmp_path / "missing.safetensors", "sdxl-1.0")


def test_single_image_dataset_is_rejected(temp_project_dir):
    DatasetService.initialize_project(temp_project_dir, "One", "S", trigger_token="s_v1")
    kf = Path(temp_project_dir) / "Keyframes_Out"
    Image.new("RGB", (256, 256)).save(kf / "s_v1_0001.png")
    (kf / "s_v1_0001.txt").write_text("s_v1, one image", encoding="utf-8")
    with pytest.raises(ValueError, match="only has 1 keyframe"):
        TrainingService.start_training_pipeline(project_dir=temp_project_dir, base_model="sdxl-1.0", execution_mode="validate_only")


def test_registry_never_lists_a_lora_as_base_checkpoint(tmp_path, monkeypatch):
    from app.services.settings_service import SettingsService

    root = tmp_path / "models"
    (root / "checkpoints").mkdir(parents=True)
    lora = root / "checkpoints" / "style_lora.safetensors"
    # > 100 MB so the size filter does not hide it
    save_file({"lora_unet_block_0.lora_down.weight": torch.zeros(8, 640), "lora_unet_block_0.lora_up.weight": torch.zeros(640, 8), "pad": torch.zeros(26_500_000)}, str(lora))
    assert lora.stat().st_size > 100 * 1024 * 1024
    monkeypatch.setattr(SettingsService, "get_all_model_directories", classmethod(lambda cls: [root]))
    ModelRegistry._cache.clear()
    assert ModelRegistry.classify_checkpoint(lora)["is_lora"] is True
    assert ModelRegistry.find_checkpoints() == []


def test_large_safetensors_without_lora_pairs_is_not_a_lora(project):
    """A well-formed, large checkpoint fragment (no lora_down/lora_up keys) must never count as a usable LoRA."""
    p, out = project
    f = out / "fragment.safetensors"
    save_file({"model.diffusion_model.block.weight": torch.randn(512, 512), "model.diffusion_model.other.weight": torch.randn(256, 256)}, str(f),
              metadata={"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"})
    assert f.stat().st_size > 64 * 1024
    truth = EvaluationService._artifact_truth(f)
    assert truth["verified"] is False and "pairs" in truth["reason"]
    m = {x["filename"]: x for x in EvaluationService.list_trained_models(p)}["fragment.safetensors"]
    assert m["verified"] is False


def test_tiny_but_valid_safetensors_is_rejected_as_stub(project):
    """A valid safetensors file below 64 KB cannot be a real adapter (one rank-4 module is already larger)."""
    p, out = project
    f = out / "stub.safetensors"
    save_file({"lora_unet_a.lora_down.weight": torch.zeros(1, 4), "lora_unet_a.lora_up.weight": torch.zeros(4, 1),
               "lora_unet_b.lora_down.weight": torch.zeros(1, 4), "lora_unet_b.lora_up.weight": torch.zeros(4, 1),
               "lora_unet_c.lora_down.weight": torch.zeros(1, 4), "lora_unet_c.lora_up.weight": torch.zeros(4, 1),
               "lora_unet_d.lora_down.weight": torch.zeros(1, 4), "lora_unet_d.lora_up.weight": torch.zeros(4, 1)}, str(f))
    assert f.stat().st_size < 64 * 1024
    truth = EvaluationService._artifact_truth(f)
    assert truth["verified"] is False and truth.get("is_stub") is True
