import json
from pathlib import Path

import pytest
from PIL import Image

from app.core.architectures import ARCHITECTURE_BY_ID
from app.services.dataset_service import DatasetService
from app.services.training_service import TrainingService


def _project_with_images(tmp_dir: str, n: int = 3, size=(320, 180)):
    DatasetService.initialize_project(tmp_dir, "TrainProj", "Subject", trigger_token="subj_v1")
    kf = Path(tmp_dir) / "Keyframes_Out"
    for i in range(n):
        Image.new("RGB", size, (i * 40, 90, 120)).save(kf / f"subj_v1_{i:04d}.png")
        (kf / f"subj_v1_{i:04d}.txt").write_text(f"subj_v1, test image {i}", encoding="utf-8")


def test_capabilities_report_every_registered_architecture():
    caps = TrainingService.get_training_capabilities(include_models=False)
    ids = {a["id"] for a in caps["architectures"]}
    assert ids == set(ARCHITECTURE_BY_ID)
    for a in caps["architectures"]:
        assert a["backends"], a["id"]
        assert isinstance(a["available"], bool)
        # an architecture is only "available" when an executing backend is available
        executing = [b for b in a["backends"] if b["available"] and b.get("executes", True)]
        assert a["available"] == bool(executing)
    assert "builtin" in caps and "kohya" in caps


def test_start_training_rejects_invalid_images_and_never_falls_back(temp_project_dir):
    DatasetService.initialize_project(temp_project_dir, "PipelineTest", "Subject")
    kf = Path(temp_project_dir) / "Keyframes_Out"
    for i in range(1, 3):
        (kf / f"s_{i:04d}.png").write_bytes(b"image")
        (kf / f"s_{i:04d}.txt").write_text(f"subject, frame {i}", encoding="utf-8")
    with pytest.raises(ValueError, match="valid, fully captioned keyframes"):
        TrainingService.start_training_pipeline(project_dir=temp_project_dir, base_model="sdxl-1.0", execution_mode="validate_only")
    assert not list((Path(temp_project_dir) / "Training" / "output").glob("*.safetensors"))


def test_start_training_rejects_uncaptioned_dataset(temp_project_dir):
    _project_with_images(temp_project_dir, n=3)
    (Path(temp_project_dir) / "Keyframes_Out" / "subj_v1_0001.txt").unlink()
    with pytest.raises(ValueError, match="uncaptioned"):
        TrainingService.start_training_pipeline(project_dir=temp_project_dir, base_model="sdxl-1.0", execution_mode="validate_only")


def test_external_architecture_produces_handoff_not_weights(temp_project_dir):
    _project_with_images(temp_project_dir, n=3)
    res = TrainingService.start_training_pipeline(project_dir=temp_project_dir, base_model="wan-2.1-t2v", backend="external", execution_mode="validate_only", repeats=2)
    assert res["status"] == "handoff"
    handoff = Path(res["handoff_file"])
    assert handoff.exists()
    assert "no verified in-app trainer" in handoff.read_text(encoding="utf-8").lower()
    assert not list((Path(temp_project_dir) / "Training" / "output").glob("*.safetensors"))
    manifest = json.loads((Path(temp_project_dir) / "Training" / "training_run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["trainer_supported"] is False
    status = TrainingService.get_job_status(temp_project_dir)
    assert status["status"] == "handoff"


def test_validate_only_with_builtin_backend(temp_project_dir, monkeypatch):
    """When a matching base checkpoint is discoverable, validate_only exports the dataset and writes a command but no weights."""
    from app.services.model_registry import ModelRegistry

    fake_ckpt = Path(temp_project_dir) / "fake_sdxl.safetensors"
    fake_ckpt.write_bytes(b"0" * 10)
    monkeypatch.setattr(ModelRegistry, "resolve_base_for_architecture", classmethod(lambda cls, arch_id, preferred=None: {"path": str(fake_ckpt), "name": fake_ckpt.name, "family": "sdxl", "source": "scan"}))
    monkeypatch.setattr(TrainingService, "builtin_status", classmethod(lambda cls: {"available": True, "reason": "test"}))
    _project_with_images(temp_project_dir, n=3, size=(640, 360))
    res = TrainingService.start_training_pipeline(project_dir=temp_project_dir, base_model="sdxl-1.0", backend="builtin", execution_mode="validate_only", repeats=2, resolution=512)
    assert res["status"] == "validated"
    assert res["backend"] == "builtin"
    cmd = json.loads(Path(res["training_command"]).read_text(encoding="utf-8"))
    assert cmd["backend"] == "builtin"
    assert any("lora_trainer_worker.py" in part for part in cmd["command"])
    assert any(part == "--resolution=512" for part in cmd["command"])
    exported = res["dataset"]
    assert exported["exported_frames"] == 3
    assert list(exported["buckets"].keys()) == ["640x384"]  # 16:9 at 512px → 640x384, no distortion
    assert not list((Path(temp_project_dir) / "Training" / "output").glob("*.safetensors"))


def test_kohya_command_for_flux_includes_components(temp_project_dir):
    backend = {
        "backend": "kohya", "engine": "Kohya sd-scripts", "spec": ARCHITECTURE_BY_ID["flux-1-dev"], "checkpoint": Path("flux1-dev.safetensors"),
        "python": "python", "script": Path("flux_train_network.py"), "cwd": ".",
        "components": {"clip_l": Path("clip_l.safetensors"), "t5xxl": Path("t5xxl_fp16.safetensors"), "ae": Path("ae.safetensors")},
    }
    cfg = {"resolution": 1024, "lora_rank": 16, "lora_alpha": 16, "learning_rate": 1e-4, "epochs": 2, "batch_size": 1, "gradient_accumulation": 1,
           "mixed_precision": "bf16", "optimizer": "auto", "lr_scheduler": "cosine", "lr_warmup_steps": 0, "noise_offset": 0.0, "min_snr_gamma": 0.0,
           "caption_dropout": 0.0, "seed": 1, "gradient_checkpointing": True, "train_text_encoder": False, "shuffle_tags": False, "flip_aug": False,
           "save_every_n_epochs": 0, "max_train_steps": 0, "network_targets": "attn+ff"}
    cmd = TrainingService._command(backend, Path("img"), Path("out"), "name", cfg)
    joined = " ".join(cmd)
    assert "--network_module=networks.lora_flux" in joined
    assert "--clip_l=clip_l.safetensors" in joined and "--t5xxl=t5xxl_fp16.safetensors" in joined and "--ae=ae.safetensors" in joined
    assert "--fp8_base" in joined and "--network_train_unet_only" in joined


def test_verify_artifact_checks_family(tmp_path):
    import torch
    from safetensors.torch import save_file

    f = tmp_path / "lora.safetensors"
    tensors = {}
    for i in range(6):
        tensors[f"lora_unet_block_{i}.lora_down.weight"] = torch.randn(8, 640)
        tensors[f"lora_unet_block_{i}.lora_up.weight"] = torch.randn(640, 8)
        tensors[f"lora_unet_block_{i}.alpha"] = torch.tensor(8.0)
    # pad to > 256 KB
    tensors["lora_unet_pad.lora_down.weight"] = torch.randn(64, 2048)
    tensors["lora_unet_pad.lora_up.weight"] = torch.randn(2048, 64)
    save_file(tensors, str(f), metadata={"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"})
    info = TrainingService.verify_artifact(f, "sdxl-1.0")
    assert info["adapter_pairs"] == 7
    with pytest.raises(RuntimeError, match="does not match"):
        TrainingService.verify_artifact(f, "sd-1.5")
