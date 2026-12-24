from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.dataset_service import DatasetService
from app.services.evaluation_service import EvaluationService

client = TestClient(app)


def _write_lora(path: Path, family: str = "sdxl", pairs: int = 6):
    import torch
    from safetensors.torch import save_file

    tensors = {}
    prefix = "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_"
    for i in range(pairs):
        tensors[f"{prefix}{i}.lora_down.weight"] = torch.randn(8, 640)
        tensors[f"{prefix}{i}.lora_up.weight"] = torch.randn(640, 8) * 0.01
        tensors[f"{prefix}{i}.alpha"] = torch.tensor(8.0)
    tensors["lora_unet_pad.lora_down.weight"] = torch.randn(32, 4096)
    tensors["lora_unet_pad.lora_up.weight"] = torch.randn(4096, 32) * 0.01
    tensors["lora_unet_pad.alpha"] = torch.tensor(32.0)
    if family == "sdxl":
        tensors["lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"] = torch.randn(8, 1280)
        tensors["lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_up.weight"] = torch.randn(5120, 8) * 0.01
    meta = {"modelspec.architecture": "stable-diffusion-xl-v1-base/lora" if family == "sdxl" else "stable-diffusion-v1/lora", "ss_network_dim": "8", "ss_network_alpha": "8", "ss_steps": "120"}
    save_file(tensors, str(path), metadata=meta)


@pytest.fixture
def active_project(tmp_path):
    p_dir = str(tmp_path / "Test_Project")
    DatasetService.initialize_project(project_dir=p_dir, project_name="Test_Project", character_name="Subject", trigger_token="subj_v1", style_description="photograph")
    out_dir = Path(p_dir) / "Training" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_lora(out_dir / "subject_sdxl_lora.safetensors", "sdxl")
    (out_dir / "not_a_lora.safetensors").write_bytes(b"\x00" * 10)
    return p_dir


def test_list_trained_models_distinguishes_valid_external_from_junk(active_project):
    models = {m["filename"]: m for m in EvaluationService.list_trained_models(active_project)}
    good = models["subject_sdxl_lora.safetensors"]
    assert good["verified"] is True
    assert good["provenance"] == "metadata_only"  # no .metrics.json → valid but not trained here
    assert good["family"] == "sdxl"
    assert good["renderable"] is True
    bad = models["not_a_lora.safetensors"]
    assert bad["verified"] is False


def test_inspect_reports_real_tensor_stats(active_project):
    res = EvaluationService.inspect_lora_model(active_project, "subject_sdxl_lora.safetensors")
    assert res["success"] is True
    assert res["adapter_pairs"] == 8
    assert res["rank"] == 8
    assert res["text_encoder_layers"] == 2
    assert res["health_grade"] in ("OPTIMAL", "LOW_DELTA")
    bad = EvaluationService.inspect_lora_model(active_project, "not_a_lora.safetensors")
    assert bad["success"] is False


def test_generate_suggested_prompts_are_subject_agnostic(active_project):
    res = EvaluationService.generate_suggested_prompts(active_project)
    assert res["success"] is True
    assert res["trigger_token"] == "subj_v1"
    assert len(res["prompts"]) >= 5
    for p in res["prompts"]:
        if p["id"] == "no_trigger":
            assert "subj_v1" not in p["positive"]  # deliberate leak check
        else:
            assert p["positive"].startswith("subj_v1")
        assert "rubber" not in p["positive"].lower() and "cartoon" not in p["positive"].lower()


def test_analytics_without_provenance_reports_no_telemetry(active_project):
    res = EvaluationService.get_training_analytics(active_project)
    assert res["success"] is True
    assert res["metrics_verified"] is False
    assert res["telemetry_verified"] is False


def test_render_refuses_missing_or_invalid_lora(active_project):
    with pytest.raises(ValueError, match="Select a verified"):
        EvaluationService.render_test_sample(project_dir=active_project, prompt="subj_v1", lora_scale=0.85, seed=1)
    with pytest.raises(ValueError, match="not usable"):
        EvaluationService.render_test_sample(project_dir=active_project, prompt="subj_v1", lora_scale=0.85, seed=1, model_filename="not_a_lora.safetensors")


def test_api_evaluation_endpoints(active_project):
    res = client.get(f"/api/evaluation/models?project_dir={active_project}")
    assert res.status_code == 200 and res.json()["count"] == 2
    res = client.get(f"/api/evaluation/inspect?project_dir={active_project}&model_filename=not_a_lora.safetensors")
    assert res.status_code == 400
    res = client.get(f"/api/evaluation/inspect?project_dir={active_project}&model_filename=subject_sdxl_lora.safetensors")
    assert res.status_code == 200 and res.json()["success"] is True
    res = client.get(f"/api/evaluation/prompts?project_dir={active_project}")
    assert res.status_code == 200 and len(res.json()["prompts"]) >= 5
    res = client.post("/api/evaluation/test_render", json={"project_dir": active_project, "prompt": "subj_v1", "lora_scale": 0.9, "seed": 42, "model_filename": "not_a_lora.safetensors"})
    assert res.status_code == 400
    res = client.get("/api/evaluation/base_checkpoints")
    assert res.status_code == 200


def test_comfyui_workflow_is_family_aware(active_project):
    wf = EvaluationService.build_comfyui_workflow(active_project, "x.safetensors", "sdxl", "base.safetensors")
    assert wf["1"]["class_type"] == "CheckpointLoaderSimple"
    assert wf["3"]["inputs"]["text"].startswith("subj_v1")
    wf = EvaluationService.build_comfyui_workflow(active_project, "x.safetensors", "flux", "flux1-dev.safetensors", {"clip_l": "clip_l.safetensors"})
    assert wf["1"]["class_type"] == "UNETLoader" and wf["4"]["class_type"] == "LoraLoaderModelOnly"


def test_aspect_ratio_preservation_and_fitting():
    from PIL import Image

    img_16_9 = Image.new("RGB", (1920, 1080), (255, 0, 0))
    assert DatasetService.fit_image_aspect_ratio(img_16_9, 512, 512, mode="pad").size == (512, 512)
    assert DatasetService.fit_image_aspect_ratio(img_16_9, 512, 512, mode="crop").size == (512, 512)
    img_9_16 = Image.new("RGB", (1080, 1920), (0, 255, 0))
    assert DatasetService.fit_image_aspect_ratio(img_9_16, 512, 512, mode="pad").size == (512, 512)
    fitted, info = DatasetService.fit_image(img_9_16, "bucket", 1024)
    assert (info["fitted_width"], info["fitted_height"]) == (768, 1344)
    assert fitted.size == (768, 1344)
    assert info["cropped_px"] < 64
    fitted, info = DatasetService.fit_image(Image.new("RGB", (1000, 1500)), "bucket", 512)
    assert fitted.size[0] % 64 == 0 and fitted.size[1] % 64 == 0
    assert abs((fitted.size[0] / fitted.size[1]) / (1000 / 1500) - 1) < 0.08


def test_detect_dataset_aspect_ratio(tmp_path):
    from PIL import Image

    p_dir = tmp_path / "AspectProj"
    DatasetService.initialize_project(str(p_dir), "AspectProj", "Subject")
    for i in range(3):
        Image.new("RGB", (1080, 1920), (50, 50, 50)).save(p_dir / "Keyframes_Out" / f"frame_{i:04d}.png")
    detected = DatasetService.detect_dataset_aspect_ratio(str(p_dir))
    assert detected["detected_ratio"] == "9:16"
    assert detected["is_vertical"] is True
    assert detected["recommended_512"] == (384, 640)
    assert detected["recommended_1024"] == (768, 1344)
