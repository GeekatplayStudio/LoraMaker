"""Model card / usage snippets / test script generation (unit + API integration)."""
import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from app.main import app
from app.services.dataset_service import DatasetService
from app.services.evaluation_service import EvaluationService
from app.services.model_card_service import ModelCardService

client = TestClient(app)


def _write_lora(path: Path, family: str = "sdxl"):
    tensors = {}
    prefix = "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_"
    for i in range(6):
        tensors[f"{prefix}{i}.lora_down.weight"] = torch.randn(8, 640)
        tensors[f"{prefix}{i}.lora_up.weight"] = torch.randn(640, 8) * 0.01
        tensors[f"{prefix}{i}.alpha"] = torch.tensor(8.0)
    tensors["lora_unet_pad.lora_down.weight"] = torch.randn(32, 4096)
    tensors["lora_unet_pad.lora_up.weight"] = torch.randn(4096, 32) * 0.01
    if family == "sdxl":
        tensors["lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"] = torch.randn(8, 1280)
        tensors["lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_up.weight"] = torch.randn(5120, 8) * 0.01
    arch = {"sdxl": "stable-diffusion-xl-v1-base/lora", "sd15": "stable-diffusion-v1/lora", "flux": "flux-1-dev/lora"}[family]
    save_file(tensors, str(path), metadata={"modelspec.architecture": arch, "ss_network_dim": "8", "ss_network_alpha": "8", "ss_steps": "120", "ss_trigger_token": "tok_v1"})


@pytest.fixture
def project(tmp_path):
    p = str(tmp_path / "CardProject")
    DatasetService.initialize_project(p, "CardProject", "Cat", trigger_token="tok_v1", style_description="", subject_type="product")
    kf = Path(p) / "Keyframes_Out"
    from PIL import Image

    for i, cap in enumerate(["tok_v1, a silver robot cat toy, on a wooden desk, soft window light", "tok_v1, a silver robot cat toy, in a kitchen, overhead lighting"]):
        Image.new("RGB", (64, 64)).save(kf / f"tok_v1_{i:04d}.png")
        (kf / f"tok_v1_{i:04d}.txt").write_text(cap, encoding="utf-8")
    out = Path(p) / "Training" / "output"
    out.mkdir(parents=True, exist_ok=True)
    _write_lora(out / "cat_sdxl.safetensors", "sdxl")
    (out / "junk.safetensors").write_bytes(b"\x00" * 10)
    return p


def test_model_card_files_are_written_and_reused(project):
    card = EvaluationService.get_model_card(project, "cat_sdxl.safetensors")
    assert card["success"]
    files = card["files"]
    assert Path(files["readme"]).is_file() and Path(files["test_script"]).is_file() and Path(files["prompts"]).is_file()
    md = Path(files["readme"]).read_text(encoding="utf-8")
    assert "tok_v1" in md and "## Quick start" in md and "ComfyUI" in md and "load_lora_weights" in md
    assert "Stable Diffusion XL" in md
    assert "metadata only" in md  # not trained here -> honest provenance line
    assert "not recorded" in md  # unknown training values are never invented
    # snippets for every target
    assert set(card["snippets"]) == {"comfyui", "a1111_forge", "diffusers"}
    assert "<lora:cat_sdxl:" in card["snippets"]["a1111_forge"]
    assert "set_adapters" in card["snippets"]["diffusers"] and "cross_attention_kwargs" not in card["snippets"]["diffusers"].split("#")[0]
    # generated test script is valid Python and family-aware
    script = Path(files["test_script"]).read_text(encoding="utf-8")
    compile(script, files["test_script"], "exec")
    assert "StableDiffusionXLPipeline" in script and "set_adapters" in script
    prompts = json.loads(Path(files["prompts"]).read_text(encoding="utf-8"))
    assert prompts["prompts"][0]["positive"].startswith("tok_v1")
    # second call reads the existing README instead of rewriting
    Path(files["readme"]).write_text(md + "\nUSER EDIT", encoding="utf-8")
    again = EvaluationService.get_model_card(project, "cat_sdxl.safetensors", regenerate=False)
    assert again["markdown"].endswith("USER EDIT")
    regenerated = EvaluationService.get_model_card(project, "cat_sdxl.safetensors", regenerate=True)
    assert not regenerated["markdown"].endswith("USER EDIT")


def test_model_card_refuses_unusable_file(project):
    res = EvaluationService.get_model_card(project, "junk.safetensors")
    assert res["success"] is False
    assert not (Path(project) / "Training" / "output" / "junk.README.md").exists()


def test_flux_card_uses_flux_pipeline_and_no_negative(tmp_path):
    p = str(tmp_path / "FluxProject")
    DatasetService.initialize_project(p, "FluxProject", "Thing", trigger_token="thing_v1")
    out = Path(p) / "Training" / "output"
    out.mkdir(parents=True)
    _write_lora(out / "thing_flux.safetensors", "flux")
    truth = EvaluationService._artifact_truth(out / "thing_flux.safetensors")
    assert truth["verified"] and truth["family"] == "flux"
    card = ModelCardService.build_card(p, out / "thing_flux.safetensors", truth)
    assert "FluxPipeline" in card["test_script"] and "FluxPipeline" in card["snippets"]["diffusers"]
    assert card["inference_defaults"]["negative"] is None
    assert "no negative prompt" in card["markdown"]


def test_api_model_card_endpoints(project):
    res = client.get(f"/api/evaluation/model_card?project_dir={project}&model_filename=cat_sdxl.safetensors")
    assert res.status_code == 200
    data = res.json()
    assert data["success"] and data["files"]["readme"].endswith("cat_sdxl.README.md")
    res = client.post("/api/evaluation/model_card", json={"project_dir": project, "model_filename": "cat_sdxl.safetensors", "regenerate": True})
    assert res.status_code == 200 and res.json()["success"]
    assert client.get(f"/api/evaluation/model_card?project_dir={project}&model_filename=junk.safetensors").status_code == 400
    assert client.get(f"/api/evaluation/model_card?project_dir={project}&model_filename=missing.safetensors").status_code == 404
    res = client.get(f"/api/evaluation/prompts?project_dir={project}&model_filename=cat_sdxl.safetensors")
    assert res.status_code == 200 and res.json()["family"] == "sdxl"
