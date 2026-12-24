"""Opt-in end-to-end tests on real hardware.

    set LORAMAKER_E2E=1 && venv\\Scripts\\python -m pytest tests/test_e2e_real_training.py -q -s
    set LORAMAKER_E2E_ARCH=z-image-base   (optional: also run one musubi-tuner architecture; needs its weights + external/musubi-tuner)

Needs a CUDA GPU (or patience on CPU) and an SD 1.5 or SDXL checkpoint in a configured model folder.
It trains a tiny LoRA (8 optimizer steps) with the built-in trainer on synthetic images, verifies the
artifact + provenance + model card, then renders base vs LoRA on the same seed with real diffusers
inference and asserts the LoRA changes the picture.  The musubi variant does the same through
musubi-tuner (latent cache -> text-encoder cache -> train -> generate).
"""
import os
import time
from pathlib import Path

import pytest
from PIL import Image

from app.services.dataset_service import DatasetService
from app.services.evaluation_service import EvaluationService
from app.services.model_registry import ModelRegistry
from app.services.training_service import TrainingService
from tests.conftest import REAL_PIPE_LOADER, e2e_enabled

pytestmark = pytest.mark.e2e


def _pick_base():
    for fam in ("sd15", "sdxl"):
        found = ModelRegistry.find_checkpoints(families=[fam])
        if found:
            return fam, found[0]["path"]
    return None, None


def _synthetic_project(project_dir: str, res: int, n: int = 4):
    DatasetService.initialize_project(project_dir, "E2E", "Blob", trigger_token="e2eblob_v1", subject_type="object", base_resolution=res)
    kf = Path(project_dir) / "Keyframes_Out"
    for i in range(n):
        img = Image.new("RGB", (640, 360), (30 + i * 50, 200 - i * 40, 90))
        for x in range(0, 640, 40):
            img.paste((255, 255, 255), (x, 0, x + 8, 360))
        img.save(kf / f"e2eblob_v1_{i:04d}.png")
        (kf / f"e2eblob_v1_{i:04d}.txt").write_text(f"e2eblob_v1, a striped colour panel number {i}, flat lighting, centred", encoding="utf-8")


def _wait(project_dir: str, limit_s: int):
    t0 = time.time()
    while True:
        st = TrainingService.get_job_status(project_dir)
        if st["status"] in ("completed", "failed", "stopped"):
            return st
        assert time.time() - t0 < limit_s, f"training took longer than {limit_s}s"
        time.sleep(3)


@pytest.mark.skipif(not e2e_enabled(), reason="set LORAMAKER_E2E=1 to run the real training end-to-end test")
def test_real_training_then_real_inference(temp_project_dir, monkeypatch):
    fam, ckpt = _pick_base()
    if not ckpt:
        pytest.skip("no SD1.5 / SDXL checkpoint found in the configured model folders")
    arch = "sd-1.5" if fam == "sd15" else "sdxl-1.0"
    res_px = 512 if fam == "sd15" else 768
    _synthetic_project(temp_project_dir, res_px)
    start = TrainingService.start_training_pipeline(project_dir=temp_project_dir, base_model=arch, backend="builtin", base_checkpoint=ckpt, lora_rank=4, lora_alpha=4,
                                                    epochs=2, repeats=2, resolution=res_px, max_train_steps=8, output_name="e2e_lora", execution_mode="real_gpu")
    assert start["status"] == "started"
    st = _wait(temp_project_dir, 1800)
    assert st["status"] == "completed", "\n".join(st.get("log", [])[-30:])
    out = Path(st["output_file"])
    assert out.is_file() and out.with_suffix(".metrics.json").is_file()
    assert st["model_card"]["readme"].endswith("e2e_lora.README.md")

    models = {m["filename"]: m for m in EvaluationService.list_trained_models(temp_project_dir)}
    assert models["e2e_lora.safetensors"]["provenance"] == "verified"
    inspect = EvaluationService.inspect_lora_model(temp_project_dir, "e2e_lora.safetensors")
    assert inspect["success"] and inspect["rank"] == 4 and inspect["health_grade"] in ("OPTIMAL", "LOW_DELTA")

    monkeypatch.setattr(EvaluationService, "get_real_diffusion_pipe", REAL_PIPE_LOADER)
    cmp = EvaluationService.compare_lora(temp_project_dir, "e2eblob_v1, a striped colour panel, flat lighting", "", scales=[0.0, 1.0], seed=3, steps=8,
                                         model_filename="e2e_lora.safetensors", base_checkpoint=ckpt)
    EvaluationService.unload_pipeline()
    assert cmp["real_inference"] and len(cmp["renders"]) == 2
    lora_render = cmp["renders"][1]
    assert lora_render["lora_applied"] and lora_render["diff_vs_base"]["mean_abs_pixel_diff"] > 0.0


@pytest.mark.skipif(not e2e_enabled() or not os.environ.get("LORAMAKER_E2E_ARCH"), reason="set LORAMAKER_E2E=1 and LORAMAKER_E2E_ARCH=<musubi architecture id>")
def test_real_musubi_training_then_inference(temp_project_dir):
    arch = os.environ["LORAMAKER_E2E_ARCH"]
    caps = {a["id"]: a for a in TrainingService.get_training_capabilities()["architectures"]}
    if arch not in caps or not caps[arch]["available"]:
        pytest.skip(f"{arch} is not trainable on this machine: {caps.get(arch, {}).get('missing_requirements')}")
    assert any(b["id"] == "musubi" and b["available"] for b in caps[arch]["backends"])
    _synthetic_project(temp_project_dir, 512)
    start = TrainingService.start_training_pipeline(project_dir=temp_project_dir, base_model=arch, backend="musubi", lora_rank=4, lora_alpha=4, epochs=1, repeats=1,
                                                    max_train_steps=4, output_name="e2e_musubi", execution_mode="real_gpu")
    assert start["status"] == "started"
    st = _wait(temp_project_dir, 3600)
    assert st["status"] == "completed", "\n".join(st.get("log", [])[-40:])
    assert st["steps"] == ["caching latents", "caching text encoder", "training"]
    out = Path(st["output_file"])
    assert out.is_file() and out.with_suffix(".metrics.json").is_file()
    models = {m["filename"]: m for m in EvaluationService.list_trained_models(temp_project_dir)}
    m = models["e2e_musubi.safetensors"]
    assert m["provenance"] == "verified" and m["training_engine"] == "musubi-tuner"
    if m["renderable"]:
        cmp = EvaluationService.compare_lora(temp_project_dir, "e2eblob_v1, a striped colour panel, flat lighting", "", scales=[0.0, 1.0], seed=3, steps=8, model_filename="e2e_musubi.safetensors")
        assert cmp["real_inference"] and cmp["renders"][1]["lora_applied"]
        assert "musubi" in cmp["renders"][1]["inference_engine"]
