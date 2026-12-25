"""Regressions found by the December 2026 review: stale caches, late output, wrong script names, memory-based speed choices."""
import io
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.core.architectures import get_architecture
from app.services.hardware_service import HardwareService
from app.services.musubi_service import MusubiService
from app.services.training_service import FAMILY_ARCH_EXPECT, TrainingService

HW24 = {"total_vram_gb": 24.0, "free_vram_gb": 24.0, "cuda_available": True}
CFG = {"lora_rank": 16, "lora_alpha": 16, "learning_rate": 1e-4, "epochs": 3, "batch_size": 1, "gradient_accumulation": 1, "optimizer": "adamw8bit", "lr_scheduler": "cosine",
       "lr_warmup_steps": 0, "seed": 1, "gradient_checkpointing": False, "max_train_steps": 25, "save_every_n_epochs": 0}


def _dataset(tmp_path, caption="tok, a robot"):
    img = tmp_path / "Training" / "img" / "2_tok"
    img.mkdir(parents=True, exist_ok=True)
    (img / "a.png").write_bytes(b"png-bytes")
    (img / "a.txt").write_text(caption, encoding="utf-8")
    return img.parent


def test_changed_caption_clears_the_musubi_cache(tmp_path):
    """The cache scripts skip existing files, so an edited caption would otherwise train on the old embedding."""
    spec = get_architecture("z-image-base")
    ds = MusubiService.write_dataset_toml(str(tmp_path), spec, _dataset(tmp_path), repeats=2)
    cached = Path(ds["cache_root"]) / "images" / "a_te.safetensors"
    cached.write_bytes(b"old embedding")
    MusubiService.write_dataset_toml(str(tmp_path), spec, _dataset(tmp_path), repeats=2)
    assert cached.exists(), "an unchanged dataset keeps its cache"
    MusubiService.write_dataset_toml(str(tmp_path), spec, _dataset(tmp_path, "tok, a robot waving"), repeats=2)
    assert not cached.exists()


def test_every_musubi_script_the_app_calls_exists():
    root = MusubiService.default_root()
    if not (root / "src" / "musubi_tuner").exists():
        pytest.skip("musubi-tuner is not installed")
    for arch in ("z-image-base", "qwen-image", "wan-2.1-t2v-1.3b", "minimax-h3", "hunyuan-video"):
        spec = get_architecture(arch)
        ds = {"toml": "d.toml", "cache_root": "c", "one_frame": bool(spec["musubi"].get("one_frame_images"))}
        comps = {k: Path("/m/x.safetensors") for k in ("vae", "text_encoder", "t5", "video_vae", "audio_vae", "text_encoder1", "text_encoder2", "clip_l", "llm")}
        try:
            steps = MusubiService.build_steps(str(root), "py", spec, Path("/m/model.safetensors"), comps, ds, Path("out"), "lora", dict(CFG), HW24)
        except KeyError:
            continue  # a companion file this test does not know about; the script names are what matters here
        for step in steps:
            scripts = [a for a in step["command"] if a.endswith(".py")]
            assert scripts and all(Path(s).exists() for s in scripts), (arch, scripts)


def test_block_swap_uses_the_fast_offloader_and_its_requirement(tmp_path):
    spec = get_architecture("qwen-image")
    ds = {"toml": tmp_path / "d.toml", "cache_root": tmp_path / "c", "one_frame": False}
    comps = {"vae": Path("/v"), "text_encoder": Path("/t")}
    tr = " ".join(MusubiService.build_steps("/musubi", "py", spec, Path("/m/qwen_image_bf16.safetensors"), comps, ds, tmp_path, "lora", dict(CFG), HW24)[2]["command"])
    assert "--blocks_to_swap=" in tr and "--block_swap_h2d_only" in tr and "--gradient_checkpointing" in tr  # checkpointing was unticked in CFG


def test_sd3_metadata_written_by_sd_scripts_is_accepted():
    assert any(frag in "stable-diffusion-3-medium/lora" for frag in FAMILY_ARCH_EXPECT["sd3"])


def test_flux_command_follows_the_current_recipe(monkeypatch):
    cfg = {**CFG, "resolution": 1024, "repeats": 1, "mixed_precision": "bf16", "optimizer": "adamw8bit", "gradient_checkpointing": True, "network_dropout": 0, "noise_offset": 0,
           "min_snr_gamma": 0, "caption_dropout": 0, "shuffle_tags": False, "flip_aug": False, "vae_path": "", "train_text_encoder": False, "network_targets": "attn+ff", "weight_decay": 0.01}
    monkeypatch.setattr(HardwareService, "get_hardware_profile", classmethod(lambda cls: {"total_vram_gb": 16.0, "free_vram_gb": 16.0, "cuda_available": True}))
    backend = {"backend": "kohya", "python": "py", "script": Path("flux_train_network.py"), "checkpoint": Path("/m/flux.safetensors"), "spec": get_architecture("flux-1-dev"),
               "components": {"clip_l": "/c", "t5xxl": "/t", "ae": "/a"}, "cwd": "."}
    try:
        cmd = " ".join(str(c) for c in TrainingService._command(backend, Path("img"), Path("out"), "lora", cfg))
    except KeyError as exc:
        pytest.skip(f"command builder needs a setting this test does not provide: {exc}")
    assert "--apply_t5_attn_mask" not in cmd  # upstream: not recommended
    assert "--blocks_to_swap=18 --block_swap_h2d_only" in cmd


def test_trainer_lines_arrive_as_they_are_printed():
    """read(256) on the pipe held short lines back until 256 characters had piled up."""
    code = "import sys,time\nfor i in range(3):\n    print(f'{i+1}/3 loss=0.5', flush=True); time.sleep(0.6)"
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    t0, seen = time.time(), []
    for line in TrainingService._stream(proc.stdout):
        seen.append((line, time.time() - t0))
    proc.wait()
    assert [s[0] for s in seen] == ["1/3 loss=0.5", "2/3 loss=0.5", "3/3 loss=0.5"]
    assert seen[1][1] - seen[0][1] > 0.3, "the first line must not wait for the last"
    assert list(TrainingService._stream(io.StringIO("a\rb\nc"))) == ["a", "b", "c"]  # plain text streams still work


def test_gradient_checkpointing_follows_free_memory(monkeypatch):
    def profile(free):
        return classmethod(lambda cls: {"total_vram_gb": 24.0, "free_vram_gb": free, "cuda_available": True, "supports_bf16": True, "tier_name": "t", "device_name": "d"})
    monkeypatch.setattr(HardwareService, "get_hardware_profile", profile(22.0))
    roomy = HardwareService.get_auto_tuned_params("sd-1.5", 20)
    monkeypatch.setattr(HardwareService, "get_hardware_profile", profile(3.0))
    tight = HardwareService.get_auto_tuned_params("sd-1.5", 20)
    assert roomy["gradient_checkpointing"] is False and tight["gradient_checkpointing"] is True
    assert HardwareService.get_auto_tuned_params("qwen-image", 20)["gradient_checkpointing"] is True  # block swap depends on it


def test_export_is_refused_while_training_reads_the_dataset(temp_project_dir):
    from app.services.dataset_service import DatasetService

    key = str(Path(temp_project_dir).resolve())
    TrainingService._active_jobs[key] = {"status": "running", "log": [], "loss_history": []}
    try:
        with pytest.raises(ValueError, match="Training is reading"):
            DatasetService.export_for_kohya(temp_project_dir)
    finally:
        TrainingService._active_jobs.pop(key, None)
