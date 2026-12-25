"""musubi-tuner backend: command/TOML builders, registry classification of the new families, capability wiring.

No musubi install, GPU or model weights are needed: builders are pure functions and the registry is fed
synthetic safetensors files that carry the real key patterns / dtypes of each family."""
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from app.core.architectures import ARCHITECTURE_BY_ID, get_architecture
from app.services.model_registry import ModelRegistry
from app.services.musubi_service import MusubiService
from app.services.training_service import FAMILY_ARCH_EXPECT, TrainingService

HW24 = {"total_vram_gb": 24.0, "cuda_available": True}
HW12 = {"total_vram_gb": 12.0, "cuda_available": True}


def _comps(**kw):
    return {k: Path(v) for k, v in kw.items()}


# ----------------------------------------------------------------------------- dataset toml
def test_dataset_toml_image_only_and_with_clips(tmp_path):
    img = tmp_path / "Training" / "img" / "10_tok"
    img.mkdir(parents=True)
    spec = get_architecture("z-image-base")
    ds = MusubiService.write_dataset_toml(str(tmp_path), spec, img, repeats=7, resolution=768)
    text = Path(ds["toml"]).read_text(encoding="utf-8")
    assert "resolution = [768, 768]" in text and "num_repeats = 7" in text and "enable_bucket = true" in text
    assert text.count("[[datasets]]") == 1 and "video_directory" not in text
    assert Path(ds["cache_root"]).is_dir() and ds["one_frame"] is False
    # video architecture + clips folder -> second dataset with its own cache
    clips = tmp_path / "Training" / "clips"
    clips.mkdir()
    (clips / "a.mp4").write_bytes(b"0")
    wan = get_architecture("wan-2.1-t2v-1.3b")
    ds2 = MusubiService.write_dataset_toml(str(tmp_path), wan, img, repeats=2, clips_dir=clips)
    t2 = Path(ds2["toml"]).read_text(encoding="utf-8")
    assert "resolution = [832, 480]" in t2 and t2.count("[[datasets]]") == 2 and "target_frames = [33]" in t2 and 'frame_extraction = "head"' in t2
    assert ds2["videos"] == 1
    caches = [l.split("=")[1].strip() for l in t2.splitlines() if l.startswith("cache_directory")]
    assert len(set(caches)) == 2  # musubi requires distinct cache dirs per dataset
    # MiniMax-H3 image LoRAs train in one-frame mode and never get a video dataset from clips
    h3 = get_architecture("minimax-h3")
    ds3 = MusubiService.write_dataset_toml(str(tmp_path), h3, img, repeats=1, clips_dir=clips)
    assert ds3["one_frame"] is True and ds3["videos"] == 0


# ----------------------------------------------------------------------------- steps
def _cfg(**kw):
    base = {"lora_rank": 16, "lora_alpha": 16, "learning_rate": 1e-4, "epochs": 3, "batch_size": 1, "gradient_accumulation": 1, "optimizer": "adamw8bit", "lr_scheduler": "cosine",
            "lr_warmup_steps": 0, "seed": 1, "gradient_checkpointing": True, "max_train_steps": 25, "save_every_n_epochs": 0}
    base.update(kw)
    return base


def test_zimage_steps_have_cache_cache_train_order(tmp_path):
    spec = get_architecture("z-image-base")
    ds = {"toml": tmp_path / "d.toml", "cache_root": tmp_path / "c", "one_frame": False}
    steps = MusubiService.build_steps("/musubi", "py", spec, Path("/m/z_image_bf16.safetensors"), _comps(vae="/m/ae.safetensors", text_encoder="/m/qwen_3_4b.safetensors"), ds, tmp_path / "out", "lora", _cfg(), HW24)
    assert [s["name"] for s in steps] == ["caching latents", "caching text encoder", "training"]
    lat, te, tr = (" ".join(s["command"]) for s in steps)
    assert "zimage_cache_latents.py" in lat and "--vae=" in lat and "--skip_existing" in lat
    assert "zimage_cache_text_encoder_outputs.py" in te and "--text_encoder=" in te and "--fp8_llm" not in te
    assert "accelerate.commands.launch" in tr and "zimage_train_network.py" in tr
    assert "--network_module=networks.lora_zimage" in tr and "--discrete_flow_shift=2.0" in tr and "--timestep_sampling=shift" in tr
    assert "--metadata_arch=z-image/lora" in tr and "--max_train_steps=25" in tr and "--max_train_epochs" not in tr and "--network_dim=16" in tr
    assert "--optimizer_type=adamw8bit" in tr  # explicit name, never the studio's "auto"
    auto = MusubiService.build_steps("/musubi", "py", spec, Path("/m/z.safetensors"), _comps(vae="/v", text_encoder="/t"), ds, tmp_path / "out", "lora", _cfg(optimizer="auto"), {"total_vram_gb": 0, "cuda_available": False})
    assert "--optimizer_type=adamw" in " ".join(auto[2]["command"]) and "--optimizer_type=auto" not in " ".join(auto[2]["command"])
    assert "--fp8_base" in tr and "--fp8_scaled" in tr  # 24 GB -> fp8 path, no swap needed for the 6B model
    assert "--blocks_to_swap" not in tr
    assert all(s["cwd"] == "/musubi" for s in steps)


def test_low_vram_adds_fp8_text_encoder_and_block_swap(tmp_path):
    spec = get_architecture("qwen-image")
    ds = {"toml": tmp_path / "d.toml", "cache_root": tmp_path / "c", "one_frame": False}
    steps = MusubiService.build_steps("/musubi", "py", spec, Path("/m/qwen_image_bf16.safetensors"), _comps(vae="/m/qwen_image_vae.safetensors", text_encoder="/m/qwen_2.5_vl_7b.safetensors"), ds, tmp_path, "lora", _cfg(), HW12)
    te, tr = " ".join(steps[1]["command"]), " ".join(steps[2]["command"])
    assert "--fp8_vl" in te and "--batch_size=1" in te and "--model_version=original" in te
    assert "--blocks_to_swap=45" in tr and "--fp8_base --fp8_scaled" in tr and "--network_module=networks.lora_qwen_image" in tr
    steps24 = MusubiService.build_steps("/musubi", "py", spec, Path("/m/q.safetensors"), _comps(vae="/v", text_encoder="/t"), ds, tmp_path, "lora", _cfg(), HW24)
    assert "--blocks_to_swap=16" in " ".join(steps24[2]["command"])


def test_wan_steps_use_task_t5_and_dual_dit(tmp_path):
    ds = {"toml": tmp_path / "d.toml", "cache_root": tmp_path / "c", "one_frame": False}
    small = get_architecture("wan-2.1-t2v-1.3b")
    steps = MusubiService.build_steps("/musubi", "py", small, Path("/m/wan2.1_t2v_1.3B_bf16.safetensors"), _comps(vae="/m/wan_2.1_vae.safetensors", t5="/m/umt5.safetensors"), ds, tmp_path, "lora", _cfg(), HW24)
    lat, te, tr = (" ".join(s["command"]) for s in steps)
    assert "wan_cache_latents.py" in lat
    assert "wan_cache_text_encoder_outputs.py" in te and "--t5=" in te
    assert "--task=t2v-1.3B" in tr and "--t5=" in tr and "--network_module=networks.lora_wan" in tr and "--dit_high_noise" not in tr and "--blocks_to_swap" not in tr
    dual = get_architecture("wan-2.2-t2v-a14b")
    steps2 = MusubiService.build_steps("/musubi", "py", dual, Path("/m/low.safetensors"), _comps(vae="/v", t5="/t", dit_high_noise="/m/high.safetensors"), ds, tmp_path, "lora", _cfg(), HW24)
    tr2 = " ".join(steps2[2]["command"])
    assert "--task=t2v-A14B" in tr2 and "--dit_high_noise=" in tr2 and "--timestep_boundary=0.875" in tr2 and "--offload_inactive_dit" not in tr2 and "--fp8_base --fp8_scaled" in tr2 and "--blocks_to_swap=20 --block_swap_h2d_only" in tr2 and "--gradient_checkpointing" in tr2


def test_minimax_steps_one_frame_guidance_loss(tmp_path):
    spec = get_architecture("minimax-h3")
    ds = {"toml": tmp_path / "d.toml", "cache_root": tmp_path / "c", "one_frame": True}
    steps = MusubiService.build_steps("/musubi", "py", spec, Path("/m/h3_int8.safetensors"), _comps(video_vae="/m/vv", audio_vae="/m/av", text_encoder="/m/te_int8"), ds, tmp_path, "lora", _cfg(), HW24)
    lat, te, tr = (" ".join(s["command"]) for s in steps)
    assert "--video_vae=" in lat and "--audio_vae=" in lat and "--task=t2va" in lat and "--one_frame" in lat
    assert "--uncond_output=" in te and "--text_encoder_blocks_to_swap=50" in te and "--one_frame" in te
    assert "--h3_guidance_loss_scale=4.0" in tr and "--h3_guidance_loss_uncond_cache=" in tr and "--blocks_to_swap=48 " in tr and "--block_swap_h2d_only" in tr and "--gradient_checkpointing" in tr and "--one_frame" in tr
    assert tr.count("--task=t2va") == 1
    assert "--vae=" not in tr and "--fp8_base" not in tr  # H3 takes no --vae at train time and rejects fp8


def test_generate_command_lora_and_video_flags(tmp_path):
    z = get_architecture("z-image-base")
    cmd = MusubiService.build_generate_command("/musubi", "py", z, Path("/m/z.safetensors"), _comps(vae="/v", text_encoder="/t"), "tok, a cat", "", tmp_path, 7, 20, None, Path("/l/lora.safetensors"), 0.8, HW24, 1024, 768)
    j = " ".join(cmd)
    assert "zimage_generate_image.py" in j and "--image_size 768 1024" in j and "--lora_weight=" in j and "--lora_multiplier=0.8" in j and "--guidance_scale=4.0" in j and "--fp8_scaled" in j
    base = MusubiService.build_generate_command("/musubi", "py", z, Path("/m/z.safetensors"), _comps(vae="/v", text_encoder="/t"), "tok", "", tmp_path, 7, 20, None, None, 0.0, HW24)
    assert "--lora_weight" not in " ".join(base)
    w = get_architecture("wan-2.1-t2v-1.3b")
    cmdw = MusubiService.build_generate_command("/musubi", "py", w, Path("/m/w.safetensors"), _comps(vae="/v", t5="/t"), "tok", "", tmp_path, 1, None, None, None, 0.0, HW24)
    jw = " ".join(cmdw)
    assert "wan_generate_video.py" in jw and "--video_size 480 832" in jw and "--video_length=33" in jw and "--output_type=both" in jw and "--task=t2v-1.3B" in jw and "--fp8" in jw


def test_more_blocks_are_swapped_when_other_programs_hold_vram():
    """Seen for real: an open video editor held 8 GB, 3.7 GB of Qwen-Image spilled into system memory and training crawled."""
    def swap(arch, free):
        return MusubiService.swap_for(get_architecture(arch), {"total_vram_gb": 24.0, "free_vram_gb": free})

    assert swap("qwen-image", 22.5) == 16  # normal desktop: unchanged
    assert swap("qwen-image", 15.6) == 36
    assert swap("qwen-image", 4.0) == 45  # never above the model's own limit
    assert swap("z-image-base", 15.6) == 10
    assert swap("wan-2.1-t2v-1.3b", 15.6) == 0  # small model still fits
    assert MusubiService.swap_for(get_architecture("qwen-image"), {"total_vram_gb": 24.0}) == 16


def test_free_vram_comes_from_the_driver(monkeypatch):
    """PyTorch on Windows said 13.1 GB were free when the driver said 1.4 GB."""
    from types import SimpleNamespace

    from app.services import hardware_service as hs

    monkeypatch.setattr(hs.subprocess, "run", lambda cmd, **kw: SimpleNamespace(stdout="1428\n"))
    assert hs.HardwareService._driver_free_gb("abc") == 1.39
    monkeypatch.setattr(hs.subprocess, "run", lambda cmd, **kw: SimpleNamespace(stdout="[N/A]\n"))
    assert hs.HardwareService._driver_free_gb("") is None


# ----------------------------------------------------------------------------- registry
def _write(path: Path, tensors, meta=None):
    save_file(tensors, str(path), metadata=meta or {})


def test_registry_recognises_new_families_and_quantisation(tmp_path):
    z = tmp_path / "z.safetensors"
    _write(z, {"cap_embedder.0.weight": torch.zeros(4, 4, dtype=torch.bfloat16), "layers.0.attention.to_k.weight": torch.zeros(4, 4, dtype=torch.bfloat16)})
    info = ModelRegistry.classify_checkpoint(z)
    assert info["family"] == "zimage" and info["quantization"] == "bf16" and info["kind"] == "transformer"

    q = tmp_path / "q.safetensors"
    _write(q, {f"transformer_blocks.0.{n}.weight": torch.zeros(2, 2, dtype=torch.bfloat16) for n in ["img_mod.1", "img_mlp.net.0.proj", "attn.to_q", "attn.to_k"] + [f"x{i}" for i in range(14)]} | {"img_in.weight": torch.zeros(2, 2), "txt_in.weight": torch.zeros(2, 2)})
    assert ModelRegistry.classify_checkpoint(q)["family"] == "qwen_image"
    q21 = tmp_path / "q21.safetensors"
    _write(q21, {"transformer_blocks.0.img_mod.1.weight": torch.zeros(2, 2, dtype=torch.bfloat16), "transformer_blocks.0.attn.to_q.weight": torch.zeros(2, 2), "img_in.weight": torch.zeros(2, 2), "txt_in.weight": torch.zeros(2, 2)})
    assert ModelRegistry.classify_checkpoint(q21)["family"] == "qwen_image_2_1"

    wan = tmp_path / "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors"
    _write(wan, {"blocks.0.cross_attn.k.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn), "blocks.0.cross_attn.k.scale_weight": torch.zeros(1), "patch_embedding.weight": torch.zeros(5120, 16, 1, 2, 2, dtype=torch.float16)})
    w = ModelRegistry.classify_checkpoint(wan)
    assert w["family"] == "wan" and w["quantization"] == "fp8_scaled" and w["size"] == "14B" and "low_noise" in w["variant"] and "wan2.2" in w["variant"]
    wan13 = tmp_path / "wan2.1_t2v_1.3B_bf16.safetensors"
    _write(wan13, {"model.diffusion_model.blocks.0.cross_attn.k.weight": torch.zeros(4, 4, dtype=torch.bfloat16), "model.diffusion_model.patch_embedding.weight": torch.zeros(1536, 16, 1, 2, 2, dtype=torch.bfloat16)})
    assert ModelRegistry.classify_checkpoint(wan13)["size"] == "1.3B"

    h3 = tmp_path / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    _write(h3, {"audio_patch_proj.weight": torch.zeros(2, 2, dtype=torch.bfloat16), "blocks.0.attn.out_proj.weight": torch.zeros(2, 2, dtype=torch.int8), "blocks.0.attn.out_proj.weight_scale": torch.zeros(2)})
    h = ModelRegistry.classify_checkpoint(h3)
    assert h["family"] == "minimax_h3" and h["quantization"] == "int8_convrot" and "pruned" in h["variant"]

    nv = tmp_path / "te_nvfp4.safetensors"
    _write(nv, {"model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2, dtype=torch.uint8), "model.layers.0.self_attn.q_proj.weight_scale_2": torch.zeros(1)})
    n = ModelRegistry.classify_checkpoint(nv)
    assert n["quantization"] == "nvfp4" and n["kind"] == "text_encoder"

    flux_aio = tmp_path / "flux1-dev-fp8.safetensors"
    _write(flux_aio, {"model.diffusion_model.double_blocks.0.img_attn.qkv.weight": torch.zeros(2, 2, dtype=torch.float8_e4m3fn), "text_encoders.clip_l.logit_scale": torch.zeros(1), "vae.decoder.conv_in.weight": torch.zeros(1)})
    f = ModelRegistry.classify_checkpoint(flux_aio)
    assert f["family"] == "flux" and f["quantization"] == "all_in_one" and f["has_text_encoders"]

    lora = tmp_path / "zlora.safetensors"
    _write(lora, {"diffusion_model.layers.0.adaLN_modulation.0.lora_A.weight": torch.zeros(2, 2), "diffusion_model.layers.0.adaLN_modulation.0.lora_B.weight": torch.zeros(2, 2)})
    assert ModelRegistry.classify_checkpoint(lora)["is_lora"] and ModelRegistry.classify_checkpoint(lora)["family"] == "zimage"


def test_component_patterns_with_extension_match_exact_names(tmp_path, monkeypatch):
    from app.services.settings_service import SettingsService

    root = tmp_path / "models"
    (root / "vae").mkdir(parents=True)
    _write(root / "vae" / "ace_1.5_vae.safetensors", {"decoder.conv_in.weight": torch.zeros(1)})
    monkeypatch.setattr(SettingsService, "get_all_model_directories", classmethod(lambda cls: [root]))
    assert ModelRegistry.find_component({"patterns": ["ae.safetensors"], "folders": ["vae"]}) is None
    _write(root / "vae" / "ae.safetensors", {"decoder.conv_in.weight": torch.zeros(1)})
    assert ModelRegistry.find_component({"patterns": ["ae.safetensors"], "folders": ["vae"]}).name == "ae.safetensors"
    # a dot inside a stem is an ordinary substring pattern, and rejected quantisations are skipped in favour of the clean file
    (root / "text_encoders").mkdir()
    _write(root / "text_encoders" / "qwen_2.5_vl_7b_fp8_scaled.safetensors", {"model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2, dtype=torch.float8_e4m3fn), "model.layers.0.self_attn.q_proj.scale_weight": torch.zeros(1)})
    _write(root / "text_encoders" / "qwen_2.5_vl_7b.safetensors", {"model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2, dtype=torch.bfloat16)})
    found = ModelRegistry.find_component({"patterns": ["qwen_2.5_vl_7b"], "folders": ["text_encoders"], "reject": ["fp8_scaled"]})
    assert found is not None and found.name == "qwen_2.5_vl_7b.safetensors"


def test_rejected_quantisation_is_never_offered_as_base(tmp_path, monkeypatch):
    from app.services.settings_service import SettingsService

    root = tmp_path / "models"
    (root / "diffusion_models").mkdir(parents=True)
    fp8 = root / "diffusion_models" / "wan2.1_t2v_14B_fp8_scaled.safetensors"
    _write(fp8, {"blocks.0.cross_attn.k.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn), "blocks.0.cross_attn.k.scale_weight": torch.zeros(1),
                 "patch_embedding.weight": torch.zeros(5120, 16, 1, 2, 2, dtype=torch.float16), "pad": torch.zeros(26_500_000, dtype=torch.float32)})
    monkeypatch.setattr(SettingsService, "get_all_model_directories", classmethod(lambda cls: [root]))
    ModelRegistry._cache.clear()
    cands = ModelRegistry.candidates_for_architecture("wan-2.1-t2v-14b")
    assert cands and cands[0]["trainable"] is False
    assert ModelRegistry.resolve_base_for_architecture("wan-2.1-t2v-14b") is None
    with pytest.raises(ValueError, match="rejects"):
        TrainingService._resolve_backend("wan-2.1-t2v-14b", "musubi", str(fp8))


# ----------------------------------------------------------------------------- capabilities / verification wiring
def test_every_musubi_architecture_declares_its_contract():
    for spec in ARCHITECTURE_BY_ID.values():
        if "musubi" in spec["backends"]:
            m = spec["musubi"]
            assert m["prefix"] and m["network_module"].startswith("networks.") and m["generate"].endswith(".py")
            assert spec["family"] in FAMILY_ARCH_EXPECT, spec["id"]
            assert spec["output_arch_tag"].split("/")[0].split("-")[0] in spec["output_arch_tag"]
    caps = TrainingService.get_training_capabilities(include_models=False)
    ids = {a["id"] for a in caps["architectures"]}
    assert {"z-image-base", "z-image-turbo", "qwen-image", "wan-2.1-t2v-1.3b", "wan-2.1-t2v-14b", "wan-2.2-t2v-a14b", "minimax-h3", "flux-1-dev", "ltx-2"} <= ids
    assert "musubi" in caps
    for a in caps["architectures"]:
        if a["id"] == "ltx-2":
            assert a["available"] is False and a["recommended_backend"] == "external"


def test_a_character_animation_model_is_not_offered_as_wan_text_to_video(tmp_path, monkeypatch):
    """Seen for real: Wan 2.1 14B was called trainable because a SCAIL-2 file has the same name pattern and size."""
    def wan(name, channels):
        f = tmp_path / name
        _write(f, {"blocks.0.cross_attn.k.weight": torch.zeros(4, 4, dtype=torch.float16), "patch_embedding.weight": torch.zeros(5120, channels, 1, 2, 2, dtype=torch.float16)})
        return {"path": str(f), "name": name, "trainable": True, **ModelRegistry.classify_checkpoint(f)}

    scail, t2v = wan("wan2.1_14B_SCAIL_2_fp16.safetensors", 20), wan("wan2.1_t2v_14B_fp16.safetensors", 16)
    monkeypatch.setattr(ModelRegistry, "find_checkpoints", classmethod(lambda cls, **kw: [scail, t2v]))
    assert [c["name"] for c in ModelRegistry.candidates_for_architecture("wan-2.1-t2v-14b")] == [t2v["name"]]
    with pytest.raises(ValueError, match="pose-conditioned"):
        TrainingService._resolve_backend("wan-2.1-t2v-14b", base_checkpoint=scail["path"])


def test_the_trainers_own_error_is_reported():
    log = ["Traceback (most recent call last):", "RuntimeError: size mismatch for patch_embedding.weight", "Traceback (most recent call last):",
           "subprocess.CalledProcessError: Command '[...]' returned non-zero exit status 1."]
    assert TrainingService._failure_reason(log) == "RuntimeError: size mismatch for patch_embedding.weight"
    assert TrainingService._failure_reason(["just stopped"]) == "just stopped"


def test_verify_artifact_accepts_musubi_metadata(tmp_path):
    f = tmp_path / "z.safetensors"
    tensors = {}
    for i in range(6):
        tensors[f"lora_unet_layers_{i}_attention_to_q.lora_down.weight"] = torch.randn(8, 640)
        tensors[f"lora_unet_layers_{i}_attention_to_q.lora_up.weight"] = torch.randn(640, 8)
        tensors[f"lora_unet_layers_{i}_attention_to_q.alpha"] = torch.tensor(8.0)
    tensors["lora_unet_pad.lora_down.weight"] = torch.randn(64, 2048)
    tensors["lora_unet_pad.lora_up.weight"] = torch.randn(2048, 64)
    save_file(tensors, str(f), metadata={"modelspec.architecture": "z-image/lora", "ss_network_module": "networks.lora_zimage"})
    assert TrainingService.verify_artifact(f, "z-image-base")["adapter_pairs"] == 7
    with pytest.raises(RuntimeError, match="does not match"):
        TrainingService.verify_artifact(f, "qwen-image")
