"""Unit tests for the standalone built-in trainer helpers (no model loading)."""
import importlib.util
import sys
from pathlib import Path

import torch

WORKER = Path(__file__).resolve().parent.parent / "app" / "services" / "lora_trainer_worker.py"
spec = importlib.util.spec_from_file_location("lora_trainer_worker", WORKER)
worker = importlib.util.module_from_spec(spec)
sys.modules["lora_trainer_worker"] = worker
spec.loader.exec_module(worker)


def test_compute_bucket_keeps_aspect_and_area():
    for (w, h) in [(1920, 1080), (1080, 1920), (1000, 1500), (640, 480), (1024, 1024)]:
        bw, bh = worker.compute_bucket(w, h, 1024)
        assert bw % 64 == 0 and bh % 64 == 0
        assert bw * bh <= 1024 * 1024 * 1.02
        assert abs((bw / bh) / (w / h) - 1) < 0.08
    assert worker.compute_bucket(1920, 1080, 1024) == (1344, 768)
    assert worker.compute_bucket(1024, 1024, 512) == (512, 512)


def test_peft_to_kohya_key_conversion():
    sd = {
        "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.lora_A.weight": torch.zeros(4, 640),
        "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.lora_B.weight": torch.zeros(640, 4),
        "mid_block.attentions.0.transformer_blocks.0.ff.net.0.proj.lora_A.default.weight": torch.zeros(4, 1280),
        "mid_block.attentions.0.transformer_blocks.0.ff.net.0.proj.lora_B.default.weight": torch.zeros(10240, 4),
    }
    out = worker.peft_to_kohya(sd, "lora_unet_", 4.0, torch.float16)
    assert "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight" in out
    assert "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.lora_up.weight" in out
    assert "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.alpha" in out
    assert "lora_unet_mid_block_attentions_0_transformer_blocks_0_ff_net_0_proj.lora_down.weight" in out
    assert out["lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight"].dtype == torch.float16
    assert float(out["lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q.alpha"]) == 4.0


def test_load_samples_reads_repeats_from_folder_name(tmp_path):
    from PIL import Image

    concept = tmp_path / "7_subject person"
    concept.mkdir()
    Image.new("RGB", (64, 64)).save(concept / "a.png")
    (concept / "a.txt").write_text("subject, a", encoding="utf-8")
    Image.new("RGB", (64, 64)).save(concept / "b.png")  # no caption
    samples = worker.load_samples(tmp_path, ".txt")
    assert len(samples) == 2
    assert samples[0]["repeats"] == 7
    assert samples[0]["caption"] == "subject, a"
    assert samples[1]["caption"] == ""


def test_shuffle_caption_keeps_first_token():
    cap = "trigger, red hat, blue coat, smiling"
    for _ in range(5):
        out = worker.shuffle_caption(cap)
        assert out.startswith("trigger,")
        assert sorted(out.split(", ")) == sorted(cap.split(", "))
