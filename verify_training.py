#!/usr/bin/env python3
"""Prove that LoRA training really runs on this machine.

Trains a LoRA with the built-in trainer on a small made-up dataset, then checks that

  * the trainer ran every step and wrote an adapter,
  * the adapter's "up" matrices moved away from zero (only gradient descent does that),
  * the loss on one fixed batch is lower after training than before (--tiny, where it is reliable),
  * the file loads back into diffusers.

    venv\\Scripts\\python verify_training.py                 your SD 1.5 / SDXL checkpoint, needs a CUDA GPU
    venv\\Scripts\\python verify_training.py --tiny          a miniature model built on the spot, CPU is fine
    venv\\Scripts\\python verify_training.py --checkpoint "D:/models/sd_xl_base_1.0.safetensors"

Exit code 0 means training is verified.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
WORKER = ROOT / "app" / "services" / "lora_trainer_worker.py"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def make_dataset(root: Path, size: int, n: int = 4) -> Path:
    from PIL import Image, ImageDraw

    concept = root / "10_zorb"
    concept.mkdir(parents=True)
    for i in range(n):
        im = Image.new("RGB", (size, size), (30 + 40 * i, 80, 200 - 30 * i))
        ImageDraw.Draw(im).ellipse((size // 8 * (1 + i), size // 5, size // 8 * (4 + i), size // 5 * 4), fill=(250, 200, 50))
        im.save(concept / f"zorb_{i}.png")
        (concept / f"zorb_{i}.txt").write_text(f"zorb, a yellow blob, pose {i}", encoding="utf-8")
    return root


def make_tiny_model(root: Path) -> Path:
    """A complete Stable Diffusion pipeline with a few hundred thousand random weights."""
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    torch.manual_seed(0)
    tok_dir = root / "tokenizer_src"
    tok_dir.mkdir(parents=True)
    chars = [chr(c) for c in range(33, 127)]
    vocab = {t: i for i, t in enumerate(chars + [c + "</w>" for c in chars] + ["<|startoftext|>", "<|endoftext|>"])}
    (tok_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    end = vocab["<|endoftext|>"]
    text = CLIPTextModel(CLIPTextConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=37, num_attention_heads=4, num_hidden_layers=2,
                                        projection_dim=32, bos_token_id=vocab["<|startoftext|>"], eos_token_id=end, pad_token_id=end))
    unet = UNet2DConditionModel(block_out_channels=(32, 64), layers_per_block=1, sample_size=32, in_channels=4, out_channels=4, cross_attention_dim=32,
                                attention_head_dim=4, down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"))
    vae = AutoencoderKL(block_out_channels=[32, 64], in_channels=3, out_channels=3, latent_channels=4,
                        down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2)
    pipe = StableDiffusionPipeline(vae=vae, text_encoder=text, unet=unet, safety_checker=None, feature_extractor=None, requires_safety_checker=False,
                                   tokenizer=CLIPTokenizer(str(tok_dir / "vocab.json"), str(tok_dir / "merges.txt"), model_max_length=77),
                                   scheduler=DDPMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012))
    pipe.save_pretrained(root / "model")
    return root / "model"


def find_checkpoint():
    from app.services.model_registry import ModelRegistry

    for family in ("sd15", "sdxl"):
        found = ModelRegistry.find_checkpoints(families=[family])
        if found:
            return found[0]["path"], family
    return None, None


def run(args: argparse.Namespace, work: Path) -> int:
    import torch

    cuda = torch.cuda.is_available()
    print(f"[verify] torch {torch.__version__}, " + (torch.cuda.get_device_name(0) if cuda else "no CUDA GPU"))
    if args.tiny:
        checkpoint, family = str(make_tiny_model(work / "tiny")), "sd15"
    elif args.checkpoint:
        from app.services.model_registry import ModelRegistry

        checkpoint = args.checkpoint
        family = "sdxl" if Path(checkpoint).is_dir() and (Path(checkpoint) / "text_encoder_2").is_dir() else None
        family = family or (ModelRegistry.classify_checkpoint(Path(checkpoint)).get("family") if Path(checkpoint).is_file() else "sd15")
    else:
        checkpoint, family = find_checkpoint()
        if not checkpoint:
            print("[verify] No SD 1.5 or SDXL checkpoint in the configured model folders. Use --checkpoint, or --tiny to test the trainer alone.")
            return 2
    if not cuda and not args.tiny:
        print("[verify] No CUDA GPU: a full checkpoint is too slow on the CPU. Use --tiny to test the trainer alone.")
        return 2

    steps = args.steps or (40 if args.tiny else 20)
    size = 128 if args.tiny else (args.resolution or 512)
    out_dir, name = work / "output", "verify_lora"
    cmd = [sys.executable, str(WORKER), f"--pretrained_model_name_or_path={checkpoint}", f"--train_data_dir={make_dataset(work / 'img', max(size, 256))}",
           f"--output_dir={out_dir}", f"--output_name={name}", f"--resolution={size}", "--network_dim=8", "--network_alpha=8", "--max_train_epochs=100",
           f"--max_train_steps={steps}", "--lr_scheduler=constant", f"--learning_rate={'1e-2' if args.tiny else '1e-4'}", "--save_precision=fp32" if args.tiny else "--save_precision=fp16"]
    if not args.tiny:
        cmd.append("--gradient_checkpointing")
    print(f"[verify] {steps} steps at {size}px on {checkpoint}")
    started = time.time()
    proc = subprocess.run(cmd, text=True, capture_output=True, encoding="utf-8", errors="replace", cwd=str(ROOT), env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    result = next((json.loads(line[len("TRAINER_RESULT "):]) for line in proc.stdout.splitlines() if line.startswith("TRAINER_RESULT ")), None)
    if proc.returncode or not result:
        print(proc.stdout[-3000:], proc.stderr[-3000:], sep="\n")
        print(f"[verify] FAILED: the trainer exited with code {proc.returncode}.")
        return 1

    from app.services.training_service import TrainingService

    target = out_dir / f"{name}.safetensors"
    before, after = result["fixed_batch_loss_before"], result["fixed_batch_loss_after"]
    print(f"[verify] {result['steps']} steps, loss on a fixed batch {before:.5f} -> {after:.5f}")
    try:
        trained = TrainingService.check_trained(target)
    except RuntimeError as exc:
        print(f"[verify] FAILED: {exc}")
        return 1
    print(f"[verify] {trained} LoRA modules carry learned weights")
    if result["steps"] != steps:
        print(f"[verify] FAILED: asked for {steps} steps.")
        return 1
    if args.tiny and not after < before:
        print("[verify] FAILED: the loss did not go down.")
        return 1

    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    cls = StableDiffusionXLPipeline if family == "sdxl" else StableDiffusionPipeline
    try:
        load = cls.from_single_file if Path(checkpoint).is_file() else cls.from_pretrained
        pipe = load(checkpoint, torch_dtype=torch.float16 if cuda and not args.tiny else torch.float32)
        pipe.load_lora_weights(str(target), adapter_name="verify")
        loaded = sum(1 for n, _ in pipe.unet.named_modules() if n.endswith("lora_A"))
    except Exception as exc:
        print(f"[verify] FAILED: the LoRA does not load in diffusers: {exc}")
        return 1
    if loaded != trained:
        print(f"[verify] FAILED: diffusers attached {loaded} of {trained} modules.")
        return 1
    print(f"[verify] PASS: real training verified in {time.time() - started:.0f}s; diffusers loads all {loaded} modules.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Prove that LoRA training really runs on this machine.")
    ap.add_argument("--checkpoint", help="SD 1.5 or SDXL checkpoint file, or a diffusers folder")
    ap.add_argument("--tiny", action="store_true", help="use a miniature model built on the spot (CPU is fine, no download)")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--resolution", type=int)
    ap.add_argument("--keep", action="store_true", help="keep the temporary files")
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="loramaker_verify_"))
    try:
        return run(args, work)
    finally:
        if args.keep:
            print(f"[verify] files kept in {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
