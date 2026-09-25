# Training backends and architectures

The studio never fakes a training run. Each architecture in `app/core/architectures.py` lists which backends can train it; at runtime `TrainingService.get_training_capabilities()` probes the machine and reports, per architecture, whether a backend is actually executable and why not.

| Architecture | Family | Built-in trainer | kohya sd-scripts | Notes |
| --- | --- | --- | --- | --- |
| Stable Diffusion XL 1.0 (and every SDXL fine-tune) | `sdxl` | ✅ | ✅ | 8 GB VRAM+ at 1024 px with 8-bit AdamW + gradient checkpointing |
| Stable Diffusion 1.5 (and fine-tunes) | `sd15` | ✅ | ✅ | 4-6 GB VRAM at 512 px |
| Stable Diffusion 2.x | `sd2` | ✅ (auto-detected) | ✅ | v-prediction handled automatically |
| FLUX.1 [dev] / [schnell] | `flux` | – | ✅ | needs `clip_l`, `t5xxl`, `ae` next to the transformer; 16 GB+ with block swap |
| Stable Diffusion 3.x | `sd3` | – | ✅ | needs `clip_l`, `clip_g`, `t5xxl` |
| Qwen-Image, Wan 2.x, HunyuanVideo, LTX-Video | `dit` / `video` | – | – | **hand-off only**: dataset exported + `EXTERNAL_TRAINER_HANDOFF.md` for musubi-tuner / diffusion-pipe / ai-toolkit |

## Built-in trainer (`app/services/lora_trainer_worker.py`)

A standalone script run as a subprocess with the studio's own virtual environment. It needs nothing but `torch`, `diffusers`, `peft`, `safetensors`, `accelerate` (all in `requirements.txt`). `bitsandbytes` is optional (8-bit AdamW).

What it does, in order:

1. Detects the architecture from the checkpoint header (`conditioner.embedders.1` → SDXL, cross-attention context width → SD1/SD2) or from `model_index.json` for diffusers folders.
2. Loads the pipeline (`from_single_file` or `from_pretrained`) in the training dtype (bf16 on Ampere+, fp16 otherwise, fp32 on CPU/MPS).
3. Encodes every training image once with the VAE (fp32 for SDXL to avoid NaNs) into its aspect bucket; latents are cached on CPU. Optional horizontal-flip augmentation doubles the cache.
4. Encodes captions once with the text encoders (SDXL: penultimate hidden states of both encoders concatenated + pooled projection). Text encoders are then moved off the GPU unless `--train_text_encoder` or `--shuffle_tags` is set.
5. Adds PEFT LoRA adapters to the UNet (`to_q/k/v/out.0` and optionally `ff.net.0.proj/ff.net.2/proj_in/proj_out`), optionally to both text encoders (`q/k/v/out_proj, fc1, fc2`).
6. Trains with the standard denoising objective (ε or v-prediction according to the scheduler config), optional noise offset, Min-SNR weighting, caption dropout, gradient accumulation, gradient clipping, cosine/constant/linear LR schedules, AdamW / AdamW8bit / Prodigy.
7. Prints `step/total loss=… avr_loss=… lr=… epoch=…` per optimizer step, optional epoch checkpoints, and a final `TRAINER_RESULT {json}` line.
8. Saves Kohya-format keys (`lora_unet_<module path with _>.lora_down.weight / lora_up.weight / alpha`, `lora_te1_/lora_te2_/lora_te_` for text encoders) with `modelspec.*` and `ss_*` metadata. This format loads in ComfyUI, A1111/Forge, InvokeAI and diffusers.

Verified on an RTX 3090: SDXL base 1.0, 76 images at 1344×768/1408×704 buckets, rank 8, bf16, 8-bit AdamW → ~1.4 s per step, 40 MB adapter, loads in diffusers without unexpected keys and changes the output at strength 1.0.

VRAM guide (built-in, gradient checkpointing on, batch 1):

| Model / resolution | 8-bit AdamW | AdamW |
| --- | --- | --- |
| SD1.5 @ 512 | ~4 GB | ~5 GB |
| SDXL @ 1024 | ~9-10 GB | ~12 GB |
| SDXL @ 1024 + text encoders | ~13 GB | ~16 GB |

CPU and Apple MPS work but are slow (minutes per step for SDXL); use SD1.5 at 512 px, rank 4-8 and `--max_train_steps`.

## kohya sd-scripts backend

Used for FLUX.1, SD3 and (optionally) SD1.5/SDXL. Requirements:

- A checkout of [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) (`sd3` branch for FLUX/SD3).
- A Python interpreter in which `import library.train_util` works (sd-scripts pins its own diffusers/transformers versions, so it must have **its own** virtual environment).

`install_kohya.ps1` (Windows) / `install_kohya.sh` (Linux/macOS) clone the sd3 branch into `external/sd-scripts`, create `external/kohya_venv`, install the pinned requirements and write `KOHYA_ROOT` / `KOHYA_PYTHON` into `user_settings.json`. If you already have kohya_ss / fluxgym installed, point *Settings → kohya sd-scripts directory* and *Python interpreter for kohya* at it; the studio validates the interpreter with a real import before it lists FLUX as trainable.

Generated command highlights: `--enable_bucket` with the requested resolution, `--sdpa`, `--cache_latents`, `--network_train_unet_only` (unless text-encoder training is on), 8-bit AdamW by default, `--no_half_vae` for SDXL, and for FLUX `--fp8_base`, shift timestep sampling, `--blocks_to_swap` sized to your VRAM, cached text-encoder outputs. The full command is saved in `Training/real_training_command.json`.

## External hand-off

For video/DiT models the studio still does the valuable part: extraction, captioning, audit, fitted export, `metadata.jsonl`. `Training/EXTERNAL_TRAINER_HANDOFF.md` contains the paths, the suggested hyper-parameters and a musubi-tuner dataset TOML snippet. Drop the resulting `.safetensors` into `Training/output/` and it appears in the Evaluation tab as “valid (external)”. ComfyUI deployment works for those files too; the in-app test bench renders only SD1.5/SD2/SDXL.

## Hyper-parameter defaults (auto-tune)

`HardwareService.get_auto_tuned_params(base_model, images)` picks resolution, batch size, gradient accumulation, precision and optimizer from the detected VRAM and the architecture family, and repeats/epochs so that a run is roughly 1200-1500 optimizer steps. Reasonable starting points:

| Goal | Rank/alpha | LR | Steps |
| --- | --- | --- | --- |
| Character / person, 15-40 images, SDXL | 16/16 | 1e-4 | 1000-2000 |
| Art style, 40-100 images, SDXL | 32/16 | 8e-5 | 2000-3000 |
| SD1.5 anything | 16/16 (`tags` captions, shuffle tags on) | 1e-4 | 1500-2500 |
| FLUX.1 dev via kohya | 16/16 | 1e-4 | 1000-1500 |

Over-trained symptoms: LoRA reproduces training backgrounds at strength 1.0, prompt words stop working. Under-trained: base-vs-LoRA comparison shows only a small pixel difference and the subject is not recognisable. Use epoch checkpoints (`Save every N epochs`) and compare them in the Evaluation tab.
