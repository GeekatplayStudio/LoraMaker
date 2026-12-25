# Training backends and architectures

The studio never fakes a training run. Each architecture in `app/core/architectures.py` lists which backends can train it; at runtime `TrainingService.get_training_capabilities()` probes the machine and reports, per architecture, whether a backend is actually executable and why not.

| Architecture | Family | Backend | Base weights the trainer accepts | Companion files | VRAM |
| --- | --- | --- | --- | --- | --- |
| **Z-Image** base / Turbo | `zimage` | musubi-tuner | `z_image_bf16` / `z_image_turbo_bf16` (Comfy-Org) | `qwen_3_4b` text encoder, `ae.safetensors` VAE | 12-16 GB (fp8 + block swap) |
| **Qwen-Image** | `qwen_image` | musubi-tuner | `qwen_image_bf16` (40 GB, Comfy-Org). fp8 / fp8_scaled files are rejected | `qwen_2.5_vl_7b`, `qwen_image_vae` | 24 GB (fp8 + 16 blocks swapped), 12 GB (45 blocks) |
| **Wan 2.1** T2V 1.3B / 14B | `wan` | musubi-tuner | `wan2.1_t2v_1.3B_bf16`, `wan2.1_t2v_14B_fp16/bf16`; fp8_scaled rejected | `umt5-xxl-enc-bf16` (or `umt5_xxl_fp16`), `wan_2.1_vae` | 8 GB / 24 GB |
| **Wan 2.2** T2V A14B (dual DiT) | `wan` | musubi-tuner | `wan2.2_t2v_low_noise_14B_fp16` + `wan2.2_t2v_high_noise_14B_fp16` | same as 2.1 | 24 GB + 64 GB RAM |
| **MiniMax-H3** (Hailuo 3, open weights Aug 2026) | `minimax_h3` | musubi-tuner | `minimax_h3_fl2va_pruned_int8_convrot` (or bf16); fp8 / nvfp4 rejected | `qwen3vl_32b_minimax_h3_int8_convrot` (or bf16) text encoder, video + audio VAE | 24 GB with 48/50 blocks swapped, 64 GB RAM; experimental |
| HunyuanVideo | `hunyuan_video` | musubi-tuner | transformer bf16 | `llava_llama3`, `clip_l`, `hunyuan_video_vae` | 16-24 GB |
| **FLUX.1** [dev] / [schnell] | `flux` | kohya sd-scripts | bf16 transformer (`flux1-dev` / `flux1-schnell`); the all-in-one fp8 checkpoint is rejected | `clip_l`, `t5xxl` (fp8 ok), `ae` | 16-24 GB with block swap |
| Stable Diffusion XL / 1.5 / 2.x | `sdxl` / `sd15` / `sd2` | built-in (or kohya) | any checkpoint | – | 4-12 GB |
| Stable Diffusion 3.x | `sd3` | kohya sd-scripts | sd3.5 medium | `clip_l`, `clip_g`, `t5xxl` | 12 GB |
| **LTX-2 / 2.3** | `ltx2` | hand-off | – | – | official trainer is Linux, 32-80 GB |
| FLUX.2 klein | `flux2` | hand-off | musubi trains the *base* variants only with reference images | – | – |

Quantisation is read from the safetensors header (`quantization` = bf16 / fp16 / fp8 / fp8_scaled / int8_convrot / nvfp4 / all_in_one). Files a trainer rejects are listed on the architecture card as *skipped* and are never picked automatically; the error message says which file to download instead.

## musubi-tuner backend (`app/services/musubi_service.py`)

[kohya-ss/musubi-tuner](https://github.com/kohya-ss/musubi-tuner) lives in its own virtual environment (`install_musubi.ps1` / `install_musubi.sh` → `external/musubi-tuner` + `external/musubi_venv`, registered as `MUSUBI_ROOT` / `MUSUBI_PYTHON`). A run is three subprocess steps, each streamed into the training job:

1. `<prefix>_cache_latents.py` – VAE latents for every image (and video clip) into `Training/musubi_cache/<arch>/`.
2. `<prefix>_cache_text_encoder_outputs.py` – caption embeddings (fp8 text encoder below 16 GB VRAM).
3. `accelerate launch <prefix>_train_network.py` – LoRA training with the architecture's flow-matching settings (`--timestep_sampling shift`, `--discrete_flow_shift` 2.0 Z-Image / 2.2 Qwen-Image / 3.0 Wan / uniform for H3), `--fp8_base --fp8_scaled` and `--blocks_to_swap` sized to the VRAM that is free when the run starts (close other programs that use the graphics card: a large model next to an open video editor trains much slower), `--metadata_arch` so the studio's verification and model cards work unchanged.

The dataset is `Training/musubi_dataset.toml`: an image dataset from the exported `Training/img/` folder plus, for video architectures, a video dataset from `Training/clips/` (drop short mp4/mov clips there; `target_frames` defaults to the architecture's clip length). MiniMax-H3 image LoRAs use musubi's one-frame mode with the guidance-loss recipe (uncond cache written during text-encoder caching), which the upstream docs require to avoid structural drift.

Outputs are kohya-format (`lora_unet_*`) adapters. Z-Image additionally gets a `<name>_comfy.safetensors` copy (`convert_lora.py --target other`) which the Deploy button uses; Wan / Qwen-Image / MiniMax adapters load in ComfyUI as they are.

Evaluation: Z-Image, Qwen-Image and Wan LoRAs render through musubi's own `*_generate_*.py` scripts (base vs LoRA on the same seed; videos are shown in the test bench and compared on their first frame). MiniMax-H3 and HunyuanVideo are evaluated in ComfyUI with the generated workflow.

### Verified runs (2026-09-26, RTX 3090 24 GB, 94 GB RAM, musubi-tuner 0.3.5 @ 4e7c714, torch 2.14+cu126)

One dataset of 76 images. Figures come from each adapter's `.metrics.json`.

| Architecture | Trainer | Steps | Rank | Resolution | Time | Adapter | LoRA modules |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Z-Image (base) | musubi-tuner | 152 | 16 | 1024 | 18 min | 66.9 MB | 210 |
| Wan 2.1 T2V 1.3B | musubi-tuner | 152 | 16 | 480 | 5 min | 41.8 MB | 300 |
| FLUX.1 [schnell] | kohya sd-scripts | 152 | 16 | 1024 | 28 min | 146.2 MB | 304 |
| SDXL 1.0 | built-in | 300 | 16 | 1024 | 6 min | 80.2 MB | 700 |

"Verified" means the trainer finished and the file is a valid adapter whose hash matches its record. These are short runs that prove the pipeline, not finished-quality LoRAs.

### Short runs (2026-12-24, same machine, musubi-tuner 0.3.6, sd-scripts 0.13.1)

Runs of 8 to 12 steps through the app, repeated after the trainer update. They show that caching, training, saving and verification work for each model. They say nothing about the quality of a full run.

| Architecture | Trainer | Time | LoRA modules |
| --- | --- | --- | --- |
| SDXL 1.0 | kohya sd-scripts | 89 s | 722 |
| SDXL 1.0 | built-in | 77 s | 700 |
| SD 1.5 | built-in | 31 s | 160 |
| Wan 2.1 T2V 1.3B | musubi-tuner | 255 s | 300 |
| Z-Image (base) | musubi-tuner | 147 s | 210 |
| Z-Image Turbo | musubi-tuner | 132 s | 210 |
| Qwen-Image | musubi-tuner | 453 s | 836 of 840 |
| MiniMax-H3 (one frame) | musubi-tuner | 368 s | 200 |

- MiniMax-H3 reports a loss of about 11 to 16, against 0.8 for the same images without the guidance loss. That is the expected order of magnitude: the guidance target is amplified by 4, so the unpredictable part of the squared error grows about 16 times. Compare H3 losses only with other H3 runs at the same guidance scale.
- Wan 2.1 14B was not run: this machine has no text-to-video weights of that size in a format the trainer accepts.
- No recorded run yet: Wan 2.2, HunyuanVideo, FLUX.1 [dev] and SD 3. FLUX.1 [schnell] was not repeated with sd-scripts 0.13.1.


## Built-in trainer (`app/services/lora_trainer_worker.py`)

A standalone script run as a subprocess with the studio's own virtual environment. It needs nothing but `torch`, `diffusers`, `peft`, `safetensors`, `accelerate` (all in `requirements.txt`). `bitsandbytes` (8-bit AdamW) and `prodigyopt` (Prodigy) are optional.

What it does, in order:

1. Detects the architecture from the checkpoint header (`conditioner.embedders.1` → SDXL, cross-attention context width → SD1/SD2) or from `model_index.json` for diffusers folders.
2. Loads the pipeline (`from_single_file` or `from_pretrained`) in the training dtype (bf16 on Ampere+, fp16 + loss scaling otherwise, fp32 on CPU/MPS).
3. Encodes every training image once with the VAE (fp32 for SDXL to avoid NaNs) into its aspect bucket and records the original size and crop offsets; latents are cached on CPU. Optional horizontal-flip augmentation doubles the cache.
4. Encodes captions once with the text encoders (SDXL: penultimate hidden states of both encoders concatenated + pooled projection). Text encoders are then moved off the GPU unless `--train_text_encoder` or `--shuffle_tags` is set.
5. Adds PEFT LoRA adapters to the UNet (`to_q/k/v/out.0` and optionally `ff.net.0.proj/ff.net.2/proj_in/proj_out`), optionally to both text encoders (`q/k/v/out_proj, fc1, fc2`).
6. Trains with the standard denoising objective (ε or v-prediction according to the scheduler config). SDXL receives per-image micro-conditioning `(original size, crop offset, bucket size)`. Optional noise offset, Min-SNR weighting, caption dropout, gradient accumulation, gradient clipping, cosine/constant/linear LR schedules, AdamW / AdamW8bit / Prodigy.
7. Prints `step/total loss=… avr_loss=… lr=… epoch=…` per optimizer step, optional epoch checkpoints, and a final `TRAINER_RESULT {json}` line.
8. Saves Kohya-format keys (`lora_unet_<module path with _>.lora_down.weight / lora_up.weight / alpha`, `lora_te1_/lora_te2_/lora_te_` for text encoders) with `modelspec.*` and `ss_*` metadata. This format loads in ComfyUI, A1111/Forge, InvokeAI and diffusers (all 700 modules of an SDXL attn+ff adapter convert without unexpected keys).

### Verified run (2026-09-26)

RTX 3090 · torch 2.14.0+cu126 · diffusers 0.40 · peft 0.21 · bitsandbytes 0.50

| | |
| --- | --- |
| Dataset | 76 captioned frames, buckets 1344×768 / 1408×704 (1024 px) |
| Settings | SDXL base 1.0, rank 16 / alpha 16, lr 1e-4 cosine, bf16, AdamW8bit, gradient checkpointing, 300 optimizer steps |
| Speed | ~1.0 s per step after a 100 s load + latent cache; 80 MB adapter |
| Verification | 700 LoRA modules, metadata architecture matches, SHA-256 provenance written, model card + test script written |
| Same-seed comparison (identity prompt) | strength 0.5 → 15.7 % mean pixel difference, strength 1.0 → 19.7 % ("changes the image strongly"); visually the base model draws a generic robot, the LoRA draws the dataset's character |
| Leak check (no trigger, strength 1.0) | 16.9 % difference: with 300 steps and style words in every caption, some style leaks without the trigger. Longer runs with caption dropout or more varied captions reduce this. |

Gradient checkpointing halves the memory and costs time. Measured on SDXL at 1024 px, rank 16, batch 1 (RTX 3090, 24 steps, same seed):

| Gradient checkpointing | Time per step | Peak VRAM | Loss on the fixed batch after training |
| --- | --- | --- | --- |
| on | 0.82 s | 6.8 GB | 0.07693 |
| off | 0.57 s | 14.1 GB | 0.07693 |

The auto-tuned default switches it off only when that much memory is free at that moment. `channels_last` was measured too and made no difference (0.59 s both ways), so it is not used.

Each step line also carries the mean noise level (`t=`) and the gradient size before clipping (`gn=`), and `LAYERS {json}` lines report the size of the weight change per block. The 3D views on the training page are drawn from these.

VRAM guide (built-in, gradient checkpointing on, batch 1):

| Model / resolution | 8-bit AdamW | AdamW |
| --- | --- | --- |
| SD1.5 @ 512 | ~4 GB | ~5 GB |
| SDXL @ 1024 | ~9-10 GB | ~12 GB |
| SDXL @ 1024 + text encoders | ~13 GB | ~16 GB |

CPU and Apple MPS work but are slow (minutes per step for SDXL); use SD1.5 at 512 px, rank 4-8 and `Max steps`.

## What you get after a run

Next to `Training/output/<name>.safetensors`:

| File | Content |
| --- | --- |
| `<name>.metrics.json` | provenance: engine, base checkpoint (+ hash when < 3 GB), command hash, exit code, output SHA-256, all hyper-parameters, loss history |
| `<name>.README.md` | model card: trigger, recommended strength / sampler / steps / guidance, ComfyUI + A1111/Forge + diffusers instructions, dataset-derived test prompts, training table, dataset summary, troubleshooting |
| `<name>.test_diffusers.py` | runnable script: base-vs-LoRA grids for every test prompt at a fixed seed (`--lora`, `--base`, `--scale`, `--seed`) |
| `<name>.comfyui_test.json` | API-format ComfyUI workflow (Checkpoint + LoraLoader for SD, UNET/DualCLIP/VAE + LoraLoaderModelOnly for FLUX) |
| `<name>.prompts.json` | the suggested prompts and per-family inference defaults |

The Evaluate tab shows the same content under *How to use this LoRA* with copy buttons; *Regenerate files* rewrites them from the current dataset. External adapters dropped into `Training/output/` get a card too (marked "metadata only").

## Test prompts

Prompts are built from the project's own captions (`app/services/prompt_service.py`): descriptors, settings, lighting and views are lifted from caption clauses; generalisation prompts use a small neutral vocabulary and only pick phrases that do **not** occur in the captions; the user's style notes are added once. Seven roles: identity, dataset echo, recombination, new context, new view, medium stress, leak check (no trigger). Guidance, steps, sampler and negative prompt follow the LoRA's model family (SD 1.x/2.x/SDXL use a CFG negative prompt; FLUX and SD3 do not). Nothing in the generator prefers a subject or an art style.

## kohya sd-scripts backend

Used for FLUX.1, SD3 and (optionally) SD1.5/SDXL. Requirements:

- A checkout of [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) (`sd3` branch for FLUX/SD3).
- A Python interpreter in which `import library.train_util` works (sd-scripts pins its own diffusers/transformers versions, so it must have **its own** virtual environment).

`install_kohya.ps1` (Windows) / `install_kohya.sh` (Linux/macOS) clone the sd3 branch into `external/sd-scripts`, create `external/kohya_venv`, install the pinned requirements and write `KOHYA_ROOT` / `KOHYA_PYTHON` into `user_settings.json`. If you already have kohya_ss / fluxgym installed, point *Settings → kohya sd-scripts directory* and *Python interpreter for kohya* at it; the studio validates the interpreter with a real import before it lists FLUX as trainable.

Generated command highlights: `--enable_bucket` with the requested resolution, `--sdpa`, `--cache_latents`, `--network_train_unet_only` (unless text-encoder training is on), 8-bit AdamW by default, `--no_half_vae` for SDXL, and for FLUX `--fp8_base`, shift timestep sampling, `--blocks_to_swap` sized to your VRAM, cached text-encoder outputs. The full command is saved in `Training/real_training_command.json`.

## External hand-off

For video/DiT models the studio still does the valuable part: extraction, captioning, audit, fitted export, `metadata.jsonl`. `Training/EXTERNAL_TRAINER_HANDOFF.md` contains the paths, the suggested hyper-parameters and a musubi-tuner dataset TOML snippet. Drop the resulting `.safetensors` into `Training/output/` and it appears in the Evaluation tab as "valid (external)" with a model card. ComfyUI deployment works for those files too; the in-app test bench renders only SD1.5/SD2/SDXL.

## Hyper-parameter defaults (auto-tune)

`HardwareService.get_auto_tuned_params(base_model, images)` picks resolution, batch size, gradient accumulation, precision and optimizer from the detected VRAM and the architecture family, and repeats/epochs so that a run is roughly 1200-1500 optimizer steps. Reasonable starting points:

| Goal | Rank/alpha | LR | Steps |
| --- | --- | --- | --- |
| Character / person, 15-40 images, SDXL | 16/16 | 1e-4 | 1000-2000 |
| Art style, 40-100 images, SDXL | 32/16 | 8e-5 | 2000-3000 |
| SD1.5 anything | 16/16 (`tags` captions, shuffle tags on) | 1e-4 | 1500-2500 |
| FLUX.1 dev via kohya | 16/16 | 1e-4 | 1000-1500 |

Over-trained symptoms: LoRA reproduces training backgrounds at strength 1.0, prompt words stop working, the *leak check* prompt shows the subject. Under-trained: base-vs-LoRA comparison shows only a small pixel difference and the subject is not recognisable. Use epoch checkpoints (`Save every N epochs`) and compare them in the Evaluation tab.
