# Pipeline reference

This document describes exactly what happens at each stage, which files are written, and what the guarantees are. Everything runs locally.

```
Input_Video/*.mp4 ─► Frame extraction ─► Keyframes_Out/*.png (+ .txt) ─► Captioning (Ollama)
        ▲                                                                      │
   or image folder import                                                      ▼
                                                        Audit ─► Export (Training/img) ─► Trainer
                                                                                          │
                                       Evaluate & Test ◄─ Training/output/*.safetensors ◄─┘
                                        (base vs LoRA)     + *.metrics.json (provenance)
```

## 1. Project

`POST /api/projects/init` creates the folder layout and `project.json`:

| Field | Purpose |
| --- | --- |
| `trigger_token` | Rare word that starts every caption and prompt. Sanitised to `[A-Za-z0-9_-]`. |
| `subject_type` | `character`, `person`, `product`, `style`, `environment`. Used as the kohya class token and in captioner prompts. |
| `subject_description` | One line that tells the captioner what the subject is (“a black robot cat toy”). |
| `style_token` | Optional style/medium notes for the captioner and test prompts. |
| `base_resolution` | 512 / 768 / 1024. Drives the bucket size of extraction, export and training. |

## 2. Frame extraction (`app/services/video_service.py`)

- **Manual cut** (`POST /api/video/cut_frame`): the current frame is decoded with OpenCV, converted to RGB and passed through `DatasetService.fit_image`.
- **Auto-extract** (`POST /api/video/auto_extract`, background job): the video is read sequentially once. Every `stride`-th frame is analysed (Laplacian sharpness, 8×8 average hash, HSV histogram, brightness).
  - `scene` mode: shot boundaries are detected where histogram correlation drops below 0.72; the sharpest unused frame of each shot is taken round-robin until `count` frames are chosen.
  - `even` mode: the range is split into `count` windows and the sharpest usable frame of each window is taken.
  - Frames below `min_sharpness`, nearly black/white frames, and frames whose hash is within `dedupe_distance` of an already chosen one are skipped.
- **Image import** (`POST /api/video/import_images`): copies an existing folder (recursively), fits every image, renames to `<trigger>_00001.png`, and carries over `.txt` captions with the same stem.

### Fitting rules (never stretched)

`DatasetService.compute_bucket(w, h, base)` returns the multiple-of-64 box whose aspect ratio is closest to the source and whose area is ≤ base² (+2 %). Examples at 1024: 1920×1080 → 1344×768, 1080×1920 → 768×1344, 1000×1500 → 832×1280.

| Mode | Behaviour |
| --- | --- |
| `bucket` (default) | Uniform scale to *cover* the bucket, centre-crop the leftover (< 64 px). |
| `pad` | Uniform scale to *fit inside* the bucket, white letterbox. |
| `crop` | Square `base×base`, cover + centre-crop. |
| `native` | No resize. |

The same function is used by manual cut, auto-extract, import and export, so the images the trainer sees are exactly the ones you reviewed in the gallery.

## 3. Captioning (`app/services/vision_service.py`)

- Vision-capable Ollama models are detected through `ollama show` capabilities (falls back to name heuristics).
- The prompt is built from the trigger token, subject description, subject type and style notes. Three formats: `natural` (1-2 sentences, best for SDXL/FLUX), `tags` (booru style, good for anime/SD1.5), `hybrid`.
- Output is cleaned (preambles, quotes, `<think>` blocks removed, duplicate trigger mentions replaced) and the trigger token is guaranteed to be the first word.
- **On failure nothing is written.** The image stays “missing caption” and the UI reports the error. There is no placeholder caption.
- Batch captioning is a background job (`/api/captions/batch`, `/api/captions/batch/status`) with progress, cancel and resume-on-reload.

## 4. Audit (`DatasetService.audit_dataset`)

Counts, caption coverage, images below 256 px / below half the training resolution, near-duplicates (average hash distance ≤ 3), captions without the trigger, very short captions, aspect distribution. `is_ready_for_training` requires ≥ 5 images, all captioned, no blocking issue.

## 5. Export (`DatasetService.export_for_kohya`)

Writes `Training/img/<repeats>_<trigger> <class>/` with fitted PNGs and captions (trigger prepended if missing) and `Training/dataset_manifest.json` (source size, fitted size, upscaled flag, hashes, caption, bucket histogram). `export_for_comfyui` additionally writes `Assets/ComfyUI_Dataset/` with `metadata.jsonl` for diffusers / ai-toolkit / musubi-tuner.

## 6. Training (`app/services/training_service.py`)

`POST /api/training/start`:

1. Preflight: ≥ 2 valid, fully captioned images; architecture registered; a backend resolved (see [TRAINING.md](TRAINING.md)); base checkpoint found and family-checked.
2. Dataset export (step 5) at the requested resolution/framing.
3. `Training/training_run_manifest.json` (all parameters) and `Training/real_training_command.json` (the exact subprocess command).
4. `validate_only` stops here. `real_gpu` launches the trainer subprocess and streams its stdout into the job (`/api/training/status`: phase, step, loss history, ETA, log tail).
5. On exit code 0 the output file is opened, LoRA tensor pairs are counted and the safetensors metadata architecture must match the requested family. Only then `<name>.metrics.json` is written (`verified: true`, engine, base checkpoint hash, output hash, loss history, parameters), followed by the model card files.

Anything else is `failed` with the last error line and the log tail. Stopping kills the subprocess.

## 7. Evaluation (`app/services/evaluation_service.py`)

- `list_trained_models`: every `.safetensors` in `Training/output/`. A file is *usable* if it contains LoRA pairs; it is *verified* (trained here) if a matching `.metrics.json` with a valid SHA-256 exists. External files are still usable, labelled “metadata-only provenance”.
- `inspect`: real tensor statistics (rank, alpha, per-module ‖ΔW‖ = ‖B·A·α/r‖, NaN check).
- `prompts`: seven test prompts built from the project's captions by `PromptService` (identity, dataset echo, recombination, new context, new view, medium stress, leak check) with guidance / steps / negative prompt for the LoRA's model family.
- `test_render`: diffusers `StableDiffusionPipeline` / `StableDiffusionXLPipeline` on the chosen base checkpoint (single-file or diffusers folder), LoRA loaded with `load_lora_weights` and the strength applied once through `set_adapters`, seed fixed on CPU generator. Renders are saved to `Training/test_renders/`.
- `compare`: same prompt and seed at several strengths (0 = untouched base model). Reports mean absolute pixel difference and histogram distance versus the base render. These numbers say *how much* the LoRA changes the image, not whether it is good; look at the pictures.
- `deploy_comfyui`: copies the adapter into the ComfyUI `models/loras` folder and writes an API-format workflow (Checkpoint+LoraLoader for SD, UNET/DualCLIP/VAE + LoraLoaderModelOnly for FLUX).
- `model_card`: `ModelCardService` writes `<name>.README.md`, `<name>.test_diffusers.py`, `<name>.comfyui_test.json` and `<name>.prompts.json` next to the adapter (automatically after a verified run, on demand for external files).

## Files written per project

```
project.json
Input_Video/                     source videos
Keyframes_Out/<trigger>_NNNNNN.png + .txt
Prompts/animation_script.json    (assistant storyboard, optional)
Assets/ComfyUI_Dataset/          images + metadata.jsonl
Training/img/<repeats>_<trigger> <class>/
Training/dataset_manifest.json
Training/training_run_manifest.json
Training/real_training_command.json
Training/EXTERNAL_TRAINER_HANDOFF.md   (only for architectures without a local trainer)
Training/output/<name>.safetensors + <name>.metrics.json (+ epoch checkpoints)
Training/output/<name>.README.md · <name>.test_diffusers.py · <name>.comfyui_test.json · <name>.prompts.json
Training/test_renders/*.png
Training/comfyui_test_<name>.json
```
