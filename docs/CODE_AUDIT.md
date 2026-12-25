# Code audit (v3.1.0, 2026-09-26)

Module-by-module justification of what is in the codebase, why it is there, and
what the audit changed. Findings are listed first; the per-module notes follow.
Line references are to the file at the time of writing.

## Findings that changed behaviour

| # | Where | Problem | Fix |
| --- | --- | --- | --- |
| 1 | `evaluation_service._generate` | LoRA strength was applied twice: `set_adapters(adapter_weights=[s])` **and** `cross_attention_kwargs={"scale": s}`. With the PEFT backend both multiply, so a 0.85 render was really 0.72 and 0.5 was 0.25. Every base-vs-LoRA comparison under-reported the adapter. | Strength is applied once through `set_adapters`. |
| 2 | `lora_trainer_worker` | SDXL micro-conditioning `time_ids` used the bucket size as original size and `(0, 0)` crop for every image. Cropped images were therefore trained with wrong `crop_coords_top_left`. | `fit_cover` returns the crop offsets; `time_ids` carry `(orig_h, orig_w, crop_top, crop_left, bucket_h, bucket_w)` per sample, as kohya does. |
| 3 | `lora_trainer_worker` | `torch.cuda.amp.GradScaler()` is deprecated in torch ≥ 2.3 and warns on every fp16 run. | `torch.amp.GradScaler("cuda")`. |
| 4 | `dataset_service.average_hash` | `Image.getdata()` is deprecated in Pillow 12 (removed 2027). | numpy path. |
| 5 | `install.ps1` | The verification one-liner contained `''CPU''`, which PowerShell passes to Python as `''CPU''` → `SyntaxError`; the installer reported success anyway. | Verification is a here-string script with explicit exit code check. |
| 6 | `install.bat` / `install.ps1` / `install_kohya.*` | Pinned CUDA 12.4 wheels (torch 2.6, no RTX 50-series support) and installed `torchaudio`, which is unused and breaks imports after a torch upgrade. | Driver / compute-capability detection picks cu126 (driver ≥ 528) or cu130 (RTX 50xx or driver ≥ 580), `--upgrade`, no torchaudio. |
| 7 | `requirements.txt` | `prodigyopt` was selectable in the UI but never installed; minimums were older than anything tested. | Added; minimums raised to tested-compatible releases, tested versions documented. |
| 8 | `evaluation_service.generate_suggested_prompts` | Test prompts were hard-coded phrases ("bright city street at dawn", "pencil sketch") that lean towards a look and ignore the dataset; guidance/negative prompt were SDXL-only. | New `prompt_service.py`: every phrase comes from the project's captions (descriptors, settings, lighting, views), neutral generalisation phrases are chosen only from what the captions do not contain, and guidance / steps / negative prompt follow the LoRA's model family. |
| 9 | `training_service` (missing) | A finished LoRA had no description or usage instructions. | `model_card_service.py` writes `<name>.README.md`, `<name>.test_diffusers.py`, `<name>.comfyui_test.json`, `<name>.prompts.json` after every verified run; `/api/evaluation/model_card` serves and regenerates them; the Evaluate tab shows ComfyUI / A1111-Forge / diffusers snippets with copy buttons. |
| 10 | UI | Gradient/glow buttons, round avatars, pulsing dots, pill badges and emoji labels. | Flat button system (one height, 4 px radius, no glow/motion), square avatars/dots, text labels only. |
| 11 | `evaluation.js` | Choosing a LoRA from the vault was overridden by `load()` re-selecting the first verified file. | Selection is kept when it is still valid. |

Verified after the changes (RTX 3090, torch 2.14.0+cu126, diffusers 0.40, peft 0.21): 300-step SDXL run on 76 captioned frames finishes, passes verification, writes the model card, and the same-seed comparison shows a clear difference between base and LoRA (see `docs/TRAINING.md`).

## Priority-model backends (added 2026-09-26, second pass)

The user's priority order is Qwen-Image, Z-Image, FLUX, LTX, MiniMax, Wan. What was done and why:

| Model | Backend chosen | Reason | Local verification |
| --- | --- | --- | --- |
| Z-Image base/Turbo | musubi-tuner (`zimage_*`) | upstream support, 6B fits 24 GB in fp8 | see TRAINING.md verified runs |
| Qwen-Image | musubi-tuner (`qwen_image_*`, model_version original) | only trainer accepting the Comfy-Org bf16 file; fp8 rejected upstream | see TRAINING.md |
| Wan 2.1 1.3B / 14B, Wan 2.2 A14B | musubi-tuner (`wan_*`, task per entry, dual DiT for 2.2) | fp16/bf16 Comfy files accepted, fp8_scaled rejected | 1.3B: see TRAINING.md |
| MiniMax-H3 | musubi-tuner (`minimax_h3_*`, one-frame + guidance loss) | INT8 ConvRot pruned transformer accepted; needs the INT8 text encoder streamed from CPU | experimental |
| FLUX.1 dev/schnell | kohya sd-scripts (fresh `external/sd-scripts`, sd3 branch 2026-06) | mature FLUX LoRA path; the all-in-one fp8 checkpoint is rejected, bf16 transformer + clip_l + t5xxl + ae required | see TRAINING.md |
| LTX-2 / FLUX.2 klein | hand-off | LTX trainer is Linux/32-80 GB; klein training needs reference images | – |

New code: `musubi_service.py` (status probe, dataset TOML, three-step commands, generate commands, Z-Image key conversion), registry quantisation detection + family signatures from real headers, `candidates_for_architecture` with reject/prefer/size rules, multi-step `_run_worker`, musubi renderer in the evaluation service, family-aware ComfyUI workflows and model cards, Settings fields, `install_musubi.ps1/.sh`.

Bugs found by real runs, all fixed: `optimizer=auto` reached musubi; `ae.safetensors` pattern matched `ace_1.5_vae`; dotted patterns (`qwen_2.5_vl_7b`) were treated as exact names; Wan 1.3B keys carry a `model.diffusion_model.` prefix (size now from `patch_embedding`); `$PSScriptRoot` is empty inside `param()` defaults (kohya installer); PowerShell wrote `user_settings.json` with a BOM that the JSON reader rejected, silently dropping every registered path.

## `app/core`

**`config.py`** – one `AppSettings` object: names, version, host/port, the six standard project folders, Ollama host and preferred models. Optional roots (`COMFYUI_ROOT`, `MODELS_DIR`, `KOHYA_ROOT`, `KOHYA_PYTHON`) come from the environment only; `SettingsService` overrides them from `user_settings.json`. Nothing machine-specific is hard-coded.

**`architectures.py`** – the registry of trainable targets. Each entry says *what* it is (family, category, resolution, sensible LoRA defaults, minimum VRAM) and *how* it can be trained (`backends`, kohya script/network module, companion models such as `clip_l` / `t5xxl` / `ae`). Availability is never asserted here; `TrainingService` probes the machine. `external` entries (Qwen-Image, Wan, Hunyuan, LTX) are honest hand-offs.

## `app/services`

**`lora_trainer_worker.py`** (built-in trainer, run as a subprocess)
- `parse_args` – kohya-compatible flag names so the same UI form drives both backends.
- `detect_arch` – header keys decide SD1.x / SD2.x / SDXL; FLUX is refused with a pointer to kohya.
- `compute_bucket` / `fit_cover` – multiple-of-64 aspect buckets, area ≤ base², cover-and-crop with reported offsets (audit item 2).
- `load_samples` – kohya `N_concept` folders give repeats; captions are required (uncaptioned images are dropped, and the service already refuses them upstream).
- `encode_prompt_sd` / `encode_prompt_sdxl` – last hidden state for SD, penultimate hidden states of both encoders concatenated plus the projected pooled embedding for SDXL, matching the inference pipelines.
- `peft_to_kohya` – PEFT `lora_A/lora_B` → kohya `lora_down/lora_up` with an `alpha` tensor per module; `lora_unet_` + diffusers module path is the naming ComfyUI, A1111/Forge and diffusers all accept (verified: 700/700 modules convert in diffusers).
- `main` – device/precision selection (bf16 on Ampere+, fp16 with GradScaler otherwise, fp32 on CPU/MPS); VAE latents cached once (fp32 VAE for SDXL to avoid NaNs); text embeddings cached unless the text encoders train or tags shuffle; PEFT adapters on attention (+ feed-forward / projections) and optionally both text encoders; AdamW8bit → AdamW fallback, Prodigy option; cosine/constant/linear schedules; ε or v-prediction target from the scheduler config; optional noise offset, Min-SNR, caption dropout, flip; gradient accumulation and clipping; per-step telemetry line; epoch checkpoints; `modelspec.*` + `ss_*` metadata; final `TRAINER_RESULT` JSON.

**`training_service.py`** – orchestration. `builtin_status` / `get_training_capabilities` probe packages, the worker script, kohya and base checkpoints and report per-backend reasons. `_resolve_backend` refuses family mismatches (an SD1.5 checkpoint cannot train an SDXL LoRA). `_command` builds the exact subprocess command (saved to `real_training_command.json`). `start_training_pipeline` runs preflight (≥ 2 valid captioned images), exports the dataset, writes the run manifest, and either validates, hands off, or launches `_run_worker`, which streams stdout into the job (phase, step, loss, ETA, log), verifies the artifact (`verify_artifact`: size, LoRA pairs, family in metadata), writes `.metrics.json` with SHA-256 provenance and now the model card (audit item 9).

**`evaluation_service.py`** – `_artifact_truth` decides whether a file is a LoRA and where it came from (verified provenance requires `verified: true`, exit code 0, an allow-listed engine and a matching output SHA-256). `inspect_lora_model` computes real tensor statistics (rank, alpha, ‖ΔW‖ per module, NaN check). `get_real_diffusion_pipe` caches one diffusers pipeline per checkpoint; `_generate` applies the LoRA once (audit item 1); `compare_lora` renders the same seed at several strengths with plain pixel/histogram differences. `generate_suggested_prompts` delegates to `PromptService`; `get_model_card` to `ModelCardService`. `deploy_to_comfyui` copies the adapter and writes an API-format workflow.

**`prompt_service.py`** (new) – caption analysis (`split_clauses`, whole-word hint matchers for lighting/view/context/medium, style-note de-duplication) and seven prompt roles: identity, dataset echo, recombination, new context, new view, medium stress, leak check. `FAMILY_INFERENCE` holds per-family sampler/steps/guidance/negative/strength defaults.

**`model_card_service.py`** (new) – README markdown, ComfyUI / A1111-Forge / diffusers snippets, a runnable `test_diffusers.py` (base-vs-LoRA grids, fixed seed), prompts JSON. Unknown values print "not recorded"; nothing is invented.

**`dataset_service.py`** – projects (`project.json`), distortion-free fitting (`compute_bucket`, `fit_image` with bucket/pad/crop/native), image import, the dataset audit (counts, captions, tiny images, near-duplicates via average hash, trigger coverage, aspect distribution), kohya export with per-image hashes and an imagefolder export for other trainers. Corrupt images abort an export rather than being skipped.

**`vision_service.py`** – Ollama discovery (capability metadata, then name hints), a captioner prompt built from the project (trigger, subject description, style notes, format), output cleaning (preambles, `<think>` blocks, duplicate trigger mentions, trigger first), batch captioning with retry on timeout. A failed call writes nothing.

**`model_registry.py`** – safetensors header classification (LoRA vs checkpoint vs VAE/text encoder; SD1/SD2/SDXL/SD3/FLUX/video/DiT), cached by path+size+mtime; scanning of configured folders; companion-model lookup; HuggingFace snapshot lookup; base resolution for an architecture.

**`hardware_service.py`** – CUDA/MPS/CPU probe, VRAM tiers, `get_auto_tuned_params` (batch, accumulation, precision, optimizer, repeats/epochs aimed at ~1200–1500 optimizer steps).

**`settings_service.py`** – `user_settings.json`, multi-folder model search paths, download/cache redirection (`HF_HOME`, `TORCH_HOME`), ComfyUI/kohya auto-detection, model inventory, server-side folder browser.

**`runtime_service.py`** – kohya root normalisation and a real `import library.train_util` probe of the configured interpreter (cached), accelerator profile.

**`video_service.py`** – OpenCV probing, frame fetch as data URI, single-frame cut, auto-extraction (scene-change or even windows, Laplacian sharpness, average-hash de-duplication, brightness rejection), all through `DatasetService.fit_image`.

**`job_service.py`** – thread-backed cancellable jobs with progress/log for extraction, captioning and imports.

**`diagnostics_service.py`** – ring-buffer log capture, structured error records with suggestions, diagnostic report.

## `app/agents`

`supervisor.py` routes chat to tools (capabilities, audit, LoRA report, storyboard) and otherwise to the local LLM with a pipeline-aware system prompt. `visual_agent.py` holds style presets for the *advice* endpoint only (they never touch captions or prompts). `trainer_agent.py` wraps the audit and per-architecture profiles. `story_agent.py` / `video_agent.py` build storyboards and video summaries. All optional to the training path.

## `app/api`

Thin FastAPI routers; every endpoint delegates to a service and turns `ValueError`/`FileNotFoundError` into 400/404 with the message. `training.start` records failures in the diagnostics console with the request payload. `evaluation` gained `GET/POST /model_card` and a `model_filename` / `family` parameter on `/prompts`.

## `app/static`

`index.html` – five workspaces (Video & Frames, Dataset & Captions, Assistant, LoRA Training, Evaluate & Test) plus modals. `style.css` – flat design tokens, the button system, panels, tables, the new usage panel. JS modules: `app.js` (state, tabs, projects, presets, hardware badge), `scrubber.js`, `gallery.js`, `supervisor.js`, `training.js` (capability cards, auto-tune, telemetry, vault), `evaluation.js` (inspection, analytics, prompts, test bench, comparison, model card), `settings.js`, `console.js`.

## Launchers and installers

`install.bat` / `install.ps1` / `install.sh` – one installer core (`scripts/install_common.*`): Python discovery, venv creation and repair, PyTorch build chosen from the card and proven on it, requirements with PyTorch pinned, `scripts/check_install.py` as the final proof. `install_kohya.*` / `install_musubi.*` – optional trainers in their own environments, registered in `user_settings.json`. `start.bat` / `start.ps1` / `start.sh` – check the environment, launch `run_app.py` on a free port (browser opens automatically). See [INSTALL.md](INSTALL.md).

## Removed or deliberately not present

- No fake trainer, no placeholder captions, no simulated loss curves, no synthetic "test cels".
- No style-specific defaults in the training or evaluation path; presets exist only as optional one-click project templates.
- No `torchaudio`, no CUDA 12.4 pin.
