# Geekatplay LoRA Maker

**Video or image folder → training-ready dataset → local AI captions → real LoRA training → side-by-side evaluation → ComfyUI.**
Runs entirely on your machine. Any subject (a person, a character, a product, an art style, a place), any base model your hardware can handle.

Created by **Vladimir Chopine** ([Geekatplay Studio](https://github.com/GeekatplayStudio)) · Repository: <https://github.com/GeekatplayStudio/LoraMaker.git> · Version 3.1.0 · MIT

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![Diffusers + PEFT](https://img.shields.io/badge/Trainer-Diffusers%20%2B%20PEFT-yellow.svg?style=flat)](https://github.com/huggingface/diffusers)
[![Ollama](https://img.shields.io/badge/Captions-Ollama-black.svg?style=flat)](https://ollama.ai)
[![ComfyUI](https://img.shields.io/badge/Deploy-ComfyUI-orange.svg)](https://comfy.org)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## What it does

| Step | What happens | Where |
| --- | --- | --- |
| 1. Project | Name, subject type, **trigger token**, one-line subject description, style notes, training resolution | `+ New Project` |
| 2. Frames | Load a video (upload, path, or project folder). **Auto-extract** N sharp, non-duplicate frames (scene-change or evenly spaced), or cut frames by hand, or **import an image folder**. Every image is resized **without distortion** into a multiple-of-64 aspect bucket (1920×1080 → 1344×768 at 1024 px). | *Video & Frames* |
| 3. Captions | Local Ollama vision model (qwen2.5-vl, llama3.2-vision, …) writes one caption per image, trigger token first, in natural, tag or hybrid style. Background job with progress; nothing is invented when the model fails. Edit any caption inline. | *Dataset & Captions* |
| 4. Audit | Counts, missing captions, tiny images, near-duplicates, captions without the trigger, aspect distribution. | *Dataset & Captions* / *LoRA Training* |
| 5. Train | Pick an architecture; the app shows which **trainer backends are really available** on this machine and which base checkpoints it found (and which files it skipped because their quantisation cannot train). **musubi-tuner** for Z-Image, Qwen-Image, Wan 2.1/2.2, MiniMax-H3 and HunyuanVideo (latent cache → text-encoder cache → train), kohya sd-scripts for FLUX.1 / SD3, built-in Diffusers/PEFT trainer for SD 1.5 / SD 2 / SDXL, dataset hand-off for LTX-2 / FLUX.2. Live loss curve, ETA, log, stop button. Output is verified before it is called a LoRA. | *LoRA Training* |
| 6. Evaluate | Inspect tensors (rank, alpha, real ‖ΔW‖), read the recorded loss, render **test prompts built from your own captions** with real diffusers inference, **compare the untouched base model against the LoRA at several strengths on the same seed** with difference metrics, deploy to ComfyUI with a ready workflow. | *Evaluate & Test* |
| 7. Use | Every verified LoRA gets a **model card** (`<name>.README.md`: trigger, strength, sampler, ComfyUI / A1111-Forge / diffusers instructions, test prompts, training details), a runnable `<name>.test_diffusers.py` (base-vs-LoRA grids), a ComfyUI workflow and a prompts file. | *Evaluate & Test → How to use this LoRA* |

Everything is model-agnostic (architectures are a registry, checkpoints are recognised by their safetensors header, not by file name), hardware-agnostic (CUDA / Apple MPS / CPU with honest speed warnings; VRAM-aware defaults) and theme-agnostic (no assumptions about what you are training).

## Requirements

- Windows 10 / 11 (Linux and macOS work with `install.sh`), Python 3.10 – 3.13 (3.12 is the tested version), about 8 GB of disk space
- A GPU is strongly recommended: NVIDIA 6 GB+ for SD 1.5, 8 GB+ for SDXL, 16 GB+ for FLUX (via kohya). CPU / Apple Silicon work for small SD 1.5 runs.
- [Ollama](https://ollama.ai) with a vision model for automatic captions: `ollama pull qwen2.5vl:7b` (optional but recommended)
- Base checkpoints you already have (ComfyUI / A1111 folders are used in place), e.g. `sd_xl_base_1.0.safetensors`, `v1-5-pruned-emaonly.safetensors`, or diffusers folders from the HuggingFace cache.
- Git, only for the optional trainers and for `git clone`

## Install

**Windows** – get the project (`git clone https://github.com/GeekatplayStudio/LoraMaker.git`, or *Code → Download ZIP* and unpack everything), then double-click **`install.bat`**. Start the studio with **`start.bat`**.

**Linux / macOS** – `./install.sh`, then `./start.sh`.

The installer finds a suitable Python (and offers to install one on Windows when there is none), creates `venv`, installs the PyTorch build that fits your graphics card and driver (`cu130`, `cu126` or `cpu`), installs the packages in `requirements.txt` and checks that everything works, including a computation on the graphics card. You do not install PyTorch or CUDA yourself.

**Run it again whenever something is off.** It is safe to repeat and repairs what it finds: missing or outdated packages, a wrong or damaged PyTorch, an environment that no longer starts. After `git pull`, run it once to pick up new requirements. `install.bat -Recreate` starts over with a fresh `venv`; `install.bat -Torch cu126` (or `cu130`, `cpu`) overrides the detection. Errors end in one line that says what to do, and `install.log` has the details.

**Optional trainers** – each gets its own environment under `external/` and is registered in Settings automatically:

| For | Windows | Linux / macOS |
| --- | --- | --- |
| Z-Image, Qwen-Image, Wan 2.1 / 2.2, MiniMax-H3, HunyuanVideo (musubi-tuner) | `install_musubi.bat` | `./install_musubi.sh` |
| FLUX.1, SD3 (kohya sd-scripts) | `install_kohya.bat` | `./install_kohya.sh` |

They need Git and Python 3.10 – 3.12. musubi-tuner needs bf16/fp16 weights in ComfyUI layout: `diffusion_models/z_image_bf16`, `qwen_image_bf16`, `wan2.1_t2v_1.3B_bf16`, `minimax_h3_fl2va_pruned_int8_convrot` plus their text encoders and VAEs (see [docs/TRAINING.md](docs/TRAINING.md)); fp8_scaled files are skipped. Existing kohya_ss / fluxgym installs can be pointed to from *Settings → kohya sd-scripts directory* + *Python interpreter for kohya*.

Full details, options and a table of error messages: **[docs/INSTALL.md](docs/INSTALL.md)**.

<details><summary>Manual installation</summary>

```bash
git clone https://github.com/GeekatplayStudio/LoraMaker.git
cd LoraMaker
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # cu126 for older cards or drivers, cpu without NVIDIA; macOS: pip install torch torchvision
pip freeze | findstr /b torch > torch-pins.txt                                      # Linux/macOS: pip freeze | grep ^torch > torch-pins.txt
pip install -r requirements.txt -c torch-pins.txt     # the pins keep pip from replacing the CUDA build with the CPU one from PyPI
python scripts/check_install.py
python run_app.py                # opens http://127.0.0.1:7860 (or the next free port)
```

</details>

## First run

1. **Settings** (header) → add your model folder(s). Point *ComfyUI folder* at your ComfyUI root if you want one-click deployment. Press *Scan All* to see what was recognised (SDXL, SD1.5, FLUX, LoRAs, text encoders, VAEs).
2. **+ New Project** → subject name, a unique trigger token (`elena_v1`, `robocat_style`), what is being learned, a one-line description, optional style notes, training resolution (1024 for SDXL/FLUX, 512 for SD 1.5).
3. **Video & Frames** → load a video → *Auto-extract frames* (24 is a good start) with *Caption automatically* on, or import an image folder.
4. **Dataset & Captions** → check captions, fix or re-caption, *Audit dataset*.
5. **LoRA Training** → pick an architecture that shows ✅, keep the auto-tuned defaults, *Start training*. Watch loss and ETA. A `.safetensors` + `.metrics.json` lands in `projects/<name>/Training/output/`.
6. **Evaluate & Test** → *Compare base vs LoRA* on the *Identity check* prompt; the subject should appear only when the LoRA is on, and the *Leak check* prompt (no trigger) should not show it. Read *How to use this LoRA* for ready-to-paste ComfyUI / A1111 / diffusers usage, then deploy to ComfyUI.

### Is training really working?

Double-click `verify_training.bat`. It trains a few real steps on your SD 1.5 or SDXL checkpoint and checks that the LoRA learned and loads. `verify_training.bat --tiny` does the same on a miniature model without a GPU or a download. For a check on your own dataset, pick the **Smoke test** preset in the training form.

## Hardware tiers (auto-detected)

| VRAM | Defaults | Trainable here |
| --- | --- | --- |
| 24 GB+ | SDXL batch 2, bf16, AdamW; FLUX via kohya; Qwen-Image / Wan 14B / MiniMax-H3 via musubi with fp8 + block swap | Z-Image, Qwen-Image, Wan 2.1/2.2, MiniMax-H3 (experimental), FLUX, SDXL, SD1.5, SD3 |
| 16 – 23 GB | SDXL batch 1, bf16, AdamW8bit; FLUX via kohya with block swap; Z-Image / Wan 1.3B via musubi | Z-Image, Wan 1.3B, SDXL, SD1.5, FLUX |
| 10 – 15 GB | SDXL batch 1, fp16/bf16, AdamW8bit, gradient checkpointing; Z-Image / Qwen-Image with maximum block swap | Z-Image, Qwen-Image (slow), Wan 1.3B, SDXL, SD1.5 |
| 6 – 9 GB | SDXL 768 px or SD1.5 512 px, rank 8, AdamW8bit | SD1.5, SDXL (768) |
| < 6 GB / CPU / Apple | SD1.5 512 px, rank 4-8, fp32, plain AdamW (slow) | SD1.5 |

## Project layout

```
LoraMaker/
├── app/
│   ├── core/architectures.py      architecture registry (families, backends, defaults, companions)
│   ├── core/config.py             settings (no hard-coded machine paths)
│   ├── services/
│   │   ├── video_service.py       probing, scrubbing, auto-extraction (scene/even, sharpness, dedupe)
│   │   ├── dataset_service.py     projects, distortion-free fitting/buckets, import, audit, export
│   │   ├── vision_service.py      Ollama captioning (capability detection, prompt builder, cleaning)
│   │   ├── model_registry.py      safetensors-header classification of local checkpoints
│   │   ├── training_service.py    backend resolution, preflight, subprocess streaming, verification
│   │   ├── lora_trainer_worker.py built-in Diffusers/PEFT trainer (SD1.5 / SD2 / SDXL)
│   │   ├── musubi_service.py      musubi-tuner backend: dataset TOML, cache/train/generate commands (Z-Image, Qwen-Image, Wan, MiniMax-H3)
│   │   ├── evaluation_service.py  inspection, real inference, strength comparison, ComfyUI deploy
│   │   ├── prompt_service.py      dataset-derived, family-aware test prompts
│   │   ├── model_card_service.py  README / usage snippets / test script per LoRA
│   │   ├── settings_service.py    user paths, auto-detect, multi-folder scanning
│   │   ├── runtime_service.py     kohya interpreter probing
│   │   └── job_service.py         background jobs with progress/cancel
│   ├── agents/                    assistant (Ollama LLM), storyboard, style advice, audit
│   ├── api/                       FastAPI routers
│   └── static/                    web UI (vanilla JS)
├── docs/                          INSTALL.md · PIPELINE.md · TRAINING.md · TESTING.md · TROUBLESHOOTING.md · CODE_AUDIT.md
├── projects/                      your projects (git-ignored)
├── tests/                         unit + integration suite, mutation runner, opt-in GPU e2e test
├── pytest.ini                     markers (e2e) and warning filters
├── scripts/                       installer helpers and check_install.py (environment check)
├── install.bat / .ps1 / .sh       installer: creates, updates and repairs the environment
├── install_kohya.bat / .ps1 / .sh optional kohya sd-scripts environment (FLUX.1 / SD3)
├── install_musubi.bat / .ps1 / .sh optional musubi-tuner environment (Z-Image / Qwen-Image / Wan / MiniMax-H3 / HunyuanVideo)
├── start.bat / .ps1 / .sh         launcher (takes the next free port when 7860 is busy)
├── verify_training.bat            proves that training works on this machine
└── run_app.py                     entry point
```

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md) – installing, updating, repairing, error messages
- [docs/PIPELINE.md](docs/PIPELINE.md) – what each stage does, files written, fitting rules
- [docs/TRAINING.md](docs/TRAINING.md) – backends, architecture matrix, VRAM guide, hyper-parameters
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) – common errors and fixes
- [docs/TESTING.md](docs/TESTING.md) – unit, integration, mutation and end-to-end tests
- [docs/CODE_AUDIT.md](docs/CODE_AUDIT.md) – module-by-module justification and the September 2026 audit findings
- Interactive API docs: `http://127.0.0.1:7860/docs` (use the port the studio printed at start)

## Honesty guarantees

- A LoRA is listed as **trained here** only when a real trainer process exited successfully, the file contains LoRA tensor pairs, its metadata matches the requested architecture and its SHA-256 matches the provenance record.
- Captions are never invented: a failed Ollama call leaves the image uncaptioned.
- Test renders are real diffusers inference on the checkpoint you chose; the LoRA strength is applied exactly once; the comparison numbers are plain pixel/histogram differences, clearly labelled.
- Test prompts and model cards are built from your captions and the recorded run; unknown values are printed as "not recorded", never guessed.
- Architectures without a verified local trainer are shown as *hand-off only* and never pretend to train.

## Tests

```bash
venv\Scripts\python -m pytest tests -q                       # unit + integration (~90 s, no GPU, no downloads)
venv\Scripts\python tests\mutation\run_mutations.py         # mutation testing of the honesty guards (~4 min)
set LORAMAKER_E2E=1 && venv\Scripts\python -m pytest tests\test_e2e_real_training.py -q -s   # real training + inference on your GPU
```

Tested stack (December 2026): Python 3.12, torch 2.14.1+cu130 on the GPU and 2.16.0 on the CPU, torchvision 0.29, diffusers 0.43, transformers 5.27, peft 0.22, accelerate 1.16, safetensors 0.8, bitsandbytes 0.50 – 0.51, FastAPI 0.143 – 0.168, Pillow 12.3 – 13.0, NumPy 2.5, OpenCV 5.0 – 5.1.

## License

MIT – see [LICENSE](LICENSE).
