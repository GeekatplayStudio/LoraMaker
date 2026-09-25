# ⚡ Geekatplay LoRA Maker

**Video or image folder → training-ready dataset → local AI captions → real LoRA training → side-by-side evaluation → ComfyUI.**
Runs entirely on your machine. Any subject (a person, a character, a product, an art style, a place), any base model your hardware can handle.

Created by **Vladimir Chopine** ([Geekatplay Studio](https://github.com/GeekatplayStudio)) · Repository: <https://github.com/GeekatplayStudio/LoraMaker.git> · Version 3.0.0 · MIT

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
| 5. Train | Pick an architecture; the app shows which **trainer backends are really available** on this machine and which base checkpoints it found. Built-in Diffusers/PEFT trainer for SD 1.5 / SD 2 / SDXL, kohya sd-scripts for FLUX.1 / SD3, dataset hand-off for video/DiT models. Live loss curve, ETA, log, stop button. Output is verified before it is called a LoRA. | *LoRA Training* |
| 6. Evaluate | Inspect tensors (rank, alpha, real ‖ΔW‖), read the recorded loss, render test prompts with real diffusers inference, **compare the untouched base model against the LoRA at several strengths on the same seed** with difference metrics, deploy to ComfyUI with a ready workflow. | *Evaluate & Test* |

Everything is model-agnostic (architectures are a registry, checkpoints are recognised by their safetensors header, not by file name), hardware-agnostic (CUDA / Apple MPS / CPU with honest speed warnings; VRAM-aware defaults) and theme-agnostic (no assumptions about what you are training).

## Requirements

- Python 3.10 – 3.12, Git
- A GPU is strongly recommended: NVIDIA 6 GB+ for SD 1.5, 8 GB+ for SDXL, 16 GB+ for FLUX (via kohya). CPU / Apple Silicon work for small SD 1.5 runs.
- [Ollama](https://ollama.ai) with a vision model for automatic captions: `ollama pull qwen2.5vl:7b` (optional but recommended)
- Base checkpoints you already have (ComfyUI / A1111 folders are used in place), e.g. `sd_xl_base_1.0.safetensors`, `v1-5-pruned-emaonly.safetensors`, or diffusers folders from the HuggingFace cache.

## Install

**Windows (1 click)** – double-click `install.bat` (creates `venv`, installs PyTorch with CUDA 12.4 when an NVIDIA GPU is present, installs `requirements.txt`, verifies the trainer stack). Then `start.bat`.

**Manual (all platforms)**

```bash
git clone https://github.com/GeekatplayStudio/LoraMaker.git
cd LoraMaker
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # NVIDIA; otherwise: pip install torch torchvision
pip install -r requirements.txt
python run_app.py                # opens http://127.0.0.1:7860
```

**FLUX.1 / SD3 training (optional)** – `.\install_kohya.ps1` (or `./install_kohya.sh`) clones kohya sd-scripts into `external/` with its own virtual environment and registers it in Settings. Existing kohya_ss / fluxgym installs can be pointed to from *Settings → kohya sd-scripts directory* + *Python interpreter for kohya*.

## First run

1. **Settings** (header) → add your model folder(s). Point *ComfyUI folder* at your ComfyUI root if you want one-click deployment. Press *Scan All* to see what was recognised (SDXL, SD1.5, FLUX, LoRAs, text encoders, VAEs).
2. **+ New Project** → subject name, a unique trigger token (`elena_v1`, `robocat_style`), what is being learned, a one-line description, optional style notes, training resolution (1024 for SDXL/FLUX, 512 for SD 1.5).
3. **Video & Frames** → load a video → *Auto-extract frames* (24 is a good start) with *Caption automatically* on, or import an image folder.
4. **Dataset & Captions** → check captions, fix or re-caption, *Audit dataset*.
5. **LoRA Training** → pick an architecture that shows ✅, keep the auto-tuned defaults, *Start training*. Watch loss and ETA. A `.safetensors` + `.metrics.json` lands in `projects/<name>/Training/output/`.
6. **Evaluate & Test** → *Compare base vs LoRA* on a suggested prompt; the subject should appear only when the LoRA is on. Deploy to ComfyUI.

## Hardware tiers (auto-detected)

| VRAM | Defaults | Trainable here |
| --- | --- | --- |
| 24 GB+ | SDXL batch 2, bf16, AdamW; FLUX via kohya without block swap | SDXL, SD1.5, FLUX, SD3 |
| 16 – 23 GB | SDXL batch 1, bf16, AdamW8bit; FLUX via kohya with block swap | SDXL, SD1.5, FLUX |
| 10 – 15 GB | SDXL batch 1, fp16/bf16, AdamW8bit, gradient checkpointing | SDXL, SD1.5 |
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
│   │   ├── evaluation_service.py  inspection, real inference, strength comparison, ComfyUI deploy
│   │   ├── settings_service.py    user paths, auto-detect, multi-folder scanning
│   │   ├── runtime_service.py     kohya interpreter probing
│   │   └── job_service.py         background jobs with progress/cancel
│   ├── agents/                    assistant (Ollama LLM), storyboard, style advice, audit
│   ├── api/                       FastAPI routers
│   └── static/                    web UI (vanilla JS)
├── docs/                          PIPELINE.md · TRAINING.md · TROUBLESHOOTING.md
├── projects/                      your projects (git-ignored)
├── tests/                         pytest suite (no GPU / model downloads needed)
├── install.bat / install.ps1      1-click environment
├── install_kohya.ps1 / .sh        optional kohya sd-scripts environment
├── start.bat / start.ps1          launcher
└── run_app.py                     entry point
```

## Documentation

- [docs/PIPELINE.md](docs/PIPELINE.md) – what each stage does, files written, fitting rules
- [docs/TRAINING.md](docs/TRAINING.md) – backends, architecture matrix, VRAM guide, hyper-parameters
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) – common errors and fixes
- Interactive API docs: `http://127.0.0.1:7860/docs`

## Honesty guarantees

- A LoRA is listed as **trained here** only when a real trainer process exited successfully, the file contains LoRA tensor pairs, its metadata matches the requested architecture and its SHA-256 matches the provenance record.
- Captions are never invented: a failed Ollama call leaves the image uncaptioned.
- Test renders are real diffusers inference on the checkpoint you chose; the comparison numbers are plain pixel/histogram differences, clearly labelled.
- Architectures without a verified local trainer are shown as *hand-off only* and never pretend to train.

## Tests

```bash
venv\Scripts\python -m pytest tests -q
```

## License

MIT – see [LICENSE](LICENSE).
