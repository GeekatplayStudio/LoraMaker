# Troubleshooting

Open **Logs & Errors** in the header first: every failed request and trainer crash is recorded with the Python traceback, and “Copy diagnostic report” gives you a Markdown snapshot to paste into an issue.

## Architecture card says “checking…”

The studio is testing whether that trainer's Python environment really works, which means loading PyTorch from disk. The first check after an install or update can take a few minutes on a hard drive or a busy computer; the page stays usable and updates by itself. A successful check is remembered in `.cache/trainer_probes.json` until the environment changes. To force a new check, open `http://127.0.0.1:7860/api/system/runtime?refresh=true`.

## Architecture card says “unavailable”

| Message | Fix |
| --- | --- |
| `No … checkpoint found in your model folders` | Settings → add the folder that contains `checkpoints/` (or the file itself in a flat folder). Files are classified by reading the safetensors header, so names do not matter. |
| `Python packages missing in this environment: peft` | Run `install.bat` again; it installs what is missing. |
| `kohya sd-scripts root is not configured` | Run `install_kohya.bat` or set the path in Settings. |
| `ModuleNotFoundError: No module named 'toml'` (kohya) | The configured interpreter is not the kohya venv. Set *Python interpreter for kohya* to `<kohya>/venv/Scripts/python.exe` or run `install_kohya.bat`. |
| `Missing companion models: clip_l, t5xxl, ae` (FLUX) | Put `clip_l.safetensors` and `t5xxl_fp16.safetensors` (or fp8) in `clip/` or `text_encoders/`, `ae.safetensors` in `vae/` of any configured model folder. |
| `'x' is a FLUX.1 checkpoint and cannot train a Stable Diffusion XL LoRA` | Pick a base checkpoint that matches the architecture card. |

## musubi-tuner architectures (Z-Image / Qwen-Image / Wan / MiniMax-H3)

| Message | Fix |
| --- | --- |
| `musubi-tuner is not installed at ...` | Run `install_musubi.bat` (Windows) / `./install_musubi.sh`, or point *Settings → musubi-tuner directory* + *Python interpreter* at an existing checkout. Needs Python 3.10-3.12. |
| `No trainable Qwen-Image weights ... N file(s) skipped: fp8_scaled` | The trainer only loads bf16/fp16 (Qwen-Image also rejects plain fp8). Download the Comfy-Org `*_bf16` file listed in the card description; the fp8 file stays usable for ComfyUI inference. |
| `Missing companion models: text_encoder` | Put `qwen_3_4b` (Z-Image), `qwen_2.5_vl_7b` (Qwen-Image), `umt5-xxl-enc-bf16` (Wan) or `qwen3vl_32b_minimax_h3_int8_convrot` (MiniMax) in `text_encoders/`; fp8_scaled / nvfp4 text encoders are skipped for training. |
| `Step 'caching latents' exited ...` | Read the last log lines: usually an image the VAE cannot open or a video clip shorter than `target_frames`. Remove it from `Keyframes_Out` / `Training/clips`. |
| `CUDA out of memory` during training | The studio already sets fp8 + block swap from your VRAM; lower the resolution (Training resolution 768), set rank 8, or remove video clips from `Training/clips`. MiniMax-H3 on 24 GB is experimental. |
| Z-Image LoRA does nothing in ComfyUI | Load the `<name>_comfy.safetensors` copy (converted keys); the Deploy button copies that one automatically. |

## Captioning

The captioning panel always shows the stage (checking Ollama, sending the image, waiting for the model, writing), the file, how long that stage has lasted, the model and whether it runs on the GPU, the speed and the time left. *Log* lists every step with its time and the request that was sent; *Copy log* puts it on the clipboard for an issue. `http://127.0.0.1:7860/api/captions/health?warm=true` runs the same checks by hand.

- **“No answer from Ollama for 180 s”**: Ollama took the request and sent nothing back, so its server is stuck. Quit Ollama from the tray icon and start it again. The job stops by itself with this message instead of waiting on every image. Ollama's own log is `%LOCALAPPDATA%\Ollama\server.log`.
- **“The model runs on the CPU”** (or “40% GPU”): Ollama found no graphics card, or not enough free graphics memory, when it loaded the model. Captions then take minutes instead of seconds. Close other programs that hold graphics memory and restart Ollama; if its log says `GPU discovery ... timed out` at start, restarting Ollama is the fix.
- **Slow even on the GPU**: the first image includes loading the model; later ones are faster, and the model stays loaded for 15 minutes. Images are sent to the model at 768 px on the long side (`CAPTION_IMAGE_SIDE` changes that; the files on disk are not touched). The model is loaded with a 4096-token context (`CAPTION_NUM_CTX`; 0 keeps Ollama's default), which keeps its video memory small. A smaller vision model (`qwen3-vl:4b`, `gemma3:4b`) is faster than an 8B or 11B one.
- **A slow machine needs more patience**: set `OLLAMA_LOAD_TIMEOUT` and `OLLAMA_FIRST_WORD_TIMEOUT` (seconds, default 180) before starting the studio.
- **“Ollama is not reachable”**: start Ollama; check the host in Settings (`http://localhost:11434` by default).
- **“Ollama does not have the model …”**: `ollama pull qwen3-vl:8b` (or `llama3.2-vision`, `minicpm-v`), then press Refresh.
- **“returned an empty caption … spent its whole answer on thinking”**: pick a vision model without a thinking mode. Thinking is switched off automatically for models that allow it.
- **Captions are wrong / too generic**: fill *subject description* and *style notes* in the project; use `tags` style for anime; re-caption with a bigger model. Captions are plain `.txt` files next to the images, edit them in the gallery.
- **Some images failed**: the panel stays open and lists them with the reason; the others keep their captions. Failed images are left without a caption, never with an invented one.

## Training

- **`CUDA out of memory`**: lower resolution (1024 → 768), keep batch 1, enable gradient checkpointing, use `adamw8bit`, switch off text-encoder training, reduce rank, or set `Max steps` to test.
- **Loss is NaN**: use `bf16` (Ampere+) or `fp32`, lower the learning rate, remove `noise offset`.
- **Very slow first minute**: the base checkpoint (6 GB for SDXL) is read from disk and latents are cached once; watch the log (`CACHE n/N`).
- **`Trainer exited with code 1: …`**: read the last log lines in the telemetry panel. Common: corrupt image (delete it in the gallery), a caption file that is empty, bitsandbytes missing (falls back automatically unless you forced `adamw8bit`).
- **Output not verified**: the produced file lacks LoRA pairs or its metadata architecture does not match. This only happens when a trainer wrote something unexpected; the file is left in place for inspection but is not marked as trained.
- **Server restarted during training**: the subprocess is killed with the server. Epoch checkpoints (`Save every N epochs`) are valid LoRAs you can evaluate.

## Evaluation

- **“No SD1.5 / SD2 / SDXL checkpoint found”**: the test bench needs a base checkpoint of the LoRA's family in a configured model folder. FLUX/video LoRAs must be tested in ComfyUI (Deploy button + saved workflow).
- **LoRA family does not match base checkpoint**: choose a base of the same family the LoRA was trained on.
- **First render is slow**: the pipeline is loaded once per checkpoint and cached in VRAM. `POST /api/evaluation/unload` frees it.
- **Difference metric is tiny**: the LoRA barely changes the image. Train longer, raise the learning rate, or check that the prompt contains the trigger token.
- **Leak check prompt still shows the subject**: the adapter fires without its trigger. Captions were too uniform (the same style words in every caption) or the run was long; add varied backgrounds, caption the differences, use caption dropout, or pick an earlier epoch checkpoint.
- **Model card says "not recorded"**: the adapter was not trained by this studio (no `.metrics.json`), so training values are unknown and are not guessed. Usage instructions and prompts still work.

## Installation

Run `install.bat` (Linux / macOS: `./install.sh`) again: it repairs missing or outdated packages, a wrong or damaged PyTorch and an environment that no longer starts. `venv\Scripts\python scripts\check_install.py` shows what is wrong without changing anything. The full table of installer messages is in [INSTALL.md](INSTALL.md#when-something-goes-wrong).

- **The installer chose the wrong PyTorch build**: `install.bat -Torch cu126` (older cards or drivers), `-Torch cu130` (RTX 50-series; RTX 20-series and newer with driver 580+) or `-Torch cpu`.
- **Training suddenly runs on the CPU after installing a package by hand**: `pip install` replaced the CUDA build of PyTorch with the CPU one from PyPI. Run `install.bat`; it puts the right build back.
- **`OSError: Could not load this library: ...torchaudio...`** after an upgrade: a stale torchaudio. Run `install.bat` (it removes it), or `venv\Scripts\pip uninstall -y torchaudio`.
- **`running scripts is disabled on this system`**: use the `.bat` files, or `powershell -ExecutionPolicy Bypass -File install.ps1`.
- **`Port 7860 is in use by another program; using 7861 instead`**: not an error; another program (often a ComfyUI front end, A1111 or Forge) has the port. Open the address the studio prints.

## Storage & paths

- Downloads, HuggingFace configs and torch caches go to the *download folder* in Settings. Existing ComfyUI / A1111 folders are searched in place, nothing is copied.
- `diffusers` needs the model *config* files (a few KB) from the HuggingFace Hub the first time it loads a single-file checkpoint; they are cached afterwards. Fully offline machines: copy `~/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0` from another machine or set `HF_HUB_OFFLINE=1` once the cache exists.

## Tests

See [TESTING.md](TESTING.md): `pytest tests -q` (unit + integration, no GPU), `tests\mutation\run_mutations.py` (mutation testing), `LORAMAKER_E2E=1` (real GPU end-to-end).
