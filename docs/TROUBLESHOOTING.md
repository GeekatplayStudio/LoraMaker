# Troubleshooting

Open **Logs & Errors** in the header first: every failed request and trainer crash is recorded with the Python traceback, and “Copy diagnostic report” gives you a Markdown snapshot to paste into an issue.

## Architecture card says “unavailable”

| Message | Fix |
| --- | --- |
| `No … checkpoint found in your model folders` | Settings → add the folder that contains `checkpoints/` (or the file itself in a flat folder). Files are classified by reading the safetensors header, so names do not matter. |
| `Python packages missing in this environment: peft` | `venv\Scripts\pip install -r requirements.txt` (or rerun `install.bat`). |
| `kohya sd-scripts root is not configured` | Run `install_kohya.ps1` or set the path in Settings. |
| `ModuleNotFoundError: No module named 'toml'` (kohya) | The configured interpreter is not the kohya venv. Set *Python interpreter for kohya* to `<kohya>/venv/Scripts/python.exe` or run `install_kohya.ps1`. |
| `Missing companion models: clip_l, t5xxl, ae` (FLUX) | Put `clip_l.safetensors` and `t5xxl_fp16.safetensors` (or fp8) in `clip/` or `text_encoders/`, `ae.safetensors` in `vae/` of any configured model folder. |
| `'x' is a FLUX.1 checkpoint and cannot train a Stable Diffusion XL LoRA` | Pick a base checkpoint that matches the architecture card. |

## Captioning

- **“No Ollama vision model is installed”**: `ollama pull qwen2.5vl:7b` (or `llama3.2-vision`, `qwen3-vl:8b`, `minicpm-v`). Restart nothing; press Refresh.
- **Ollama offline**: start Ollama; check the host in Settings (`http://localhost:11434` by default).
- **Captions are wrong / too generic**: fill *subject description* and *style notes* in the project; use `tags` style for anime; re-caption with a bigger model. Captions are plain `.txt` files next to the images, edit them in the gallery.
- **Batch job “failed”**: the status box shows the last error; individual failures do not stop the batch and leave those images uncaptioned.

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

## Storage & paths

- Downloads, HuggingFace configs and torch caches go to the *download folder* in Settings. Existing ComfyUI / A1111 folders are searched in place, nothing is copied.
- `diffusers` needs the model *config* files (a few KB) from the HuggingFace Hub the first time it loads a single-file checkpoint; they are cached afterwards. Fully offline machines: copy `~/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0` from another machine or set `HF_HUB_OFFLINE=1` once the cache exists.

## Tests

```bash
venv\Scripts\python -m pytest tests -q
```

The suite does not load models or call the GPU; Ollama tests skip gracefully when Ollama is offline.
