# Changelog

## 3.1.2 – captioning you can watch

### Fixed
- A stuck Ollama server made captioning wait up to 15 minutes per image with a frozen progress bar. The job now checks Ollama first, and stops with the reason after 3 minutes of silence (or two unanswered images).
- Vision models with a thinking mode (qwen3-vl) could spend their whole answer on thoughts and return no caption; thinking is switched off for them.
- Automatic frame extraction lost its result when the caption step failed; the frames are kept and the caption failure is reported.

### Added
- Live status for captioning: stage, file, seconds in that stage, model, GPU or CPU, seconds per image, time left, counts, a timestamped log with the request that was sent, and *Copy log*. A failed or partly failed run stays on screen until closed.
- Warnings while it runs: Ollama silent for a long time, or the model running on the CPU.
- Cancel interrupts a request that is waiting, not only between images.
- `GET /api/captions/health`: server reachable, model installed, loaded, and where it runs.
- Images are sent to the vision model at 768 px on the long side (`CAPTION_IMAGE_SIDE`); the files on disk are unchanged.
- The caption model is loaded with a 4096-token context (`CAPTION_NUM_CTX`) instead of Ollama's default, which is 32768 on a 24 GB card. Measured on an RTX 3090 with `qwen2.5vl:7b`: 5.4 GB of video memory instead of 13.5 GB, and 1.3 s per image at either size.

## 3.1.1 – installers

### Fixed
- **The installer replaced the GPU build of PyTorch with the CPU-only one.** `install.bat` and `install.ps1` installed the CUDA build and then ran `pip install --upgrade -r requirements.txt`, which lists `torch` and so fetched the newer CPU-only wheel from PyPI. Training then ran on the CPU. PyTorch is now pinned while the other packages are installed, and the installer checks afterwards that the build did not change.
- `install.ps1` stopped with an error on every machine without `torchaudio`, which is every new one (Windows PowerShell 5.1 treats pip's "not installed" note as a fatal error).
- `install.ps1`, `install_kohya.ps1` and `install_musubi.ps1` carried on after a failed `pip` or `git` command and reported success.
- `install.bat` crashed when `nvidia-smi` was present but could not reach the driver.
- A `venv` whose Python had been uninstalled, or that was built with an unsupported Python, was reused and failed later with unrelated errors. It is now rebuilt.
- The optional trainers were always installed with the `cu126` build, which does not run on RTX 50-series cards, and with whatever `python` was first on `PATH`.
- Shell scripts were stored with whatever line endings the author's git produced; batch files in the GitHub ZIP had Unix line endings. `.gitattributes` now fixes both.
- A damaged `user_settings.json` made the trainer installers fail at the last step. It is now saved as a backup and replaced.

### Added
- One installer core for Windows (`scripts/install_common.ps1`) behind `install.bat`, `install_kohya.bat` and `install_musubi.bat`, so a double-click works even where PowerShell scripts are blocked.
- `install.sh`, `start.sh` and a shared `scripts/install_common.sh` for Linux and macOS.
- Python discovery through the `py` launcher, `PATH`, the usual install folders and `uv`; the Microsoft Store placeholder, 32-bit and unsupported versions are skipped. On Windows the installer offers to install Python 3.12 with winget when none is found.
- The PyTorch build is chosen from the card and driver, then proven with a computation on the card; `cu130` falls back to `cu126` when the card cannot use it. A PyTorch of another build, a damaged one and a stale `torchaudio` are replaced.
- `scripts/check_install.py`: lists every part of the environment and what is wrong with it. Used by the installers and by `start.bat` when the environment does not start.
- The installer refuses to change an environment that a running studio is using, warns about low disk space, long paths and cloud-synced folders, retries failed downloads once, and writes `install.log`.
- The studio takes the next free port when 7860 is busy (a port given with `--port` is never changed).
- `-Update` / `--update` for the trainer installers, `-Recreate` / `--recreate` for all of them.
- [docs/INSTALL.md](docs/INSTALL.md), and GitHub jobs that run `install.bat` on fresh Windows machines with Python 3.10, 3.12 and 3.13 and `install.sh` on Ubuntu and macOS.

## 3.1

Two lines of work met here: the model-agnostic v3 rewrite, and a parallel rewrite of the SDXL trainer
that had been published on `main`. v3.1 keeps the v3 code and takes over what only the other line had.

### Added
- musubi-tuner backend for Z-Image, Qwen-Image, Wan 2.1/2.2 and MiniMax H3, next to the built-in trainer and kohya sd-scripts.
- Presets with a fixed step budget (smoke test, fast, balanced, quality) that fill in the training form for the chosen model, GPU and dataset.
- Learning check in the built-in trainer: loss on the same images and noise before and after training, stored with the run.
- `verify_training.bat` / `verify_training.py`: proves that training works on this machine. `--tiny` needs no GPU, model or download.
- Model cards, usage snippets and test prompts written next to each trained LoRA.
- GitHub Actions workflow for the test suite.
- Tested with diffusers 0.43, peft 0.22, transformers 5.27 and accelerate 1.16.
- 3D training views, drawn only from measured values. "Loss space" shows every step as a point (step, noise level, loss) with the mean-loss surface, the trend and the learning-rate schedule. "Layer terrain" shows how far each block of the network has moved. The built-in trainer reports noise level, gradient size and per-block weight change for them; external trainers show step and loss.
- A warning before training when some images have no caption, with a shortcut to caption them.

### Changed
- Trainer environments are checked in the background, one at a time, and a successful check is remembered. The page no longer waits for them.
- SDXL and SD 1.5 train without gradient checkpointing when enough graphics memory is free: 31 % less time per step in our measurement (0.82 s to 0.57 s at 1024 px), identical losses. It needs about 14 GB free instead of 7, so it stays on when another program holds the card.
- Trainers that swap blocks (Qwen-Image, Wan 14B, FLUX below 23 GB) use the one-way offloader that upstream documents as about 25 % faster. On this machine an 8-step Qwen-Image run took the same time either way (365 s and 370 s), so treat the gain as unproven here.
- Recipes follow the current trainer docs: scaled fp8 for Wan, `--video_only` for MiniMax H3 image runs, no T5 attention mask for FLUX.1, learning rate 2e-4 for HunyuanVideo, Wan latents cached on the GPU from 16 GB.
- The built-in trainer's automatic optimizer is AdamW; 8-bit AdamW remains selectable.
- Keyframe suggestions are the frames where the picture changes most. They no longer carry guessed pose names.

### Fixed
- An adapter whose weights never moved from zero, or that contains NaN, is no longer accepted as trained.
- `Max steps` was ignored by kohya sd-scripts and musubi-tuner, because the epoch count was passed as well.
- Large models were offloaded for an empty graphics card. With a video editor open, training spilled into system memory and crawled; the memory that is really free now counts.
- Wan 2.1 14B was offered as trainable when only a character-animation model of that size was installed.
- A failed external run shows the trainer's own error instead of the launcher's exit code.
- MiniMax H3 training aborted at the first step (its guidance loss clashed with the default offloader).
- musubi caches were reused after a caption or image changed, so the run trained on the old data.
- Trainer output reached the page in bursts of several lines; loss and progress now arrive as they are printed.
- SD3 runs finished and were then rejected, because the check did not know the name sd-scripts writes.
- HunyuanVideo caching called scripts that do not exist; Wan 2.2 combined two options the trainer refuses together.
- A test image left its model on the graphics card when training started.
- A trainer could keep running after its run was marked failed or after the server closed.
- One training run at a time: a second project can no longer start on the same card, and the dataset cannot be re-exported under a running trainer.
- A run that exits without writing a file can no longer pass with the previous run's file.
- The page kept polling after a project switch, with Start disabled.
- Wan models were sent to training at 1024 px because the resolution list had no 480 or 720.
- Stop ends the whole trainer process tree.
- Ollama on `localhost` answered two seconds late on Windows.
- Test runs no longer touch the real `user_settings.json`.

### Security
- Cross-origin requests are limited to the app's own local addresses, and file endpoints to media inside a project.
