# Changelog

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
