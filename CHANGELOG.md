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

### Changed
- Trainer environments are checked in the background, one at a time, and a successful check is remembered. The page no longer waits for them.
- Keyframe suggestions are the frames where the picture changes most. They no longer carry guessed pose names.

### Fixed
- An adapter whose weights never moved from zero, or that contains NaN, is no longer accepted as trained.
- `Max steps` was ignored by kohya sd-scripts and musubi-tuner, because the epoch count was passed as well.
- Large models were offloaded for an empty graphics card. With a video editor open, training spilled into system memory and crawled; the memory that is really free now counts.
- Wan 2.1 14B was offered as trainable when only a character-animation model of that size was installed.
- A failed external run shows the trainer's own error instead of the launcher's exit code.
- MiniMax H3 training aborted at the first step (its guidance loss clashed with the default offloader).
- Wan models were sent to training at 1024 px because the resolution list had no 480 or 720.
- Stop ends the whole trainer process tree.
- Ollama on `localhost` answered two seconds late on Windows.
- Test runs no longer touch the real `user_settings.json`.

### Security
- Cross-origin requests are limited to the app's own local addresses, and file endpoints to media inside a project.
