# Testing

Four layers, all runnable from the project's virtual environment. None of the
unit / integration tests download models, need a GPU or contact Ollama (Ollama
tests skip when it is offline).

| Layer | Command | What it covers | Time |
| --- | --- | --- | --- |
| Unit | `venv\Scripts\python -m pytest tests -q` | pure functions: bucket maths, caption cleaning, kohya key conversion, prompt building, model-card content, artifact classification | ~90 s (includes the two below) |
| Integration | same command | FastAPI routers through `TestClient`, project lifecycle, video probe → cut → auto-extract job, dataset export, training preflight with a stubbed checkpoint, evaluation/model-card endpoints | |
| Mutation | `venv\Scripts\python tests\mutation\run_mutations.py` | 22 deliberate source mutations of the honesty guards; each must be *killed* by the suite | ~4 min |
| End-to-end (opt-in) | `set LORAMAKER_E2E=1 && venv\Scripts\python -m pytest tests\test_e2e_real_training.py -q -s` | real built-in training (8 optimizer steps) on the first SD1.5/SDXL checkpoint found, artifact verification, provenance, model card, then real diffusers inference base-vs-LoRA on the same seed. Add `LORAMAKER_E2E_ARCH=z-image-base` (or `qwen-image`, `wan-2.1-t2v-1.3b`, `minimax-h3`) to also run one musubi-tuner architecture: cache → cache → train → musubi generate | 2–6 min on a GPU (musubi: 5–20 min) |

Tests use temporary settings and never read or write the real `user_settings.json`, so several test files can run at the same time in separate terminals. The mutation runner is the exception: it edits source files in place, so run it alone.

## Installers

The GitHub workflow starts from machines that have never seen the project: `install.bat` on Windows
with Python 3.10, 3.12 and 3.13 (fresh install, second run, repair of a damaged environment, then
the whole suite inside the environment the installer built) and `install.sh` on Ubuntu and macOS
(fresh install, second run, repair, studio start). Locally, `venv\Scripts\python scripts\check_install.py`
checks an existing environment without changing it.

## Unit and integration suite

`tests/` files and what they pin down:

- `test_trainer_worker.py` – the standalone trainer's helpers: `compute_bucket` (multiple-of-64, area cap, aspect kept), `peft_to_kohya` (key names, alpha tensor, dtype), `load_samples` (kohya repeat folders), `shuffle_caption` (trigger stays first).
- `test_training.py` – capability report lists every registered architecture and only marks it available with an executing backend; preflight rejects corrupt images, uncaptioned sets; external architectures produce a hand-off and never weights; `validate_only` writes the command and exports the dataset without training; kohya FLUX command includes the companion models; `verify_artifact` checks the family in the metadata.
- `test_env_probe.py` – trainer checks never block a page, a slow computer is reported as *checking* rather than *unavailable*, and a remembered result is dropped when the environment changes.
- `test_hardening.py` – Stop ends the whole trainer process tree, a second Start is refused while the first is preparing, options a trainer refuses are switched off and logged, and the API only touches media inside studio projects.
- `test_honesty_guards.py` – a modified adapter loses its *verified* provenance; a metrics file from a failed run is not verified; `verify_artifact` rejects non-LoRA tensors; one image is not a dataset; a LoRA file is never listed as a base checkpoint.
- `test_evaluation.py` – valid external vs junk artifacts, tensor inspection, analytics without provenance, render refusals, ComfyUI workflow per family, fitting/bucketing.
- `test_prompt_service.py` – prompts are built from caption clauses; whole-word hint matching; neutral contexts/views/media are chosen from what the captions do **not** contain; FLUX gets no negative prompt; the leak-check prompt has no trigger; no hard-coded style words.
- `test_model_card.py` – README / test script / prompts / workflow files are written next to the adapter, reused until regenerated, never written for junk, family-aware (`FluxPipeline`), and the generated Python compiles.
- `test_musubi_backend.py` – musubi-tuner dataset TOML (image + clip datasets, distinct caches, one-frame for MiniMax-H3), the three-step command builders per architecture (flags, fp8/block-swap by VRAM, dual-DiT Wan 2.2, guidance loss for H3, optimizer name mapping), generate commands, registry classification of Z-Image / Qwen-Image (2025 vs 2.1) / Wan sizes / MiniMax / FLUX all-in-one / nvfp4 / int8 ConvRot from synthetic headers, exact-name component patterns, rejected quantisations never offered as base, verification of musubi metadata.
- `test_dataset_service.py`, `test_vision_service.py`, `test_video_service.py`, `test_api.py`, `test_diagnostics.py`, `test_hardware_and_system.py`, `test_runtime_service.py`, `test_supervisor.py`, `test_story_agent.py` – the rest of the pipeline.

## Mutation testing

`tests/mutation/run_mutations.py` patches one guard at a time (for example
"accept a safetensors file without LoRA pairs", "skip the SHA-256 provenance
check", "let a single image through preflight", "keep the trigger in the leak
check prompt"), runs the tests that must catch it, restores the file, and
prints `KILLED` or `SURVIVED`. Exit code 1 if anything survives. Run it after
changing any of the guarded modules; `--list` prints the catalogue and `-k`
selects a subset.

Do not run it concurrently with the normal suite: it edits source files in
place (they are always restored, even on Ctrl-C).

## End-to-end on real hardware

The opt-in e2e test is what "production ready" means for the trainer: it uses
the real `lora_trainer_worker.py` subprocess, the real base checkpoint from your
model folders, the real verification/provenance path and real diffusers
inference. It restores the pipeline loader that the unit tests mock out.

For a longer, human-judged check use the studio itself: train with the
auto-tuned defaults, open *Evaluate & Test*, run *Compare base vs LoRA* on the
*Identity check* and *Leak check* prompts, then run the generated
`<name>.test_diffusers.py` for a full grid.
