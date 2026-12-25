#!/usr/bin/env python3
"""Targeted mutation testing for the honesty-critical code paths.

Each mutant flips one guard in the source (e.g. "accept a file without LoRA
pairs", "skip the SHA-256 provenance check"), runs the tests that are supposed
to catch it, restores the file, and reports whether the mutant was *killed*
(tests failed) or *survived* (tests still passed = a hole in the suite).

    venv\\Scripts\\python tests\\mutation\\run_mutations.py            # all mutants
    venv\\Scripts\\python tests\\mutation\\run_mutations.py --list     # show the catalogue
    venv\\Scripts\\python tests\\mutation\\run_mutations.py -k prov    # subset by id

Exit code is 1 when any mutant survives, so it can gate CI.  Mutants are kept
deterministic and few on purpose: every one of them corresponds to a real
regression we do not want to ship, and the whole run takes a few minutes.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable


@dataclass
class Mutant:
    id: str
    file: str
    old: str
    new: str
    tests: List[str]
    why: str


MUTANTS: List[Mutant] = [
    Mutant("train-step-cap", "app/services/training_presets.py",
           "if cap and (not items or", "if False and (not items or",
           ["tests/test_training_presets.py::test_external_trainers_get_only_the_shorter_run_length"],
           "a step cap must reach kohya and musubi, which let an epoch count override it"),
    Mutant("musubi-stale-cache", "app/services/musubi_service.py",
           "if cache_root.exists() and (not stamp.exists() or", "if False and (not stamp.exists() or",
           ["tests/test_review_fixes.py::test_changed_caption_clears_the_musubi_cache"],
           "an edited caption must not train on the embedding cached for the old one"),
    Mutant("export-during-run", "app/services/dataset_service.py",
           'if TrainingService.get_job_status(str(p_dir)).get("status") == "running":', "if False:",
           ["tests/test_review_fixes.py::test_export_is_refused_while_training_reads_the_dataset"],
           "the dataset folder must not be deleted under a running trainer"),
    Mutant("ckpt-by-free-memory", "app/services/hardware_service.py",
           'grad_ckpt = float(hw.get("free_vram_gb") or 0) < need', "grad_ckpt = False",
           ["tests/test_review_fixes.py::test_gradient_checkpointing_follows_free_memory"],
           "the faster setting needs twice the memory and may only be chosen when it is free"),
    Mutant("train-untrained-adapter", "app/services/training_service.py",
           "if trained < max(1, len(ups) // 2):", "if False:",
           ["tests/test_training_presets.py::test_an_untrained_adapter_is_rejected"],
           "an adapter whose up matrices are still zero was never trained"),
    # ---- evaluation_service: artifact truth / provenance
    Mutant("eval-pairs-threshold", "app/services/evaluation_service.py",
           'if pairs < 4:\n            return {"verified": False, "reason": "Artifact lacks LoRA adapter tensor pairs (not a LoRA)."}',
           'if pairs < 0:\n            return {"verified": False, "reason": "Artifact lacks LoRA adapter tensor pairs (not a LoRA)."}',
           ["tests/test_honesty_guards.py::test_large_safetensors_without_lora_pairs_is_not_a_lora"],
           "a checkpoint fragment without LoRA pairs must never be listed as a usable LoRA"),
    Mutant("eval-size-threshold", "app/services/evaluation_service.py",
           'if stat.st_size < 64 * 1024:', 'if stat.st_size < 0:',
           ["tests/test_honesty_guards.py::test_tiny_but_valid_safetensors_is_rejected_as_stub"],
           "tiny stub files must be rejected"),
    Mutant("eval-provenance-sha", "app/services/evaluation_service.py",
           'if data.get("output_sha256") and cls._sha256(model_file) != data["output_sha256"]:',
           'if False:',
           ["tests/test_diagnostics.py", "tests/test_evaluation.py::test_analytics_without_provenance_reports_no_telemetry", "tests/test_honesty_guards.py::test_modified_artifact_loses_verified_provenance"],
           "a modified/replaced adapter must lose its 'trained here' status"),
    Mutant("eval-provenance-flag", "app/services/evaluation_service.py",
           'if data.get("verified") is not True or data.get("exit_code") not in (0, None):',
           'if False:',
           ["tests/test_honesty_guards.py::test_failed_run_provenance_is_not_verified"],
           "a metrics file from a failed run must not count as verified"),
    Mutant("eval-render-requires-verified", "app/services/evaluation_service.py",
           'if not lora_truth["verified"]:\n                raise ValueError(f"Selected LoRA is not usable: {lora_truth.get(\'reason\')}")',
           'if False:\n                raise ValueError("unreachable")',
           ["tests/test_evaluation.py::test_render_refuses_missing_or_invalid_lora"],
           "the test bench must refuse to load a non-LoRA"),
    # ---- training_service: verification of the trainer output
    Mutant("train-verify-pairs", "app/services/training_service.py",
           'if pairs < 4:\n            raise RuntimeError("Output lacks LoRA tensor pairs.")',
           'if pairs < 0:\n            raise RuntimeError("Output lacks LoRA tensor pairs.")',
           ["tests/test_honesty_guards.py::test_verify_artifact_rejects_non_lora"],
           "verify_artifact must reject outputs without LoRA pairs"),
    Mutant("train-verify-family", "app/services/training_service.py",
           'if expect and arch and not any(e in arch for e in expect):',
           'if False:',
           ["tests/test_training.py::test_verify_artifact_checks_family"],
           "an SDXL file must not be accepted as an SD1.5 LoRA"),
    Mutant("train-min-images", "app/services/training_service.py",
           'if dataset["total_count"] < 2:', 'if dataset["total_count"] < 1:',
           ["tests/test_honesty_guards.py::test_single_image_dataset_is_rejected"],
           "training needs at least two images"),
    Mutant("train-uncaptioned", "app/services/training_service.py",
           'if dataset["captioned_count"] < dataset["total_count"]:', 'if False:',
           ["tests/test_training.py::test_start_training_rejects_uncaptioned_dataset"],
           "uncaptioned images must block training"),
    Mutant("train-external-no-weights", "app/services/training_service.py",
           '"trainer_supported": bool(backend and backend["backend"] in EXECUTING_BACKENDS),',
           '"trainer_supported": True,',
           ["tests/test_training.py::test_external_architecture_produces_handoff_not_weights"],
           "hand-off manifests must say the trainer was NOT executed"),
    Mutant("train-stop-tree", "app/services/training_service.py",
           'tree = root.children(recursive=True) + [root]', 'tree = [root]',
           ["tests/test_hardening.py::test_stop_ends_the_whole_process_tree"],
           "Stop must end the trainer behind accelerate launch, not only the launcher"),
    # ---- dataset_service
    Mutant("dataset-trigger-prepend", "app/services/dataset_service.py",
           'if ensure_trigger and trigger and trigger.lower() not in caption.lower():\n                caption = f"{trigger}, {caption}"',
           'if False:\n                caption = caption',
           ["tests/test_dataset_service.py"],
           "exported captions must contain the trigger token"),
    Mutant("dataset-unreadable-image", "app/services/dataset_service.py",
           'raise ValueError(f"Unreadable reference image \'{src_img.name}\': {exc}") from exc\n            caption = f["caption"].strip()',
           'continue\n            caption = f["caption"].strip()',
           ["tests/test_dataset_service.py"],
           "a corrupt image must abort the export, not be skipped silently"),
    Mutant("dataset-bucket-area", "app/services/dataset_service.py",
           'if bw * bh <= area * 1.02:\n                    candidates.append', 'if True:\n                    candidates.append',
           ["tests/test_evaluation.py::test_aspect_ratio_preservation_and_fitting", "tests/test_dataset_service.py"],
           "buckets must not exceed the training area"),
    # ---- vision_service: no invented captions
    Mutant("vision-empty-caption", "app/services/vision_service.py",
           'if len(caption.split()) < 3:', 'if False:',
           ["tests/test_vision_service.py::test_generate_caption_rejects_empty_model_answer"],
           "an empty model answer must not be saved as a caption"),
    Mutant("vision-trigger-first", "app/services/vision_service.py",
           'if not text.lower().startswith(trigger_token.lower()):\n                text = f"{trigger_token}, {text}" if text else trigger_token',
           'if False:\n                text = text',
           ["tests/test_vision_service.py"],
           "captions must start with the trigger token"),
    # ---- prompt_service / model card
    Mutant("prompt-no-trigger-control", "app/services/prompt_service.py",
           'cls._join(d0, d1, ctx_ds, style) or "a simple scene", 1.0, "dataset"),',
           'cls._join(trigger, d0, d1, ctx_ds, style) or "a simple scene", 1.0, "dataset"),',
           ["tests/test_prompt_service.py::test_build_prompts_uses_dataset_vocabulary_and_family_defaults"],
           "the leak-check prompt must not contain the trigger"),
    Mutant("prompt-flux-negative", "app/services/prompt_service.py",
           '"flux": {"cfg": 3.5, "steps": 20, "negative": None,', '"flux": {"cfg": 3.5, "steps": 20, "negative": _SD_NEG,',
           ["tests/test_prompt_service.py::test_build_prompts_flux_has_no_negative_prompt"],
           "FLUX prompts must not carry an SD negative prompt"),
    Mutant("card-unusable", "app/services/evaluation_service.py",
           'if not truth["verified"]:\n            return {"success": False, "error": f"\'{model_file.name}\' is not a usable LoRA: {truth.get(\'reason\')}"}',
           'if False:\n            return {"success": False, "error": "unreachable"}',
           ["tests/test_model_card.py::test_model_card_refuses_unusable_file"],
           "no model card for junk files"),
    # ---- trainer worker helpers
    Mutant("worker-alpha", "app/services/lora_trainer_worker.py",
           'out[f"{kohya_base}.alpha"] = torch.tensor(float(alpha), dtype=torch.float32)',
           'out[f"{kohya_base}.alpha"] = torch.tensor(1.0, dtype=torch.float32)',
           ["tests/test_trainer_worker.py::test_peft_to_kohya_key_conversion"],
           "alpha must be stored so loaders scale the adapter correctly"),
    Mutant("worker-shuffle-keeps-trigger", "app/services/lora_trainer_worker.py",
           'head, tail = parts[0], parts[1:]\n    random.shuffle(tail)\n    return ", ".join([head] + tail)',
           'random.shuffle(parts)\n    return ", ".join(parts)',
           ["tests/test_trainer_worker.py::test_shuffle_caption_keeps_first_token"],
           "tag shuffling must keep the trigger first"),
    # ---- model_registry
    Mutant("registry-lora-not-checkpoint", "app/services/model_registry.py",
           'if info["is_lora"] or info["kind"] in ("vae", "text_encoder"):\n                        continue',
           'if info["kind"] in ("vae", "text_encoder"):\n                        continue',
           ["tests/test_honesty_guards.py::test_registry_never_lists_a_lora_as_base_checkpoint"],
           "a LoRA file must never be offered as a base checkpoint"),
]


def run(mutant: Mutant) -> tuple[bool, float, str]:
    path = ROOT / mutant.file
    original = path.read_text(encoding="utf-8")
    if mutant.old not in original:
        return False, 0.0, "PATTERN NOT FOUND (source changed?)"
    t0 = time.time()
    try:
        path.write_text(original.replace(mutant.old, mutant.new, 1), encoding="utf-8")
        proc = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *mutant.tests], cwd=str(ROOT), capture_output=True, text=True, timeout=900)
        killed = proc.returncode != 0
        tail = (proc.stdout.strip().splitlines() or [""])[-1]
        return killed, time.time() - t0, tail
    finally:
        path.write_text(original, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("-k", default="", help="only mutants whose id contains this text")
    args = ap.parse_args()
    selected = [m for m in MUTANTS if args.k in m.id]
    if args.list:
        for m in selected:
            print(f"{m.id:32s} {m.file:44s} {m.why}")
        return 0
    survived = []
    print(f"Running {len(selected)} mutants with {PY}\n")
    for m in selected:
        killed, secs, tail = run(m)
        status = "KILLED " if killed else "SURVIVED"
        print(f"[{status}] {m.id:32s} {secs:5.1f}s  {tail}")
        if not killed:
            survived.append(m)
    print()
    if survived:
        print(f"{len(survived)} mutant(s) survived - the test suite does not protect against:")
        for m in survived:
            print(f"  - {m.id}: {m.why}")
        return 1
    print(f"All {len(selected)} mutants killed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
