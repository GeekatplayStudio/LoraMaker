"""Model card, usage snippets and ready-to-run test code for every LoRA.

For each ``Training/output/<name>.safetensors`` the studio can write:

* ``<name>.README.md``            – human-readable card: what it is, how to load it in
                                    ComfyUI / A1111-Forge / diffusers, recommended
                                    strength and sampler settings, test prompts built from
                                    the dataset, training details and provenance.
* ``<name>.test_diffusers.py``    – standalone script that renders base-vs-LoRA grids
                                    with fixed seeds (SD 1.x/2.x/SDXL/FLUX/SD3).
* ``<name>.comfyui_test.json``    – API-format ComfyUI workflow using the adapter.
* ``<name>.prompts.json``         – the suggested prompts and inference defaults.

Everything is derived from real files: safetensors metadata, the ``.metrics.json``
provenance (when the LoRA was trained here) and the project's captions.  Nothing
is invented when a value is unknown; the card then says "not recorded".
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.architectures import ARCHITECTURE_BY_ID
from app.services.prompt_service import PromptService

FAMILY_LABEL = {"sd15": "Stable Diffusion 1.x", "sd2": "Stable Diffusion 2.x", "sdxl": "Stable Diffusion XL", "sd3": "Stable Diffusion 3.x", "flux": "FLUX.1", "flux2": "FLUX.2",
                "zimage": "Z-Image", "qwen_image": "Qwen-Image", "wan": "Wan 2.x video", "minimax_h3": "MiniMax-H3 (Hailuo 3)", "hunyuan_video": "HunyuanVideo", "ltx2": "LTX-2 video",
                "dit": "Diffusion transformer", "video": "Video diffusion"}
DIFFUSERS_PIPE = {"sd15": "StableDiffusionPipeline", "sd2": "StableDiffusionPipeline", "sdxl": "StableDiffusionXLPipeline", "flux": "FluxPipeline", "sd3": "StableDiffusion3Pipeline",
                  "zimage": "ZImagePipeline", "qwen_image": "QwenImagePipeline", "wan": "WanPipeline", "hunyuan_video": "HunyuanVideoPipeline"}
VIDEO_PIPES = {"wan", "hunyuan_video"}
DIFFUSERS_HUB_DEFAULT = {"sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5", "sd2": "stabilityai/stable-diffusion-2-1", "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
                         "flux": "black-forest-labs/FLUX.1-dev", "sd3": "stabilityai/stable-diffusion-3.5-medium", "zimage": "Tongyi-MAI/Z-Image-Turbo", "qwen_image": "Qwen/Qwen-Image",
                         "wan": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "hunyuan_video": "hunyuanvideo-community/HunyuanVideo"}


class ModelCardService:
    # ------------------------------------------------------------------ helpers
    @staticmethod
    def card_paths(model_file: Path) -> Dict[str, Path]:
        stem = model_file.with_suffix("")
        return {"readme": Path(str(stem) + ".README.md"), "test_script": Path(str(stem) + ".test_diffusers.py"),
                "comfyui_workflow": Path(str(stem) + ".comfyui_test.json"), "prompts": Path(str(stem) + ".prompts.json")}

    @staticmethod
    def _fmt(v: Any, default: str = "not recorded") -> str:
        if v is None or v == "":
            return default
        if isinstance(v, float):
            return f"{v:.6g}"
        return str(v)

    # ------------------------------------------------------------------ snippets
    @classmethod
    def usage_snippets(cls, lora_name: str, family: str, trigger: str, base_name: str, example_prompt: str, scale: float, inf: Dict[str, Any]) -> Dict[str, str]:
        stem = Path(lora_name).stem
        pipe_cls = DIFFUSERS_PIPE.get(family)
        hub = DIFFUSERS_HUB_DEFAULT.get(family, "")
        neg = inf.get("negative")
        a1111 = (f"Positive prompt:\n{example_prompt} <lora:{stem}:{scale}>\n"
                 + (f"Negative prompt:\n{neg}\n" if neg else "")
                 + f"Sampler: {inf.get('sampler')}  Steps: {inf.get('steps')}  CFG: {inf.get('cfg')}\n"
                 f"Copy {lora_name} into <A1111 or Forge>/models/Lora/ and pick it from the LoRA tab (or type the tag above).")
        comfy = (f"1. Copy {lora_name} to <ComfyUI>/models/loras/ (the Deploy button does this).\n"
                 f"2. Load {stem}.comfyui_test.json (drag it onto the canvas or use the API).\n"
                 + ("3. Nodes: CheckpointLoaderSimple -> LoraLoader (strength_model/strength_clip = " + str(scale) + ") -> CLIPTextEncode -> KSampler.\n" if family in ("sd15", "sd2", "sdxl")
                    else "3. Nodes: UNETLoader + DualCLIPLoader + VAELoader -> LoraLoaderModelOnly (strength " + str(scale) + ") -> FluxGuidance -> KSampler.\n" if family == "flux"
                    else "3. Load the base model with its own loader nodes, insert LoraLoaderModelOnly (strength " + str(scale) + ") between the model loader and the sampler.\n")
                 + f"4. Prompt must start with the trigger token: {trigger}")
        if pipe_cls:
            if family in ("sd15", "sd2", "sdxl"):
                load = (f"pipe = {pipe_cls}.from_single_file(BASE, torch_dtype=torch.float16)  # BASE = path to {base_name or 'your base .safetensors'}\n"
                        f"# or: pipe = {pipe_cls}.from_pretrained(\"{hub}\", torch_dtype=torch.float16)")
            else:
                load = f"pipe = {pipe_cls}.from_pretrained(\"{hub}\", torch_dtype=torch.bfloat16)  # base weights from the HuggingFace Hub (or a local diffusers folder)"
            neg_kw = f"negative_prompt=\"{neg}\", " if neg else ""
            if family in VIDEO_PIPES:
                tail = (f"video = pipe(\"{example_prompt}\", {neg_kw}num_frames=33, num_inference_steps={inf.get('steps')}, guidance_scale={inf.get('cfg')},\n"
                        f"             generator=torch.Generator(\"cpu\").manual_seed(42)).frames[0]\nfrom diffusers.utils import export_to_video\nexport_to_video(video, \"{stem}_test.mp4\", fps=16)")
            else:
                tail = (f"image = pipe(\"{example_prompt}\", {neg_kw}num_inference_steps={inf.get('steps')}, guidance_scale={inf.get('cfg')},\n"
                        f"             generator=torch.Generator(\"cpu\").manual_seed(42)).images[0]\nimage.save(\"{stem}_test.png\")")
            note = ("# musubi-tuner LoRA keys (lora_unet_*) load in diffusers >= 0.36; for Z-Image use the *_comfy.safetensors copy if the raw file is rejected.\n" if family in ("zimage", "qwen_image", "wan", "hunyuan_video") else "")
            diffusers = (f"import torch\nfrom diffusers import {pipe_cls}\n\n{note}"
                         f"{load}\npipe.to(\"cuda\")\n"
                         f"pipe.load_lora_weights(r\"<path to>/{lora_name}\", adapter_name=\"{stem}\")\n"
                         f"pipe.set_adapters([\"{stem}\"], adapter_weights=[{scale}])  # LoRA strength; do not also pass cross_attention_kwargs scale\n\n"
                         f"{tail}")
        else:
            diffusers = (f"# {FAMILY_LABEL.get(family, family)} adapters are loaded by their own pipelines (e.g. WanPipeline / LTXPipeline / QwenImagePipeline in diffusers):\n"
                         f"# pipe.load_lora_weights(r\"<path to>/{lora_name}\"); pipe.set_adapters([...], adapter_weights=[{scale}])\n"
                         f"# Prompt must start with: {trigger}")
        return {"comfyui": comfy, "a1111_forge": a1111, "diffusers": diffusers}

    # ------------------------------------------------------------------ test script
    @classmethod
    def test_script(cls, lora_name: str, family: str, base_path: str, prompts: List[Dict[str, Any]], inf: Dict[str, Any], scale: float) -> str:
        pipe_cls = DIFFUSERS_PIPE.get(family, "StableDiffusionXLPipeline")
        hub = DIFFUSERS_HUB_DEFAULT.get(family, "stabilityai/stable-diffusion-xl-base-1.0")
        single_file = family in ("sd15", "sd2", "sdxl")
        is_video = family in VIDEO_PIPES
        if is_video:
            base_path = ""  # video pipelines load from a diffusers folder / hub id, never from the single-file training weights
        prompt_lines = ",\n".join(f"    ({json.dumps(p['positive'])}, {json.dumps(p.get('negative') or '')}, {p.get('recommended_lora_scale', scale)})" for p in prompts[:6])
        base_default = json.dumps(base_path or hub)
        return f'''#!/usr/bin/env python3
"""Base-vs-LoRA test render for {lora_name} ({FAMILY_LABEL.get(family, family)}).

Generated by Geekatplay LoRA Maker.  Renders every test prompt twice with the same seed:
once on the untouched base model and once with the LoRA at its recommended strength,
and saves side-by-side PNGs.  Run inside the studio's virtual environment:

    python "{Path(lora_name).stem}.test_diffusers.py" --lora "<path to {lora_name}>" [--base <checkpoint or hub id>] [--scale {scale}] [--seed 42]
"""
import argparse
from pathlib import Path

import torch
from diffusers import {pipe_cls}
from PIL import Image

PROMPTS = [
{prompt_lines}
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True, help="path to {lora_name}")
    ap.add_argument("--base", default={base_default}, help="{'single-file checkpoint or diffusers folder' if single_file else 'diffusers folder or HuggingFace repo id'}")
    ap.add_argument("--scale", type=float, default={scale})
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default={inf.get('steps', 28)})
    ap.add_argument("--guidance", type=float, default={inf.get('cfg', 6.0)})
    ap.add_argument("--out", default="test_renders")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    base = Path(args.base)
    if base.is_file():
        pipe = {pipe_cls}.from_single_file(str(base), torch_dtype=dtype)
    else:
        pipe = {pipe_cls}.from_pretrained(str(args.base), torch_dtype=dtype)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    for i, (positive, negative, rec_scale) in enumerate(PROMPTS):
        strength = args.scale if args.scale > 0 else rec_scale
        kw = dict(num_inference_steps=args.steps, guidance_scale=args.guidance)
        if negative:
            kw["negative_prompt"] = negative
        gen = torch.Generator("cpu").manual_seed(args.seed)
        pipe.unload_lora_weights()
        base_out = pipe(positive, generator=gen, **kw)
        base_img = base_out.images[0] if hasattr(base_out, "images") else base_out.frames[0][0]
        pipe.load_lora_weights(args.lora, adapter_name="test_lora")
        pipe.set_adapters(["test_lora"], adapter_weights=[strength])
        gen = torch.Generator("cpu").manual_seed(args.seed)
        lora_out = pipe(positive, generator=gen, **kw)
        lora_img = lora_out.images[0] if hasattr(lora_out, "images") else lora_out.frames[0][0]
        if not isinstance(base_img, Image.Image):
            base_img = Image.fromarray(base_img); lora_img = Image.fromarray(lora_img)
        w, h = base_img.size
        grid = Image.new("RGB", (w * 2, h))
        grid.paste(base_img, (0, 0)); grid.paste(lora_img, (w, 0))
        path = out / f"{{i:02d}}_base_vs_lora_{{strength:.2f}}.png"
        grid.save(path)
        print(f"[{{i + 1}}/{{len(PROMPTS)}}] {{path}}  <- left: base model, right: LoRA @ {{strength}}  prompt: {{positive[:80]}}")
    print("Done. Judge by eye: the subject/style should appear only on the right, and the prompt should still be followed.")

if __name__ == "__main__":
    main()
'''

    # ------------------------------------------------------------------ card
    @classmethod
    def build_card(cls, project_dir: str, model_file: Path, truth: Dict[str, Any], workflow: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Assemble the card content (dict) without writing anything."""
        from app.services.dataset_service import DatasetService

        meta = DatasetService.load_project_meta(project_dir) or {}
        data = truth.get("data", {})
        family = truth.get("family") or data.get("family") or "unknown"
        arch_id = truth.get("arch_id")
        spec = ARCHITECTURE_BY_ID.get(arch_id) if arch_id else None
        trigger = data.get("trigger_token") or meta.get("trigger_token") or "subject"
        captions = PromptService.read_captions(project_dir)
        suggestions = PromptService.build_prompts({**meta, "trigger_token": trigger}, captions, family)
        inf = suggestions["inference_defaults"]
        lo, hi = inf["recommended_scale_range"]
        scale = round((lo + hi) / 2, 2)
        base_ckpt = data.get("base_checkpoint") or ""
        base_name = Path(base_ckpt).name if base_ckpt else ""
        example = suggestions["prompts"][0]["positive"]
        snippets = cls.usage_snippets(model_file.name, family, trigger, base_name, example, scale, inf)
        verified = truth.get("provenance") == "verified"
        history = data.get("loss_history") or []
        initial, final = data.get("initial_loss"), data.get("final_loss")
        reduction = round((1 - final / max(initial, 1e-6)) * 100, 1) if (initial is not None and final is not None) else None
        manifest = {}
        try:
            mf = Path(project_dir) / "Training" / "dataset_manifest.json"
            if mf.is_file():
                manifest = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

        rows = [
            ("Architecture", spec["name"] if spec else FAMILY_LABEL.get(family, family)),
            ("Base checkpoint", base_name or "not recorded (external file)"),
            ("Trainer", data.get("training_engine") or "not recorded"),
            ("Provenance", "verified: trained by this studio, SHA-256 matches its .metrics.json" if verified else "metadata only: file was not produced by a verified run in this project"),
            ("LoRA rank / alpha", f"{cls._fmt(data.get('lora_rank'))} / {cls._fmt(data.get('lora_alpha'))}"),
            ("Learning rate", cls._fmt(data.get("learning_rate"))),
            ("Optimizer steps", cls._fmt(data.get("total_steps"))),
            ("Epochs", cls._fmt(data.get("epochs"))),
            ("Training images x repeats", f"{cls._fmt(data.get('dataset_images'))} x {cls._fmt(data.get('repeats'))}"),
            ("Resolution", cls._fmt(data.get("resolution"))),
            ("Loss (first -> last)", f"{cls._fmt(initial)} -> {cls._fmt(final)}" + (f" ({reduction}% lower)" if reduction is not None else "")),
            ("Duration", f"{cls._fmt(data.get('duration_seconds'))} s"),
            ("Output SHA-256", cls._fmt(data.get("output_sha256"))),
            ("Adapter modules", cls._fmt(truth.get("adapter_pairs"))),
        ]
        lines: List[str] = [
            f"# {model_file.stem}",
            "",
            f"LoRA adapter for **{spec['name'] if spec else FAMILY_LABEL.get(family, family)}** trained on the project **{meta.get('project_name', Path(project_dir).name)}** "
            f"({meta.get('subject_type', 'subject')}: {meta.get('character_name', trigger)}). Generated {time.strftime('%Y-%m-%d %H:%M')} by Geekatplay LoRA Maker.",
            "",
            "## Quick start",
            "",
            f"- **Trigger token:** `{trigger}` — put it first in every prompt.",
            f"- **Strength:** start at **{scale}** (useful range {lo}–{hi}). Below {lo} the effect fades; above 1.0 the base model's prompt following degrades.",
            f"- **Sampler / steps / guidance:** {inf.get('sampler')} · {inf.get('steps')} steps · guidance {inf.get('cfg')}" + (f" · negative prompt: `{inf.get('negative')}`" if inf.get("negative") else " · this model family uses no negative prompt"),
            f"- **File:** `{model_file.name}` (Kohya key format: loads in ComfyUI, A1111, Forge, InvokeAI and diffusers).",
            "",
            "### ComfyUI",
            "",
            "```text",
            snippets["comfyui"],
            "```",
            "",
            "### Automatic1111 / Forge",
            "",
            "```text",
            snippets["a1111_forge"],
            "```",
            "",
            "### diffusers (Python)",
            "",
            "```python",
            snippets["diffusers"],
            "```",
            "",
            f"A runnable version of this (base vs LoRA grids for every test prompt, fixed seed) is next to the adapter: `{model_file.stem}.test_diffusers.py`.",
            "",
            "## Test prompts (built from this dataset's captions)",
            "",
            "| Purpose | Prompt | Strength | Source |",
            "| --- | --- | --- | --- |",
        ]
        for p in suggestions["prompts"]:
            lines.append(f"| {p['category']} | `{p['positive']}` | {p['recommended_lora_scale']} | {p['source']} |")
        lines += [
            "",
            "What to look for: the subject/style should appear only when the LoRA is on (compare strength 0 vs the recommended value on the same seed); "
            "the *new context* and *new view* prompts should still be obeyed; the *leak check* prompt should **not** show the subject.",
            "",
            "## Prompting notes",
            "",
            f"- Words the captions use most: {', '.join(suggestions['caption_keywords'][:10]) or 'n/a'}.",
            f"- Descriptors seen in captions: {'; '.join(suggestions['dataset_descriptors'][:5]) or 'n/a'}.",
            f"- Settings seen in captions: {'; '.join(suggestions['dataset_contexts'][:4]) or 'n/a'}.",
            "- Reusing caption vocabulary gives the strongest, most faithful results; new vocabulary tests generalisation.",
            "",
            "## Training details",
            "",
            "| Field | Value |",
            "| --- | --- |",
            *[f"| {k} | {v} |" for k, v in rows],
            "",
            "## Dataset",
            "",
            f"- Images: {manifest.get('total_images', len(captions) or 'not recorded')} · buckets: {', '.join(f'{k} x{v}' for k, v in (manifest.get('buckets') or {}).items()) or 'not recorded'} · fitting: {manifest.get('framing_mode', 'not recorded')}",
            f"- Example caption: `{captions[0][:220]}`" if captions else "- Captions: none found in Keyframes_Out",
            "",
            "## Troubleshooting",
            "",
            "- **Too weak / subject not recognisable:** raise strength to 1.0; if still weak the run was too short (more epochs/repeats) or the learning rate too low.",
            "- **Everything looks like the training frames, prompt ignored:** over-trained; lower strength (0.5–0.7), use an earlier epoch checkpoint, or retrain with fewer steps / caption dropout.",
            "- **Subject appears without the trigger:** captions were too uniform; add varied backgrounds and caption the differences, or train with caption dropout.",
            "- **Wrong base:** this adapter only works with the architecture listed above; loading it on another family silently does nothing or errors.",
            "",
            "## Licence",
            "",
            "The adapter inherits the licence of the base model it was trained on and of your training images. Check both before distributing.",
        ]
        return {"markdown": "\n".join(lines), "snippets": snippets, "prompts": suggestions, "family": family, "trigger_token": trigger,
                "recommended_scale": scale, "inference_defaults": inf, "base_checkpoint": base_ckpt, "verified": verified,
                "test_script": cls.test_script(model_file.name, family, base_ckpt, suggestions["prompts"], inf, scale), "workflow": workflow}

    @classmethod
    def write_card(cls, project_dir: str, model_file: Path, truth: Dict[str, Any], workflow: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        card = cls.build_card(project_dir, model_file, truth, workflow)
        paths = cls.card_paths(model_file)
        paths["readme"].write_text(card["markdown"], encoding="utf-8")
        paths["test_script"].write_text(card["test_script"], encoding="utf-8")
        paths["prompts"].write_text(json.dumps({k: card["prompts"][k] for k in card["prompts"]}, indent=2), encoding="utf-8")
        if workflow:
            paths["comfyui_workflow"].write_text(json.dumps(workflow, indent=2), encoding="utf-8")
        card["files"] = {k: str(v.resolve()) for k, v in paths.items() if v.exists()}
        return card

    @classmethod
    def read_card(cls, model_file: Path) -> Optional[str]:
        p = cls.card_paths(model_file)["readme"]
        return p.read_text(encoding="utf-8") if p.is_file() else None
