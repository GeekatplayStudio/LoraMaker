"""Test-prompt suggestions built from the project's own captions.

Nothing here assumes a subject or a visual style.  Every phrase in a suggested
prompt comes from one of three places, and each prompt says which:

* ``dataset``  – clauses lifted verbatim from the captions of the images that
  were trained on (descriptors, settings, lighting, views, actions);
* ``neutral``  – a small, style-free list of contexts / views / media used only
  to test generalisation, and only those that do *not* already occur in the
  captions;
* ``project``  – the trigger token and the user's own style notes.

Inference settings (guidance, steps, negative prompt) follow the model family
the LoRA targets: negative prompts only exist for the SD 1.x / 2.x / SDXL
CFG pipelines, FLUX uses distilled guidance, etc.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# --------------------------------------------------------------------------- neutral vocab
NEUTRAL_CONTEXTS: Sequence[str] = (
    "on a plain neutral background",
    "outdoors in daylight",
    "indoors with soft window light",
    "at night with city lights in the background",
    "in a forest",
    "on a beach",
    "in a snowy landscape",
    "in a kitchen",
)
NEUTRAL_VIEWS: Sequence[str] = (
    "front view",
    "three-quarter view",
    "profile view",
    "seen from behind",
    "full body shot",
    "close-up",
    "wide shot",
    "seen from above",
)
NEUTRAL_MEDIA: Sequence[str] = (
    "photograph",
    "oil painting",
    "pencil sketch",
    "watercolor painting",
    "3d render",
    "flat vector illustration",
    "ink drawing",
    "pixel art",
)


def _hint_re(*phrases: str) -> "re.Pattern[str]":
    """Whole-word matcher: 'light' must not match 'slightly', 'cel' must not match 'celebrate'."""
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in phrases) + r")(?![a-z0-9])")


_CONTEXT_RE = _hint_re("background", "backdrop", "in a", "in an", "in the", "on a", "on the", "at a", "at the", "inside", "outdoors", "outdoor", "indoors", "indoor",
                       "street", "room", "landscape", "scene", "setting", "sky", "wall", "floor", "field", "forest", "city", "beach", "water", "table", "desk")
_LIGHT_RE = _hint_re("lighting", "lit", "backlit", "backlight", "rim light", "soft light", "hard light", "natural light", "warm light", "cool light", "dramatic light",
                     "studio light", "light from", "glow", "glowing", "shadows", "sunset", "sunrise", "sunlight", "neon", "overcast", "golden hour", "high contrast")
_VIEW_RE = _hint_re("close-up", "close up", "wide shot", "medium shot", "full body", "full-body", "portrait", "profile", "three-quarter", "3/4", "from above", "from below",
                    "from behind", "front view", "side view", "angle", "framing", "headshot", "bust shot", "cowboy shot", "facing forward", "facing the camera", "looking at the camera")
_MEDIA_RE = _hint_re("photo", "photograph", "painting", "render", "3d", "illustration", "anime", "manga", "sketch", "drawing", "cartoon", "animation", "animated", "cel",
                     "pixel", "watercolor", "oil", "ink", "vector", "comic", "digital art", "concept art", "film still", "screenshot")
_ACTION_RE = re.compile(r"\b(\w+ing)\b")
_LEAD_RE = re.compile(r"^(?:(?:in|on|at|with|and|is|are|as|of|inside|from|under|over|near|by)\s+(?:a|an|the)?\s*|(?:a|an|the)\s+)+")
_DANGLING = {"a", "an", "the", "with", "and", "of", "in", "on", "at", "to", "by", "for", "or", "is", "are", "as", "from"}
_STOP = {"the", "a", "an", "and", "with", "of", "in", "on", "is", "are", "to", "at", "his", "her", "its", "their", "this", "that", "from", "as", "by", "for", "it", "there",
         "into", "over", "very", "while", "has", "have", "which", "who", "what", "where", "some", "one", "two", "three"}

# Family-aware inference defaults.  ``negative`` is None where the pipeline has no CFG negative prompt.
_SD_NEG = "blurry, low quality, deformed, distorted, watermark, text, extra limbs, bad anatomy, jpeg artifacts"
FAMILY_INFERENCE: Dict[str, Dict[str, Any]] = {
    "sd15": {"cfg": 7.0, "steps": 28, "negative": _SD_NEG, "sampler": "DPM++ 2M Karras", "scale": (0.7, 1.0)},
    "sd2": {"cfg": 7.0, "steps": 28, "negative": _SD_NEG, "sampler": "DPM++ 2M Karras", "scale": (0.7, 1.0)},
    "sdxl": {"cfg": 6.0, "steps": 28, "negative": _SD_NEG, "sampler": "DPM++ 2M Karras", "scale": (0.7, 1.0)},
    "sd3": {"cfg": 4.5, "steps": 28, "negative": "", "sampler": "Euler (flow)", "scale": (0.7, 1.0)},
    "flux": {"cfg": 3.5, "steps": 20, "negative": None, "sampler": "Euler simple", "scale": (0.8, 1.0)},
    "dit": {"cfg": 4.0, "steps": 30, "negative": None, "sampler": "Euler (flow)", "scale": (0.8, 1.0)},
    "video": {"cfg": 5.0, "steps": 30, "negative": None, "sampler": "UniPC (flow)", "scale": (0.8, 1.0)},
    "zimage": {"cfg": 4.0, "steps": 28, "negative": "", "sampler": "Euler (flow, shift 2)", "scale": (0.8, 1.0)},
    "qwen_image": {"cfg": 4.0, "steps": 25, "negative": " ", "sampler": "Euler (flow, shift 2.2)", "scale": (0.8, 1.0)},
    "wan": {"cfg": 5.0, "steps": 20, "negative": "", "sampler": "UniPC / Euler (flow shift 3-5)", "scale": (0.8, 1.0)},
    "minimax_h3": {"cfg": 5.0, "steps": 30, "negative": None, "sampler": "Euler (flow)", "scale": (0.8, 1.0)},
    "hunyuan_video": {"cfg": 6.0, "steps": 20, "negative": None, "sampler": "Euler (flow shift 7)", "scale": (0.8, 1.0)},
    "ltx2": {"cfg": 3.0, "steps": 25, "negative": None, "sampler": "Euler (flow)", "scale": (0.8, 1.0)},
    "flux2": {"cfg": 3.5, "steps": 20, "negative": None, "sampler": "Euler simple", "scale": (0.8, 1.0)},
}


class PromptService:
    # ------------------------------------------------------------------ captions
    @staticmethod
    def read_captions(project_dir: str, limit: int = 200) -> List[str]:
        out: List[str] = []
        kf = Path(project_dir) / "Keyframes_Out"
        if not kf.is_dir():
            return out
        for txt in sorted(kf.glob("*.txt"))[:limit]:
            try:
                cap = txt.read_text(encoding="utf-8", errors="replace").strip()
            except Exception:
                continue
            if cap:
                out.append(cap)
        return out

    @staticmethod
    def strip_trigger(caption: str, trigger: str) -> str:
        text = caption.strip()
        if trigger:
            text = re.sub(re.escape(trigger), " ", text, flags=re.I)
        text = re.sub(r"\s+", " ", text).strip(" ,.;:-")
        return text

    @staticmethod
    def norm_clause(text: str) -> str:
        """Comparison key: lower-case, leading connectors removed ('in a', 'with', 'and', 'is' ...)."""
        t = re.sub(r"\s+", " ", (text or "").lower()).strip(" ,.;:-\"'")
        t = _LEAD_RE.sub("", t)
        return t.strip()

    @classmethod
    def split_clauses(cls, text: str) -> List[str]:
        """Split a caption on punctuation into short clauses; drop dangling fragments ('with a', 'and the')."""
        out = []
        for part in re.split(r"[,.;:]\s*", text):
            part = re.sub(r"\s+", " ", part).strip(" -\"'")
            words = part.lower().split()
            if not (2 <= len(words) <= 14):
                continue
            if words[-1] in _DANGLING or not cls.norm_clause(part):
                continue
            out.append(part.lower())
        return out

    @classmethod
    def analyze_captions(cls, captions: Sequence[str], trigger: str, style: str = "") -> Dict[str, Any]:
        """Bucket caption clauses by what they describe.  Everything returned is dataset vocabulary."""
        style_norms = {cls.norm_clause(c) for c in cls.split_clauses(style.lower())} if style else set()
        descriptors: Counter = Counter()
        contexts: Counter = Counter()
        lighting: Counter = Counter()
        views: Counter = Counter()
        actions: Counter = Counter()
        media: Counter = Counter()
        words: Counter = Counter()
        cleaned: List[str] = []
        for cap in captions:
            body = cls.strip_trigger(cap, trigger)
            if not body:
                continue
            cleaned.append(body)
            clauses = cls.split_clauses(body)
            for i, cl in enumerate(clauses):
                n = cls.norm_clause(cl)
                if any(n == sn or sn in n for sn in style_norms):
                    continue  # the user's style notes are added once, separately
                if _MEDIA_RE.search(cl):
                    media[cl] += 1
                if _LIGHT_RE.search(cl):
                    lighting[cl] += 1
                elif _VIEW_RE.search(cl):
                    views[cl] += 1
                elif _CONTEXT_RE.search(cl):
                    contexts[cl] += 1
                elif _ACTION_RE.search(cl) and i > 0:
                    actions[cl] += 1
                elif i < 3:
                    descriptors[cl] += 1
            for w in set(re.findall(r"[a-zA-Z][a-zA-Z\-]{3,}", body.lower())):
                if w not in _STOP and w != trigger.lower():
                    words[w] += 1
        # neutral picks are checked against the captions AND the user's style notes, so a style like
        # "product photograph" never gets "photograph" suggested as a "new medium"
        lower_blob = " ".join(cleaned + [style]).lower()
        return {
            "captions": cleaned,
            "descriptors": [c for c, _ in descriptors.most_common(12)],
            "contexts": [c for c, _ in contexts.most_common(12)],
            "lighting": [c for c, _ in lighting.most_common(8)],
            "views": [c for c, _ in views.most_common(8)],
            "actions": [c for c, _ in actions.most_common(8)],
            "media": [c for c, _ in media.most_common(6)],
            "keywords": [w for w, _ in words.most_common(12)],
            "blob": lower_blob,
        }

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _first_absent(options: Sequence[str], blob: str) -> Optional[str]:
        """First neutral option whose content words are absent from the dataset captions."""
        for opt in options:
            tokens = [t for t in re.findall(r"[a-z0-9\-]+", opt.lower()) if t not in _STOP and len(t) > 2]
            if not any(t in blob for t in tokens):
                return opt
        return options[0] if options else None

    @classmethod
    def _join(cls, *parts: Optional[str]) -> str:
        """Comma-join parts, splitting multi-clause parts (style notes) and dropping repeated clauses."""
        seen, out = set(), []
        for p in parts:
            for clause in re.split(r",\s*", (p or "")):
                clause = clause.strip(" ,.")
                key = cls.norm_clause(clause)
                if clause and key and key not in seen:
                    seen.add(key)
                    out.append(clause)
        return ", ".join(out)

    @staticmethod
    def inference_defaults(family: Optional[str]) -> Dict[str, Any]:
        return dict(FAMILY_INFERENCE.get(family or "sdxl", FAMILY_INFERENCE["sdxl"]))

    # ------------------------------------------------------------------ prompts
    @classmethod
    def build_prompts(cls, meta: Dict[str, Any], captions: Sequence[str], family: Optional[str] = None) -> Dict[str, Any]:
        trigger = (meta.get("trigger_token") or "subject").strip()
        style = (meta.get("style_token") or "").strip()
        subject_type = (meta.get("subject_type") or "character").strip()
        a = cls.analyze_captions(captions, trigger, style)
        inf = cls.inference_defaults(family)
        neg = inf["negative"]
        lo, hi = inf["scale"]
        mid = round((lo + hi) / 2, 2)
        desc = a["descriptors"]
        d0 = desc[0] if desc else ""
        d1 = desc[1] if len(desc) > 1 else ""
        ctx_ds = a["contexts"][0] if a["contexts"] else ""
        light_ds = a["lighting"][0] if a["lighting"] else ""
        ctx_new = cls._first_absent(NEUTRAL_CONTEXTS, a["blob"])
        view_new = cls._first_absent(NEUTRAL_VIEWS, a["blob"])
        medium_new = cls._first_absent(NEUTRAL_MEDIA, a["blob"])
        echo = ""
        if a["captions"]:
            ranked = sorted(a["captions"], key=lambda c: abs(len(c.split()) - 18))
            echo = ranked[0]

        def P(pid: str, category: str, description: str, positive: str, scale: float, source: str) -> Dict[str, Any]:
            return {"id": pid, "category": category, "description": description, "positive": positive, "negative": neg if neg is not None else "",
                    "recommended_lora_scale": scale, "cfg": inf["cfg"], "steps": inf["steps"], "source": source, "family": family or "unknown"}

        prompts: List[Dict[str, Any]] = [
            P("identity", "Identity check", "Trigger token plus the two most frequent descriptors from your captions. The subject should be recognisable from this alone.",
              cls._join(trigger, d0, d1, style), mid, "dataset"),
            P("dataset_echo", "Dataset echo", "A real caption from the training set, verbatim. Should look very close to the training images; if it does not, the LoRA is under-trained.",
              cls._join(trigger, echo) if echo else cls._join(trigger, style), 1.0, "dataset"),
            P("recombination", "Recombination", "Descriptor from one caption combined with a setting or lighting from another. Tests whether the LoRA learned parts, not whole frames.",
              cls._join(trigger, d0, ctx_ds or light_ds, style), mid, "dataset"),
            P("new_context", "New context", f"Places the {subject_type} somewhere that does not occur in the captions ({ctx_new}). Tests generalisation.",
              cls._join(trigger, d0, ctx_new, style), mid, "dataset+neutral"),
            P("new_view", "New view", f"A camera view that is not in the captions ({view_new}), keeping the dataset lighting where available.",
              cls._join(trigger, view_new, light_ds, style), hi, "dataset+neutral"),
            P("medium_stress", "Medium stress test", f"Asks for a medium absent from the captions ({medium_new}). Shows how hard the LoRA locks the look; lower strength if it ignores the request.",
              cls._join(trigger, d0, f"as a {medium_new}" if medium_new else ""), lo, "dataset+neutral"),
            P("no_trigger", "Leak check (no trigger)", "The descriptors WITHOUT the trigger token at full strength. If the subject still appears, the LoRA leaks into every prompt (over-trained or captions too uniform).",
              cls._join(d0, d1, ctx_ds, style) or "a simple scene", 1.0, "dataset"),
        ]
        return {
            "trigger_token": trigger, "style_description": style, "subject_type": subject_type, "family": family or "unknown",
            "inference_defaults": {k: v for k, v in inf.items() if k != "scale"} | {"recommended_scale_range": [lo, hi]},
            "caption_keywords": a["keywords"], "dataset_descriptors": desc[:6], "dataset_contexts": a["contexts"][:6], "dataset_lighting": a["lighting"][:4],
            "dataset_views": a["views"][:4], "dataset_media": a["media"][:4], "caption_count": len(a["captions"]),
            "prompts": prompts,
        }
