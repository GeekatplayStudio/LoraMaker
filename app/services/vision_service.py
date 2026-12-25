"""Local captioning with Ollama vision models.

Captions are written for *any* subject or style: the prompt is built from the
project's trigger token, subject description and style notes.  When the model
call fails nothing is written to disk – a training set must never contain
invented captions.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import ollama

from app.core.config import settings

logger = logging.getLogger(__name__)

CAPTION_STYLES = ("natural", "tags", "hybrid")

# How long Ollama may stay silent.  Loading a vision model from disk and reading the image happen before the
# first word, so that wait is the long one; once words flow, a gap this long means the server is stuck.
# Slow machines can raise both with the environment variables of the same names (seconds).
FIRST_WORD_TIMEOUT = int(os.getenv("OLLAMA_FIRST_WORD_TIMEOUT", "180"))
LOAD_TIMEOUT = int(os.getenv("OLLAMA_LOAD_TIMEOUT", "180"))
# Long side, in pixels, of the copy sent to the vision model (CAPTION_IMAGE_SIDE=0 sends the original).
CAPTION_IMAGE_SIDE = int(os.getenv("CAPTION_IMAGE_SIDE", "768")) or 100000
# Context window asked of Ollama. One image and a short caption need little; Ollama's own default on a
# 24 GB card is 32768, which takes about twice the memory and loads slower (CAPTION_NUM_CTX=0 keeps Ollama's default).
CAPTION_NUM_CTX = int(os.getenv("CAPTION_NUM_CTX", "4096"))
CONTEXT_OPTIONS = {"num_ctx": CAPTION_NUM_CTX} if CAPTION_NUM_CTX > 0 else {}
HANG_HELP = ("Ollama accepted the request but sent nothing back. The Ollama server is stuck or overloaded: quit Ollama "
             "(tray icon > Quit Ollama), start it again, and retry. Its own log is %LOCALAPPDATA%\\Ollama\\server.log.")


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """Ollama answers are objects in new client versions and dicts in old ones (and in tests)."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def explain_ollama_error(exc: Exception, model: str, waited: float) -> str:
    """One sentence a user can act on, instead of 'timed out'."""
    text = str(exc) or type(exc).__name__
    low = text.lower()
    host = settings.OLLAMA_HOST
    if "timed out" in low or "timeout" in type(exc).__name__.lower():
        return f"No answer from Ollama for {waited:.0f} s (model {model}). {HANG_HELP}"
    if "connect" in low or "refused" in low or "10061" in low or "all connection attempts failed" in low:
        return f"Ollama is not reachable at {host}. Start Ollama (or correct the address in Settings) and retry."
    if "not found" in low and "model" in low:
        return f"Ollama does not have the model '{model}'. Install it with: ollama pull {model}"
    if "closed" in low or "cancel" in low:
        return "The request was cancelled."
    if "memory" in low or "cuda" in low or "vram" in low:
        return f"Ollama could not load '{model}': {text}. Close other programs that use graphics memory, or choose a smaller vision model."
    return f"Ollama returned an error for '{model}': {text}"
_VISION_HINTS = ("vl", "vision", "llava", "moondream", "minicpm-v", "bakllava", "cogvlm", "gemma3", "granite3.2-vision", "pixtral", "mistral-small3")


def ollama_client(timeout: Optional[float] = None) -> ollama.Client:
    """Client for the configured Ollama server.

    On Windows ``localhost`` is tried as IPv6 first; Ollama listens on IPv4 only, so every call would lose about two
    seconds waiting for that attempt to fail."""
    host = settings.OLLAMA_HOST
    if platform.system() == "Windows":
        host = re.sub(r"^((?:https?://)?)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", host, flags=re.I)
    return ollama.Client(host=host, timeout=timeout)


class VisionService:
    _capability_cache: Dict[str, bool] = {}

    # ------------------------------------------------------------------ discovery
    @classmethod
    def _client(cls, timeout: Optional[float] = None) -> ollama.Client:
        return ollama_client(timeout)

    @classmethod
    def ollama_online(cls) -> bool:
        try:
            cls._client(timeout=3).list()
            return True
        except Exception:
            return False

    @classmethod
    def _has_vision_capability(cls, client: ollama.Client, name: str, digest: str) -> Optional[bool]:
        key = f"{name}|{digest}"
        if key in cls._capability_cache:
            return cls._capability_cache[key]
        try:
            info = client.show(name)
            caps = getattr(info, "capabilities", None)
            if caps is None and isinstance(info, dict):
                caps = info.get("capabilities")
            if caps is not None:
                result = "vision" in [str(c).lower() for c in caps]
                cls._capability_cache[key] = result
                return result
        except Exception:
            pass
        return None

    @classmethod
    def list_installed_models(cls, probe_capabilities: bool = True) -> List[Dict[str, Any]]:
        try:
            client = cls._client(timeout=8)
            res = client.list()
            raw_models = getattr(res, "models", None) or (res.get("models", []) if isinstance(res, dict) else [])
            out = []
            for m in raw_models:
                get = (lambda k, d=None: getattr(m, k, None) if not isinstance(m, dict) else m.get(k, d))
                name = get("model") or get("name")
                if not name:
                    continue
                size = get("size", 0) or 0
                digest = str(get("digest", "") or "")
                is_vision = cls._has_vision_capability(client, name, digest) if probe_capabilities else None
                if is_vision is None:
                    is_vision = cls._is_vision_model(name)
                out.append({"name": name, "size_gb": round(size / (1024 ** 3), 2) if size else 0, "is_vision": bool(is_vision), "modified_at": str(get("modified_at", "") or "")})
            return out
        except Exception as exc:
            logger.warning("Could not connect to Ollama at %s: %s", settings.OLLAMA_HOST, exc)
            return []

    @classmethod
    def _is_vision_model(cls, model_name: str) -> bool:
        n = (model_name or "").lower()
        return any(k in n for k in _VISION_HINTS)

    @classmethod
    def get_best_vision_model(cls) -> Optional[str]:
        installed = cls.list_installed_models()
        names = [m["name"] for m in installed]
        for pref in settings.PREFERRED_VISION_MODELS:
            for inst in names:
                if inst == pref or inst.split(":")[0] == pref.split(":")[0]:
                    return inst
        for m in installed:
            if m["is_vision"]:
                return m["name"]
        return None

    @classmethod
    def get_best_llm_model(cls) -> Optional[str]:
        installed = [m["name"] for m in cls.list_installed_models(probe_capabilities=False)]
        for pref in settings.PREFERRED_LLM_MODELS:
            for inst in installed:
                if inst == pref or inst.split(":")[0] == pref.split(":")[0]:
                    return inst
        return installed[0] if installed else None

    # ------------------------------------------------------------------ prompt
    @staticmethod
    def build_prompt(trigger_token: str, subject_description: str = "", style_token: str = "", caption_style: str = "natural", subject_type: str = "", max_words: int = 60) -> str:
        subject = subject_description.strip() or subject_type.strip() or "the main subject"
        style = style_token.strip()
        base = [
            "You write training captions for a diffusion-model LoRA dataset.",
            f"The main subject of this image is: {subject}. In the caption refer to it ONLY as \"{trigger_token}\" (this exact token, never a different name).",
        ]
        if style:
            base.append(f"Style / medium context: {style}. Mention the style briefly and accurately if it is visible.")
        base.append("Describe what is actually visible: pose, expression, clothing or materials, camera angle, framing (close-up / full body / wide), lighting, background, colours.")
        base.append("Do not guess names, brands or facts that are not visible. Do not describe things that are not in the image.")
        if caption_style == "tags":
            base.append(f"Output ONE line of comma-separated tags (booru style), starting with \"{trigger_token}\", 12-25 tags, no sentences.")
        elif caption_style == "hybrid":
            base.append(f"Output ONE line: start with \"{trigger_token}\", then 6-10 comma-separated tags, then one short descriptive sentence. Max {max_words} words.")
        else:
            base.append(f"Output ONE or TWO plain sentences starting with \"{trigger_token}\", maximum {max_words} words. No lists, no headings, no quotes, no preamble like 'This image shows'.")
        return "\n".join(base)

    @staticmethod
    def clean_caption(raw: str, trigger_token: str) -> str:
        text = (raw or "").strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        text = text.strip("\"'` \n")
        text = re.sub(r"^(here is|here's|here are)( the| a| your)?( training| lora)?( caption| description)?\s*[:\-–]?\s*", "", text, flags=re.I).strip()
        text = re.sub(r"^(caption|training caption|description|output)\s*[:\-–]\s*", "", text, flags=re.I).strip()
        text = text.strip("\"'` \n")
        text = re.sub(r"\s*\n+\s*", " ", text)
        text = re.sub(r"\s{2,}", " ", text)
        text = re.sub(r"^(this|the) (image|picture|photo|frame|illustration) (shows|depicts|features|is of)\s*", "", text, flags=re.I)
        if trigger_token:
            pattern = re.compile(re.escape(trigger_token), re.I)
            occurrences = pattern.findall(text)
            if len(occurrences) > 1:
                first = pattern.search(text)
                head = text[: first.end()]
                tail = pattern.sub("the subject", text[first.end():])
                text = head + tail
            if not text.lower().startswith(trigger_token.lower()):
                text = f"{trigger_token}, {text}" if text else trigger_token
        return text.strip(" ,")

    # ------------------------------------------------------------------ readiness
    @classmethod
    def _model_capabilities(cls, client: Any, name: str) -> List[str]:
        try:
            return [str(c).lower() for c in (_field(client.show(name), "capabilities") or [])]
        except Exception:  # noqa: BLE001 - old servers, test doubles
            return []

    @classmethod
    def _where_loaded(cls, client: Any, model: str) -> Optional[str]:
        """'GPU', 'CPU', '60% GPU' when the model is in memory, None when it is not loaded (or the server cannot say)."""
        try:
            for m in _field(client.ps(), "models") or []:
                if (_field(m, "model") or _field(m, "name")) == model:
                    size, vram = _field(m, "size", 0) or 0, _field(m, "size_vram", 0) or 0
                    if not size or vram >= size:
                        return "GPU"
                    return "CPU" if vram <= 0 else f"{round(100 * vram / size)}% GPU"
        except Exception:  # noqa: BLE001
            pass
        return None

    @classmethod
    def check_ready(cls, model_name: Optional[str] = None, warm: bool = False, on_event: Optional[Callable[..., None]] = None,
                    register_abort: Optional[Callable[[Optional[Callable[[], None]]], None]] = None) -> Dict[str, Any]:
        """Find out *before* a batch whether captioning can work, and say exactly what is wrong when it cannot.

        Steps, each reported through ``on_event(phase, text)``: server reachable, model installed, model loaded
        (``warm`` loads it and waits at most LOAD_TIMEOUT), and whether it runs on the GPU.
        """
        say = on_event or (lambda *a, **k: None)
        host = settings.OLLAMA_HOST
        out: Dict[str, Any] = {"ok": False, "host": host, "model": model_name, "online": False, "installed": False,
                               "loaded": False, "processor": None, "load_seconds": None, "error": None, "steps": []}

        def step(text: str) -> None:
            out["steps"].append(text)
            say("checking", text)

        step(f"Contacting Ollama at {host}")
        try:
            listing = cls._client(timeout=5).list()
            out["online"] = True
        except Exception as exc:  # noqa: BLE001
            out["error"] = explain_ollama_error(exc, model_name or "?", 5)
            return out
        names = [(_field(m, "model") or _field(m, "name")) for m in (_field(listing, "models") or [])]
        model = model_name or cls.get_best_vision_model()
        out["model"] = model
        if not model:
            out["error"] = "No Ollama vision model is installed. Install one with: ollama pull qwen2.5vl:7b"
            return out
        if names and not any(n == model or (n or "").split(":")[0] == model for n in names):
            out["error"] = f"Ollama does not have the model '{model}'. Install it with: ollama pull {model}"
            return out
        out["installed"] = True
        client = cls._client(timeout=LOAD_TIMEOUT)
        if register_abort:
            register_abort(lambda: client._client.close())
        try:
            where = cls._where_loaded(client, model)
            if where is None and warm:
                step(f"Loading {model} into memory (can take a minute the first time)")
                t0 = time.time()
                try:
                    # an empty prompt only loads the model; same context size as the captions, or Ollama would load it twice
                    client.generate(model=model, prompt="", keep_alive="15m", options=dict(CONTEXT_OPTIONS))
                except Exception as exc:  # noqa: BLE001
                    out["error"] = explain_ollama_error(exc, model, time.time() - t0)
                    return out
                out["load_seconds"] = round(time.time() - t0, 1)
                where = cls._where_loaded(client, model)
        finally:
            if register_abort:
                register_abort(None)
        out["loaded"] = where is not None
        out["processor"] = where
        if where and where != "GPU":
            step(f"{model} runs on the {where}: captions will be slow. Ollama found no free graphics memory (or no graphics card).")
        elif where:
            step(f"{model} is loaded on the GPU" + (f" ({out['load_seconds']} s)" if out["load_seconds"] else ""))
        out["ok"] = True
        return out

    # ------------------------------------------------------------------ captioning
    @staticmethod
    def image_for_model(path: Path, max_side: int = CAPTION_IMAGE_SIDE) -> tuple:
        """(bytes, description) of the picture as it is sent.

        Vision models cut a picture into tiles and read every tile, so the time per image grows with its area.  A
        caption needs the content, not the pixels: a copy with the long side at ``max_side`` reads several times
        faster than a 1024 px training image.  The file on disk is not touched.
        """
        raw = path.read_bytes()
        try:
            import io

            from PIL import Image

            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
                if max(w, h) <= max_side:
                    return raw, f"{w}x{h}"
                scale = max_side / max(w, h)
                small = im.convert("RGB").resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
                buf = io.BytesIO()
                small.save(buf, format="JPEG", quality=90)
                return buf.getvalue(), f"{small.size[0]}x{small.size[1]} from {w}x{h}"
        except Exception:  # noqa: BLE001 - an unreadable picture is sent as it is; Ollama reports the problem
            return raw, "original"

    @classmethod
    def generate_caption(cls, image_path: str, trigger_token: str = "subject", style_token: str = "", model_name: Optional[str] = None,
                         timeout_seconds: Optional[int] = None, subject_description: str = "", caption_style: str = "natural", subject_type: str = "",
                         max_words: int = 60, write_file: bool = True, on_event: Optional[Callable[..., None]] = None,
                         register_abort: Optional[Callable[[Optional[Callable[[], None]]], None]] = None) -> Dict[str, Any]:
        """Caption one image.  ``timeout_seconds`` is how long Ollama may stay silent, not a limit on the whole call.

        The answer is streamed, so ``on_event(phase, text, **numbers)`` hears about every stage (sending, waiting for
        the first word, writing, done) and a stuck server is noticed instead of waited for.
        """
        img_p = Path(image_path)
        if not img_p.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        say = on_event or (lambda *a, **k: None)
        active_model = model_name or cls.get_best_vision_model()
        if not active_model:
            return {"success": False, "error": "No Ollama vision model is installed. Run e.g. `ollama pull qwen2.5vl:7b`.", "image_file": str(img_p)}

        prompt = cls.build_prompt(trigger_token, subject_description, style_token, caption_style, subject_type, max_words)
        started = time.time()
        client = None
        try:
            client = cls._client(timeout=timeout_seconds or FIRST_WORD_TIMEOUT)
            img_bytes, sent_as = cls.image_for_model(img_p)
            # about 1.6 tokens per word, plus room for the trigger and punctuation
            budget = max(96, min(220, int(max_words * 1.8) + 40))
            kwargs: Dict[str, Any] = {"model": active_model, "prompt": prompt, "images": [img_bytes], "stream": True,
                                      "options": {"temperature": 0.2, "num_predict": budget, **CONTEXT_OPTIONS}, "keep_alive": "15m"}
            # a model that "thinks" would spend the whole answer budget on thoughts and return no caption
            if "thinking" in cls._model_capabilities(client, active_model):
                kwargs["think"] = False
            request = (f"POST {settings.OLLAMA_HOST}/api/generate  model={active_model}  image={img_p.name} ({sent_as}, {len(img_bytes) // 1024} KB)  "
                       f"num_predict={budget}  temperature=0.2" + (f"  num_ctx={CAPTION_NUM_CTX}" if CONTEXT_OPTIONS else "") + ("  think=false" if "think" in kwargs else ""))
            say("sending", f"Sending {img_p.name} to {active_model}", request=request)
            if register_abort:
                register_abort(lambda: client._client.close())
            logger.info("caption request: %s", request)
            answer = client.generate(**kwargs)
            chunks = [answer] if (isinstance(answer, dict) or hasattr(answer, "response")) else answer
            say("waiting", f"Waiting for {active_model} to read {img_p.name}")
            parts: List[str] = []
            thoughts = 0
            last: Any = None
            for chunk in chunks:
                last = chunk
                piece = _field(chunk, "response", "") or ""
                if _field(chunk, "thinking"):
                    thoughts += 1
                    say("thinking", f"{active_model} is thinking about {img_p.name}", tokens=thoughts)
                if piece:
                    parts.append(piece)
                    say("writing", f"{active_model} is writing the caption for {img_p.name}", tokens=len(parts))
            raw = "".join(parts)
            ns = lambda key: round((_field(last, key, 0) or 0) / 1e9, 2)   # noqa: E731 - Ollama reports nanoseconds
            timing = {"seconds": round(time.time() - started, 2), "load_seconds": ns("load_duration"), "image_seconds": ns("prompt_eval_duration"),
                      "write_seconds": ns("eval_duration"), "tokens": _field(last, "eval_count", 0) or len(parts)}
            caption = cls.clean_caption(raw, trigger_token)
            if len(caption.split()) < 3:
                why = (f"Model '{active_model}' returned an empty caption."
                       + (" It spent its whole answer on thinking; choose a vision model without a thinking mode." if thoughts else ""))
                logger.warning("caption failed for %s: %s (raw=%r)", img_p.name, why, raw[:200])
                return {"success": False, "error": why, "model_used": active_model, "image_file": str(img_p), "raw": raw, "timing": timing}
            txt_path = cls.save_caption_file(str(img_p), caption) if write_file else None
            logger.info("caption ok: %s in %.1f s (load %.1f, image %.1f, writing %.1f, %s tokens)", img_p.name, timing["seconds"],
                        timing["load_seconds"], timing["image_seconds"], timing["write_seconds"], timing["tokens"])
            return {"success": True, "model_used": active_model, "caption": caption, "caption_file": str(txt_path) if txt_path else None,
                    "image_file": str(img_p), "timing": timing}
        except Exception as exc:
            waited = time.time() - started
            message = explain_ollama_error(exc, active_model, waited)
            logger.error("caption failed for %s after %.1f s (%s): %s: %s", img_p.name, waited, active_model, type(exc).__name__, exc)
            return {"success": False, "error": message, "model_used": active_model, "image_file": str(img_p),
                    "connection_problem": any(k in message for k in ("No answer from Ollama", "not reachable")), "timing": {"seconds": round(waited, 2)}}
        finally:
            if register_abort:
                register_abort(None)

    @classmethod
    def caption_project(cls, project_dir: str, model_name: Optional[str] = None, force_overwrite: bool = False, caption_style: str = "natural", progress: Optional[Any] = None, max_words: int = 60) -> Dict[str, Any]:
        """Caption every (uncaptioned) image of a project. Designed to run inside a JobService job.

        The job always says what it is doing: which check, which image, which stage of that image, how long the
        stage has lasted, the speed so far and the time left.  A server that does not answer fails the job after one
        clear message instead of being waited for image after image.
        """
        from app.services.dataset_service import DatasetService

        meta = DatasetService.load_project_meta(project_dir) or {}
        trigger = meta.get("trigger_token", "subject")
        style = meta.get("style_token", "")
        subject_desc = meta.get("subject_description", "") or meta.get("character_name", "")
        subject_type = meta.get("subject_type", "")
        frames = DatasetService.get_project_dataset(project_dir, include_dims=False)["frames"]
        todo = frames if force_overwrite else [f for f in frames if not f["has_caption"]]

        update = progress.update if progress and hasattr(progress, "update") else (lambda **k: None)
        log = progress.log if progress else (lambda m: None)
        abort = progress.on_abort if progress and hasattr(progress, "on_abort") else None
        cancelled = lambda: bool(progress and progress.cancelled)   # noqa: E731

        if progress:
            progress.set_total(len(todo))
        update(step="captioning", phase="checking", total=len(todo), ok=0, failed=0, current_file=None, model=model_name)
        if not todo:
            log("Every image already has a caption; nothing to do.")
            return {"processed_count": 0, "failed_count": 0, "failed": [], "model_used": model_name, "total_requested": 0}

        ready = cls.check_ready(model_name, warm=True, on_event=lambda phase, text, **k: log(text), register_abort=abort)
        if cancelled():
            return {"processed_count": 0, "failed_count": 0, "failed": [], "model_used": ready.get("model"), "total_requested": len(todo)}
        if not ready["ok"]:
            raise RuntimeError(ready["error"])
        model = ready["model"]
        update(model=model, processor=ready["processor"])
        log(f"Captioning {len(todo)} image(s) with {model}" + (f" on the {ready['processor']}" if ready["processor"] else ""))

        ok, failed, durations, silent_in_a_row = 0, [], [], 0
        for index, f in enumerate(todo, start=1):
            if cancelled():
                break
            name = f["file_name"]

            def on_event(phase: str, text: str, _name=name, _index=index, **extra: Any) -> None:
                update(phase=phase, current_file=_name, index=_index, detail=text, **extra)

            update(phase="sending", current_file=name, index=index, tokens=0, detail=f"Sending {name}")
            res = cls.generate_caption(f["file_path"], trigger, style, model, subject_description=subject_desc, caption_style=caption_style,
                                       subject_type=subject_type, max_words=max_words, on_event=on_event, register_abort=abort)
            if cancelled():
                break
            took = (res.get("timing") or {}).get("seconds", 0)
            if res.get("success"):
                ok += 1
                silent_in_a_row = 0
                durations.append(took)
                if progress:
                    progress.advance(1, f"OK  {name}  ({took:.0f} s): {res['caption'][:90]}")
            else:
                failed.append({"file": name, "error": res.get("error")})
                silent_in_a_row = silent_in_a_row + 1 if res.get("connection_problem") else 0
                if progress:
                    progress.advance(1, f"FAILED  {name}  ({took:.0f} s): {res.get('error')}")
            avg = sum(durations) / len(durations) if durations else None
            update(ok=ok, failed=len(failed), avg_seconds=round(avg, 1) if avg else None,
                   eta_seconds=round(avg * (len(todo) - index)) if avg else None, last_caption=res.get("caption"))
            if silent_in_a_row >= 2:
                # two images in a row without any answer: the server is down or stuck, the rest would only wait
                raise RuntimeError(f"Stopped after {index} of {len(todo)} images ({ok} captioned): {res.get('error')}")
        update(phase="finished", current_file=None)
        return {"processed_count": ok, "failed_count": len(failed), "failed": failed, "model_used": model, "total_requested": len(todo)}

    # ------------------------------------------------------------------ files
    @staticmethod
    def save_caption_file(image_path: str, caption_text: str) -> Path:
        txt_p = Path(image_path).with_suffix(".txt")
        txt_p.write_text(caption_text.strip(), encoding="utf-8")
        return txt_p

    @staticmethod
    def read_caption_file(image_path: str) -> Optional[str]:
        txt_p = Path(image_path).with_suffix(".txt")
        if txt_p.exists():
            return txt_p.read_text(encoding="utf-8").strip()
        return None
