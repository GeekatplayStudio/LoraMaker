"""Project lifecycle, dataset bookkeeping and distortion-free image fitting.

All resizing in this module preserves the source aspect ratio.  Images are
never stretched or squeezed; they are scaled uniformly and then either
letterboxed (``pad``), centre-cropped (``crop``) or snapped to the nearest
multiple-of-64 *bucket* (``bucket``), which is what SD/SDXL/FLUX trainers
expect.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
FRAMING_MODES = ("bucket", "pad", "crop", "native")


class DatasetService:
    # ------------------------------------------------------------------ utils
    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def clean_token(raw: str, fallback: str = "subject") -> str:
        cleaned = "".join(c for c in (raw or "") if c.isalnum() or c in ("_", "-")).strip("_-")
        return cleaned or fallback

    @staticmethod
    def average_hash(image: Any, size: int = 8) -> int:
        """Perceptual average-hash used for near-duplicate detection."""
        import numpy as np
        from PIL import Image

        small = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
        pixels = np.asarray(small, dtype=np.float32).reshape(-1)  # Image.getdata() is deprecated in Pillow 12
        avg = float(pixels.mean())
        bits = 0
        for i, p in enumerate(pixels):
            if p > avg:
                bits |= 1 << i
        return bits

    @staticmethod
    def hamming(a: int, b: int) -> int:
        return bin(a ^ b).count("1")

    @staticmethod
    def sharpness(image: Any) -> float:
        """Variance of Laplacian on a downscaled grayscale copy (higher = sharper)."""
        import numpy as np
        from PIL import Image, ImageFilter

        g = image.convert("L")
        if max(g.size) > 512:
            g.thumbnail((512, 512), Image.Resampling.BILINEAR)
        lap = g.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128))
        arr = np.asarray(lap, dtype=np.float32) - 128.0
        return float(arr.var())

    # ------------------------------------------------------------------ fitting
    @staticmethod
    def compute_bucket(width: int, height: int, base_resolution: int = 1024, step: int = 64, min_side: int = 256, max_side: Optional[int] = None) -> Tuple[int, int]:
        """Multiple-of-``step`` box closest to the source aspect ratio with area <= base² (+2%)."""
        if width <= 0 or height <= 0:
            return base_resolution, base_resolution
        area = float(base_resolution * base_resolution)
        aspect = width / height
        max_side = max_side or base_resolution * 2
        raw_w = math.sqrt(area * aspect)
        raw_h = math.sqrt(area / aspect)
        candidates = []
        for w_opt in (math.floor(raw_w / step) * step, math.ceil(raw_w / step) * step):
            for h_opt in (math.floor(raw_h / step) * step, math.ceil(raw_h / step) * step):
                bw = min(max_side, max(min_side, int(w_opt)))
                bh = min(max_side, max(min_side, int(h_opt)))
                if bw * bh <= area * 1.02:
                    candidates.append((abs(math.log((bw / bh) / aspect)), -(bw * bh), bw, bh))
        if not candidates:
            bw = max(min_side, int(math.floor(raw_w / step) * step))
            bh = max(min_side, int(math.floor(raw_h / step) * step))
            while bw * bh > area * 1.02 and (bw > min_side or bh > min_side):
                if bw >= bh and bw > min_side:
                    bw -= step
                elif bh > min_side:
                    bh -= step
                else:
                    break
            return bw, bh
        candidates.sort()
        return candidates[0][2], candidates[0][3]

    @classmethod
    def fit_image(cls, image: Any, mode: str = "bucket", base_resolution: int = 1024, bg_color: Tuple[int, int, int] = (255, 255, 255), target_size: Optional[Tuple[int, int]] = None) -> Tuple[Any, Dict[str, Any]]:
        """Return ``(fitted_image, info)`` without ever distorting the picture.

        - ``bucket``: scale to cover the aspect-matched bucket, centre-crop the
          few leftover pixels (< 64 px).  Output dims are multiples of 64.
        - ``pad``: scale to fit *inside* the bucket (or ``target_size``) and
          letterbox with ``bg_color``.
        - ``crop``: scale to cover a square ``base_resolution`` canvas (or
          ``target_size``) and centre-crop.
        - ``native``: no resizing.
        """
        from PIL import Image

        if image.mode != "RGB":
            image = image.convert("RGB")
        w, h = image.size
        info: Dict[str, Any] = {"original_width": w, "original_height": h, "framing_mode": mode}
        if mode not in FRAMING_MODES:
            mode = "bucket"

        if mode == "native":
            info.update({"fitted_width": w, "fitted_height": h, "scale": 1.0, "cropped_px": 0, "padded": False})
            return image, info

        if target_size:
            bw, bh = target_size
        elif mode == "crop":
            bw, bh = base_resolution, base_resolution
        else:
            bw, bh = cls.compute_bucket(w, h, base_resolution)

        if mode == "pad":
            scale = min(bw / w, bh / h)
            nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
            resized = image.resize((nw, nh), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (bw, bh), bg_color)
            canvas.paste(resized, ((bw - nw) // 2, (bh - nh) // 2))
            info.update({"fitted_width": bw, "fitted_height": bh, "scale": round(scale, 4), "cropped_px": 0, "padded": (nw != bw or nh != bh)})
            return canvas, info

        scale = max(bw / w, bh / h)
        nw, nh = max(bw, round(w * scale)), max(bh, round(h * scale))
        resized = image.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - bw) // 2
        top = (nh - bh) // 2
        fitted = resized.crop((left, top, left + bw, top + bh))
        info.update({"fitted_width": bw, "fitted_height": bh, "scale": round(scale, 4), "cropped_px": max(nw - bw, nh - bh), "padded": False,
                     "upscaled": scale > 1.0})
        return fitted, info

    @classmethod
    def fit_image_aspect_ratio(cls, image: Any, target_width: int = 512, target_height: int = 512, mode: str = "pad", bg_color: tuple = (128, 128, 128)) -> Any:
        """Backwards-compatible wrapper returning only the image."""
        from PIL import Image

        if not isinstance(image, Image.Image):
            return image
        if mode == "bucket":
            base = int(math.sqrt(target_width * target_height))
            fitted, _ = cls.fit_image(image, "bucket", base_resolution=base, bg_color=bg_color)
            return fitted
        fitted, _ = cls.fit_image(image, mode, base_resolution=max(target_width, target_height), bg_color=bg_color, target_size=(target_width, target_height))
        return fitted

    @classmethod
    def get_aspect_ratio_resolution(cls, aspect_ratio: str = "1:1", base_resolution: int = 512) -> tuple:
        try:
            a, b = aspect_ratio.split(":")
            w, h = int(a), int(b)
        except Exception:
            w, h = 1, 1
        return cls.compute_bucket(w * 100, h * 100, base_resolution)

    @classmethod
    def detect_dataset_aspect_ratio(cls, project_dir: str) -> Dict[str, Any]:
        from PIL import Image

        keyframes_dir = Path(project_dir) / "Keyframes_Out"
        widths, heights = [], []
        if keyframes_dir.exists():
            for p in sorted(keyframes_dir.iterdir())[:48]:
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    try:
                        with Image.open(p) as img:
                            w, h = img.size
                        if w > 0 and h > 0:
                            widths.append(w)
                            heights.append(h)
                    except Exception:
                        pass
        if not widths:
            return {"detected_ratio": "1:1", "aspect_float": 1.0, "native_resolution": (0, 0), "recommended_512": (512, 512), "recommended_1024": (1024, 1024), "is_vertical": False, "is_landscape": False}
        median_w = sorted(widths)[len(widths) // 2]
        median_h = sorted(heights)[len(heights) // 2]
        aspect = median_w / median_h
        ratios = [("16:9", 16 / 9), ("9:16", 9 / 16), ("2:3", 2 / 3), ("3:2", 3 / 2), ("4:3", 4 / 3), ("3:4", 3 / 4), ("1:1", 1.0), ("21:9", 21 / 9)]
        closest = min(ratios, key=lambda r: abs(r[1] - aspect))
        return {
            "detected_ratio": closest[0],
            "aspect_float": round(aspect, 3),
            "native_resolution": (median_w, median_h),
            "recommended_512": cls.compute_bucket(median_w, median_h, 512),
            "recommended_768": cls.compute_bucket(median_w, median_h, 768),
            "recommended_1024": cls.compute_bucket(median_w, median_h, 1024),
            "is_vertical": aspect < 0.9,
            "is_landscape": aspect > 1.1,
        }

    # ------------------------------------------------------------------ project
    @staticmethod
    def initialize_project(project_dir: str, project_name: str, character_name: str, style_description: str = "", trigger_token: Optional[str] = None, subject_type: str = "character", base_resolution: int = 1024) -> Dict[str, Any]:
        p_dir = Path(project_dir)
        p_dir.mkdir(parents=True, exist_ok=True)
        created = {}
        for folder in settings.STANDARD_FOLDERS:
            (p_dir / folder).mkdir(parents=True, exist_ok=True)
            created[folder] = str((p_dir / folder).resolve())
        clean_token = DatasetService.clean_token(trigger_token or character_name, fallback="subject_token")
        existing = DatasetService.load_project_meta(project_dir) or {}
        meta = {
            **existing,
            "project_name": project_name,
            "character_name": character_name,
            "subject_name": character_name,
            "subject_type": subject_type,
            "trigger_token": clean_token,
            "style_token": style_description or "",
            "base_resolution": int(base_resolution),
            "created_at": existing.get("created_at", datetime.now().isoformat()),
            "updated_at": datetime.now().isoformat(),
            "folder_structure": created,
            "status": existing.get("status", "initialized"),
        }
        (p_dir / "project.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    @staticmethod
    def load_project_meta(project_dir: str) -> Optional[Dict[str, Any]]:
        meta_file = Path(project_dir) / "project.json"
        if meta_file.exists():
            try:
                return json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.error("Error loading project metadata: %s", exc)
        return None

    @staticmethod
    def update_project_meta(project_dir: str, **fields: Any) -> Dict[str, Any]:
        meta = DatasetService.load_project_meta(project_dir) or {}
        meta.update({k: v for k, v in fields.items() if v is not None})
        meta["updated_at"] = datetime.now().isoformat()
        (Path(project_dir) / "project.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    @staticmethod
    def list_images(directory: Path) -> List[Path]:
        if not directory.is_dir():
            return []
        return sorted(f for f in directory.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)

    @staticmethod
    def get_project_dataset(project_dir: str, include_dims: bool = True) -> Dict[str, Any]:
        from PIL import Image

        p_dir = Path(project_dir)
        keyframes_dir = p_dir / "Keyframes_Out"
        frames = []
        captioned = 0
        for img in DatasetService.list_images(keyframes_dir):
            txt_file = img.with_suffix(".txt")
            caption = txt_file.read_text(encoding="utf-8", errors="replace").strip() if txt_file.exists() else ""
            has_caption = bool(caption)
            if has_caption:
                captioned += 1
            w = h = 0
            if include_dims:
                try:
                    with Image.open(img) as im:
                        w, h = im.size
                except Exception:
                    w = h = 0
            frames.append({
                "file_name": img.name,
                "file_path": str(img.resolve()),
                "relative_path": f"Keyframes_Out/{img.name}",
                "file_size_kb": round(img.stat().st_size / 1024, 1),
                "modified_at": datetime.fromtimestamp(img.stat().st_mtime).isoformat(),
                "width": w,
                "height": h,
                "has_caption": has_caption,
                "caption": caption,
                "caption_file": str(txt_file.resolve()) if txt_file.exists() else None,
            })
        total = len(frames)
        return {
            "project_dir": str(p_dir.resolve()),
            "total_count": total,
            "captioned_count": captioned,
            "uncaptioned_count": total - captioned,
            "completion_percentage": round(captioned / total * 100, 1) if total else 0,
            "frames": frames,
        }

    @staticmethod
    def update_frame_caption(image_path: str, new_caption: str) -> Dict[str, Any]:
        img_p = Path(image_path)
        if not img_p.exists():
            raise FileNotFoundError(f"Frame image not found: {image_path}")
        txt_p = img_p.with_suffix(".txt")
        txt_p.write_text(new_caption.strip(), encoding="utf-8")
        return {"success": True, "image_path": str(img_p), "caption_path": str(txt_p), "caption": new_caption.strip()}

    @staticmethod
    def delete_frame_pair(image_path: str) -> Dict[str, Any]:
        img_p = Path(image_path)
        txt_p = img_p.with_suffix(".txt")
        deleted = []
        for f in (img_p, txt_p):
            if f.exists():
                f.unlink()
                deleted.append(str(f))
        return {"success": True, "deleted_files": deleted}

    # ------------------------------------------------------------------ import
    @classmethod
    def import_images(cls, project_dir: str, source_dir: str, prefix: Optional[str] = None, framing_mode: str = "bucket", base_resolution: Optional[int] = None, recursive: bool = True, progress: Optional[Any] = None) -> Dict[str, Any]:
        """Copy an existing image folder into Keyframes_Out, fitting each image without distortion."""
        from PIL import Image

        src = Path(source_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"Source folder not found: {source_dir}")
        p_dir = Path(project_dir)
        meta = cls.load_project_meta(project_dir) or {}
        out_dir = p_dir / "Keyframes_Out"
        out_dir.mkdir(parents=True, exist_ok=True)
        base_resolution = int(base_resolution or meta.get("base_resolution", 1024))
        prefix = cls.clean_token(prefix or meta.get("trigger_token", "image"))
        files = sorted(f for f in (src.rglob("*") if recursive else src.iterdir()) if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        if progress:
            progress.set_total(len(files))
        existing = len(cls.list_images(out_dir))
        imported, skipped = [], []
        for i, f in enumerate(files):
            if progress and progress.cancelled:
                break
            try:
                with Image.open(f) as im:
                    im.load()
                    fitted, info = cls.fit_image(im, framing_mode, base_resolution)
                name = f"{prefix}_{existing + i + 1:05d}.png"
                dst = out_dir / name
                fitted.save(dst, "PNG", compress_level=2)
                cap = f.with_suffix(".txt")
                if cap.is_file():
                    shutil.copy2(cap, dst.with_suffix(".txt"))
                imported.append({"source": str(f), "file_name": name, **info})
            except Exception as exc:
                skipped.append({"source": str(f), "reason": str(exc)})
            if progress:
                progress.advance(1, f"Imported {f.name}")
        return {"success": True, "imported": len(imported), "skipped": skipped, "files": imported, "destination": str(out_dir.resolve())}

    # ------------------------------------------------------------------ audit
    @classmethod
    def audit_dataset(cls, project_dir: str, base_resolution: Optional[int] = None) -> Dict[str, Any]:
        """Deep readiness check: counts, captions, resolutions, duplicates, trigger usage."""
        from PIL import Image

        p_dir = Path(project_dir)
        meta = cls.load_project_meta(project_dir) or {}
        trigger = meta.get("trigger_token", "")
        base_resolution = int(base_resolution or meta.get("base_resolution", 1024))
        ds = cls.get_project_dataset(project_dir, include_dims=True)
        issues: List[str] = []
        warnings: List[str] = []
        recommendations: List[str] = []

        total, captioned = ds["total_count"], ds["captioned_count"]
        if total == 0:
            issues.append("No images in Keyframes_Out. Extract frames from a video or import an image folder.")
        elif total < 5:
            issues.append(f"Only {total} image(s). Use at least 5, ideally 15-40 varied images for a subject LoRA.")
        elif total < 12:
            warnings.append(f"{total} images is on the low side; 15-40 varied shots usually train better.")
        if ds["uncaptioned_count"] > 0:
            issues.append(f"{ds['uncaptioned_count']} image(s) have no caption. Run auto-captioning or write captions by hand.")

        small, tiny, hashes, dup_pairs, missing_trigger, short_caps = [], [], {}, [], [], []
        aspects: Dict[str, int] = {}
        for fr in ds["frames"]:
            w, h = fr["width"], fr["height"]
            if w and h:
                short_side = min(w, h)
                if short_side < 256:
                    tiny.append(fr["file_name"])
                elif short_side < base_resolution * 0.5:
                    small.append(fr["file_name"])
                r = w / h
                bucket = "1:1" if 0.95 <= r <= 1.05 else ("landscape" if r > 1.05 else "portrait")
                aspects[bucket] = aspects.get(bucket, 0) + 1
            if fr["has_caption"]:
                cap = fr["caption"]
                if trigger and trigger.lower() not in cap.lower():
                    missing_trigger.append(fr["file_name"])
                if len(cap.split()) < 4:
                    short_caps.append(fr["file_name"])
            try:
                with Image.open(fr["file_path"]) as im:
                    hsh = cls.average_hash(im)
                for other, ohash in hashes.items():
                    if cls.hamming(hsh, ohash) <= 3:
                        dup_pairs.append((other, fr["file_name"]))
                        break
                hashes[fr["file_name"]] = hsh
            except Exception:
                issues.append(f"'{fr['file_name']}' cannot be opened as an image.")

        if tiny:
            issues.append(f"{len(tiny)} image(s) are smaller than 256 px on the short side and will be blurry when upscaled: {', '.join(tiny[:4])}{'…' if len(tiny) > 4 else ''}")
        if small:
            warnings.append(f"{len(small)} image(s) are below half of the {base_resolution}px training resolution and will be upscaled.")
        if dup_pairs:
            warnings.append(f"{len(dup_pairs)} near-duplicate image(s) detected (e.g. {dup_pairs[0][0]} ≈ {dup_pairs[0][1]}). Duplicates over-weight a pose; consider deleting them.")
        if missing_trigger:
            warnings.append(f"{len(missing_trigger)} caption(s) do not contain the trigger token '{trigger}'. The trigger is added automatically at export, but consistent captions train better.")
        if short_caps:
            warnings.append(f"{len(short_caps)} caption(s) are very short (< 4 words).")
        if len(aspects) > 1:
            recommendations.append(f"Mixed aspect ratios detected ({', '.join(f'{k}: {v}' for k, v in aspects.items())}). Bucketing keeps every image undistorted.")

        aspect_info = cls.detect_dataset_aspect_ratio(project_dir)
        recommendations.append(f"Dominant format: {aspect_info['detected_ratio']} (median {aspect_info['native_resolution'][0]}×{aspect_info['native_resolution'][1]}). Bucket at {base_resolution}px → {aspect_info.get('recommended_1024') if base_resolution >= 1024 else aspect_info.get('recommended_512')}.")

        is_ready = not issues and total >= 5 and captioned == total
        if is_ready:
            recommendations.append("Dataset is fully captioned and ready to train.")
        return {
            "is_ready_for_training": is_ready,
            "total_frames": total,
            "captioned_frames": captioned,
            "uncaptioned_frames": ds["uncaptioned_count"],
            "trigger_token": trigger,
            "aspect_ratio": aspect_info["detected_ratio"],
            "native_resolution": aspect_info["native_resolution"],
            "aspect_float": aspect_info["aspect_float"],
            "aspect_distribution": aspects,
            "near_duplicates": [list(p) for p in dup_pairs],
            "tiny_images": tiny,
            "small_images": small,
            "captions_missing_trigger": missing_trigger,
            "issues": issues,
            "warnings": warnings,
            "recommendations": recommendations,
        }

    # ------------------------------------------------------------------ export
    @classmethod
    def export_for_kohya(cls, project_dir: str, repeats: int = 10, class_token: str = "", target_resolution: int = 1024, framing_mode: str = "bucket", ensure_trigger: bool = True) -> Dict[str, Any]:
        """Create ``Training/img/{repeats}_{trigger} {class}/`` with fitted images + captions.

        The same folder is consumed by the built-in trainer and by kohya
        sd-scripts.  A manifest with per-image fitted sizes and hashes is
        written to ``Training/dataset_manifest.json``.
        """
        from PIL import Image

        p_dir = Path(project_dir)
        from app.services.training_service import TrainingService  # late import: training_service imports this module

        if TrainingService.get_job_status(str(p_dir)).get("status") == "running":
            raise ValueError("Training is reading this dataset. Stop the run or wait for it to finish before exporting again.")
        meta = cls.load_project_meta(project_dir) or {}
        trigger = meta.get("trigger_token", "subject")
        class_token = (class_token or meta.get("subject_type") or "").strip()
        frames = [f for f in cls.get_project_dataset(project_dir, include_dims=False)["frames"] if f["has_caption"]]
        if not frames:
            raise ValueError("No captioned images found in Keyframes_Out to export.")
        if framing_mode not in FRAMING_MODES:
            raise ValueError(f"framing_mode must be one of {FRAMING_MODES}")

        training_dir = p_dir / "Training"
        img_root = training_dir / "img"
        if img_root.exists():
            shutil.rmtree(img_root)
        concept_folder_name = f"{repeats}_{trigger} {class_token}".strip()
        concept_dir = img_root / concept_folder_name
        concept_dir.mkdir(parents=True, exist_ok=True)

        items = []
        counts = {"upscaled": 0, "padded": 0, "cropped": 0}
        buckets: Dict[str, int] = {}
        for f in frames:
            src_img = Path(f["file_path"])
            dst_img = concept_dir / (src_img.stem + ".png")
            dst_txt = concept_dir / (src_img.stem + ".txt")
            try:
                with Image.open(src_img) as raw:
                    raw.load()
                    fitted, info = cls.fit_image(raw, framing_mode, target_resolution, bg_color=(255, 255, 255))
                    fitted.save(dst_img, "PNG", compress_level=2)
            except Exception as exc:
                raise ValueError(f"Unreadable reference image '{src_img.name}': {exc}") from exc
            caption = f["caption"].strip()
            if ensure_trigger and trigger and trigger.lower() not in caption.lower():
                caption = f"{trigger}, {caption}"
            dst_txt.write_text(caption, encoding="utf-8")
            if info.get("upscaled") or (info["fitted_width"] > info["original_width"] and info["fitted_height"] > info["original_height"]):
                counts["upscaled"] += 1
            if info.get("padded"):
                counts["padded"] += 1
            if info.get("cropped_px", 0) > 0:
                counts["cropped"] += 1
            bkey = f"{info['fitted_width']}x{info['fitted_height']}"
            buckets[bkey] = buckets.get(bkey, 0) + 1
            items.append({
                "filename": dst_img.name,
                "source_sha256": cls._sha256(src_img),
                "export_sha256": cls._sha256(dst_img),
                "caption_sha256": cls._sha256(dst_txt),
                "original_width": info["original_width"],
                "original_height": info["original_height"],
                "original_aspect": f"{info['original_width']}:{info['original_height']}",
                "fitted_width": info["fitted_width"],
                "fitted_height": info["fitted_height"],
                "framing_mode": framing_mode,
                "upscaled": bool(info.get("upscaled") or info["fitted_width"] > info["original_width"]),
                "cropped_px": info.get("cropped_px", 0),
                "caption": caption,
            })

        manifest = {
            "project_dir": str(p_dir.resolve()),
            "exported_at": datetime.now().isoformat(),
            "trigger_token": trigger,
            "concept_folder": concept_folder_name,
            "target_resolution": target_resolution,
            "framing_mode": framing_mode,
            "total_images": len(items),
            "total_upscaled": counts["upscaled"],
            "total_padded": counts["padded"],
            "total_cropped": counts["cropped"],
            "buckets": buckets,
            "repeats_per_image": repeats,
            "total_steps_estimate": len(items) * repeats,
            "images": items,
        }
        manifest_file = training_dir / "dataset_manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "format": "kohya_ss",
            "destination_dir": str(concept_dir.resolve()),
            "dataset_root": str(img_root.resolve()),
            "concept_folder": concept_folder_name,
            "exported_frames": len(items),
            "total_upscaled": counts["upscaled"],
            "total_padded": counts["padded"],
            "total_cropped": counts["cropped"],
            "buckets": buckets,
            "repeats": repeats,
            "target_resolution": target_resolution,
            "framing_mode": framing_mode,
            "manifest_file": str(manifest_file.resolve()),
            "total_steps_estimate": len(items) * repeats,
        }

    @staticmethod
    def get_dataset_manifest(project_dir: str) -> Dict[str, Any]:
        from PIL import Image

        p_dir = Path(project_dir)
        manifest_file = p_dir / "Training" / "dataset_manifest.json"
        if manifest_file.exists():
            try:
                return json.loads(manifest_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to read dataset manifest: %s", exc)
        meta = DatasetService.load_project_meta(project_dir) or {}
        base = int(meta.get("base_resolution", 1024))
        items = []
        upscaled = 0
        for p in DatasetService.list_images(p_dir / "Keyframes_Out"):
            txt = p.with_suffix(".txt")
            cap = txt.read_text(encoding="utf-8", errors="replace").strip() if txt.exists() else ""
            w = h = 0
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                pass
            bw, bh = DatasetService.compute_bucket(w, h, base) if w and h else (base, base)
            is_up = bool(w and h and (bw > w or bh > h))
            upscaled += int(is_up)
            items.append({"filename": p.name, "original_width": w, "original_height": h, "original_aspect": f"{w}:{h}" if h else "unknown",
                          "fitted_width": bw, "fitted_height": bh, "framing_mode": "bucket (preview)", "upscaled": is_up, "caption": cap})
        return {"project_dir": str(p_dir.resolve()), "exported_at": None, "target_resolution": base, "framing_mode": "bucket",
                "total_images": len(items), "total_upscaled": upscaled, "total_padded": 0, "total_cropped": 0,
                "repeats_per_image": 10, "total_steps_estimate": len(items) * 10, "images": items}

    @classmethod
    def export_for_comfyui(cls, project_dir: str) -> Dict[str, Any]:
        """Generic ``imagefolder`` export (metadata.jsonl) understood by diffusers, ai-toolkit, musubi and ComfyUI trainer nodes."""
        from PIL import Image

        p_dir = Path(project_dir)
        meta = cls.load_project_meta(project_dir) or {}
        trigger = meta.get("trigger_token", "")
        frames = [f for f in cls.get_project_dataset(project_dir, include_dims=False)["frames"] if f["has_caption"]]
        if not frames:
            raise ValueError("No captioned images found to export.")
        export_dir = p_dir / "Assets" / "ComfyUI_Dataset"
        export_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for f in frames:
            src_img = Path(f["file_path"])
            try:
                with Image.open(src_img) as image:
                    image.verify()
            except Exception as exc:
                raise ValueError(f"Unreadable reference image '{src_img.name}': {exc}") from exc
            caption = f["caption"].strip()
            if not caption:
                raise ValueError(f"Reference image '{src_img.name}' has an empty caption.")
            if trigger and trigger.lower() not in caption.lower():
                caption = f"{trigger}, {caption}"
            shutil.copy2(src_img, export_dir / src_img.name)
            (export_dir / src_img.with_suffix(".txt").name).write_text(caption, encoding="utf-8")
            lines.append(json.dumps({"file_name": src_img.name, "text": caption}))
        jsonl = export_dir / "metadata.jsonl"
        jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"format": "imagefolder", "destination_dir": str(export_dir.resolve()), "metadata_file": str(jsonl.resolve()), "exported_frames": len(frames)}
