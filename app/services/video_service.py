"""Video probing, frame scrubbing and automatic keyframe extraction.

Frames are handed to :class:`DatasetService` for distortion-free fitting, so
every extracted image already has training-ready dimensions.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from app.services.dataset_service import DatasetService

logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".gif"}


class VideoService:
    # ------------------------------------------------------------------ probing
    @staticmethod
    def get_video_info(video_path: str) -> Dict[str, Any]:
        p = Path(video_path)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps if fps > 0 else 0.0
            bucket_1024 = DatasetService.compute_bucket(width, height, 1024) if width and height else (1024, 1024)
            return {
                "file_path": str(p.resolve()),
                "file_name": p.name,
                "file_size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "fps": round(fps, 3),
                "total_frames": total_frames,
                "width": width,
                "height": height,
                "aspect_ratio": f"{width}:{height}",
                "training_bucket_1024": list(bucket_1024),
                "duration_seconds": round(duration, 2),
                "duration_formatted": VideoService._format_time(duration),
            }
        finally:
            cap.release()

    @staticmethod
    def list_project_videos(project_dir: str) -> List[Dict[str, Any]]:
        d = Path(project_dir) / "Input_Video"
        out = []
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
                    out.append({"file_name": f.name, "file_path": str(f.resolve()), "size_mb": round(f.stat().st_size / (1024 * 1024), 2)})
        return out

    @staticmethod
    def _read_frame(cap: cv2.VideoCapture, frame_index: int) -> Optional[np.ndarray]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index))
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        return frame

    @staticmethod
    def _to_pil(frame_bgr: np.ndarray):
        from PIL import Image

        return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    @staticmethod
    def get_frame(video_path: str, frame_index: int, format: str = "jpeg", quality: int = 85) -> Optional[str]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total > 0:
                frame_index = min(max(0, frame_index), total - 1)
            frame = VideoService._read_frame(cap, frame_index)
            if frame is None:
                return None
            ext = ".jpg" if format.lower() in ("jpg", "jpeg") else ".png"
            params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext == ".jpg" else [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
            ok, encoded = cv2.imencode(ext, frame, params)
            if not ok:
                return None
            mime = "image/jpeg" if ext == ".jpg" else "image/png"
            return f"data:{mime};base64,{base64.b64encode(encoded.tobytes()).decode('utf-8')}"
        finally:
            cap.release()

    # ------------------------------------------------------------------ extraction
    @staticmethod
    def _next_name(out_dir: Path, token: str, frame_index: int) -> str:
        name = f"{token}_{frame_index:06d}.png"
        n = 1
        while (out_dir / name).exists():
            name = f"{token}_{frame_index:06d}_{n}.png"
            n += 1
        return name

    @staticmethod
    def extract_and_save_frame(video_path: str, frame_index: int, output_dir: str, character_token: str = "subject", custom_name: Optional[str] = None,
                               framing_mode: str = "bucket", base_resolution: int = 1024) -> Dict[str, Any]:
        """Save one frame as a training-ready PNG (fitted, never stretched)."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            frame = VideoService._read_frame(cap, frame_index)
            if frame is None:
                raise ValueError(f"Failed to read frame at index {frame_index}")
        finally:
            cap.release()

        token = DatasetService.clean_token(character_token, fallback="frame")
        filename = (custom_name if custom_name.endswith(".png") else f"{custom_name}.png") if custom_name else VideoService._next_name(out_path, token, frame_index)
        dst = out_path / filename
        pil = VideoService._to_pil(frame)
        fitted, info = DatasetService.fit_image(pil, framing_mode, base_resolution)
        fitted.save(dst, "PNG", compress_level=2)
        timestamp = frame_index / fps if fps > 0 else 0.0
        return {
            "success": True,
            "file_name": filename,
            "file_path": str(dst.resolve()),
            "frame_index": frame_index,
            "timestamp_seconds": round(timestamp, 3),
            "timestamp_formatted": VideoService._format_time(timestamp),
            "width": info["fitted_width"],
            "height": info["fitted_height"],
            "source_width": info["original_width"],
            "source_height": info["original_height"],
            "framing_mode": info["framing_mode"],
            "character_token": token,
        }

    @staticmethod
    def _analyze(frame_bgr: np.ndarray) -> Dict[str, Any]:
        """Cheap per-frame stats: sharpness, average hash, HSV histogram."""
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        tiny = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
        avg = tiny.mean()
        bits = 0
        for i, v in enumerate(tiny.flatten()):
            if v > avg:
                bits |= 1 << i
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        brightness = float(gray.mean())
        return {"sharpness": sharp, "hash": bits, "hist": hist, "brightness": brightness}

    @staticmethod
    def auto_extract(video_path: str, output_dir: str, character_token: str = "subject", count: int = 24, method: str = "scene",
                     framing_mode: str = "bucket", base_resolution: int = 1024, min_sharpness: float = 15.0, dedupe_distance: int = 6,
                     start_frame: int = 0, end_frame: Optional[int] = None, progress: Optional[Any] = None) -> Dict[str, Any]:
        """Pick ``count`` sharp, distinct frames and save them training-ready.

        ``method``:
          - ``even``  : split the range into ``count`` windows and keep the sharpest
                        non-duplicate frame of each window.
          - ``scene`` : detect shot changes (HSV histogram correlation), then take
                        the sharpest frame(s) of each shot until ``count`` is reached.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                raise ValueError("Video reports zero frames.")
            end_frame = min(total - 1, end_frame if end_frame is not None else total - 1)
            start_frame = max(0, min(start_frame, end_frame))
            span = end_frame - start_frame + 1
            count = max(1, min(count, span))

            # Sample stride: analyse ~ 8 candidates per requested frame, at least 2/sec for scene mode
            stride = max(1, span // max(1, count * 8))
            if method == "scene":
                stride = max(1, min(stride, int(fps // 2) or 1))
            sample_idx = list(range(start_frame, end_frame + 1, stride))
            if progress:
                progress.set_total(len(sample_idx) + count)
                progress.log(f"Analysing {len(sample_idx)} candidate frames (stride {stride})…")

            stats: List[Dict[str, Any]] = []
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            current = start_frame
            # sequential read is far faster than seeking for each candidate
            while current <= end_frame:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if (current - start_frame) % stride == 0:
                    if progress and progress.cancelled:
                        break
                    s = VideoService._analyze(frame)
                    s["index"] = current
                    stats.append(s)
                    if progress:
                        progress.advance(1)
                current += 1

            if not stats:
                raise ValueError("No frames could be decoded from the selected range.")

            # scene segmentation
            segments: List[List[Dict[str, Any]]] = [[stats[0]]]
            for prev, cur in zip(stats, stats[1:]):
                corr = cv2.compareHist(prev["hist"], cur["hist"], cv2.HISTCMP_CORREL)
                if method == "scene" and corr < 0.72:
                    segments.append([cur])
                else:
                    segments[-1].append(cur)

            chosen: List[Dict[str, Any]] = []
            chosen_hashes: List[int] = []

            def usable(s: Dict[str, Any]) -> bool:
                if s["sharpness"] < min_sharpness:
                    return False
                if s["brightness"] < 8 or s["brightness"] > 247:
                    return False
                return all(DatasetService.hamming(s["hash"], h) > dedupe_distance for h in chosen_hashes)

            if method == "scene":
                # round-robin over shots, sharpest first inside each shot
                ordered = [sorted(seg, key=lambda s: -s["sharpness"]) for seg in segments]
                pointers = [0] * len(ordered)
                progress_made = True
                while len(chosen) < count and progress_made:
                    progress_made = False
                    for i, seg in enumerate(ordered):
                        while pointers[i] < len(seg):
                            cand = seg[pointers[i]]
                            pointers[i] += 1
                            if usable(cand):
                                chosen.append(cand)
                                chosen_hashes.append(cand["hash"])
                                progress_made = True
                                break
                        if len(chosen) >= count:
                            break
            else:
                window = max(1, len(stats) // count)
                for w in range(count):
                    block = sorted(stats[w * window:(w + 1) * window] or stats[-window:], key=lambda s: -s["sharpness"])
                    for cand in block:
                        if usable(cand):
                            chosen.append(cand)
                            chosen_hashes.append(cand["hash"])
                            break

            # top-up with the sharpest remaining distinct frames if we came up short
            if len(chosen) < count:
                for cand in sorted(stats, key=lambda s: -s["sharpness"]):
                    if len(chosen) >= count:
                        break
                    if cand not in chosen and usable(cand):
                        chosen.append(cand)
                        chosen_hashes.append(cand["hash"])

            chosen.sort(key=lambda s: s["index"])
        finally:
            cap.release()

        saved = []
        for s in chosen:
            if progress and progress.cancelled:
                break
            try:
                res = VideoService.extract_and_save_frame(video_path, s["index"], output_dir, character_token, framing_mode=framing_mode, base_resolution=base_resolution)
                res["sharpness"] = round(s["sharpness"], 1)
                saved.append(res)
            except Exception as exc:
                logger.warning("Failed to save frame %s: %s", s["index"], exc)
            if progress:
                progress.advance(1, f"Saved frame {s['index']} ({len(saved)}/{len(chosen)})")

        return {
            "success": True,
            "requested": count,
            "extracted": len(saved),
            "candidates_analysed": len(stats),
            "scenes_detected": len(segments) if method == "scene" else None,
            "method": method,
            "frames": saved,
        }

    @staticmethod
    def suggest_keyframe_candidates(video_path: str, max_candidates: int = 8) -> List[Dict[str, Any]]:
        """The frames where the picture changes most, spread over the video.  The score is measured; no pose is guessed."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                return []
            stride = max(1, total // 400)  # sample at most ~400 frames so long videos stay quick
            scores, prev = [], None
            for f_idx in range(0, total, stride):
                frame = VideoService._read_frame(cap, f_idx)
                if frame is None:
                    continue
                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
                if prev is not None:
                    scores.append((f_idx, float(np.mean(np.abs(small - prev)))))
                prev = small
            top = max((s for _, s in scores), default=0.0) or 1.0
            min_gap = max(1, total // (max_candidates * 2))
            chosen: List[Any] = []
            for f_idx, score in sorted(scores, key=lambda x: x[1], reverse=True):
                if len(chosen) < max_candidates and all(abs(f_idx - c) >= min_gap for c, _ in chosen):
                    chosen.append((f_idx, score))
            out = []
            for f_idx, score in sorted(chosen):
                sec = f_idx / fps
                out.append({"frame_index": f_idx, "timestamp": round(sec, 2), "timestamp_formatted": VideoService._format_time(sec), "change_score": round(score / top, 3),
                            "reason": f"Picture change is {round(100 * score / top)}% of the strongest change in this video"})
            return out
        finally:
            cap.release()

    @staticmethod
    def _format_time(seconds: float) -> str:
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds - int(seconds)) * 1000)
        return f"{hrs:02d}:{mins:02d}:{secs:02d}.{millis:03d}"
