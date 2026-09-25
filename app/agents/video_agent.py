from typing import Any, Dict

from app.services.dataset_service import DatasetService
from app.services.video_service import VideoService


class VideoAgent:
    """Video specialist: source suitability, bucketing recommendation and extraction plan."""

    @staticmethod
    def analyze_source_video(video_path: str) -> Dict[str, Any]:
        info = VideoService.get_video_info(video_path)
        fps, width, height = info["fps"], info["width"], info["height"]
        aspect = width / height if height else 1.0
        b1024 = DatasetService.compute_bucket(width, height, 1024) if width and height else (1024, 1024)
        b512 = DatasetService.compute_bucket(width, height, 512) if width and height else (512, 512)
        orientation = "square" if 0.95 <= aspect <= 1.05 else ("landscape" if aspect > 1.05 else "portrait")
        notes = []
        if fps < 20:
            notes.append("Low frame rate (<20 fps): expect fewer distinct poses per second.")
        short_side = min(width, height)
        if short_side < 512:
            notes.append(f"Short side is {short_side}px; frames will be upscaled for 1024px training. Prefer a higher-resolution source or train SD1.5 at 512px.")
        elif short_side < 900:
            notes.append(f"Short side is {short_side}px: fine for SD1.5 (512px) and acceptable for SDXL (mild upscale).")
        else:
            notes.append(f"{width}x{height} is a good source for 1024px training.")
        seconds = info["duration_seconds"]
        suggested = int(max(8, min(60, seconds / 2))) if seconds else 24
        return {
            **info,
            "orientation": orientation,
            "recommended_bucket": f"{orientation}: {b1024[0]}x{b1024[1]} at 1024px, {b512[0]}x{b512[1]} at 512px",
            "suggested_frame_count": suggested,
            "quality_assessment": "High" if short_side >= 900 and fps >= 23 else "Standard",
            "video_agent_notes": notes,
        }
