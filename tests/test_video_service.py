from pathlib import Path

from PIL import Image

from app.services.video_service import VideoService


def test_video_metadata_extraction(sample_video_path):
    info = VideoService.get_video_info(sample_video_path)
    assert info["total_frames"] == 48
    assert info["width"] == 512 and info["height"] == 512
    assert info["fps"] == 24.0
    assert info["training_bucket_1024"] == [1024, 1024]


def test_get_frame_base64(sample_video_path):
    data_uri = VideoService.get_frame(sample_video_path, 10)
    assert data_uri and data_uri.startswith("data:image/jpeg;base64,")


def test_extract_and_save_frame_is_training_ready(sample_video_path, temp_project_dir):
    res = VideoService.extract_and_save_frame(sample_video_path, 5, temp_project_dir, "hero_v1", framing_mode="bucket", base_resolution=768)
    assert res["success"] is True
    assert res["file_name"] == "hero_v1_000005.png"
    assert (res["width"], res["height"]) == (768, 768)
    assert (res["source_width"], res["source_height"]) == (512, 512)
    with Image.open(res["file_path"]) as im:
        assert im.size == (768, 768)
    # second cut of the same frame does not overwrite
    res2 = VideoService.extract_and_save_frame(sample_video_path, 5, temp_project_dir, "hero_v1")
    assert res2["file_name"] == "hero_v1_000005_1.png"


def test_extract_native_keeps_size(sample_video_path, temp_project_dir):
    res = VideoService.extract_and_save_frame(sample_video_path, 3, temp_project_dir, "hero_v1", framing_mode="native")
    assert (res["width"], res["height"]) == (512, 512)


def test_auto_extract_even_and_scene(sample_video_path, temp_project_dir):
    res = VideoService.auto_extract(sample_video_path, temp_project_dir, "hero_v1", count=6, method="even", base_resolution=512, min_sharpness=0.0, dedupe_distance=0)
    assert res["extracted"] == 6
    assert len(list(Path(temp_project_dir).glob("hero_v1_*.png"))) == 6
    indices = [f["frame_index"] for f in res["frames"]]
    assert indices == sorted(indices)
    res2 = VideoService.auto_extract(sample_video_path, str(Path(temp_project_dir) / "scene"), "hero_v1", count=4, method="scene", base_resolution=512, min_sharpness=0.0, dedupe_distance=0)
    assert 1 <= res2["extracted"] <= 4
    assert res2["scenes_detected"] >= 1


def test_suggest_keyframe_candidates(sample_video_path):
    cands = VideoService.suggest_keyframe_candidates(sample_video_path, max_candidates=4)
    assert len(cands) == 4
    frames = [c["frame_index"] for c in cands]
    assert frames == sorted(frames) and min(b - a for a, b in zip(frames, frames[1:])) >= 48 // 8
    assert max(c["change_score"] for c in cands) == 1.0
    assert not any("suggested_pose" in c for c in cands)  # a pose label would be a guess
