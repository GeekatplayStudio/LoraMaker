import json
from pathlib import Path

import pytest
from PIL import Image

from app.core.config import settings
from app.services.dataset_service import DatasetService


def test_initialize_project_structure(temp_project_dir):
    meta = DatasetService.initialize_project(project_dir=temp_project_dir, project_name="TestProject", character_name="My Subject!", style_description="photograph", subject_type="product", base_resolution=768)
    assert meta["project_name"] == "TestProject"
    assert meta["trigger_token"] == "MySubject"
    assert meta["subject_type"] == "product"
    assert meta["base_resolution"] == 768
    for folder in settings.STANDARD_FOLDERS:
        assert (Path(temp_project_dir) / folder).is_dir(), folder
    assert DatasetService.load_project_meta(temp_project_dir)["character_name"] == "My Subject!"


def test_dataset_tracking_export_and_manifest(temp_project_dir):
    DatasetService.initialize_project(temp_project_dir, "ExportTest", "Pete", trigger_token="pete_v1")
    kf = Path(temp_project_dir) / "Keyframes_Out"
    sizes = [(1920, 1080), (1080, 1920), (800, 800)]
    for i, size in enumerate(sizes, 1):
        Image.new("RGB", size, (i * 20, 30, 40)).save(kf / f"pete_{i:04d}.png")
        (kf / f"pete_{i:04d}.txt").write_text(f"pose #{i}" if i > 1 else "pete_v1, pose #1", encoding="utf-8")

    summary = DatasetService.get_project_dataset(temp_project_dir)
    assert summary["total_count"] == 3 and summary["captioned_count"] == 3
    assert summary["frames"][0]["width"] == 1920

    res = DatasetService.export_for_kohya(temp_project_dir, repeats=10, target_resolution=1024, framing_mode="bucket")
    assert res["exported_frames"] == 3
    assert res["concept_folder"] == "10_pete_v1 character"  # class token = project subject_type
    dest = Path(res["destination_dir"])
    assert (dest / "pete_0001.png").exists() and (dest / "pete_0001.txt").exists()
    # trigger token is guaranteed at the front of every exported caption
    assert (dest / "pete_0002.txt").read_text(encoding="utf-8").startswith("pete_v1, ")
    assert (dest / "pete_0001.txt").read_text(encoding="utf-8") == "pete_v1, pose #1"
    with Image.open(dest / "pete_0001.png") as im:
        assert im.size == (1344, 768)
    with Image.open(dest / "pete_0002.png") as im:
        assert im.size == (768, 1344)
    with Image.open(dest / "pete_0003.png") as im:
        assert im.size == (1024, 1024)
    assert set(res["buckets"]) == {"1344x768", "768x1344", "1024x1024"}

    manifest = json.loads(Path(res["manifest_file"]).read_text(encoding="utf-8"))
    assert manifest["total_images"] == 3
    assert manifest["images"][0]["fitted_width"] == 1344 and manifest["images"][0]["fitted_height"] == 768
    assert DatasetService.get_dataset_manifest(temp_project_dir)["buckets"] == res["buckets"]

    comfy = DatasetService.export_for_comfyui(temp_project_dir)
    assert comfy["exported_frames"] == 3
    lines = Path(comfy["metadata_file"]).read_text(encoding="utf-8").strip().splitlines()
    assert all(json.loads(l)["text"].startswith("pete_v1") for l in lines)


def test_caption_update_and_delete(temp_project_dir):
    DatasetService.initialize_project(temp_project_dir, "EditTest", "Bendy")
    kf = Path(temp_project_dir) / "Keyframes_Out"
    img = kf / "Bendy_0001.png"
    img.write_bytes(b"image")
    res = DatasetService.update_frame_caption(str(img), "Bendy, updated caption")
    assert res["success"] is True
    assert (kf / "Bendy_0001.txt").read_text(encoding="utf-8") == "Bendy, updated caption"
    del_res = DatasetService.delete_frame_pair(str(img))
    assert del_res["success"] is True
    assert not img.exists() and not (kf / "Bendy_0001.txt").exists()


def test_export_rejects_corrupt_reference_image(temp_project_dir):
    DatasetService.initialize_project(temp_project_dir, "Integrity", "Bendy")
    kf = Path(temp_project_dir) / "Keyframes_Out"
    (kf / "Bendy_0001.png").write_bytes(b"not a png")
    (kf / "Bendy_0001.txt").write_text("Bendy, scan", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreadable reference image"):
        DatasetService.export_for_kohya(temp_project_dir)


def test_audit_flags_duplicates_small_images_and_missing_trigger(temp_project_dir):
    DatasetService.initialize_project(temp_project_dir, "Audit", "Cat", trigger_token="cat_v1")
    kf = Path(temp_project_dir) / "Keyframes_Out"
    base = Image.new("RGB", (900, 900), (10, 200, 30))
    for i in range(1, 6):
        base.save(kf / f"cat_{i:04d}.png")
        (kf / f"cat_{i:04d}.txt").write_text("cat_v1, a green square" if i < 5 else "a green square", encoding="utf-8")
    Image.new("RGB", (120, 120), (0, 0, 0)).save(kf / "cat_tiny.png")
    (kf / "cat_tiny.txt").write_text("cat_v1, tiny", encoding="utf-8")
    audit = DatasetService.audit_dataset(temp_project_dir)
    assert audit["total_frames"] == 6
    assert audit["is_ready_for_training"] is False  # tiny image is an issue
    assert audit["tiny_images"] == ["cat_tiny.png"]
    assert len(audit["near_duplicates"]) >= 3
    assert audit["captions_missing_trigger"] == ["cat_0005.txt".replace(".txt", ".png")]


def test_import_images_fits_and_copies_captions(temp_project_dir, tmp_path):
    DatasetService.initialize_project(temp_project_dir, "Import", "Dog", trigger_token="dog_v1", base_resolution=512)
    src = tmp_path / "src"
    src.mkdir()
    Image.new("RGB", (1600, 900), (1, 2, 3)).save(src / "photo1.jpg")
    (src / "photo1.txt").write_text("dog running", encoding="utf-8")
    Image.new("RGB", (600, 900), (1, 2, 3)).save(src / "photo2.png")
    res = DatasetService.import_images(temp_project_dir, str(src))
    assert res["imported"] == 2
    kf = Path(temp_project_dir) / "Keyframes_Out"
    files = sorted(p.name for p in kf.glob("*.png"))
    assert files == ["dog_v1_00001.png", "dog_v1_00002.png"]
    assert (kf / "dog_v1_00001.txt").read_text(encoding="utf-8") == "dog running"
    with Image.open(kf / "dog_v1_00001.png") as im:
        assert im.size == (640, 384)
