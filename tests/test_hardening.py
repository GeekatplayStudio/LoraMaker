"""Stop / start safety, trainer option conflicts and file-access limits."""
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest
from fastapi.testclient import TestClient

from app.core.architectures import ARCHITECTURE_BY_ID
from app.core.paths import PathNotAllowed, ensure_allowed_file, safe_filename
from app.main import LOCAL_ORIGINS, app
from app.services.dataset_service import DatasetService
from app.services.training_service import TrainingService

client = TestClient(app)


# --------------------------------------------------------------------------- stop / start
def test_stop_ends_the_whole_process_tree(temp_project_dir):
    """accelerate launch -> trainer: the grandchild holds the GPU, so it has to die too."""
    child = "import time; time.sleep(60)"
    parent = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}]).wait()"
    proc = subprocess.Popen([sys.executable, "-c", parent])
    key = str(Path(temp_project_dir).resolve())
    TrainingService._active_jobs[key] = {"status": "running", "log": [], "loss_history": []}
    TrainingService._active_procs[key] = proc
    tree = []
    try:
        def trainer_running():
            return any(child in " ".join(p.cmdline()) and "Popen" not in " ".join(p.cmdline()) for p in tree)
        end = time.time() + 20
        while time.time() < end:
            tree = psutil.Process(proc.pid).children(recursive=True)
            if trainer_running():
                break
            time.sleep(0.1)
        assert trainer_running()
        assert TrainingService.stop_training(temp_project_dir)["status"] == "stopped"
        _, alive = psutil.wait_procs(tree, timeout=5)
        assert alive == [] and proc.poll() is not None
    finally:
        for p in tree:
            if p.is_running():
                p.kill()
        TrainingService._active_jobs.pop(key, None)
        TrainingService._active_procs.pop(key, None)


def test_second_start_is_rejected_while_the_first_is_preparing(temp_project_dir, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def slow_start(cls, project_dir, *a, **k):
        entered.set()
        release.wait(10)
        return {"status": "started"}

    monkeypatch.setattr(TrainingService, "_start", classmethod(slow_start))
    results = []
    t = threading.Thread(target=lambda: results.append(TrainingService.start_training_pipeline(temp_project_dir)))
    t.start()
    assert entered.wait(5)
    with pytest.raises(ValueError, match="already in progress"):
        TrainingService.start_training_pipeline(temp_project_dir)
    release.set()
    t.join(5)
    assert results == [{"status": "started"}]
    assert TrainingService.start_training_pipeline(temp_project_dir) == {"status": "started"}  # the reservation is released


# --------------------------------------------------------------------------- options the trainers refuse
@pytest.mark.parametrize("arch,backend,expected", [
    ("flux-1-dev", "kohya", {"shuffle_tags", "caption_dropout"}),
    ("sd3-medium", "kohya", {"shuffle_tags", "caption_dropout"}),
    ("sdxl-1.0", "kohya", set()),
    ("sdxl-1.0", "builtin", set()),
    ("z-image-base", "musubi", {"shuffle_tags", "caption_dropout", "flip_aug", "noise_offset"}),
])
def test_incompatible_options_are_switched_off_and_named(arch, backend, expected):
    cfg = {"shuffle_tags": True, "caption_dropout": 0.05, "flip_aug": True, "noise_offset": 0.03, "min_snr_gamma": 0.0, "train_text_encoder": False}
    dropped = TrainingService._drop_unsupported_options(backend, ARCHITECTURE_BY_ID[arch], cfg)
    assert set(dropped) == expected
    assert all(not cfg[name] for name in expected)
    assert all(cfg[name] for name in {"shuffle_tags", "caption_dropout", "flip_aug", "noise_offset"} - expected)


# --------------------------------------------------------------------------- file access
def test_safe_filename_strips_directories_and_bad_chars():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename('a<b>:"c".mp4') == "abc.mp4"
    assert safe_filename("   ") == "upload"


def test_ensure_allowed_file_checks_type_and_project(temp_project_dir, tmp_path):
    loose = tmp_path / "loose.png"
    loose.write_bytes(b"png")
    assert ensure_allowed_file(str(loose), {".png"}) == loose.resolve()
    with pytest.raises(PathNotAllowed):
        ensure_allowed_file(str(loose), {".png"}, within_project=True)
    DatasetService.initialize_project(temp_project_dir, "P", "C")
    inside = Path(temp_project_dir) / "Keyframes_Out" / "f.png"
    inside.write_bytes(b"png")
    assert ensure_allowed_file(str(inside), {".png"}, within_project=True) == inside.resolve()


def test_api_refuses_files_outside_a_project(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    loose = tmp_path / "loose.png"
    loose.write_bytes(b"png")
    assert client.get("/api/datasets/image", params={"image_path": str(secret)}).status_code == 403
    assert client.get("/api/video/stream", params={"video_path": str(secret)}).status_code == 403
    assert client.request("DELETE", "/api/datasets/frame", json={"image_path": str(loose)}).status_code == 403
    assert client.put("/api/datasets/caption", json={"image_path": str(loose), "caption": "x"}).status_code == 403
    assert client.post("/api/captions/generate", json={"image_path": str(loose)}).status_code == 403
    assert loose.exists() and not loose.with_suffix(".txt").exists()


def test_project_images_can_still_be_captioned_and_deleted(temp_project_dir):
    DatasetService.initialize_project(temp_project_dir, "P", "C")
    image = Path(temp_project_dir) / "Keyframes_Out" / "f.png"
    image.write_bytes(b"png")
    assert client.put("/api/datasets/caption", json={"image_path": str(image), "caption": "hello"}).status_code == 200
    assert image.with_suffix(".txt").read_text(encoding="utf-8").strip() == "hello"
    assert client.request("DELETE", "/api/datasets/frame", json={"image_path": str(image)}).status_code == 200
    assert not image.exists()


def test_other_websites_cannot_call_the_api():
    preflight = {"Access-Control-Request-Method": "DELETE", "Access-Control-Request-Headers": "content-type"}
    evil = client.options("/api/datasets/frame", headers={"Origin": "https://evil.example", **preflight})
    assert "access-control-allow-origin" not in evil.headers
    ok = client.options("/api/datasets/frame", headers={"Origin": LOCAL_ORIGINS[0], **preflight})
    assert ok.headers["access-control-allow-origin"] == LOCAL_ORIGINS[0]


def test_upload_requires_project_and_video_type(temp_project_dir, sample_video_path):
    data = Path(sample_video_path).read_bytes()

    def upload(name, project=temp_project_dir):
        return client.post("/api/video/upload", data={"project_dir": str(project)}, files={"file": (name, data, "video/mp4")})

    assert upload("a.mp4").status_code == 400  # not a project yet
    DatasetService.initialize_project(temp_project_dir, "Up", "C")
    assert upload("notes.txt").status_code == 400
    res = upload("../../escape.mp4")
    assert res.status_code == 200, res.text
    assert Path(res.json()["saved_path"]) == (Path(temp_project_dir) / "Input_Video" / "escape.mp4").resolve()
