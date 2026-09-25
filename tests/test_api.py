from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_api_health_and_index():
    assert client.get("/").status_code == 200
    info = client.get("/api/system/info").json()
    assert info["app_name"] == "Geekatplay LoRA Maker"


def test_api_project_lifecycle(temp_project_dir):
    init_res = client.post("/api/projects/init", json={"project_dir": temp_project_dir, "project_name": "API_Project", "character_name": "Robot", "trigger_token": "robot v1!", "style_description": "3d render", "subject_type": "character", "subject_description": "a small silver robot"})
    assert init_res.status_code == 200
    data = init_res.json()
    assert data["success"] is True
    assert data["project"]["trigger_token"] == "robotv1"
    assert data["project"]["subject_description"] == "a small silver robot"
    info = client.get(f"/api/projects/info?project_dir={temp_project_dir}").json()
    assert info["metadata"]["character_name"] == "Robot"
    assert info["dataset"]["total_count"] == 0
    upd = client.post("/api/projects/update", json={"project_dir": temp_project_dir, "style_token": "photo", "base_resolution": 768})
    assert upd.status_code == 200 and upd.json()["project"]["base_resolution"] == 768


def test_api_video_probe_cut_and_auto_extract(sample_video_path, temp_project_dir):
    client.post("/api/projects/init", json={"project_dir": temp_project_dir, "project_name": "VideoCutTest", "character_name": "Hero", "trigger_token": "hero_v1", "base_resolution": 512})
    v_info = client.get(f"/api/video/info?video_path={sample_video_path}").json()
    assert v_info["total_frames"] == 48
    assert "data:image/jpeg;base64," in client.get(f"/api/video/frame?video_path={sample_video_path}&frame_index=5").json()["image_data"]

    cut = client.post("/api/video/cut_frame", json={"video_path": sample_video_path, "frame_index": 12, "project_dir": temp_project_dir, "auto_caption": False})
    assert cut.status_code == 200
    cut_data = cut.json()
    assert cut_data["frame"]["file_name"] == "hero_v1_000012.png"
    assert (cut_data["frame"]["width"], cut_data["frame"]["height"]) == (512, 512)

    job = client.post("/api/video/auto_extract", json={"video_path": sample_video_path, "project_dir": temp_project_dir, "count": 4, "method": "even", "min_sharpness": 0, "dedupe_distance": 0, "auto_caption": False}).json()
    assert job["success"] is True
    import time

    for _ in range(100):
        st = client.get(f"/api/video/job?job_id={job['job_id']}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert st["status"] == "completed", st
    assert st["result"]["extracted"] == 4
    frames = client.get(f"/api/datasets/frames?project_dir={temp_project_dir}").json()
    assert frames["total_count"] == 5


def test_api_captions_and_dataset(temp_project_dir):
    client.post("/api/projects/init", json={"project_dir": temp_project_dir, "project_name": "CaptionTest", "character_name": "Subject"})
    img_path = Path(temp_project_dir) / "Keyframes_Out" / "Subject_00001.png"
    img_path.write_bytes(b"dummy")
    assert client.put("/api/datasets/caption", json={"image_path": str(img_path), "caption": "Subject, smiling"}).status_code == 200
    frames = client.get(f"/api/datasets/frames?project_dir={temp_project_dir}").json()
    assert frames["total_count"] == 1 and frames["captioned_count"] == 1
    models = client.get("/api/captions/models").json()
    assert "vision_models" in models and "caption_styles" in models
    assert client.get(f"/api/captions/batch/status?project_dir={temp_project_dir}").json()["status"] == "idle"


def test_api_supervisor_endpoints(temp_project_dir):
    models_res = client.get("/api/supervisor/models")
    assert models_res.status_code == 200
    assert "best_vision_model" in models_res.json()
    chat = client.post("/api/supervisor/chat", json={"message": "Which models are supported?", "project_dir": temp_project_dir}).json()
    assert chat["tool_called"] == "get_available_models"
    assert "Available trainers" in chat["reply"]
    script = client.post("/api/supervisor/script", json={"character_name": "hero_v1", "premise": "Escaping an assembly line", "num_scenes": 2, "project_dir": temp_project_dir}).json()
    assert len(script["script"]["scenes"]) == 2


def test_api_training_endpoints(temp_project_dir):
    client.post("/api/projects/init", json={"project_dir": temp_project_dir, "project_name": "TrainAPITest", "character_name": "Subject"})
    caps = client.get("/api/training/capabilities?include_models=false").json()
    assert {a["id"] for a in caps["architectures"]} >= {"sdxl-1.0", "sd-1.5", "flux-1-dev"}
    prof = client.get("/api/training/profile?base_model_id=flux-1-dev").json()
    assert prof["recommended_parameters"]["rank"] == 16
    tune = client.get(f"/api/training/auto_tune?project_dir={temp_project_dir}&base_model=sd-1.5").json()
    assert tune["family"] == "sd15" and tune["resolution"] in (512, 768)
    audit = client.get(f"/api/training/audit?project_dir={temp_project_dir}").json()
    assert audit["is_ready_for_training"] is False
    assert client.get(f"/api/training/status?project_dir={temp_project_dir}").json()["status"] == "idle"
    runtime = client.get("/api/system/runtime").json()
    assert "builtin" in runtime and "kohya" in runtime
