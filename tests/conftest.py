import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.evaluation_service import EvaluationService  # noqa: E402

# Kept so the opt-in end-to-end test can restore real inference after the autouse mock below.
REAL_PIPE_LOADER = EvaluationService.__dict__["get_real_diffusion_pipe"]


@pytest.fixture(scope="session")
def sample_video_path(tmp_path_factory):
    """Synthetic MP4 (bouncing shape + frame counter) for seek / probe / cut tests."""
    tmp_dir = tmp_path_factory.mktemp("video_data")
    video_file = tmp_dir / "sample_clip.mp4"
    width, height, fps, num_frames = 512, 512, 24.0, 48
    out = cv2.VideoWriter(str(video_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        cx, cy = int(256 + 100 * np.sin(i * 0.2)), int(256 + 60 * np.cos(i * 0.2))
        cv2.circle(frame, (cx, cy), 50, (230, 230, 230), -1)
        cv2.circle(frame, (cx - 15, cy - 10), 10, (20, 20, 20), -1)
        cv2.circle(frame, (cx + 15, cy - 10), 10, (20, 20, 20), -1)
        cv2.putText(frame, f"Frame {i:03d}", (30, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        out.write(frame)
    out.release()
    return str(video_file)


@pytest.fixture
def temp_project_dir():
    """Fresh temporary project directory."""
    temp_dir = tempfile.mkdtemp(prefix="loramaker_test_project_")
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture(autouse=True)
def mock_external_heavy_services(monkeypatch):
    """Unit/integration tests never load diffusion models or call an LLM.  The e2e test restores the real loader."""
    from app.agents.story_agent import StoryAgent

    monkeypatch.setattr(EvaluationService, "get_real_diffusion_pipe", classmethod(lambda cls, *args, **kwargs: None))
    monkeypatch.setattr(StoryAgent, "_get_best_llm_model", classmethod(lambda cls, *args, **kwargs: None))


@pytest.fixture(autouse=True)
def isolated_user_state(request, monkeypatch, tmp_path_factory):
    """Tests never touch the real ``user_settings.json`` / probe cache and never import torch in a trainer environment.

    Without this, a test run rewrites the user's own settings, and two runs side by side corrupt them."""
    if request.module.__name__.endswith("test_e2e_real_training"):
        yield  # opt-in: exists to exercise the real installation
        return
    from app.core.config import settings
    from app.services.env_probe import EnvProbe
    from app.services.settings_service import SettingsService

    state = tmp_path_factory.mktemp("user_state")
    saved = {k: getattr(settings, k) for k in ("COMFYUI_ROOT", "MODELS_DIR", "KOHYA_ROOT", "KOHYA_PYTHON", "OLLAMA_HOST")}
    for var in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME"):
        if var in os.environ:
            monkeypatch.setenv(var, os.environ[var])
        else:
            monkeypatch.delenv(var, raising=False)
    env_before = {v: os.environ.get(v) for v in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME")}
    monkeypatch.setattr(SettingsService, "SETTINGS_FILE", state / "user_settings.json")
    monkeypatch.setattr(EnvProbe, "CACHE_FILE", state / "trainer_probes.json")
    monkeypatch.setattr(EnvProbe, "_memory", {})
    monkeypatch.setattr(EnvProbe, "_running", {})
    if not request.node.get_closest_marker("real_probe"):
        monkeypatch.setattr(EnvProbe, "_execute", staticmethod(lambda python_exe, code, args, cwd: {"ok": False, "python": python_exe, "reason": "not checked in unit tests"}))
    yield
    for key, value in saved.items():
        setattr(settings, key, value)
    for var, value in env_before.items():
        if value is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = value


def e2e_enabled() -> bool:
    return os.environ.get("LORAMAKER_E2E", "") == "1"
