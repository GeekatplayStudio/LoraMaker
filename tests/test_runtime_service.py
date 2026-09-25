from pathlib import Path

from app.core.config import AppSettings
from app.services.runtime_service import RuntimeService


def test_discover_uses_configured_roots_and_finds_scripts(tmp_path):
    comfy_root = tmp_path / "comfy"
    (comfy_root / "models" / "checkpoints").mkdir(parents=True)
    (comfy_root / "models" / "loras").mkdir()
    kohya_checkout = tmp_path / "kohya"
    scripts = kohya_checkout / "sd-scripts"
    (scripts / "library").mkdir(parents=True)
    (scripts / "sdxl_train_network.py").write_text("# test", encoding="utf-8")
    (scripts / "flux_train_network.py").write_text("# test", encoding="utf-8")

    discovered = RuntimeService.discover(AppSettings(COMFYUI_ROOT=comfy_root, KOHYA_ROOT=kohya_checkout))
    assert discovered["comfyui"]["exists"] is True
    assert discovered["comfyui"]["checkpoints_exists"] is True
    assert discovered["comfyui"]["loras_exists"] is True
    assert discovered["kohya"][0]["sd_scripts_root"] == str(scripts.resolve())
    assert discovered["kohya"][0]["sdxl_train_network.py_exists"] is True
    assert discovered["kohya"][0]["flux_train_network.py_exists"] is True


def test_discover_handles_unconfigured_paths(tmp_path):
    discovered = RuntimeService.discover(AppSettings(COMFYUI_ROOT=None, KOHYA_ROOT=None))
    assert discovered["comfyui"]["exists"] is False
    assert discovered["kohya"] == []


def test_kohya_status_reports_reason_when_not_configured(monkeypatch):
    from app.services.settings_service import SettingsService

    monkeypatch.setattr(SettingsService, "get_user_settings", classmethod(lambda cls: {"KOHYA_ROOT": "", "KOHYA_PYTHON": ""}))
    st = RuntimeService.kohya_status()
    assert st["available"] is False
    assert "not configured" in st["reason"]


def test_kohya_status_rejects_folder_without_library(tmp_path, monkeypatch):
    from app.services.settings_service import SettingsService

    monkeypatch.setattr(SettingsService, "get_user_settings", classmethod(lambda cls: {"KOHYA_ROOT": str(tmp_path), "KOHYA_PYTHON": ""}))
    st = RuntimeService.kohya_status()
    assert st["available"] is False
    assert "library" in st["reason"]


def test_runtime_profile_is_serializable(tmp_path):
    profile = RuntimeService.runtime_profile(AppSettings(COMFYUI_ROOT=tmp_path / "comfy", KOHYA_ROOT=tmp_path / "kohya"))
    assert profile["accelerator"]["backend"] in {"cpu", "cuda", "mps"}
    assert isinstance(profile["accelerator"]["torch_available"], bool)
    assert "installations" in profile
