"""Trainer environment checks: never block a page, never call a slow computer a broken trainer."""
import sys
import time
from pathlib import Path

import pytest

import app.services.env_probe as env_probe
from app.services.env_probe import EnvProbe
from app.services.musubi_service import MusubiService
from app.services.runtime_service import RuntimeService
from app.services.settings_service import SettingsService
from app.services.training_service import TrainingService

pytestmark = pytest.mark.real_probe


def _settle(timeout=180):  # a real "import torch" can take a minute on a busy machine
    end = time.time() + timeout
    while EnvProbe._running and time.time() < end:
        time.sleep(0.05)
    assert not EnvProbe._running


def test_non_blocking_check_answers_immediately_then_has_the_result():
    code = "import time; time.sleep(1.5); print('some library notice'); print('OK 1.0')"
    t = time.time()
    first = EnvProbe.check("t", sys.executable, code, wait=False)
    assert time.time() - t < 1.0
    assert first["checking"] is True and first["ok"] is False
    _settle()
    again = EnvProbe.check("t", sys.executable, code, wait=False)
    assert again["ok"] is True and "checking" not in again and again["reason"] == "OK 1.0"


def test_success_survives_restart_and_is_dropped_when_environment_changes(tmp_path, monkeypatch):
    watched = tmp_path / "HEAD"
    watched.write_text("a")
    assert EnvProbe.check("t", sys.executable, "print('OK')", watch=[watched])["ok"]
    monkeypatch.setattr(EnvProbe, "_memory", {})          # "restart"
    monkeypatch.setattr(EnvProbe, "_disk_loaded_from", None)
    monkeypatch.setattr(EnvProbe, "_execute", staticmethod(lambda *a: {"ok": False, "reason": "ran again"}))
    assert EnvProbe.check("t", sys.executable, "print('OK')", watch=[watched])["ok"]
    import os

    os.utime(watched, (1, 1))
    assert EnvProbe.check("t", sys.executable, "print('OK')", watch=[watched])["reason"] == "ran again"


def test_timeout_is_not_remembered_as_broken(monkeypatch):
    monkeypatch.setattr(env_probe, "PROBE_TIMEOUT_SECONDS", 0.3)
    slow = "import time; time.sleep(1.0); print('OK')"
    assert EnvProbe.check("t", sys.executable, slow)["timed_out"] is True
    monkeypatch.setattr(env_probe, "PROBE_TIMEOUT_SECONDS", 30)
    assert EnvProbe.check("t", sys.executable, slow)["ok"] is True


def test_real_failure_reports_the_reason():
    res = EnvProbe.check("t", sys.executable, "import a_module_that_does_not_exist")
    assert res["ok"] is False and "a_module_that_does_not_exist" in res["reason"] and not res.get("checking")


def test_slow_kohya_and_musubi_are_checking_not_unavailable(tmp_path, monkeypatch):
    (tmp_path / "library").mkdir()
    scripts = tmp_path / "src" / "musubi_tuner"
    scripts.mkdir(parents=True)
    (scripts / "zimage_train_network.py").write_text("")
    cfg = {"KOHYA_ROOT": str(tmp_path), "KOHYA_PYTHON": sys.executable, "MUSUBI_ROOT": str(tmp_path), "MUSUBI_PYTHON": sys.executable}
    monkeypatch.setattr(SettingsService, "get_user_settings", classmethod(lambda cls: cfg))
    monkeypatch.setattr(EnvProbe, "_execute", staticmethod(lambda *a: {"ok": False, "timed_out": True, "reason": "busy"}))
    for status in (RuntimeService.kohya_status, MusubiService.status):
        assert status(wait=False)["checking"] is True
        assert status(wait=True)["checking"] is True
    _settle()


def test_capabilities_flag_architectures_whose_trainer_is_still_checking(monkeypatch):
    pending = {"available": False, "checking": True, "reason": "Checking"}
    monkeypatch.setattr(MusubiService, "status", classmethod(lambda cls, wait=True: pending))
    monkeypatch.setattr(RuntimeService, "kohya_status", classmethod(lambda cls, wait=True: {"available": False, "reason": "not configured"}))
    caps = TrainingService.get_training_capabilities(include_models=False, wait=False)
    by_id = {a["id"]: a for a in caps["architectures"]}
    assert caps["checking"] is True
    assert by_id["z-image-base"]["checking"] is True
    assert by_id["flux-1-dev"]["checking"] is False
    _settle()


def test_ollama_localhost_skips_the_slow_ipv6_attempt_on_windows(monkeypatch):
    import app.services.vision_service as vs

    seen = []
    monkeypatch.setattr(vs.ollama, "Client", lambda host, timeout=None: seen.append(host))
    for system, host in [("Windows", "http://localhost:11434"), ("Windows", "http://localhost.example:11434"), ("Linux", "http://localhost:11434")]:
        monkeypatch.setattr(vs.platform, "system", lambda s=system: s)
        monkeypatch.setattr(vs.settings, "OLLAMA_HOST", host)
        vs.ollama_client()
    assert seen == ["http://127.0.0.1:11434", "http://localhost.example:11434", "http://localhost:11434"]


def test_custom_ollama_address_survives_a_restart(monkeypatch):
    from app.core.config import settings

    SettingsService.SETTINGS_FILE.write_text('{"OLLAMA_HOST": "http://192.168.1.5:11434"}', encoding="utf-8")
    monkeypatch.setattr(settings, "OLLAMA_HOST", "http://localhost:11434")  # what a fresh process starts with
    SettingsService.apply_env_from_settings()
    assert settings.OLLAMA_HOST == "http://192.168.1.5:11434"
