"""Captioning must always say what it is doing and must fail fast, with the reason, when Ollama does not answer."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services import vision_service
from app.services.job_service import JobService
from app.services.vision_service import VisionService


def make_project(root: str, n: int = 3) -> str:
    out = Path(root) / "Keyframes_Out"
    out.mkdir(parents=True)
    for i in range(n):
        cv2.imwrite(str(out / f"tok_{i:03d}.png"), np.full((64, 64, 3), 40 * (i + 1), dtype=np.uint8))
    (Path(root) / "project.json").write_text(json.dumps({"trigger_token": "tok_v1", "subject_description": "a robot"}), encoding="utf-8")
    return root


class FakeOllama:
    """Stands in for ollama.Client: streams words, or fails the way a dead or stuck server does."""

    def __init__(self, words=("tok_v1", " standing", " in", " a", " red", " room"), fail=None, capabilities=("vision",), loaded=True, installed=("fake-vl:1",)):
        self.words, self.fail, self.capabilities, self.loaded, self.installed = words, fail, capabilities, loaded, installed
        self.calls = []
        self._client = self          # .close() is what Cancel calls
        self.closed = False

    def close(self):
        self.closed = True

    def list(self):
        if self.fail == "offline":
            raise ConnectionError("All connection attempts failed")
        return {"models": [{"model": n} for n in self.installed]}

    def show(self, name):
        return {"capabilities": list(self.capabilities)}

    def ps(self):
        return {"models": [{"model": "fake-vl:1", "size": 100, "size_vram": 100}] if self.loaded else []}

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail == "hang":
            raise TimeoutError("timed out")
        if not kwargs.get("stream"):
            self.loaded = True
            return {"response": ""}
        def stream():
            for w in self.words:
                yield {"response": w}
            yield {"response": "", "done": True, "eval_count": len(self.words), "load_duration": 2_000_000_000, "prompt_eval_duration": 500_000_000, "eval_duration": 1_000_000_000}
        return stream()


def use(monkeypatch, fake):
    monkeypatch.setattr(VisionService, "_client", classmethod(lambda cls, timeout=None: fake))
    monkeypatch.setattr(VisionService, "get_best_vision_model", classmethod(lambda cls: "fake-vl:1"))
    return fake


def run_job(fn, timeout=20):
    job = JobService.start("caption_batch", fn, scope=f"test-{time.time()}")
    end = time.time() + timeout
    while job["status"] == "running" and time.time() < end:
        time.sleep(0.02)
    return job


def test_streamed_caption_reports_every_stage(temp_project_dir, monkeypatch):
    fake = use(monkeypatch, FakeOllama())
    img = Path(make_project(temp_project_dir, 1)) / "Keyframes_Out" / "tok_000.png"
    seen = []
    res = VisionService.generate_caption(str(img), "tok_v1", model_name="fake-vl:1", on_event=lambda phase, text, **k: seen.append((phase, k)))
    assert res["success"] and res["caption"] == "tok_v1 standing in a red room"
    phases = [p for p, _ in seen]
    assert phases[:2] == ["sending", "waiting"] and phases[-1] == "writing"
    assert "POST" in seen[0][1]["request"] and "tok_000.png" in seen[0][1]["request"]      # the request is shown for debugging
    assert seen[-1][1]["tokens"] == 6
    assert res["timing"]["load_seconds"] == 2.0 and res["timing"]["tokens"] == 6
    assert fake.calls[0]["stream"] is True and "think" not in fake.calls[0]


def test_thinking_models_are_told_not_to_think(temp_project_dir, monkeypatch):
    fake = use(monkeypatch, FakeOllama(capabilities=("vision", "thinking")))
    img = Path(make_project(temp_project_dir, 1)) / "Keyframes_Out" / "tok_000.png"
    assert VisionService.generate_caption(str(img), "tok_v1", model_name="fake-vl:1")["success"]
    assert fake.calls[0]["think"] is False


def test_stuck_server_is_named_not_waited_for(temp_project_dir, monkeypatch):
    """The model is loaded but generation never answers: stop after two images, say why, leave no captions."""
    fake = use(monkeypatch, FakeOllama(fail="hang", loaded=True))
    make_project(temp_project_dir, 6)
    job = run_job(lambda h: VisionService.caption_project(temp_project_dir, "fake-vl:1", progress=h))
    assert job["status"] == "failed"
    assert "No answer from Ollama" in job["error"] and "Quit Ollama" in job["error"]
    assert "Stopped after 2 of 6" in job["error"]
    assert len([c for c in fake.calls if c.get("stream")]) == 2                 # not all six
    assert not list(Path(temp_project_dir, "Keyframes_Out").glob("*.txt"))
    assert job["message"] == job["error"]                                        # the page shows the reason, not a stale line


def test_model_that_cannot_load_fails_before_any_image(temp_project_dir, monkeypatch):
    fake = use(monkeypatch, FakeOllama(fail="hang", loaded=False))
    make_project(temp_project_dir, 4)
    job = run_job(lambda h: VisionService.caption_project(temp_project_dir, "fake-vl:1", progress=h))
    assert job["status"] == "failed" and "No answer from Ollama" in job["error"]
    assert not any(c.get("stream") for c in fake.calls)
    assert any("Loading fake-vl:1" in line for line in job["log"])


@pytest.mark.parametrize("fake, expect", [
    (FakeOllama(fail="offline"), "not reachable"),
    (FakeOllama(installed=("other:1",)), "ollama pull fake-vl:1"),
])
def test_readiness_check_says_what_is_wrong(monkeypatch, fake, expect):
    use(monkeypatch, fake)
    ready = VisionService.check_ready("fake-vl:1", warm=True)
    assert ready["ok"] is False and expect in ready["error"]


def test_readiness_reports_cpu(monkeypatch):
    fake = use(monkeypatch, FakeOllama())
    fake.ps = lambda: {"models": [{"model": "fake-vl:1", "size": 100, "size_vram": 0}]}
    ready = VisionService.check_ready("fake-vl:1", warm=True)
    assert ready["ok"] and ready["processor"] == "CPU" and any("slow" in s for s in ready["steps"])


def test_job_state_log_and_clocks(temp_project_dir, monkeypatch):
    use(monkeypatch, FakeOllama())
    make_project(temp_project_dir, 3)
    job = run_job(lambda h: VisionService.caption_project(temp_project_dir, "fake-vl:1", progress=h))
    assert job["status"] == "completed" and job["result"]["processed_count"] == 3
    st = job["state"]
    assert st["ok"] == 3 and st["failed"] == 0 and st["model"] == "fake-vl:1" and st["processor"] == "GPU" and st["total"] == 3
    assert all(line[2] == ":" and line[5] == ":" for line in job["log"])           # every log line carries its time
    assert sum("OK  tok_" in line for line in job["log"]) == 3
    snap = JobService.snapshot(job)
    assert snap["elapsed_seconds"] >= 0 and snap["idle_seconds"] >= 0 and "phase_seconds" in snap["state"]


def test_running_job_shows_current_file_and_stage(temp_project_dir, monkeypatch):
    """While Ollama is silent the status still names the file and the stage, and the stage clock keeps counting."""
    import threading
    gate = threading.Event()
    fake = use(monkeypatch, FakeOllama())
    real = fake.generate

    def slow(**kwargs):
        if not kwargs.get("stream"):
            return real(**kwargs)
        def stream():
            gate.wait(10)
            yield from real(**kwargs)
        return stream()
    fake.generate = slow
    make_project(temp_project_dir, 2)
    job = JobService.start("caption_batch", lambda h: VisionService.caption_project(temp_project_dir, "fake-vl:1", progress=h), scope=f"t-{time.time()}")
    try:
        end = time.time() + 5
        while (job.get("state") or {}).get("phase") != "waiting" and time.time() < end:
            time.sleep(0.02)
        time.sleep(0.15)
        snap = JobService.snapshot(job)
        assert snap["status"] == "running"
        assert snap["state"]["phase"] == "waiting" and snap["state"]["current_file"] == "tok_000.png" and snap["state"]["index"] == 1
        assert snap["state"]["phase_seconds"] >= 0.1 and "POST" in snap["state"]["request"]
    finally:
        gate.set()
    end = time.time() + 10
    while job["status"] == "running" and time.time() < end:
        time.sleep(0.02)
    assert job["status"] == "completed"


def test_cancel_interrupts_a_waiting_request(temp_project_dir, monkeypatch):
    import threading
    gate = threading.Event()
    fake = use(monkeypatch, FakeOllama())
    real = fake.generate

    def blocked(**kwargs):
        if not kwargs.get("stream"):
            return real(**kwargs)
        def stream():
            gate.wait(10)
            if fake.closed:
                raise RuntimeError("connection closed")
            yield from real(**kwargs)
        return stream()
    fake.generate = blocked
    fake.close = lambda: (setattr(fake, "closed", True), gate.set())
    make_project(temp_project_dir, 3)
    job = JobService.start("caption_batch", lambda h: VisionService.caption_project(temp_project_dir, "fake-vl:1", progress=h), scope=f"t-{time.time()}")
    end = time.time() + 5
    while (job.get("state") or {}).get("phase") != "waiting" and time.time() < end:
        time.sleep(0.02)
    assert JobService.cancel(job["id"])
    end = time.time() + 5
    while job["status"] == "running" and time.time() < end:
        time.sleep(0.02)
    assert job["status"] == "cancelled" and fake.closed
    assert not list(Path(temp_project_dir, "Keyframes_Out").glob("*.txt"))


def test_error_explanations():
    explain = vision_service.explain_ollama_error
    assert "not reachable" in explain(ConnectionError("[WinError 10061] refused"), "m", 1)
    assert "ollama pull m" in explain(RuntimeError("model 'm' not found"), "m", 1)
    assert "No answer from Ollama for 180 s" in explain(TimeoutError("timed out"), "m", 180)


def test_caption_requests_ask_for_a_small_context():
    """Warm-up and caption must ask for the same context size, or Ollama loads the model twice."""
    from app.services import vision_service as vs
    assert vs.CONTEXT_OPTIONS == {"num_ctx": vs.CAPTION_NUM_CTX}
    assert 2048 <= vs.CAPTION_NUM_CTX <= 8192
    src = open(vs.__file__, encoding="utf-8").read()
    assert src.count("CONTEXT_OPTIONS") >= 4
