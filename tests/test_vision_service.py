from pathlib import Path

from app.services.vision_service import VisionService


def test_list_installed_models_shape():
    models = VisionService.list_installed_models(probe_capabilities=False)
    assert isinstance(models, list)
    for m in models[:3]:
        assert "name" in m and "is_vision" in m


def test_get_best_vision_model_is_none_or_vision_capable():
    best = VisionService.get_best_vision_model()
    assert best is None or isinstance(best, str)


def test_prompt_is_subject_agnostic_and_style_aware():
    p = VisionService.build_prompt("acme_v1", "a red sports car", "studio photograph", "natural", "product")
    assert "acme_v1" in p and "red sports car" in p and "studio photograph" in p
    assert "rubber" not in p.lower() and "cartoon" not in p.lower()
    tags = VisionService.build_prompt("acme_v1", "", "", "tags")
    assert "comma-separated tags" in tags


def test_clean_caption_normalises_output():
    assert VisionService.clean_caption('Here is the caption: "A cat on a chair."', "kitty_v1") == "kitty_v1, A cat on a chair."
    assert VisionService.clean_caption("kitty_v1 sits\n\non a chair, kitty_v1 smiles", "kitty_v1") == "kitty_v1 sits on a chair, the subject smiles"
    assert VisionService.clean_caption("<think>reasoning</think>kitty_v1, sleeping", "kitty_v1") == "kitty_v1, sleeping"
    assert VisionService.clean_caption("This image shows a dog", "dog_v1") == "dog_v1, a dog"


def test_generate_caption_never_writes_fallback_on_failure(temp_project_dir, monkeypatch):
    img = Path(temp_project_dir) / "frame.png"
    img.write_bytes(b"dummy")

    class BrokenClient:
        def __init__(self, *a, **k):
            pass

        def generate(self, *a, **k):
            raise ConnectionError("ollama down")

    monkeypatch.setattr(VisionService, "_client", classmethod(lambda cls, timeout=None: BrokenClient()))
    res = VisionService.generate_caption(str(img), "tok", model_name="fake-vl")
    assert res["success"] is False
    assert not img.with_suffix(".txt").exists()


def test_generate_caption_success_writes_txt(temp_project_dir, monkeypatch):
    img = Path(temp_project_dir) / "frame.png"
    img.write_bytes(b"dummy")

    class OkClient:
        def generate(self, *a, **k):
            return {"response": "A woman in a blue coat walking along a beach at sunset."}

    monkeypatch.setattr(VisionService, "_client", classmethod(lambda cls, timeout=None: OkClient()))
    res = VisionService.generate_caption(str(img), "elena_v1", style_token="photograph", model_name="fake-vl")
    assert res["success"] is True
    assert res["caption"].startswith("elena_v1, ")
    assert img.with_suffix(".txt").read_text(encoding="utf-8") == res["caption"]


def test_caption_file_handling(temp_project_dir):
    test_img = Path(temp_project_dir) / "test_frame.png"
    test_img.write_bytes(b"dummy_png_bytes")
    txt_path = VisionService.save_caption_file(str(test_img), "tok, smiling")
    assert txt_path.name == "test_frame.txt"
    assert VisionService.read_caption_file(str(test_img)) == "tok, smiling"


def test_generate_caption_rejects_empty_model_answer(temp_project_dir, monkeypatch):
    """A model that answers with nothing (or just the trigger) must not produce a caption file."""
    img = Path(temp_project_dir) / "frame.png"
    img.write_bytes(b"dummy")

    class EmptyClient:
        def generate(self, *a, **k):
            return {"response": "   "}

    monkeypatch.setattr(VisionService, "_client", classmethod(lambda cls, timeout=None: EmptyClient()))
    res = VisionService.generate_caption(str(img), "tok_v1", model_name="fake-vl")
    assert res["success"] is False and "empty" in res["error"]
    assert not img.with_suffix(".txt").exists()
