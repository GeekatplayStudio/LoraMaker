"""Unit tests: test prompts are built from the dataset, never from a hard-coded style."""
from pathlib import Path

from app.services.dataset_service import DatasetService
from app.services.evaluation_service import EvaluationService
from app.services.prompt_service import NEUTRAL_CONTEXTS, NEUTRAL_MEDIA, NEUTRAL_VIEWS, PromptService

CAPTIONS = [
    "tok_v1, a silver robot cat toy with glowing blue eyes, sitting on a wooden desk, soft window light, close-up",
    "tok_v1, a silver robot cat toy with glowing blue eyes, standing in a kitchen, overhead lighting, full body shot",
    "tok_v1, a silver robot cat toy, holding a red ball, on a beach at sunset, wide shot",
    "tok_v1, a silver robot cat toy with a slightly open mouth, in a forest, dappled sunlight",
]
META = {"trigger_token": "tok_v1", "style_token": "product photograph", "subject_type": "product"}


def test_norm_and_split_clauses_drop_dangling_fragments():
    assert PromptService.norm_clause("In a dark kitchen") == "dark kitchen"
    assert PromptService.norm_clause("with the red ball") == "red ball"
    clauses = PromptService.split_clauses("a silver robot cat toy, with a, and the, sitting on a wooden desk. glowing eyes")
    assert "with a" not in clauses and "and the" not in clauses
    assert "sitting on a wooden desk" in clauses and "glowing eyes" in clauses


def test_hint_matching_is_whole_word():
    a = PromptService.analyze_captions(["tok, the mouth is slightly open, a light fixture on the ceiling"], "tok")
    # "slightly" must not be classified as lighting and a "light fixture" is an object, not lighting
    assert a["lighting"] == []
    b = PromptService.analyze_captions(["tok, soft window lighting on the face"], "tok")
    assert b["lighting"] == ["soft window lighting on the face"]


def test_build_prompts_uses_dataset_vocabulary_and_family_defaults():
    res = PromptService.build_prompts(META, CAPTIONS, family="sdxl")
    ids = [p["id"] for p in res["prompts"]]
    assert ids == ["identity", "dataset_echo", "recombination", "new_context", "new_view", "medium_stress", "no_trigger"]
    by_id = {p["id"]: p for p in res["prompts"]}
    for pid, p in by_id.items():
        if pid == "no_trigger":
            assert "tok_v1" not in p["positive"]
        else:
            assert p["positive"].startswith("tok_v1"), p
        assert p["negative"]  # SDXL has a CFG negative prompt
        assert p["source"] in ("dataset", "dataset+neutral")
    assert "silver robot cat toy" in by_id["identity"]["positive"]
    # dataset echo is a real caption
    assert any(PromptService.strip_trigger(c, "tok_v1") in by_id["dataset_echo"]["positive"] for c in CAPTIONS)
    # the style notes appear once, not repeated
    assert by_id["identity"]["positive"].count("product photograph") == 1
    # neutral picks avoid things already in the captions (kitchen / beach / forest / close-up / wide shot / photograph occur)
    assert "kitchen" not in by_id["new_context"]["positive"] and "beach" not in by_id["new_context"]["positive"] and "forest" not in by_id["new_context"]["positive"]
    assert "close-up" not in by_id["new_view"]["positive"] and "wide shot" not in by_id["new_view"]["positive"]
    assert "photograph" not in by_id["medium_stress"]["positive"].replace("product photograph", "")
    assert res["inference_defaults"]["sampler"] and res["inference_defaults"]["recommended_scale_range"] == [0.7, 1.0]


def test_build_prompts_flux_has_no_negative_prompt():
    res = PromptService.build_prompts(META, CAPTIONS, family="flux")
    assert all(p["negative"] == "" for p in res["prompts"])
    assert res["inference_defaults"]["cfg"] == 3.5


def test_build_prompts_without_captions_still_returns_all_prompts():
    res = PromptService.build_prompts({"trigger_token": "x_v1"}, [], family=None)
    assert len(res["prompts"]) == 7
    assert res["prompts"][0]["positive"] == "x_v1"
    assert res["prompts"][-1]["positive"] == "a simple scene"


def test_neutral_lists_contain_no_style_words():
    banned = ("anime", "cartoon", "vintage", "1930", "retro", "cel", "manga", "photoreal", "cinematic")
    for item in list(NEUTRAL_CONTEXTS) + list(NEUTRAL_VIEWS):
        assert not any(b in item.lower() for b in banned), item
    assert len(NEUTRAL_MEDIA) >= 6


def test_generate_suggested_prompts_reads_project_captions(temp_project_dir):
    DatasetService.initialize_project(temp_project_dir, "P", "Cat", trigger_token="tok_v1", style_description="product photograph", subject_type="product")
    kf = Path(temp_project_dir) / "Keyframes_Out"
    from PIL import Image

    for i, cap in enumerate(CAPTIONS):
        Image.new("RGB", (64, 64)).save(kf / f"tok_v1_{i:04d}.png")
        (kf / f"tok_v1_{i:04d}.txt").write_text(cap, encoding="utf-8")
    res = EvaluationService.generate_suggested_prompts(temp_project_dir, family="sd15")
    assert res["success"] and res["caption_count"] == 4
    assert "silver" in res["caption_keywords"] or "robot" in res["caption_keywords"]
    assert res["inference_defaults"]["cfg"] == 7.0
    for p in res["prompts"]:
        assert "rubber" not in p["positive"].lower() and "pencil" not in p["positive"].lower() and "city street" not in p["positive"].lower()
