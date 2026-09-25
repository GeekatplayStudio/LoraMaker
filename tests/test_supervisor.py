from app.agents.supervisor import SupervisorAgent
from app.agents.trainer_agent import TrainerAgent
from app.agents.visual_agent import VisualAgent


def test_supervisor_get_available_models():
    info = SupervisorAgent.get_available_models()
    assert "best_vision_model" in info
    assert "supported_lora_architectures" in info
    available = {m["id"] for m in info["supported_lora_architectures"]}
    executable = {a["id"] for a in info["training_capabilities"]["architectures"] if a["available"]}
    assert available == executable


def test_supervisor_start_new_project(temp_project_dir):
    res = SupervisorAgent.start_new_project(project_dir=temp_project_dir, project_name="Studio", character_name="Elena", trigger_token="elena_v1", subject_type="person")
    assert res["meta"]["project_name"] == "Studio"
    assert res["meta"]["trigger_token"] == "elena_v1"
    assert "Keyframes_Out" in res["meta"]["folder_structure"]


def test_supervisor_chat_model_intent():
    res = SupervisorAgent.process_chat_message("What models are supported?")
    assert res["tool_called"] == "get_available_models"
    assert "Available trainers" in res["reply"]


def test_visual_agent_guidance_is_preset_driven():
    g = VisualAgent.get_style_tokens_and_lora_advice("Robo Cat", "Photorealistic")
    assert g["trigger_token"] == "RoboCat"
    assert g["recommended_base_model"] in ("flux-1-dev", "sdxl-1.0")
    g2 = VisualAgent.get_style_tokens_and_lora_advice("X", "1930s Rubber Hose Cel")
    assert g2["style_preset"] == "Vintage Animation"
    g3 = VisualAgent.get_style_tokens_and_lora_advice("Brand", "Product / Commercial", subject_type="style")
    assert any("style" in line.lower() for line in g3["guidelines"])


def test_trainer_agent_audit(temp_project_dir):
    SupervisorAgent.start_new_project(temp_project_dir, "AuditTest", "Subject")
    audit = TrainerAgent.audit_dataset_readiness(temp_project_dir)
    assert audit["is_ready_for_training"] is False
    assert audit["issues"]
