"""
@File: test_learning$.py
@Author: 10045
@Date: 2025/7/9
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import time
import json
import pytest
from types import SimpleNamespace

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from utils.deepseek_llm import DeepSeekLLM
from src.agents_modules.memory.memory_item import MemoryItem, MsgRole
from src.agents_modules.cognition.learning import ImmediateLearningManager, MultiTierLearning, MetaAdvice, MetaStrategyAdviceSchema

# ===================================================================
#                             MAIN
# ===================================================================
@pytest.fixture(scope="module")
def setup_learning():
    llm = DeepSeekLLM()
    #llm = ChatOpenAI(model="gpt-4o", temperature=0.3)
    immediate_mgr = ImmediateLearningManager()
    learning = MultiTierLearning(immediate_mgr=immediate_mgr, llm=llm)
    return learning, llm

def test_immediate_learning(setup_learning):
    """
    Test the immediate learning (few-shot embedding and selection).
    Covers adding fewshots and verifying they can be retrieved.
    """
    learning, llm = setup_learning

    refined_fewshots = [
        "If slip is detected, reduce the gripping force gradually rather than abrupt release.",
        "When calibration fails, reset torque limits and re-initialize sensor alignment before retry."
    ]

    result = learning.immediate(
        refined_fewshots=refined_fewshots,
        strategy="cot",
        task_type="industrial_automation"
    )

    fewshots = result["fewshots"]
    assert isinstance(fewshots, list)
    assert len(fewshots) == len(refined_fewshots)

    selected_fewshots = learning.immediate_mgr.select_fewshots(
        perception_text="The robot must recalibrate after slip detection failure.",
        top_k=1
    )
    assert isinstance(selected_fewshots, list)
    assert len(selected_fewshots) == 1

    print("\n===== ⚡ Immediate Learning Result =====")
    print(f"New Fewshots: {fewshots}")
    print(f"Selected by perception: {selected_fewshots}")

def test_short_term_and_memory_item(setup_learning):
    """
    Test short-term learning with low-level correction and episodic memory item generation.
    """
    learning, llm = setup_learning

    thought = "Check the gripper force sensor status and automatically adjust gripping force based on feedback."
    action = {"name": "calibrate_gripper", "params": {"torque": 5.5}}
    result = {"status": "failed", "error": "Abnormal force feedback from the gripper."}

    short_term_res = learning.short_term(
        thought=thought,
        action=action,
        result=result,
        task_id="ind_auto_task_004",
        agent_id="arm_bot_X",
        strategy="cot",
        task_type="industrial_automation",
        level="low",
        used_reasoner_name="cot",
        used_planner_name="least_to_most",
        registered_reasoners={"cot": None, "tot": None},
        reasoner_weights={"cot": 0.7, "tot": 0.3},
        registered_planners={"least_to_most": None, "cot_decomp": None},
        planner_weights={"least_to_most": 0.8, "cot_decomp": 0.2}
    )

    meta_feedback = short_term_res["meta_strategy_feedback"]
    correction_payload = short_term_res["correction_payload"]
    episodic_item = short_term_res["episodic_item"]

    assert meta_feedback is None  # level="low" 时 meta_feedback 为 None
    assert correction_payload is not None
    assert episodic_item is not None

    episodic_item.update_item_scores()

    assert 0.0 <= episodic_item.quality_score <= 1.0
    assert 0.0 <= episodic_item.value_score <= 1.0
    assert 0.0 <= episodic_item.relevance_score <= 1.0
    assert episodic_item.retain_score > episodic_item.forget_score

    mem_json = episodic_item.to_json()
    assert isinstance(mem_json, dict)
    assert mem_json["agent_id"] == "arm_bot_X"
    assert mem_json["task_id"] == "ind_auto_task_004"

    print("\n===== ⭐ Short-Term Learning (Low Level) Information =====")
    print(f"Episodic Item Content: {episodic_item.content}")
    print(f"Correction Payload: {json.dumps(correction_payload.model_dump(), indent=2, ensure_ascii=False)}")

    print("\n===== 📊 MemoryItem Scores =====")
    print(f"Quality Score: {episodic_item.quality_score}")
    print(f"Value Score: {episodic_item.value_score}")
    print(f"Relevance Score: {episodic_item.relevance_score}")
    print(f"Forget Score: {episodic_item.forget_score}")
    print(f"Retain Score: {episodic_item.retain_score}")

def test_mid_level_reflection(setup_learning):
    """
    Test the mid-level (failure analysis) reflection mechanism.
    """
    learning, llm = setup_learning

    thought = "Detect slip before lifting fragile component to prevent dropping."
    action = {"name": "pre_lift_check", "params": {"threshold": 0.6}}
    result = {"status": "failed", "error": "Slip detection threshold too strict; missed minor slips."}

    short_term_res = learning.short_term(
        thought=thought,
        action=action,
        result=result,
        task_id="ind_auto_task_mid",
        agent_id="arm_bot_X",
        strategy="tot",
        task_type="industrial_automation",
        level="mid",
        used_reasoner_name="tot",
        used_planner_name="least_to_most",
        registered_reasoners={"cot": None, "tot": None},
        reasoner_weights={"cot": 0.7, "tot": 0.3},
        registered_planners={"least_to_most": None, "cot_decomp": None},
        planner_weights={"least_to_most": 0.8, "cot_decomp": 0.2}
    )

    analysis = short_term_res["reflection_layer"]

    assert hasattr(analysis, "suggested_strategy")
    assert hasattr(analysis, "meta_advice")
    assert isinstance(analysis.suggested_strategy, str)
    assert isinstance(analysis.meta_advice, str)

    print("\n===== 🔬 Mid-Level Reflection Result =====")
    print(f"Suggested Strategy: {analysis.suggested_strategy}")
    print(f"Meta Advice: {analysis.meta_advice}")

def test_high_level_meta_reflection(setup_learning):
    """
    Test the high-level meta-strategy reflection mechanism.
    """
    learning, llm = setup_learning

    thought = "Sequence multiple force sensor readings before final gripping to ensure safety."
    action = {"name": "multi_sensor_sequence", "params": {"retries": 2}}
    result = {"status": "failed", "error": "Timeout during sequential confirmation, operation aborted."}

    short_term_res = learning.short_term(
        thought=thought,
        action=action,
        result=result,
        task_id="ind_auto_task_high",
        agent_id="arm_bot_X",
        strategy="cot",
        task_type="industrial_automation",
        level="high",
        used_reasoner_name="cot",
        used_planner_name="least_to_most",
        registered_reasoners={"cot": None, "tot": None},
        reasoner_weights={"cot": 0.7, "tot": 0.3},
        registered_planners={"least_to_most": None, "cot_decomp": None},
        planner_weights={"least_to_most": 0.8, "cot_decomp": 0.2}
    )

    meta_feedback = short_term_res["meta_strategy_feedback"]
    reflection_layer = short_term_res["reflection_layer"]

    assert isinstance(meta_feedback, MetaAdvice)
    assert "details" in reflection_layer.details or len(reflection_layer.details) > 0
    assert "suggestion" in reflection_layer.suggestion or len(reflection_layer.suggestion) > 0

    print("\n===== 🌐 High-Level Meta-Strategy Reflection Result =====")
    print(f"Meta Feedback: {json.dumps(meta_feedback.model_dump(), indent=2, ensure_ascii=False)}")
    print(f"Reflection Details: {reflection_layer.details}")
    print(f"Reflection Suggestion: {reflection_layer.suggestion}")

def test_long_term_learning(setup_learning):
    """
    Test the long-term learning summarization and meta-strategy suggestion.
    """
    learning, llm = setup_learning

    episodes = [
        MemoryItem(
            msg_role=MsgRole.TASK,
            agent_id="arm_bot_X",
            task_id="ind_auto_task_001",
            episodic_id="ind_auto_task_001_1",
            type="episodic",
            content="Gripper calibration and sensor feedback normal.",
            context="calibration_phase",
            tool="calibrate_gripper",
            args={"torque": 4.5},
            result="success",
            source="sensor_C",
            status="success",
            feedback_type="positive",
            confidence=0.93,
            entity="gripper_X",
            meta={"importance": 0.9, "task_id": "ind_auto_task_001"}
        ),
        MemoryItem(
            msg_role=MsgRole.TASK,
            agent_id="arm_bot_X",
            task_id="ind_auto_task_002",
            episodic_id="ind_auto_task_002_1",
            type="episodic",
            content="Gripper did not fully retract during emergency stop, resulting in timeout error.",
            context="emergency_phase",
            tool="emergency_stop",
            args={},
            result="failed",
            source="safety_sensor_A",
            status="failed",
            feedback_type="negative",
            confidence=0.85,
            entity="gripper_X",
            meta={"importance": 0.95, "task_id": "ind_auto_task_002"}
        )
    ]

    res = learning.long_term(
        episodes=episodes,
        task_id="ind_auto_task_summary",
        agent_id="arm_bot_X",
    )

    assert "long_term_item" in res
    assert "procedural_steps" in res
    assert "meta_strategy_suggestion" in res

    long_term_item = res["long_term_item"]
    assert long_term_item.agent_id == "arm_bot_X"
    assert long_term_item.task_id == "ind_auto_task_summary"
    assert isinstance(long_term_item.content, str)
    assert isinstance(res["procedural_steps"], list)
    assert isinstance(res["meta_strategy_suggestion"], MetaStrategyAdviceSchema)

    print("\n===== 🧬 Long-Term Learning Result =====")
    print("Summary:", long_term_item.content)
    print("Procedural Steps:", json.dumps(res["procedural_steps"], indent=2, ensure_ascii=False))
    print("Meta Strategy Suggestion:",
          json.dumps(res["meta_strategy_suggestion"].model_dump(), indent=2, ensure_ascii=False))