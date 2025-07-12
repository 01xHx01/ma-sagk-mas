"""
@File: test_cognition$.py
@Author: 10045
@Date: 2025/7/10
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================
import json
import pytest

from src.agents_modules.cognition.cognition_base import CognitionBase
from src.agents_modules.cognition.context_schema import ContextSchema
from utils.deepseek_llm import DeepSeekLLM

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
@pytest.fixture
def cognition():
    llm = DeepSeekLLM()
    return CognitionBase(llm=llm)

@pytest.fixture
def mock_context():
    return ContextSchema(task_type="adaptive_strategy", scenario="test_scenario")

@pytest.fixture
def action_registry():
    return {
        "move": {},
        "grasp": {},
        "release": {}
    }

def test_plan_generation(cognition, action_registry):
    goal = "Pick up object and move to target location"
    context = {"scenario": "warehouse"}

    subtasks = cognition.plan(goal, context, action_registry)

    assert isinstance(subtasks, list)
    assert len(subtasks) > 0
    assert all("description" in sub for sub in subtasks)
    assert cognition._last_planner is not None

def test_reasoning_chain(cognition, mock_context):
    observation = "Object detected at position (3,4)"
    result = cognition.reason(observation, ctx=mock_context.dict())

    assert "strategy" in result
    assert "thought" in result
    assert "decision" in result
    assert cognition._last_strategy is not None

def test_learn_immediate(cognition):
    refined_fewshots = ["Try a lower approach angle next time"]
    output = cognition.learn_immediate(refined_fewshots, strategy="cot", task_type="manipulation")

    assert "fewshots" in output
    assert isinstance(output["fewshots"], list)
    assert len(cognition.immediate_mgr.fewshot_pool) > 0

def test_short_term_learning(cognition, mock_context):
    thought = "I should approach from the left"
    action = {"name": "move", "params": {"direction": "left"}}
    result = {"success": True}

    learning_output, correction_payload = cognition.learn_short_term(
        thought=thought,
        action=action,
        result=result,
        goal="Move object",
        context=mock_context,
        strategy="cot",
        task_id="task_123",
        agent_id="agent_1",
        used_reasoner_name="cot"
    )

    assert "episodic_item" in learning_output
    assert mock_context.last_reflection is not None

def test_long_term_learning(cognition):
    class DummyMemoryItem:
        def __init__(self, task_id, meta):
            self.task_id = task_id
            self.meta = meta

    episodes = [
        DummyMemoryItem(task_id="t1", meta={"strategy": "cot", "errors": "none"}),
        DummyMemoryItem(task_id="t2", meta={"strategy": "cot", "errors": "minor deviation"})
    ]

    output = cognition.learn_long_term(episodes=episodes, task_id="main_task", agent_id="agent_1")

    assert "long_term_item" in output
    assert "procedural_steps" in output
    assert "meta_strategy_suggestion" in output

def test_learn_task_feedback(cognition, mock_context):
    feedback = {
        "safety_violation": False,
        "batch_success_rate": 0.95,
        "defect_rate": 0.02,
        "cycle_time": 100,
        "energy_consumption": 80
    }

    cognition.learn_task_feedback(
        feedback=feedback,
        context=mock_context,
        agent_id="agent_1",
        strategy="cot",
        planner_name="least_to_most"
    )

def test_update_context(cognition):
    cognition.update_context("new_scenario")
    assert cognition.planner_controller.current_context == "new_scenario"
    assert cognition.reasoning_controller.current_context == "new_scenario"

def test_update_meta_strategy(cognition):
    cognition.update_meta_strategy(
        planner_name="least_to_most",
        planner_reward=0.2,
        reasoner_name="cot",
        reasoner_reward=0.3,
        reflection_meta={"success": True}
    )

