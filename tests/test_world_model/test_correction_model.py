"""
@File: test_correction_model$.py
@Author: 10045
@Date: 2025/7/10
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import pytest

# ========== Internal Application Modules ==========
from src.agents_modules.world_model.transition_model import TransitionModel
from src.agents_modules.world_model.correction_model import CorrectionModel
from src.agents_modules.world_model.event_bus import EventBus
from src.agents_modules.world_model.state_model import StateSchema
from src.agents_modules.memory.memory_item import MemoryItem
from src.agents_modules.world_model.adapter import CognitionReflection, AdjustTransition, MetaInfo
from src.agents_modules.world_model.state_model import TaskContext
from utils.deepseek_llm import DeepSeekLLM
from config import ENVIRONMENT_LAYOUT
# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
@pytest.fixture
def setup_objects():
    event_bus = EventBus()

    env_layout = {
    "zones": [
        {"zone_id": "A", "exit_points": ["B"]},
        {"zone_id": "B", "exit_points": ["C"]},
        {"zone_id": "C", "exit_points": []}
    ]
}

    transition_model = TransitionModel(environment_layout=env_layout, event_bus=event_bus)

    source_state = StateSchema(
        meta={"agent_name": "test_agent"},
        task_context=TaskContext(location="A", task_status="running", current_action="move"),
        environment_layout={}
    )

    target_state = StateSchema(
        meta={"agent_name": "test_agent"},
        task_context=TaskContext(location="B", task_status="running", current_action="move"),
        environment_layout={}
    )

    transition_model.record_transition(source_state, "move", target_state, probability=0.9, reward=1.0)

    correction_model = CorrectionModel(event_bus=event_bus, transition_model=transition_model)

    llm = DeepSeekLLM()

    return event_bus, transition_model, correction_model, source_state, target_state, llm

# ===================================================================
#                             MAIN
# ===================================================================
@pytest.mark.asyncio
async def test_apply_probability_feedback(setup_objects):
    event_bus, transition_model, correction_model, source_state, target_state, llm = setup_objects

    feedback_item = MemoryItem(agent_id="test_agent", task_id="task1", type="feedback", content="probability feedback", status="running", layer="WM", meta={})

    cognition_reflection = CognitionReflection(
        adjust_transition=AdjustTransition(adjust_type="probability", value=0.6),
        meta=MetaInfo(source_state=source_state.model_dump(), target_state=target_state.model_dump())
    ).model_dump()

    collected = []
    event_bus.subscribe("feedback_correction", lambda item: collected.append(item))

    correction_model.apply_feedback("move", feedback_item, cognition_reflection)

    source_id = transition_model._generate_state_id(source_state)
    target_id = transition_model._generate_state_id(target_state)
    edge_data = transition_model.graph.get_edge_data(source_id, target_id)

    assert edge_data["metadata"]["probability"] == 0.6
    assert len(collected) == 1


@pytest.mark.asyncio
async def test_apply_reward_feedback(setup_objects):
    event_bus, transition_model, correction_model, source_state, target_state, llm = setup_objects

    feedback_item = MemoryItem(agent_id="test_agent", task_id="task2", type="feedback", content="reward feedback", status="running", layer="WM", meta={})

    cognition_reflection = CognitionReflection(
        adjust_transition=AdjustTransition(adjust_type="reward", value=5.0),
        meta=MetaInfo(source_state=source_state.model_dump(), target_state=target_state.model_dump())
    ).model_dump()

    collected = []
    event_bus.subscribe("feedback_correction", lambda item: collected.append(item))

    correction_model.apply_feedback("move", feedback_item, cognition_reflection)

    source_id = transition_model._generate_state_id(source_state)
    target_id = transition_model._generate_state_id(target_state)
    edge_data = transition_model.graph.get_edge_data(source_id, target_id)

    assert edge_data["metadata"]["reward"] == 5.0
    assert len(collected) == 1


@pytest.mark.asyncio
async def test_apply_disable_feedback(setup_objects):
    event_bus, transition_model, correction_model, source_state, target_state, llm = setup_objects

    feedback_item = MemoryItem(agent_id="test_agent", task_id="task3", type="feedback", content="disable feedback", status="running", layer="WM", meta={})

    cognition_reflection = CognitionReflection(
        adjust_transition=AdjustTransition(adjust_type="disable", value=0),
        meta=MetaInfo(source_state=source_state.model_dump(), target_state=target_state.model_dump())
    ).model_dump()

    collected = []
    event_bus.subscribe("feedback_correction", lambda item: collected.append(item))

    correction_model.apply_feedback("move", feedback_item, cognition_reflection)

    source_id = transition_model._generate_state_id(source_state)
    target_id = transition_model._generate_state_id(target_state)

    assert not transition_model.graph.has_edge(source_id, target_id)
    assert len(collected) == 1


@pytest.mark.asyncio
async def test_apply_feedback_without_reflection(setup_objects):
    event_bus, transition_model, correction_model, source_state, target_state, llm = setup_objects

    feedback_item = MemoryItem(agent_id="test_agent", task_id="task4", type="feedback", content="no reflection", status="running", layer="WM", meta={})

    collected = []
    event_bus.subscribe("feedback_correction", lambda item: collected.append(item))

    correction_model.apply_feedback("move", feedback_item, cognition_reflection=None)

    source_id = transition_model._generate_state_id(source_state)
    target_id = transition_model._generate_state_id(target_state)

    assert transition_model.graph.has_edge(source_id, target_id)
    assert len(collected) == 0