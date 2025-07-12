"""
@File: test_world_model$.py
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
import pytest_asyncio

# ========== Internal Application Modules ==========
from src.agents_modules.memory.memory_item import MemoryItem
from src.agents_modules.world_model.world_model_base import WorldModelBase
from src.agents_modules.world_model.adapter import MemoryAdapter, CognitionAdapter
from src.agents_modules.profiling import BasicInfo, PsychTraits, CooperationStyle, RiskTolerance, CommunicationStyle, Profile
from src.agents_modules.world_model.state_model import StateModel
from src.agents_modules.world_model.transition_model import TransitionModel
from src.agents_modules.world_model.correction_model import CorrectionModel
from utils.deepseek_llm import DeepSeekLLM

# ===================================================================
#                     ENVIRONMENT & INITIALIZATION
# ===================================================================
from logs.logging_config import setup_logging
setup_logging()

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
@pytest.fixture
def dummy_profile():
    basic = BasicInfo(
        name="agent_test_001",
        role="warehouse_worker",
        capabilities=["move", "carry", "inspect"],
        description="A warehouse worker agent specialized in handling logistics tasks."
    )
    psych = PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.LOW,
        exploration_rate=0.2,
        communication=CommunicationStyle.CONCISE,
    )
    profile = Profile(
        basic=basic,
        psych=psych,
        relations=[]
    )
    return profile

@pytest.fixture
def real_llm():
    llm = DeepSeekLLM()
    return llm

@pytest.fixture
def real_memory_adapter():
    adapter = MemoryAdapter()
    return adapter

@pytest.fixture
def dummy_perception_item():
    return MemoryItem(
        agent_id="test_agent",
        task_id="test_task",
        type="perception",
        content="Detected box",
        context="warehouse",
        ts=0,
        episodic_id=None,
        source="sensor",
        status="active",
        layer="sensor",
        meta={
            "location": "A", "example": "meta"
        }
    )

@pytest_asyncio.fixture
async def world_model(dummy_profile, real_llm, real_memory_adapter):
    env_layout = {
        "zones": [
            {"zone_id": "A", "exit_points": ["B"]},
            {"zone_id": "B", "exit_points": ["A", "C"]},
            {"zone_id": "C", "exit_points": []}
        ]
    }

    wm = WorldModelBase(dummy_profile, real_llm, env_layout)
    wm.init_adapters(memory_adapter=real_memory_adapter, cognition_adapter=CognitionAdapter())
    await wm.initialize()
    return wm

# ===================================================================
#                             MAIN
# ===================================================================
@pytest.mark.asyncio
async def test_initialize(world_model):
    assert world_model.state_model.state.meta["agent_name"] == "agent_test_001"
    print("✅ StateModel initialized with profile and system prompt generated.")

@pytest.mark.asyncio
async def test_update_state(world_model, dummy_perception_item):
    state_before = await world_model.export_current_state()
    await world_model.update_state(dummy_perception_item)
    state_after = await world_model.export_current_state()
    assert state_before != state_after
    print("✅ State updated after perception.")

@pytest.mark.asyncio
async def test_record_transition_and_query(world_model, dummy_perception_item):
    perception_item_B = MemoryItem(
        agent_id="test_agent",
        task_id="test_task",
        type="perception",
        content="Detected box in zone B.",
        context="zone B",
        ts=0,
        episodic_id=None,
        source="sensor",
        status="active",
        layer="sensor",
        meta={"location": "B", "example": "meta"}
    )
    await world_model.update_state(perception_item_B)
    source_dict = await world_model.export_current_state()

    perception_item_C = MemoryItem(
        agent_id="test_agent",
        task_id="test_task",
        type="perception",
        content="Detected box moved to zone C.",
        context="zone C",
        ts=0,
        episodic_id=None,
        source="sensor",
        status="active",
        layer="sensor",
        meta={"location": "C", "example": "meta"}
    )
    await world_model.update_state(perception_item_C)
    target_dict = await world_model.export_current_state()
    await world_model.record_transition(source_dict, "move", target_dict)
    paths = await world_model.query_paths_bfs()
    assert len(paths) > 0
    print("✅ Transition recorded and found in paths.")

@pytest.mark.asyncio
async def test_predict_future(world_model, dummy_perception_item):
    state_dict = await world_model.export_current_state()
    predicted = await world_model.predict_future(state_dict, "move")
    assert predicted is None or isinstance(predicted, dict)
    print("✅ Prediction executed (may be None if no valid target).")

@pytest.mark.asyncio
async def test_save_and_load_memory(world_model):
    await world_model.save_to_memory()
    await world_model.load_from_memory()
    print("✅ TransitionModel saved and loaded from MemoryAdapter (Neo4j).")

@pytest.mark.asyncio
async def test_correct_model(world_model, dummy_perception_item):
    feedback_data = {
        "failed_action": "move",
        "memory_item": dummy_perception_item
    }
    await world_model.correct_model(feedback_data)
    print("✅ Correction applied (using CognitionAdapter mock logic).")

@pytest.mark.asyncio
async def test_close(world_model):
    await world_model.close()
    print("✅ WorldModel closed and persisted to Neo4j.")

@pytest.mark.asyncio
async def test_replace_models(world_model):
    old_state_model = world_model.state_model
    new_state_model = StateModel(profile=old_state_model.profile, llm=old_state_model.llm_module.llm)
    world_model.replace_state_model(new_state_model)
    assert world_model.state_model is new_state_model

    old_transition_model = world_model.transition_model
    new_transition_model = TransitionModel(environment_layout={})
    world_model.replace_transition_model(new_transition_model)
    assert world_model.transition_model is new_transition_model

    old_correction_model = world_model.correction_model
    new_correction_model = CorrectionModel()
    world_model.replace_correction_model(new_correction_model)
    assert world_model.correction_model is new_correction_model

    print("✅ Models replaced successfully.")

@pytest.mark.asyncio
async def test_event_bus_subscription(world_model, dummy_perception_item):
    triggered = []

    def on_state_update(item):
        triggered.append(item)

    world_model.subscribe_event("state_update", on_state_update)
    await world_model.update_state(dummy_perception_item)

    assert len(triggered) > 0
    print("✅ Event subscription triggered on state update.")

    world_model.unsubscribe_event("state_update", on_state_update)