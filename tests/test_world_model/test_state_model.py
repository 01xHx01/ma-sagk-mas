"""
@File: demo_state_model$.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
from pathlib import Path

import pytest
import time

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle
)
from src.agents_modules.world_model.state_model import (
    StateModel,
)
from src.agents_modules.world_model.transition_model import TransitionModel
from src.schemas.memory_item import MemoryItem
from src.utils import DeepSeekLLM

# ===================================================================
#                      TEST FIXTURES FOR PROFILE & MEMORY
# ===================================================================
@pytest.fixture
def real_profile():
    basic_info = BasicInfo(
        name="DemoAgent",
        role="industrial_operator",
        capabilities=["detect", "sort", "feed bottles"],
        description="An agent responsible for operating and monitoring an industrial bottle line."
    )

    psych_traits = PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.MEDIUM,
        exploration_rate=0.6,
        communication=CommunicationStyle.FRIENDLY
    )

    return Profile(basic=basic_info, psych=psych_traits)


@pytest.fixture
def real_memory_item():
    return MemoryItem(
        agent_id="DemoAgent",
        task_id="task_456",
        type="perception",
        content=(
            "Agent DemoAgent is located in zone_A. "
            "It holds object bottle_1. "
            "A jam was detected in the conveyor."
        ),
        context="line_alert",
        ts=123456.0,
        episodic_id=None,
        source="SensorSystem",
        status="alert",
        layer="WM",
        meta={}
    )


# ===================================================================
#                        TEST CASES FOR StateModel
# ===================================================================

def test_init_from_profile(real_profile):
    llm = DeepSeekLLM()
    model = StateModel(profile=real_profile, llm=llm)
    init_state = model.init_from_profile()

    assert init_state["agent_profile"]["basic"]["name"] == "DemoAgent"
    assert init_state["task_context"]["role"] == "industrial_operator"
    assert init_state["task_context"]["task_id"] == "init_task"
    assert init_state["task_context"]["task_status"] == "initialized"


def test_extract_state_features_and_symbolic_graph(real_profile, real_memory_item):
    #llm = DeepSeekLLM()
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    model = StateModel(profile=real_profile, llm=llm)

    model.init_from_profile()
    new_state = model.extract_state_features(real_memory_item)

    print("\n====== Updated State ======")
    print(json.dumps(new_state.model_dump(), indent=2))

    assert new_state.task_context.task_id == real_memory_item.task_id
    assert new_state.task_context.task_status is not None
    assert new_state.meta["agent_name"] == "DemoAgent"

    graph_data = model.symbolic_graph.export_graph_json()
    print(">>> Graph nodes:", model.symbolic_graph.graph.nodes())
    assert "nodes" in graph_data
    assert "links" in graph_data
    assert len(graph_data["nodes"]) > 0


def test_export_and_memory_item(real_profile):
    llm = DeepSeekLLM()
    model = StateModel(profile=real_profile, llm=llm)
    model.init_from_profile()

    exported_dict = model.export_state()
    assert isinstance(exported_dict, dict)
    assert "agent_profile" in exported_dict
    assert "task_context" in exported_dict

    memory_item = model.export_as_memory_item()
    assert memory_item.agent_id == "DemoAgent"
    assert memory_item.type == "export_current_state"
    assert "state_snapshot" in memory_item.meta


def test_symbolic_sync_to_transition(real_profile):
    llm = DeepSeekLLM()
    model = StateModel(profile=real_profile, llm=llm)
    model.init_from_profile()

    transition_model = TransitionModel()
    model.bind_transition_model(transition_model)

    agent_id = "DemoAgent"
    model.symbolic_graph.add_entity(agent_id, {"type": "agent"})
    model.symbolic_graph.add_entity("zone_A", {"type": "location"})
    model.symbolic_graph.add_entity("zone_B", {"type": "location"})

    model.symbolic_graph.add_relation(agent_id, "zone_A", "in", {"timestamp": time.time() - 10})
    model.symbolic_graph.add_relation(agent_id, "zone_B", "in", {"timestamp": time.time()})

    model.sync_symbolic_to_transition()

    assert len(transition_model.graph.edges()) == 1
    edge = list(transition_model.graph.edges(data=True))[0]
    assert edge[2]["action"] == "move"
    assert "probability" in edge[2]["metadata"]


def test_save_and_load(tmp_path: Path, real_profile):
    llm = DeepSeekLLM()
    model = StateModel(profile=real_profile, llm=llm)
    model.init_from_profile()

    checkpoint_path = tmp_path / "demo_checkpoint.json"
    model.save(str(checkpoint_path))

    assert checkpoint_path.exists()
    assert (tmp_path / "graph.json").exists()

    loaded_model = StateModel.load(
        profile=real_profile,
        llm=llm,
        checkpoint_name="demo_checkpoint",
        path=str(tmp_path / "demo_checkpoint.json")
    )

    assert loaded_model.state.agent_profile["basic"]["name"] == "DemoAgent"
    assert loaded_model.symbolic_graph.graph.number_of_nodes() >= 0