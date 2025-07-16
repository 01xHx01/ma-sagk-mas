"""
@File: demo_transition_model$.py
@Author: 10045
@Date: 2025/6/24
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import pytest
import json
from unittest.mock import MagicMock

# ========== Third-Party Packages ==========
from neo4j import GraphDatabase

# ========== Internal Application Modules ==========
from src.agents_modules.world_model.state_model import StateSchema, TaskContext
from src.agents_modules.world_model.transition_model import TransitionModel
from src.agents_modules.world_model.adapter import MemoryItem,MemoryAdapter,CognitionAdapter
from utils.deepseek_llm import DeepSeekLLM
from config import ENVIRONMENT_LAYOUT, ENV

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
@pytest.fixture
def sample_env_layout():
    return ENVIRONMENT_LAYOUT
@pytest.fixture
def transition_model(sample_env_layout):
    return TransitionModel(environment_layout=sample_env_layout)

@pytest.fixture
def source_state():
    return StateSchema(
        meta={"agent_name": "agent1"},
        task_context=TaskContext(location="Z1", task_id="t1", task_status="active", current_action="move")
    )

@pytest.fixture(scope="module")
def neo4j_driver():
    """Create a real Neo4j driver for integration test."""
    driver = GraphDatabase.driver(
            ENV["NEO4J_URI"],
            auth=(ENV["NEO4J_USERNAME"], ENV["NEO4J_PASSWORD"])
        )
    yield driver
    driver.close()

@pytest.fixture
def memory_adapter(neo4j_driver):
    """Return MemoryAdapter with a real driver."""
    adapter = MemoryAdapter()
    adapter.driver = neo4j_driver
    return adapter

# ===================================================================
#                             MAIN
# ===================================================================

# ---------------------------
# Basic functionality tests
# ---------------------------
def test_initialize_static_transitions_full_graph(transition_model, source_state):
    """
    Test fully initializing static graph using layout (multi-step paths).
    """
    transition_model.initialize_static_transitions(
        base_state_template=source_state,
        default_action="move",
        default_probability=1.0,
        default_reward=0.0,
        max_depth=5
    )
    # Check if there are paths from Z1 to deep zones
    source_id = transition_model._generate_state_id(source_state)
    found_path = False
    for node_id in transition_model.graph.nodes:
        node_json = transition_model.state_id_map.get(node_id)
        node_state = StateSchema.model_validate_json(node_json)
        if node_state.task_context.location in ["Z5", "Z6"]:
            found_path = True
            break
    assert found_path

def test_record_transition(transition_model, source_state):
    """Test recording a valid transition from Z1 to Z2."""
    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target, probability=0.9, reward=1.0)

    source_id = transition_model._generate_state_id(source_state)
    target_id = transition_model._generate_state_id(target)
    assert transition_model.graph.has_edge(source_id, target_id)

def test_update_edge_probability(transition_model, source_state):
    """Test updating edge probability after recording."""
    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)
    transition_model.update_edge_probability(source_state, target, new_probability=0.5)

    source_id = transition_model._generate_state_id(source_state)
    target_id = transition_model._generate_state_id(target)
    assert transition_model.graph.edges[source_id, target_id]["metadata"]["probability"] == 0.5

def test_update_edge_reward(transition_model, source_state):
    """Test updating edge reward after recording."""
    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)
    transition_model.update_edge_reward(source_state, target, new_reward=2.0)

    source_id = transition_model._generate_state_id(source_state)
    target_id = transition_model._generate_state_id(target)
    assert transition_model.graph.edges[source_id, target_id]["metadata"]["reward"] == 2.0

def test_disable_edge(transition_model, source_state):
    """Test disabling (removing) an existing edge."""
    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)
    transition_model.disable_edge(source_state, target)

    source_id = transition_model._generate_state_id(source_state)
    target_id = transition_model._generate_state_id(target)
    assert not transition_model.graph.has_edge(source_id, target_id)

def test_find_static_node_id(transition_model, source_state):
    """
    Test mapping dynamic state (with extra params) to static node based on location.
    """
    # Initialize static graph first
    transition_model.initialize_static_transitions(base_state_template=source_state)

    # Create dynamic state with extra task_status
    dynamic_state = source_state.model_copy(deep=True)
    dynamic_state.task_context.task_status = "processing"
    dynamic_state.task_context.current_action = "inspect"

    static_node_id = transition_model.find_static_node_id(dynamic_state)
    assert static_node_id is not None

    # Validate static node corresponds to same location
    node_json = transition_model.state_id_map.get(static_node_id)
    node_state = StateSchema.model_validate_json(node_json)
    assert node_state.task_context.location == dynamic_state.task_context.location

def test_state_id_changes_with_full_mode(transition_model, source_state):
    """Test state id changes when using full_mode=True due to extra fields."""

    base_id = transition_model._generate_state_id(source_state, full_mode=False)

    modified_state = source_state.model_copy(deep=True)
    modified_state.environment_layout = {"some_key": "some_value"}

    full_mode_id = transition_model._generate_state_id(modified_state, full_mode=True)

    assert base_id != full_mode_id

def test_state_id_stable_with_whitelist(transition_model, source_state):
    """Test state id remains stable under whitelist mode (full_mode=False) even if extra fields exist."""

    base_id = transition_model._generate_state_id(source_state, full_mode=False)

    modified_state = source_state.model_copy(deep=True)
    modified_state.environment_layout = {"some_key": "some_value"}

    same_id = transition_model._generate_state_id(modified_state, full_mode=False)

    assert base_id == same_id
# ---------------------------
# Prediction & path tests
# ---------------------------
def test_predict_greedy(transition_model, source_state):
    """Test greedy prediction prefers higher probability edge."""
    target_z2 = source_state.model_copy(deep=True)
    target_z2.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target_z2, probability=0.9)

    target_z3 = target_z2.model_copy(deep=True)
    target_z3.task_context.location = "Z3"
    transition_model.record_transition(target_z2, "move", target_z3, probability=0.8)

    target_z4 = target_z2.model_copy(deep=True)
    target_z4.task_context.location = "Z4"
    transition_model.record_transition(target_z2, "move", target_z4, probability=0.2)

    predicted = transition_model.predict(target_z2, "move", mode="greedy")
    assert predicted.task_context.location == "Z3"

def test_batch_predict(transition_model, source_state):
    """Test batch prediction for multiple state-action pairs."""
    target_z2 = source_state.model_copy(deep=True)
    target_z2.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target_z2)

    target_z3 = target_z2.model_copy(deep=True)
    target_z3.task_context.location = "Z3"
    transition_model.record_transition(target_z2, "move", target_z3)

    pairs = [(source_state, "move"), (target_z2, "move")]
    results = transition_model.batch_predict(pairs, mode="greedy")

    assert results[0].task_context.location == "Z2"
    assert results[1].task_context.location == "Z3"

def test_query_paths_bfs(transition_model, source_state):
    """Test BFS path queries from a given source."""
    target_z2 = source_state.model_copy(deep=True)
    target_z2.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target_z2)

    target_z3 = target_z2.model_copy(deep=True)
    target_z3.task_context.location = "Z3"
    transition_model.record_transition(target_z2, "move", target_z3)

    def filter_func(state):
        return state.task_context.location == "Z1"

    paths = transition_model.query_paths_bfs(source_state_filter=filter_func, max_depth=2)
    assert len(paths) > 0

def test_dynamic_state_predict_based_on_static(transition_model, source_state):
    """
    Test dynamic state prediction can refer to static initialized graph.
    """
    # Initialize static transitions
    transition_model.initialize_static_transitions(base_state_template=source_state)

    # Dynamic state (simulate extra parameters)
    dynamic_state = source_state.model_copy(deep=True)
    dynamic_state.task_context.task_status = "processing"
    dynamic_state.task_context.current_action = "inspect"

    # Find mapped static node
    static_node_id = transition_model.find_static_node_id(dynamic_state)
    assert static_node_id is not None

    # Get possible successors (neighbors) in static graph
    neighbors = list(transition_model.graph.successors(static_node_id))
    assert len(neighbors) > 0

# ---------------------------
# Save / Load tests
# ---------------------------
def test_save_and_load_graph(transition_model, source_state, tmp_path):
    """Test saving and reloading the graph from file."""
    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)

    save_path = tmp_path / "graph.json"
    transition_model.save(path=str(save_path))

    new_model = TransitionModel(environment_layout=transition_model.env_layout)
    new_model.load(path=str(save_path))

    source_id = new_model._generate_state_id(source_state)
    target_id = new_model._generate_state_id(target)
    assert new_model.graph.has_edge(source_id, target_id)

# ---------------------------
# Visualization test
# ---------------------------
def test_visualize_graph(transition_model, source_state, tmp_path):
    """Test visualization output file is generated."""
    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)

    output_file = tmp_path / "graph_vis.png"
    transition_model.visualize_graph(path=str(output_file))

    assert output_file.exists()
    assert output_file.stat().st_size > 0

# ---------------------------
# Exception tests
# ---------------------------
def test_invalid_transition_should_fail(transition_model, source_state):
    """Test that invalid transitions raise ValueError."""
    invalid_target = source_state.model_copy(deep=True)
    invalid_target.task_context.location = "Z5"

    with pytest.raises(ValueError):
        transition_model.record_transition(source_state, "move", invalid_target)

def test_validate_transition_by_location_logic(transition_model):
    """Test transition feasibility based on layout logic."""
    assert transition_model.validate_transition_by_location("Z1", "Z2")
    assert not transition_model.validate_transition_by_location("Z1", "Z3")
    assert not transition_model.validate_transition_by_location("Z5", "Z2")


def test_validate_transition_logic(transition_model, source_state):
    """Test validate_transition using states directly."""
    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    assert transition_model.validate_transition(source_state, target)

    invalid_target = source_state.model_copy(deep=True)
    invalid_target.task_context.location = "Z5"
    assert not transition_model.validate_transition(source_state, invalid_target)

# ---------------------------
# Event bus test
# ---------------------------
def test_event_bus_fired(transition_model, source_state):
    """Test that event bus fire is triggered."""
    mock_bus = MagicMock()
    transition_model.event_bus = mock_bus

    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)

    assert mock_bus.fire.call_count >= 1

# ---------------------------
# Additional coverage: initialize_static_transitions
# ---------------------------
def test_initialize_static_transitions(transition_model, source_state):
    """Test static initialization of transitions from layout."""
    transition_model.initialize_static_transitions(base_state_template=source_state)
    assert len(transition_model.graph.edges) > 0

# ---------------------------
# Additional coverage: add_semantic_transition & update_node_embedding
# ---------------------------
def test_add_semantic_transition_mock_qdrant(transition_model, source_state):
    """Test adding semantic transition with mocked Qdrant client."""
    mock_client = MagicMock()
    transition_model.qdrant_client = mock_client

    embedding = [0.1, 0.2, 0.3]
    transition_model.add_semantic_transition(source_state, embedding)

    mock_client.upsert.assert_called_once()

def test_update_node_embedding(transition_model, source_state):
    """Test updating node embedding in graph."""
    # Build a legal transition: Z1 -> Z2
    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)

    # Update embedding for source_state node
    embedding = [0.1, 0.2, 0.3]
    transition_model.update_node_embedding(source_state, embedding)

    node_id = transition_model._generate_state_id(source_state)
    assert transition_model.graph.nodes[node_id]["embedding"] == embedding

# ---------------------------
# Additional coverage: predict_with_structured_prompt
# ---------------------------
def test_predict_with_structured_prompt(transition_model, source_state):
    """Test structured prompt prediction with mocked Qdrant client."""
    target_z2 = source_state.model_copy(deep=True)
    target_z2.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target_z2)

    mock_client = MagicMock()
    mock_client.query_points.return_value = [
        type("MockPoint", (), {"payload": {"node_id": transition_model._generate_state_id(target_z2)}})()
    ]
    transition_model.qdrant_client = mock_client

    embedding = [0.1, 0.2, 0.3]
    result = transition_model.predict_with_structured_prompt(source_state, embedding)
    assert result.task_context.location == "Z2"

# ---------------------------
# CognitionAdapter test using DeepSeekLLM
# ---------------------------
def test_convert_reflection_to_correction_deepseek():
    """Test CognitionAdapter reflection conversion using DeepSeekLLM."""
    content_json = {
        "adjust_transition": {
            "adjust_type": "probability",
            "value": 0.7
        },
        "meta": {
            "source_state": {
                "meta": {"agent_name": "agent1"},
                "agent_profile": {},
                "task_context": {}
            },
            "target_state": {
                "meta": {"agent_name": "agent1"},
                "agent_profile": {},
                "task_context": {}
            }
        }
    }

    mem_item = MemoryItem(
        agent_id="agent1",
        task_id="t1",
        type="reflection",
        content=json.dumps(content_json)
    )

    llm = DeepSeekLLM()
    result = CognitionAdapter.convert_reflection_to_correction(mem_item, llm)

    assert result["adjust_transition"]["adjust_type"] == "probability"
    assert result["adjust_transition"]["value"] == 0.7

# ---------------------------
# MemoryAdapter test using neo4j
# ---------------------------
def test_save_and_load_to_neo4j(memory_adapter, transition_model, source_state):
    """Test saving and loading TransitionModel graph with real Neo4j."""
    # Clear graph first
    with memory_adapter.driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")

    # Build simple graph
    target = source_state.model_copy(deep=True)
    target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)

    # Save to Neo4j
    memory_adapter.save_to_neo4j(transition_model)

    # Create a new TransitionModel and load
    new_model = TransitionModel(environment_layout=transition_model.env_layout)
    memory_adapter.load_from_neo4j(new_model)

    source_id = new_model._generate_state_id(source_state)
    target_id = new_model._generate_state_id(target)
    assert new_model.graph.has_edge(source_id, target_id)
