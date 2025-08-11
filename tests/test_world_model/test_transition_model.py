"""
@File: demo_transition_model$.py
@Author: 10045
@Date: 2025/6/24
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-
# ===================================================================
#                        IMPORTS & FIXTURES
# ===================================================================

import json
from unittest.mock import MagicMock

import pytest
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI

# ========== Internal Modules ==========
from src.agents_modules.world_model.state_model import StateSchema, TaskContext
from src.agents_modules.world_model.transition_model import TransitionModel
from src.agents_modules.world_model.adapter import MemoryItem, MemoryAdapter, CognitionAdapter
from src.utils.deepseek_llm import DeepSeekLLM
from config import ENVIRONMENT_LAYOUT, ENV

# -------------------------------------------------------------------
#                          Fixtures
# -------------------------------------------------------------------
@pytest.fixture(scope="module")
def sample_env_layout():
    return ENVIRONMENT_LAYOUT


@pytest.fixture
def transition_model(sample_env_layout):
    return TransitionModel(environment_layout=sample_env_layout)


@pytest.fixture
def source_state():
    return StateSchema(
        meta={"agent_name": "agent1"},
        task_context=TaskContext(location="Z1", task_id="t1", task_status="active", current_action="move"),
    )


@pytest.fixture(scope="module")
def neo4j_driver():
    drv = GraphDatabase.driver(
        ENV["NEO4J_URI"],
        auth=(ENV["NEO4J_USERNAME"], ENV["NEO4J_PASSWORD"]),
    )
    yield drv
    drv.close()


@pytest.fixture
def memory_adapter(neo4j_driver):
    adapter = MemoryAdapter()
    adapter.driver = neo4j_driver
    return adapter

# ===================================================================
#                       Static-graph tests
# ===================================================================
def test_initialize_static_transitions(transition_model, sample_env_layout, source_state):
    """Static init should create edges for every zone link."""
    transition_model.initialize_static_transitions(
        sample_env_layout,
        base_state_template=source_state,
    )
    assert len(transition_model.graph.edges) > 0

# ===================================================================
#                 Edge recording / updating tests
# ===================================================================
def test_record_transition(transition_model, source_state):
    target = source_state.model_copy(deep=True); target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target, probability=0.9, reward=1.0)

    sid, tid = (transition_model._generate_state_id(source_state),
                transition_model._generate_state_id(target))
    meta = transition_model.graph[sid][tid]["metadata"]
    assert transition_model.graph.has_edge(sid, tid)
    assert meta["probability"] == 0.9 and meta["reward"] == 1.0


def test_update_edge_probability_reward(transition_model, source_state):
    target = source_state.model_copy(deep=True); target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)

    transition_model.update_edge_probability(source_state, target, 0.5)
    transition_model.update_edge_reward(source_state, target, 2.0)

    sid, tid = (transition_model._generate_state_id(source_state),
                transition_model._generate_state_id(target))
    meta = transition_model.graph[sid][tid]["metadata"]
    assert meta["probability"] == 0.5 and meta["reward"] == 2.0


def test_disable_edge(transition_model, source_state):
    target = source_state.model_copy(deep=True); target.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", target)
    transition_model.disable_edge(source_state, target)

    sid, tid = (transition_model._generate_state_id(source_state),
                transition_model._generate_state_id(target))
    assert not transition_model.graph.has_edge(sid, tid)

# ===================================================================
#                 State-ID generation tests
# ===================================================================
def test_state_id_full_vs_whitelist(transition_model, source_state):
    base_id = transition_model._generate_state_id(source_state, full_mode=False)
    modified = source_state.model_copy(deep=True); modified.environment_layout = {"x": 1}

    assert transition_model._generate_state_id(modified, full_mode=True) != base_id
    assert transition_model._generate_state_id(modified, full_mode=False) == base_id

# ===================================================================
#                       Prediction tests
# ===================================================================
def test_predict_and_batch_predict(transition_model, source_state):
    z2 = source_state.model_copy(deep=True); z2.task_context.location = "Z2"
    z3 = z2.model_copy(deep=True); z3.task_context.location = "Z3"
    z4 = z2.model_copy(deep=True); z4.task_context.location = "Z4"

    transition_model.record_transition(source_state, "move", z2, probability=0.9)
    transition_model.record_transition(z2, "move", z3, probability=0.8)
    transition_model.record_transition(z2, "move", z4, probability=0.2)

    assert transition_model.predict(z2, "move").task_context.location == "Z3"
    res = transition_model.batch_predict([(source_state, "move"), (z2, "move")])
    assert res[0].task_context.location == "Z2" and res[1].task_context.location == "Z3"

# ===================================================================
#              Validate transition tests
# ===================================================================
def test_validate_transition_funcs(transition_model, source_state):
    v = source_state.model_copy(deep=True); v.task_context.location = "Z2"
    iv = source_state.model_copy(deep=True); iv.task_context.location = "Z5"
    assert transition_model.validate_transition(source_state, v)
    assert not transition_model.validate_transition(source_state, iv)

# ===================================================================
#           Save / Load / Visualization tests
# ===================================================================
def test_save_and_load_graph(tmp_path, transition_model, source_state):
    t = source_state.model_copy(deep=True); t.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", t)

    file = tmp_path / "g.json"
    transition_model.save(path=str(file))

    new_tm = TransitionModel(environment_layout=transition_model.env_layout)
    new_tm.load(path=str(file))

    sid = new_tm._generate_state_id(source_state); tid = new_tm._generate_state_id(t)
    assert new_tm.graph.has_edge(sid, tid)


def test_visualize_graph(tmp_path, transition_model, source_state):
    t = source_state.model_copy(deep=True); t.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", t)

    out = tmp_path / "vis.png"
    transition_model.visualize_graph(path_png=str(out))
    assert out.exists() and out.stat().st_size > 0

# ===================================================================
#              Event-Bus test (publish)
# ===================================================================
def test_event_bus_publish_called(transition_model, source_state):
    mock_bus = MagicMock()
    transition_model.event_bus = mock_bus
    tgt = source_state.model_copy(deep=True); tgt.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", tgt)

    mock_bus.fire.assert_called_once()

# ===================================================================
#        Additional coverage: semantic & adapters
# ===================================================================
def test_add_semantic_transition_mock_qdrant(transition_model, source_state):
    transition_model.qdrant_client = MagicMock()
    transition_model.add_semantic_transition(source_state, [0.1] * 4)
    transition_model.qdrant_client.upsert.assert_called_once()


def test_predict_with_structured_prompt_mock(transition_model, source_state):
    z2 = source_state.model_copy(deep=True); z2.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", z2)

    nid = transition_model._generate_state_id(z2)
    transition_model.qdrant_client = MagicMock()
    transition_model.qdrant_client.query_points.return_value = [type("H", (), {"payload": {"node_id": nid}})()]

    res = transition_model.predict_with_structured_prompt(source_state, [0.1] * 4)
    assert res.task_context.location == "Z2"

# ===================================================================
#  CognitionAdapter & DeepSeekLLM parsing test
# ===================================================================
def test_convert_reflection_to_correction_deepseek():
    content_json = {
        "adjust_transition": {"adjust_type": "probability", "value": 0.7},
        "meta": {"source_state": {}, "target_state": {}},
    }
    mem_item = MemoryItem(agent_id="a1", task_id="t1", type="reflection", content=json.dumps(content_json))
    #llm = DeepSeekLLM()
    llm=ChatOpenAI(model="gpt-4o", temperature=0)
    result = CognitionAdapter.convert_reflection_to_correction(mem_item, llm)
    assert result["adjust_transition"]["value"] == 0.7

# ===================================================================
#         MemoryAdapter <-> Neo4j partition test
# ===================================================================
def test_save_and_load_to_neo4j(memory_adapter, transition_model, source_state):
    with memory_adapter.driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")

    z2 = source_state.model_copy(deep=True); z2.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", z2)

    memory_adapter.save_to_neo4j(transition_model)
    new_tm = TransitionModel(environment_layout=transition_model.env_layout)
    memory_adapter.load_from_neo4j(new_tm)

    sid = new_tm._generate_state_id(source_state)
    tid = new_tm._generate_state_id(z2)
    assert new_tm.graph.has_edge(sid, tid)

# ===================================================================
#            EXTRA — timestamp / decay / namespace / qdrant
# ===================================================================
def test_timestamp_and_decay(transition_model, source_state):
    dst = source_state.model_copy(deep=True); dst.task_context.location = "Z2"
    transition_model.record_transition(source_state, "move", dst, probability=1.0)

    u, v = transition_model._generate_state_id(source_state), transition_model._generate_state_id(dst)
    old_prob = transition_model.graph[u][v]["metadata"]["probability"]
    transition_model.graph[u][v]["metadata"]["timestamp"] -= 48 * 3600
    transition_model.decay_probabilities(half_life_h=24)
    assert transition_model.graph[u][v]["metadata"]["probability"] == pytest.approx(old_prob * 0.25, rel=1e-3)


def test_agent_task_namespace():
    st = StateSchema(task_context=TaskContext(location="Z1"))
    tm_a = TransitionModel(agent_id="A"); tm_b = TransitionModel(agent_id="B")
    dst = st.model_copy(); dst.task_context.location = "Z2"
    tm_a.record_transition(st, "move", dst); tm_b.record_transition(st, "move", dst)

    ua = tm_a._generate_state_id(st); ub = tm_b._generate_state_id(st)
    ma = tm_a.graph[ua][tm_a._generate_state_id(dst)]["metadata"]
    mb = tm_b.graph[ub][tm_b._generate_state_id(dst)]["metadata"]
    assert ma.get("agent_id") != mb.get("agent_id")

def test_initialize_llm_and_predict_real(transition_model):
    """Use real LLM to extract transitions and test predict() on the result."""

    layout = {
        "rooms": [
            {"name": "Kitchen", "doors": ["Hallway"]},
            {"name": "Hallway", "doors": ["Kitchen", "LivingRoom"]},
            {"name": "LivingRoom", "doors": ["Hallway"]}
        ]
    }

    source_state = StateSchema(
        task_context=TaskContext(location="Kitchen")
    )

    #llm = DeepSeekLLM()
    llm=ChatOpenAI(model="gpt-4o", temperature=0)

    count = transition_model.initialize_llm_transitions(
        raw_layout=layout,
        llm=llm,
        full_mode=False
    )
    assert count > 0, "LLM did not return any transitions"

    print(f"✅ Graph initialized: nodes={len(transition_model.graph.nodes)}, edges={len(transition_model.graph.edges)}")
    for u, v, d in transition_model.graph.edges(data=True):
        print(f"Edge: {u[:6]} --[{d['action']}]--> {v[:6]}")

    results = transition_model.query_by_semantics("move_to_Hallway", top_k=5)
    print("🔍 Semantic query results:")
    for r in results:
        print(r)

    assert results, "No semantic results returned"
    assert any("Hallway" in r.get("action", "") or "Hallway" in str(r) for r in results), \
        "Expected action/location not found in semantic result"

    # ✅ Test predict_fuzzy
    similar_id = transition_model._find_similar_node(StateSchema(task_context=TaskContext(location="Kitchen")))
    print("🎯 Most similar state ID:", similar_id)

    result = transition_model.predict_fuzzy(
        current_state=StateSchema(task_context=TaskContext(location="Kitchen")),
        action_query="go to the hallway"
    )
    assert result is not None, "predict_fuzzy failed to return result"
    print(f"🧭 predict_fuzzy result: {result.task_context.location}")
    assert result.task_context.location == "Hallway"

    # ✅ Test query_paths_bfs with semantic action filter
    paths = transition_model.query_paths_bfs_fuzzy(
        source_state_filter=lambda s: s.task_context.location == "Kitchen",
        action_filter="open_door_to_LivingRoom",  # expect match with 'move_to_LivingRoom'
        target_state_filter=lambda s: s.task_context.location == "LivingRoom",
        max_depth=3,
        top_k=2
    )
    print(f"🗺️ query_paths_bfs (semantic) returned {len(paths)} path(s)")
    for p in paths:
        print(" -> ".join(f"{r[2]}:{r[0][:6]}→{r[1][:6]}" for r in p))

    assert paths, "query_paths_bfs returned no semantic paths"