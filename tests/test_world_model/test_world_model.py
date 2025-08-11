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
import time
import pytest_asyncio
from types import SimpleNamespace
from pathlib import Path

from langchain_openai import ChatOpenAI
# ========== Internal Application Modules ==========
from src.schemas.memory_item import MemoryItem
from src.agents_modules.world_model.world_model_base import WorldModelBase
from src.agents_modules.world_model.adapter import MemoryAdapter, CognitionAdapter
from src.agents_modules.profiling import BasicInfo, PsychTraits, CooperationStyle, RiskTolerance, CommunicationStyle, Profile

# ===================================================================
#                     ENVIRONMENT & INITIALIZATION
# ===================================================================
from logs.logging_config import setup_logging
setup_logging()

# ===================================================================
#                          TEST CONSTANTS
# ===================================================================
ENV_LAYOUT = {
    "zones": [
        {"zone_id": "zone_A", "exit_points": ["zone_B"]},
        {"zone_id": "zone_B", "exit_points": ["zone_A", "zone_C"]},
        {"zone_id": "zone_C", "exit_points": []},
    ]
}

# ===================================================================
#                         FIXTURES & STUBS
# ===================================================================
class DummyEmbedder:  # -> replaces SentenceTransformer
    def encode(self, txt):
        return [hash(txt) % 1000 / 1000.0] * 3  # short vector


@pytest.fixture(scope="session")
def dummy_profile():
    """Static agent profile reused across tests."""
    return Profile(
        basic=BasicInfo(
            name="agent_test_001",
            role="warehouse_worker",
            capabilities=["move", "carry", "inspect"],
            description="A warehouse worker agent specialized in handling logistics tasks.",
        ),
        psych=PsychTraits(
            cooperation=CooperationStyle.COOPERATIVE,
            risk_tolerance=RiskTolerance.LOW,
            exploration_rate=0.2,
            communication=CommunicationStyle.CONCISE,
        ),
        relations=[],
    )


@pytest.fixture(scope="function")
def dummy_llm():
    """A lightweight stand‑in for the real LLM object — avoids network I/O."""
    return ChatOpenAI(model="gpt-4o", temperature=0) #DeepSeekLLM()  # real class but may be locally mocked


@pytest.fixture(scope="function")
def dummy_memory_adapter(monkeypatch):
    """MemoryAdapter with Neo4j methods stubbed to no‑ops."""

    adapter = MemoryAdapter()

    for m in ("save_to_neo4j", "load_from_neo4j", "close"):
        monkeypatch.setattr(adapter, m, lambda *a, **k: None, raising=False)
    return adapter


@pytest.fixture(scope="function")
def dummy_perception_item() -> MemoryItem:
    return MemoryItem(
        agent_id="agent_test_001",
        task_id="test_task",
        type="perception",
        content="sensed box at zone_A",
        context="warehouse",
        ts=time.time(),
        episodic_id=None,
        source="sensor",
        status="active",
        layer="sensor",
        meta={"location": "A"},
    )


@pytest_asyncio.fixture(scope="function")
async def world_model(monkeypatch, dummy_profile, dummy_llm, dummy_memory_adapter):
    """Fresh WorldModelBase per‑test with embedder + qdrant mocked."""
    # Patch TransitionModel embedder + qdrant BEFORE the instance is created
    monkeypatch.setattr(
        "src.agents_modules.world_model.transition_model.QdrantClient", None, raising=False
    )
    monkeypatch.setattr(
        "src.agents_modules.world_model.transition_model.SentenceTransformer",
        lambda *_: DummyEmbedder(),
        raising=False,
    )

    wm = WorldModelBase(dummy_profile, dummy_llm, ENV_LAYOUT)
    wm._init_adapters(
        memory_adapter=lambda **kw: dummy_memory_adapter,
        cognition_adapter=CognitionAdapter,
    )
    wm.initialize()
    yield wm
    # ensure graceful close
    await wm.close()

# ===================================================================
#                             TESTS
# ===================================================================

@pytest.mark.asyncio
async def test_state_io_update_and_reset(world_model: WorldModelBase, dummy_perception_item):
    # initial fetch
    s0 = await world_model.state_io()
    assert s0["meta"]["agent_name"] == "agent_test_001"

    # update with perception
    await world_model.state_io(perception_item=dummy_perception_item)
    s1 = await world_model.state_io()
    assert s1 != s0 and s1["task_context"]["location"] == "A"

    # export MemoryItem variant
    mem_item = await world_model.state_io(as_memory_item=True)
    assert isinstance(mem_item, MemoryItem)

    # reset + verify cleared task_status
    await world_model.state_io(reset=True)
    s2 = await world_model.state_io()
    assert s2["task_context"].get("task_status") in (None, "initialized")


@pytest.mark.asyncio
async def test_update_transitions_single_and_batch(world_model: WorldModelBase):
    # craft two states
    st_a = await world_model.export_current_state()
    st_b = {**st_a, "task_context": {**st_a["task_context"], "location": "B"}}
    st_c = {**st_a, "task_context": {**st_a["task_context"], "location": "C"}}

    # single insert
    await world_model.update_transitions(single=(st_a, "move", st_b, 1.0, 0.0))

    # batch insert (B->C)
    batch = [(st_b, "move", st_c, 1.0, 0.0)]
    await world_model.update_transitions(batch=batch)

    # adjust probability on edge A->B
    await world_model.update_transitions(
        adjust_edge=(st_a, st_b, {"probability": 0.5}),
    )

    # disable edge B->C
    await world_model.update_transitions(disable=(st_b, st_c))

    # ensure graph reflects operations
    graph = world_model.transition_model.graph
    id_a = world_model.transition_model._generate_state_id(world_model._validate_state_dict(st_a))
    id_b = world_model.transition_model._generate_state_id(world_model._validate_state_dict(st_b))
    id_c = world_model.transition_model._generate_state_id(world_model._validate_state_dict(st_c))

    assert graph.has_edge(id_a, id_b)
    assert not graph.has_edge(id_b, id_c)
    assert graph[id_a][id_b]["metadata"]["probability"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_query_transitions(world_model: WorldModelBase,dummy_perception_item):
    """Validate unified query_transitions() for single‑step and multi‑step use‑cases."""
    # ------------------------------------------------------------------
    # 1)  Single‑step prediction (no edge yet → result is dict w/ None)
    # ------------------------------------------------------------------
    await world_model.state_io(perception_item=dummy_perception_item)
    curr = await world_model.export_current_state()

    res = await world_model.query_transitions(
        current_state=curr,
        actions=["move"],
        path_depth=1,
    )
    # Should always return a dict keyed by the action list provided
    assert isinstance(res, dict) and "move" in res

    # ------------------------------------------------------------------
    # 2)  Build a two‑step path A→B→C then query depth‑3 path search
    # ------------------------------------------------------------------
    st_b = {**curr, "task_context": {**curr["task_context"], "location": "B"}}
    st_c = {**curr, "task_context": {**curr["task_context"], "location": "C"}}

    await world_model.update_transitions(
        batch=[
            (curr, "move", st_b, 1.0, 0.0),
            (st_b, "move", st_c, 1.0, 0.0),
        ]
    )

    paths = await world_model.query_transitions(
        current_state=curr,
        actions=["move"],
        path_depth=3,           # allow up to A→B→C
        mode="probability",
        top_k=2,
    )

    # Expect at least one non‑empty path list
    assert paths and all(isinstance(p, list) and p for p in paths)

@pytest.mark.asyncio
async def test_snapshot_save_load_graph(tmp_path: Path, world_model: WorldModelBase):
    graph_path = tmp_path / "g.json"
    await world_model.snapshot(op="save_graph", path=str(graph_path))
    assert graph_path.exists()

    # mutate graph then reload and ensure revert
    graph = world_model.transition_model.graph
    graph.clear()
    assert graph.number_of_nodes() == 0

    await world_model.snapshot(op="load_graph", path=str(graph_path))
    assert world_model.transition_model.graph.number_of_nodes() > 0


@pytest.mark.asyncio
async def test_event_bus_subscription(world_model: WorldModelBase, dummy_perception_item):
    flag = SimpleNamespace(triggered=False)

    def on_state_update(item):
        flag.triggered = True

    world_model.subscribe_event("state_update", on_state_update)
    await world_model.state_io(perception_item=dummy_perception_item)
    assert flag.triggered
    world_model.unsubscribe_event("state_update", on_state_update)
