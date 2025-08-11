# -*- coding: utf-8 -*-
"""
@File: state_model.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import time
import json
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime, timezone
from collections import deque, defaultdict

# ========== Third-Party Packages ==========
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain.schema import OutputParserException

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import Profile
from src.schemas.memory_item import MemoryItem
from src.prompts.prompt_registry import (
    STATE_UPDATE_PROMPT,
    STATE_EXTRACTION_PROMPT
)
from src.utils.reward_model import KPI_NAMES
from config import WORLD_MODEL_DEFAULT_CFG

# ===================================================================
#                     ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================

# ========== Data Schema ==========
class TaskContext(BaseModel):
    role: Optional[str] = None
    task_id: Optional[str] = None
    task_status: Optional[str] = None
    pause_reason: Optional[str] = None
    current_action: Optional[str] = None
    event: Optional[str] = None
    location: Optional[str] = None
    entities: Optional[List[Dict[str, Any]]] = None

class StateSchema(BaseModel):
    agent_profile: Optional[Dict[str, Any]] = Field(default_factory=dict)
    task_context: Optional[TaskContext] = Field(default_factory=TaskContext)
    environment_layout: Optional[Dict[str, Any]] = Field(default_factory=dict)
    meta: Optional[Dict[str, Any]] = Field(default_factory=dict)

class Entity(BaseModel):
    id: str
    type: str
    attributes: Optional[Dict[str, str]] = Field(default_factory=dict)

class Relation(BaseModel):
    source: str
    target: str
    relation: str
    attributes: Optional[Dict[str, str]] = Field(default_factory=dict)

class StructuredPerception(BaseModel):
    entities: List[Entity]
    relations: List[Relation]

# ========== SymbolicStateGraph Class ==========
class SymbolicStateGraph:
    def __init__(self):
        """
        Initialize an empty directed graph to represent symbolic world state.
        """
        self.graph = nx.DiGraph()
        logger.info("[SymbolicStateGraph] Initialized empty graph.")

    def add_entity(self, entity_id: str, attributes: Dict[str, Any]):
        """
        Add a node representing an entity (e.g., robot, object, location) with attributes.
        """
        self.graph.add_node(entity_id, **attributes)
        logger.debug(f"[SymbolicStateGraph] Entity added: {entity_id} | Attributes: {attributes}")

    def add_relation(
        self,
        source: str,
        target: str,
        relation_type: str,
        attributes: Optional[Dict[str, Any]] = None
    ):
        """
        Add a directed relation between two entities with optional attributes.
        Example: robot → box1 with relation='holding'
        """
        attributes = attributes or {}
        if "timestamp" not in attributes:
            attributes["timestamp"] = time.time()
        self.graph.add_edge(source, target, relation=relation_type, **attributes)
        logger.debug(
            f"[SymbolicStateGraph] Relation added: {source} → {target} "
            f"| type: {relation_type} | attributes: {attributes}"
        )

    def update_from_perception(self, perception: Dict[str, Any]):
        """
        Update the graph based on parsed perception input (e.g., from a MemoryItem).
        Expected structure:
        {
            "entities": [
                {"id": "box1", "type": "object", "color": "red"},
                {"id": "robot", "type": "agent", "location": "zone_A"}
            ],
            "relations": [
                {"source": "robot", "target": "box1", "relation": "holding"},
                {"source": "robot", "target": "zone_A", "relation": "in"}
            ]
        }
        """
        logger.info("[SymbolicStateGraph] Updating from perception input...")

        entities = perception.get("entities", [])
        for ent in entities:
            try:
                self.add_entity(ent["id"], ent)
            except Exception as e:
                logger.warning(f"[SymbolicStateGraph] Failed to add entity: {ent} | Error: {e}")

        relations = perception.get("relations", [])
        for rel in relations:
            try:
                self.add_relation(
                    rel["source"],
                    rel["target"],
                    rel["relation"],
                    rel.get("attributes", {})
                )
            except Exception as e:
                logger.warning(f"[SymbolicStateGraph] Failed to add relation: {rel} | Error: {e}")

        logger.info(f"[SymbolicStateGraph] Perception update complete. Nodes: {self.graph.number_of_nodes()} | Edges: {self.graph.number_of_edges()}")

    def query_neighbors(self, entity_id: str, relation: Optional[str] = None) -> List[str]:
        """
        Return a list of neighbor entity IDs for a given entity.
        If 'relation' is provided, filter by relation type.
        """
        neighbors = []
        for neighbor in self.graph.successors(entity_id):
            rel = self.graph[entity_id][neighbor].get("relation")
            if relation is None or rel == relation:
                neighbors.append(neighbor)

        logger.debug(
            f"[SymbolicStateGraph] Neighbors queried for '{entity_id}' "
            f"| relation filter: {relation} | result: {neighbors}"
        )
        return neighbors

    def extract_location_transitions(self, agent_id: str) -> List[Tuple[str, float]]:
        """
        Return a sorted list of (location_id, timestamp) where the agent was 'in' each location.
        """
        transitions = []
        for neighbor in self.graph.successors(agent_id):
            edge_data = self.graph.get_edge_data(agent_id, neighbor)
            if edge_data.get("relation") == "in":
                ts = edge_data.get("timestamp", 0)
                transitions.append((neighbor, ts))
        transitions.sort(key=lambda x: x[1])  # ascending time
        return transitions

    def export_graph_json(self) -> Dict[str, Any]:
        """
        Export the graph in a serializable format (node-link structure),
        suitable for LLM prompts or persistence.
        """
        data = nx.node_link_data(self.graph)
        logger.info(f"[SymbolicStateGraph] Exported graph with {len(data['nodes'])} nodes and {len(data['links'])} edges.")
        return data

    def visualize_graph(self, path: Optional[str] = None):
        """
        Visualize the symbolic state graph using NetworkX and Matplotlib.

        - If `path` is provided, saves the graph to file.
        - Otherwise, displays it interactively.
        """
        try:
            if self.graph.number_of_nodes() == 0:
                logger.warning("[SymbolicStateGraph] Graph is empty — nothing to visualize.")
                return

            pos = nx.spring_layout(self.graph, seed=42)  # consistent layout

            # Prepare labels
            node_labels = {
                node: f"{node}\n{data.get('type', '')}"
                for node, data in self.graph.nodes(data=True)
            }
            edge_labels = {
                (u, v): d.get("relation", "")
                for u, v, d in self.graph.edges(data=True)
            }

            # Draw nodes and edges
            plt.figure(figsize=(8, 6))
            nx.draw(
                self.graph, pos,
                labels=node_labels,
                with_labels=True,
                node_size=1200,
                node_color="lightblue",
                font_size=8,
                font_weight="bold",
                edge_color="gray"
            )
            nx.draw_networkx_edge_labels(
                self.graph, pos,
                edge_labels=edge_labels,
                font_color="dimgray",
                font_size=7
            )

            if path:
                plt.savefig(path, bbox_inches="tight")
                logger.info(f"[SymbolicStateGraph] 📸 Graph saved to: {path}")
            else:
                logger.info("[SymbolicStateGraph] 🖼️ Displaying graph interactively")
                plt.show()

        except Exception as e:
            logger.error(f"[SymbolicStateGraph] ❌ Failed to visualize graph: {type(e).__name__}: {e}")

        finally:
            plt.close()

    def reset(self):
        """
        Clear the entire graph.
        """
        self.graph.clear()
        logger.info("[SymbolicStateGraph] Graph has been reset.")

    def save(self, path: str):
        """
        Save the symbolic graph to disk in node-link JSON format.

        Args:
            path (str): File path to save the graph (e.g., "./output/graph.json")
        """
        path = Path(path)

        try:
            # Ensure parent directories exist
            path.parent.mkdir(parents=True, exist_ok=True)

            # Convert graph to serializable format
            data = nx.node_link_data(self.graph)

            # Write to file
            with path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            logger.info(f"[SymbolicStateGraph] ✅ Graph successfully saved to: {path}")

        except Exception as e:
            logger.error(f"[SymbolicStateGraph] ❌ Failed to save graph to {path}: {type(e).__name__}: {e}")

    def load(self, path: str):
        """
        Load a symbolic graph from disk in node-link JSON format.

        Args:
            path (str): Path to the JSON file containing the graph data.
        """
        path = Path(path)

        if not path.exists():
            logger.error(f"[SymbolicStateGraph] ❌ File not found: {path}")
            return

        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            self.graph = nx.node_link_graph(data)
            logger.info(f"[SymbolicStateGraph] ✅ Graph successfully loaded from: {path}")

        except json.JSONDecodeError as e:
            logger.error(f"[SymbolicStateGraph] ❌ Invalid JSON format: {e}")
        except Exception as e:
            logger.error(f"[SymbolicStateGraph] ❌ Failed to load graph: {type(e).__name__}: {e}")

# ========== GraphUpdateModule Class ==========
class GraphUpdateModule:
    def __init__(self, llm):
        """
        Initializes the module with an LLM and a parser to convert memory items
        into structured symbolic graphs (entities + relations).
        """
        self.llm = llm
        self.parser = PydanticOutputParser(pydantic_object=StructuredPerception)

        self.prompt = PromptTemplate(
            template=STATE_EXTRACTION_PROMPT,
            input_variables=["memory_item_json"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()}
        )
        self.chain = self.prompt | self.llm

        logger.info("[GraphUpdateModule] Initialized perception-to-graph chain.")

    def extract_structured_graph(self, memory_item: MemoryItem) -> Dict[str, Any]:
        """
        Run the LLM-based chain to extract structured entities and relations
        from a perception MemoryItem.
        """
        try:
            raw_json = memory_item.model_dump_json(indent=2)
            logger.debug("[GraphUpdateModule] Input JSON:\n%s", raw_json[:500])

            response = self.chain.invoke({"memory_item_json": raw_json})

            if hasattr(response, "content"):
                raw_text = response.content
            else:
                raw_text = response

            logger.debug("[GraphUpdateModule] LLM raw output:\n%s", raw_text)

            parsed = self.parser.parse(raw_text)
            structured = parsed.model_dump()

            logger.info("[GraphUpdateModule] ✅ Successfully parsed structured perception.")
            return structured

        except Exception as e:
            logger.error(f"[GraphUpdateModule] ❌ Failed to extract structured graph: {type(e).__name__}: {e}")
            raise

# ========== LLMModule Class ==========
class LLMModule:
    def __init__(self, llm):
        """
        :param llm: LangChain LLM 对象，例如 OpenAI(model="gpt-4o")
        """
        self.llm = llm
        self.parser = PydanticOutputParser(pydantic_object=StateSchema)

        self.prompt = PromptTemplate(
            template=STATE_UPDATE_PROMPT,
            input_variables=["current_state_json", "memory_item_json"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()}
        )

        self.chain = self.prompt | self.llm
        logger.info("[LLMModule.__init__] LLMModule initialized.")

    def run_update_state(
            self,
            current_state_json: str,
            memory_item_json: str,
            max_retries: int = 3
    ) -> StateSchema:
        last_exception = None

        for attempt in range(1, max_retries + 1):
            try:
                logger.info(f"[LLMModule.run_update_state] Attempt {attempt}/{max_retries}: Calling LLM to update state.")
                logger.debug(f"[LLMModule.run_update_state] Current state JSON: {current_state_json}")
                logger.debug(f"[LLMModule.run_update_state] Memory item JSON: {memory_item_json}")

                response = self.chain.invoke({
                    "current_state_json": current_state_json,
                    "memory_item_json": memory_item_json
                })

                text = response.content if hasattr(response, "content") else response
                logger.debug(f"[LLMModule.run_update_state] Raw LLM response: {text}")

                parsed_state = self.parser.parse(text)
                logger.info("[LLMModule.run_update_state] LLM response parsed successfully.")
                return parsed_state

            except OutputParserException as e:
                logger.warning(f"[LLMModule.run_update_state] Parse failed on attempt {attempt}. Error: {e}")
                last_exception = e
            except Exception as e:
                logger.error(f"[LLMModule.run_update_state] Unexpected error on attempt {attempt}: {e}")
                last_exception = e

        logger.error("[LLMModule.run_update_state] All retries failed. Raising final exception.")
        raise last_exception

# ===================================================================
#                             CLASS: StateModel
# ===================================================================
class StateModel:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
            self,
            profile: Profile,
            llm,
            max_history: int = WORLD_MODEL_DEFAULT_CFG["MAX_HISTORY"],
            event_bus=None,
            kpi_window: int = 500,
    ):
        self.transition_model = None
        self.profile = profile
        self.symbolic_graph = SymbolicStateGraph()
        self.graph_updater = GraphUpdateModule(llm)
        self.state = StateSchema(
            agent_profile=self.profile.to_dict(),
        )
        self._history = deque(maxlen=max_history)
        self.current_task_checkpoint = None
        self.llm_module = LLMModule(llm)
        self.event_bus = event_bus
        self._kpi_hist: deque[list[float]] = deque(maxlen=kpi_window)
        logger.info("[StateModel.__init__] StateModel initialized.")

    # ------------------------------------------------------------------ #
    #                       KPI
    # ------------------------------------------------------------------ #
    def record_kpi_batch(self, kpi_data):
        try:
            if isinstance(kpi_data, dict):
                for vec in kpi_data.values():
                    if len(vec) == len(KPI_NAMES):
                        self._kpi_hist.append([float(x) for x in vec])
            else:
                self._kpi_hist.append([float(x) for x in kpi_data])
        except Exception as exc:
            logger.warning("[StateModel] KPI append failed: %s", exc)

    def recent_kpi(self, k: int = 20) -> list[list[float]]:
        n = min(k, len(self._kpi_hist))
        return list(self._kpi_hist)[-n:]

    # ------------------------------------------------------------------ #
    #                       State Management
    # ------------------------------------------------------------------ #
    def bind_transition_model(self, transition_model):
        self.transition_model = transition_model

    def init_from_profile(self) -> dict:
        logger.info("[StateModel.init_from_profile] Initializing state from profile.")
        self.state.agent_profile = self.profile.to_dict()

        self.state.task_context = TaskContext(
            role=self.profile.basic.role,
            task_id="init_task",
            task_status="initialized",
            entities=[]
        )
        self.state.agent_profile = self.profile.to_dict()
        self.state.meta["agent_name"] = self.profile.basic.name

        self.symbolic_graph.add_entity(self.profile.basic.name, self.state.agent_profile)

        self._history.clear()
        logger.info("[StateModel.init_from_profile] State initialized and history cleared.")
        return self.state.model_dump()

    def extract_state_features(
            self,
            perception_output: MemoryItem,
            full_mode: bool = False,
    ) -> StateSchema:
        logger.info("[StateModel.extract_state_features] Extracting state features from perception output.")
        perception_output.ts = time.time()
        self._history.append(perception_output)
        logger.debug(f"[StateModel.extract_state_features] Appended perception to history. Current length: {len(self._history)}")

        current_state_json = self.state.model_dump_json(indent=2)
        perception_json = perception_output.model_dump_json(indent=2)

        try:
            new_state = self.llm_module.run_update_state(current_state_json, perception_json)
        except Exception as e:
            logger.error(f"[StateModel.extract_state_features] Failed to update state: {e}")
            raise

        if new_state.task_context.location is None:
            loc = perception_output.meta.get("location")
            new_state.task_context.location = loc or self.state.task_context.location
            logger.debug("[StateModel.extract_state_features] Filled missing location from perception meta.")

        self.state = new_state

        try:
            # Prefer: MemoryItem.meta["structured_perception"] over .get() for stricter access
            perception_dict = perception_output.model_dump_json()
            if perception_dict:
                logger.info("[StateModel] Updating symbolic graph from structured perception...")
                structured_graph = self.graph_updater.extract_structured_graph(perception_output)
                self.symbolic_graph.update_from_perception(structured_graph)
            else:
                logger.debug("[StateModel] No structured_perception data found in MemoryItem.")

        except KeyError as ke:
            logger.warning(f"[StateModel] Missing expected key in MemoryItem.meta: {ke}")

        except Exception as e:
            logger.error(f"[StateModel] ❌ Symbolic graph update failed: {type(e).__name__}: {e}")

        self.sync_symbolic_to_transition(full_mode=full_mode)
        state_item = MemoryItem(
            agent_id=self.state.meta.get("agent_name", "agent"),
            task_id=self.state.task_context.task_id or "unknown",
            type="state_update",
            content=f"New state of Agent: {self.state.model_dump()}",
            context=self.state.task_context.event,
            ts=time.time(),
            episodic_id=None,
            source="StateModel",
            status=self.state.task_context.task_status,
            layer="WM",
            meta={"state_snapshot": self.state.model_dump()}
        )  # type: ignore

        if self.event_bus:
            self.event_bus.fire("state_update", state_item)
            logger.info("[StateModel.extract_state_features] Fired state_update event.")

        logger.info("[StateModel.extract_state_features] State updated successfully.")
        return self.state

    def reset_internal_state(self) -> None:
        logger.info("[StateModel.reset_internal_state] Resetting internal state and history.")
        self._history.clear()
        self.state.task_context = TaskContext()
        logger.info("[StateModel.reset_internal_state] Reset complete.")

    def export_state(self) -> dict:
        logger.info("[StateModel.export_state] Exporting current state as dict.")
        return self.state.model_dump()

    def export_symbolic_graph(self) -> dict:
        return self.symbolic_graph.export_graph_json()

    def visualize_symbolic_graph(self, path: Optional[str] = None):
        self.symbolic_graph.visualize_graph(path)

    def export_as_memory_item(self) -> MemoryItem:
        logger.info("[StateModel.export_as_memory_item] Exporting current state as MemoryItem.")
        return MemoryItem(
            agent_id=self.state.meta.get("agent_name", "agent"),
            task_id=self.state.task_context.task_id or "unknown",
            type="export_current_state",
            content=f"Current state of Agent: {self.state.model_dump()}",
            context=self.state.task_context.event,
            ts=time.time(),
            episodic_id=None,
            source="StateModel",
            status=self.state.task_context.task_status,
            layer="WM",
            meta={"state_snapshot": self.state.model_dump()}
        )  # type: ignore

    def sync_symbolic_to_transition(self, action: str = "move", full_mode: bool = False) -> None:
        """
        Synchronize symbolic movement (agent location change) into the TransitionModel.
        Extracts the last two 'in' relations (agent → location) as a state transition.
        """
        if not hasattr(self, "transition_model"):
            logger.warning("[StateModel] TransitionModel not attached — skipping sync.")
            return

        agent_id = self.state.meta.get("agent_name", "agent")
        transitions = self.symbolic_graph.extract_location_transitions(agent_id)

        if len(transitions) < 2:
            logger.info("[StateModel] Not enough location transitions found — skipping.")
            return

        source_loc, _ = transitions[-2]
        target_loc, _ = transitions[-1]

        if source_loc == target_loc:
            logger.info("[StateModel] Location unchanged — skipping transition.")
            return

        logger.info(f"[StateModel] Detected movement: {agent_id} moved from '{source_loc}' to '{target_loc}'")

        source_state = self.state.model_copy(deep=True)
        source_state.task_context.location = source_loc

        target_state = self.state.model_copy(deep=True)
        target_state.task_context.location = target_loc

        try:
            self.transition_model.record_transition(
                source_state=source_state,
                action=action,
                target_state=target_state,
                probability=1.0,
                reward=0.0,
                full_mode=full_mode,
            )
            logger.info(f"[StateModel] ✅ Transition recorded: {source_loc} --({action})--> {target_loc}")
        except Exception as e:
            logger.error(f"[StateModel] ❌ Transition sync failed: {type(e).__name__}: {e}")

    # ------------------------------------------------------------------ #
    #                       Persistence Interface
    # ------------------------------------------------------------------ #
    def to_json(self) -> str:
        logger.info("[StateModel.to_json] Serializing state to JSON string.")
        return self.state.model_dump_json(indent=2)

    def save(
            self,
            path: Optional[str] = None
    ) -> str:
        logger.info("[StateModel.save] Saving state checkpoint.")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["CHECKPOINT_DIR"] / self.profile.basic.name / f"{timestamp}.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(path, "w") as f:
                f.write(self.to_json())
            logger.info(f"[StateModel.save] Checkpoint saved at: {path}")
            graph_path = path.with_name("graph.json")
            self.symbolic_graph.save(str(graph_path))

        except Exception as e:
            logger.error(f"[StateModel.save] Failed to save checkpoint: {e}")
            raise

        return timestamp

    @classmethod
    def load(
            cls,
            profile: Profile,
            llm,
            checkpoint_name: str,
            path: Optional[str] = None,
            max_history: int = WORLD_MODEL_DEFAULT_CFG["MAX_HISTORY"]
    ) -> 'StateModel':
        logger.info(f"[StateModel.load] Loading checkpoint: {checkpoint_name}")
        agent_name = profile.basic.name
        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["CHECKPOINT_DIR"] / agent_name / f"{checkpoint_name}.json"
        path = Path(path)

        if not path.exists():
            logger.error(f"[StateModel.load] Checkpoint not found: {path}")
            raise FileNotFoundError(f"[StateModel.load] Checkpoint not found: {path}")

        try:
            with open(path, "r") as f:
                raw = f.read()
            loaded = StateSchema.model_validate_json(raw)
            logger.info(f"[StateModel.load] Checkpoint loaded successfully from: {path}")
        except Exception as e:
            logger.error(f"[StateModel.load] Failed to load checkpoint: {e}")
            raise

        instance = cls(profile, llm, max_history=max_history)
        instance.state = loaded
        graph_path = path.with_name("graph.json")
        instance.symbolic_graph.load(str(graph_path))
        logger.info("[StateModel.load] StateModel instance created from checkpoint.")
        return instance
