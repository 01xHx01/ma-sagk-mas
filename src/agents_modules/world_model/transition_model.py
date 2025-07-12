"""
@File: transition_model.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import time
import hashlib
import logging
import random
import matplotlib.pyplot as plt
from typing import Optional, Callable, List, Tuple
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)
# ========== Third-Party Packages ==========
import json
import networkx as nx
from collections import namedtuple
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

# ========== Internal Application Modules ==========
from .state_model import StateSchema
from src.agents_modules.memory.memory_item import MemoryItem
from config import WORLD_MODEL_DEFAULT_CFG, ENV

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
TransitionRecord = namedtuple(
    'TransitionRecord',
    [
        'source_state_id',
        'action',
        'target_state_id',
        'metadata'
        ]
    )

# ===================================================================
#                      CLASS: TransitionModel
# ===================================================================
class TransitionModel:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
            self,
            environment_layout: Optional[dict] = None,
            event_bus=None,
    ):
        self.graph = nx.DiGraph()
        self.state_id_map = {}  # Map: state_id -> state json (for lookup)
        self.env_layout = environment_layout or {}
        self.event_bus = event_bus
        self.hash_index = {}
        self.qdrant_client = QdrantClient(
            host=ENV["QDRANT_HOST"],
            port=ENV["QDRANT_PORT"]
        )
        self.qdrant_collection = "transition_states"

    # ------------------------------------------------------------------ #
    #                       Static initialization
    # ------------------------------------------------------------------ #
    def initialize_static_transitions(
            self,
            base_state_template: StateSchema,
            default_action: str = "move",
            default_probability: float = 1.0,
            default_reward: float = 0.0,
            max_depth: int = 5
    ) -> None:
        if not self.env_layout:
            raise ValueError("Environment layout not initialized in TransitionModel.")

        zones = self.env_layout.get("zones", [])

        for zone in zones:
            source_loc = zone["zone_id"]
            queue = [(source_loc, 0)]
            visited = set()

            while queue:
                current_loc, depth = queue.pop(0)
                if depth >= max_depth or current_loc in visited:
                    continue

                current_zone = next((z for z in zones if z["zone_id"] == current_loc), None)
                if not current_zone:
                    continue

                exit_points = current_zone.get("exit_points", [])
                for target_loc in exit_points:
                    # Copy base state for source and target
                    source_state = base_state_template.model_copy(deep=True)
                    source_state.task_context.location = current_loc

                    target_state = base_state_template.model_copy(deep=True)
                    target_state.task_context.location = target_loc

                    try:
                        self.record_transition(
                            source_state,
                            default_action,
                            target_state,
                            probability=default_probability,
                            reward=default_reward
                        )
                    except ValueError:
                        continue

                    queue.append((target_loc, depth + 1))

                visited.add(current_loc)

    def validate_transition_by_location(
            self,
            source_loc: str,
            target_loc: str
    ) -> bool:
        """Check feasibility based only on zone layout."""
        if not source_loc or not target_loc:
            return False

        if not self.env_layout:
            raise ValueError("Environment layout not initialized in TransitionModel.")

        zones = self.env_layout.get("zones", [])
        source_zone = next((z for z in zones if z["zone_id"] == source_loc), None)

        if not source_zone:
            return False

        return target_loc in source_zone.get("exit_points", [])

    def find_static_node_id(self, state: StateSchema):
        """
        Find a node id in the static graph that matches given state's location.

        Args:
            state (StateSchema): Query state.

        Returns:
            str: Node id if found, else None.
        """
        for node_id in self.graph.nodes:
            node_json = self.state_id_map.get(node_id)
            if not node_json:
                continue
            node_state = StateSchema.model_validate_json(node_json)
            if node_state.task_context.location == state.task_context.location:
                return node_id
        return None

    # ------------------------------------------------------------------ #
    #                       Transition Recording & Updating
    # ------------------------------------------------------------------ #
    def record_transition(
            self,
            source_state: StateSchema,
            action: str,
            target_state: StateSchema,
            probability=1.0,
            reward=0.0
    ):
        """Record a transition"""
        source_loc = source_state.task_context.location
        target_loc = target_state.task_context.location
        if not self.validate_transition_by_location(source_loc, target_loc):
            raise ValueError(
                f"Transition from {source_loc} to {target_loc} is not allowed (based on environment layout)."
            )

        source_id = self._generate_state_id(source_state)
        target_id = self._generate_state_id(target_state)

        timestamp = datetime.now(timezone.utc).isoformat()

        self.graph.add_edge(
            source_id,
            target_id,
            action=action,
            metadata={
                'timestamp': timestamp,
                'probability': probability,
                'reward': reward
            }
        )

        self.hash_index[(source_id, action)] = target_id

        transition_item = MemoryItem(
            agent_id=source_state.meta.get("agent_name", "agent"),
            task_id=source_state.task_context.task_id or "unknown",
            type="transition_record",
            content=f"Transition from {source_id} to {target_id} via {action}",
            context=f"{source_state.task_context.model_dump()}",
            source="TransitionModel",
            status=source_state.task_context.task_status,
            layer="WM",
            meta={
                "source_state": source_state.model_dump(),
                "target_state": target_state.model_dump(),
                "action": action,
                "probability": probability,
                "reward": reward
            }
        ) # type: ignore

        if self.event_bus:
            self.event_bus.fire("transition_record", transition_item)

    def record_transitions(
            self,
            transitions: List[Tuple[StateSchema, str, StateSchema, float, float]]
    ):
        """Batch Recording"""
        for source_state, action, target_state, prob, rew in transitions:
            self.record_transition(source_state, action, target_state, prob, rew)

    def add_semantic_transition(
            self,
            state: StateSchema,
            embedding: List[float]
    ):
        """
        Add node embedding to Qdrant for subsequent semantic retrieval
        """
        node_id = self._generate_state_id(state)
        payload = {
            "node_id": node_id,
            "agent_name": state.meta.get("agent_name", "unknown"),
            "location": state.task_context.location,
            "task_status": state.task_context.task_status,
            "current_action": state.task_context.current_action
        }
        self.qdrant_client.upsert(
            collection_name=self.qdrant_collection,
            points=[
                rest.PointStruct(
                    id=node_id,
                    vector=embedding,
                    payload=payload
                )
            ]
        )
        print(f"✅ [Qdrant] Node {node_id[:6]} added to Qdrant.")

    def update_node_embedding(
            self,
            state: StateSchema,
            embedding: List[float]
    ):
        """
        Write embedding for the specified node (update after calling external embedding service)
        """
        node_id = self._generate_state_id(state)
        if self.graph.has_node(node_id):
            self.graph.nodes[node_id]['embedding'] = embedding
            print(f"✅ [TransitionModel] Embedding updated for node {node_id[:6]}")

    def filter_candidate_nodes(
        self,
        source_state: StateSchema,
        max_depth: int = 2,
        min_reward: Optional[float] = None
    ) -> List[str]:
        """
        Starting from source_state, select a list of candidate node ids based on structural constraints
        - Configurable max_depth (reachable distance)
        - Configurable min_reward (edge reward filtering)
        """
        source_id = self._generate_state_id(source_state)
        if source_id not in self.graph:
            print(f"⚠️ [TransitionModel] Source node {source_id[:6]} not found in graph.")
            return []

        visited = set()
        queue = [(source_id, 0)]
        candidates = []

        while queue:
            current_node, depth = queue.pop(0)
            if depth >= max_depth:
                continue

            for neighbor in self.graph.successors(current_node):
                edge_data = self.graph.get_edge_data(current_node, neighbor)
                reward = edge_data['metadata'].get('reward', 0.0)

                # ✅ Reward Condition Filter
                if min_reward is not None and reward < min_reward:
                    continue

                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
                    candidates.append(neighbor)

        print(f"✅ [TransitionModel] Filtered candidates: {len(candidates)}")
        return candidates

    def update_edge_probability(
            self,
            source_state: StateSchema,
            target_state: StateSchema,
            new_probability: float
    ):
        """Online update probability"""
        source_id = self._generate_state_id(source_state)
        target_id = self._generate_state_id(target_state)
        if self.graph.has_edge(source_id, target_id):
            self.graph.edges[source_id, target_id]['metadata']['probability'] = new_probability

        if self.event_bus:
            probability_item = MemoryItem(
                agent_id=source_state.meta.get("agent_name", "agent"),
                task_id=source_state.task_context.task_id or "unknown",
                type="transition_probability_updated",
                content="Probability updated",
                context=source_state.task_context.event,
                source="TransitionModel",
                status=source_state.task_context.task_status,
                layer="WM",
                meta={
                    "source": source_state.model_dump(),
                    "target": target_state.model_dump(),
                    "new_probability": new_probability,
                    "timestamp": time.time(),
                }
            ) # type: ignore
            self.event_bus.fire("transition_probability_updated", probability_item)

    def update_edge_reward(
            self,
            source_state: StateSchema,
            target_state: StateSchema,
            new_reward: float
    ):
        """Online update reward."""
        source_id = self._generate_state_id(source_state)
        target_id = self._generate_state_id(target_state)
        if self.graph.has_edge(source_id, target_id):
            self.graph.edges[source_id, target_id]['metadata']['reward'] = new_reward

        if self.event_bus:
            if self.event_bus:
                reward_item = MemoryItem(
                    agent_id=source_state.meta.get("agent_name", "agent"),
                    task_id=source_state.task_context.task_id or "unknown",
                    type="transition_reward_updated",
                    content="Reward updated",
                    context=source_state.task_context.event,
                    source="TransitionModel",
                    status=source_state.task_context.task_status,
                    layer="WM",
                    meta={
                        "source": source_state.model_dump(),
                        "target": target_state.model_dump(),
                        "new_reward": new_reward,
                        "timestamp": time.time(),
                    }
                )# type: ignore
                self.event_bus.fire("transition_reward_updated", reward_item)

    def disable_edge(
            self,
            source_state: StateSchema,
            target_state: StateSchema
    ):
        """Directly disable an edge (transition), that is, delete the edge from source → target."""
        source_id = self._generate_state_id(source_state)
        target_id = self._generate_state_id(target_state)
        if self.graph.has_edge(source_id, target_id):
            self.graph.remove_edge(source_id, target_id)
            print(f"🚫 [TransitionModel] Edge from {source_id[:6]} to {target_id[:6]} disabled.")

        if self.event_bus:
            if self.event_bus:
                disable_item = MemoryItem(
                    agent_id=source_state.meta.get("agent_name", "agent"),
                    task_id=source_state.task_context.task_id or "unknown",
                    type="transition_disabled",
                    content="Edge disabled",
                    context=source_state.task_context.event,
                    source="TransitionModel",
                    status=source_state.task_context.task_status,
                    layer="WM",
                    meta={
                        "source": source_state.model_dump(),
                        "target": target_state.model_dump(),
                        "timestamp": time.time(),
                    }
                )# type: ignore
                self.event_bus.fire("transition_disabled", disable_item)

    # ------------------------------------------------------------------ #
    #                       Query & Prediction
    # ------------------------------------------------------------------ #
    def query_paths_bfs(self,
                        source_state_filter: Optional[Callable[[StateSchema], bool]] = None,
                        action_filter: Optional[str] = None,
                        max_depth: Optional[int] = None,
                        mode: str = 'default',  # 'default', 'topk', 'sampling'
                        top_k: int = 5) -> List[List[TransitionRecord]]:
        result = []

        for source_node in self.graph.nodes:
            source_json = self.state_id_map.get(source_node)
            if not source_json:
                print(f"⚠️ [TransitionModel] Missing state_json for node: {source_node[:6]}")
                continue
            source_state = StateSchema.model_validate_json(source_json)
            if source_state_filter and not source_state_filter(source_state):
                continue

            queue = [(source_node, [])]

            while queue:
                current_node, path_so_far = queue.pop(0)

                if max_depth is not None and len(path_so_far) >= max_depth:
                    continue

                for neighbor in self.graph.successors(current_node):
                    edge_data = self.graph.get_edge_data(current_node, neighbor)

                    if action_filter and edge_data['action'] != action_filter:
                        continue

                    new_record = TransitionRecord(
                        source_state_id=current_node,
                        action=edge_data['action'],
                        target_state_id=neighbor,
                        metadata=edge_data['metadata']
                    )
                    new_path = path_so_far + [new_record]

                    result.append(new_path)
                    queue.append((neighbor, new_path))

        # >>>>>> Mode handling <<<<<<
        if mode == 'default':
            return result

        elif mode == 'topk':
            # >>>>>> Sort by path cumulative probability <<<<<<
            def path_prob(path):
                p = 1.0
                for record in path:
                    p *= record.metadata.get('probability', 1.0)
                return p

            result.sort(key=path_prob, reverse=True)
            return result[:top_k]

        elif mode == 'sampling':
            # >>>>>> Sample a path (by probability distribution) <<<<<<
            if not result:
                return []
            weights = []
            for path in result:
                p = 1.0
                for record in path:
                    p *= record.metadata.get('probability', 1.0)
                weights.append(p)
            total = sum(weights)
            if total == 0:
                return []
            probs = [w / total for w in weights]
            sampled_path = random.choices(result, weights=probs, k=1)[0]
            return [sampled_path]

        else:
            raise ValueError(f"Unknown mode: {mode}")

    def predict(
            self,
            current_state: StateSchema,
            action: str,
            mode: str = "greedy"
    ) -> Optional[StateSchema]:
        source_id = self._generate_state_id(current_state)

        if source_id not in self.graph:
            print(f"⚠️ [TransitionModel] Node {source_id[:6]} not found in graph, returning None.")
            return None

        candidates = []
        for neighbor in self.graph.successors(source_id):
            edge_data = self.graph.get_edge_data(source_id, neighbor)
            if edge_data['action'] == action:
                prob = edge_data['metadata'].get('probability', 1.0)
                candidates.append((neighbor, prob))

        if not candidates:
            return None

        if mode == "greedy":
            target_id, _ = max(candidates, key=lambda x: x[1])
        elif mode == "sampling":
            neighbors, probs = zip(*candidates)
            total = sum(probs)
            if total == 0:
                return None
            probs_norm = [p / total for p in probs]
            target_id = random.choices(neighbors, weights=probs_norm, k=1)[0]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        target_json = self.state_id_map.get(target_id)
        return StateSchema.model_validate_json(target_json)

    def predict_with_structured_prompt(
        self,
        current_state: StateSchema,
        prompt_embedding: List[float],
        max_depth: int = 2,
        min_reward: Optional[float] = None,
        top_k: int = 5
    ) -> Optional[StateSchema]:
        """
        First filter candidate nodes by structure, then perform Qdrant subset search in these nodes
        """
        # 🟢 First use the structure to filter candidate node_id
        candidates = self.filter_candidate_nodes(current_state, max_depth=max_depth, min_reward=min_reward)
        if not candidates:
            print("⚠️ [TransitionModel] No candidates after structural filtering.")
            return None

        # 🟢 Construct Qdrant filter (only include candidate node_id)
        q_filter = rest.Filter(
            must=[
                rest.FieldCondition(
                    key="node_id",
                    match=rest.MatchAny(any=candidates)
                )
            ]
        )

        # 🟢 Use prompt_embedding to perform vector similarity retrieval from the candidate set
        search_result = self.qdrant_client.query_points(
            collection_name=self.qdrant_collection,
            query_vector=prompt_embedding,
            query_filter=q_filter,
            limit=top_k
        )

        if not search_result:
            print("⚠️ [Qdrant] No result from semantic search.")
            return None

        # 🟢 Take the most similar node_id and generate the final StateSchema
        best_node_id = search_result[0].payload["node_id"]
        target_json = self.state_id_map.get(best_node_id)

        if not target_json:
            print(f"⚠️ [TransitionModel] Node {best_node_id[:6]} not found in state_id_map.")
            return None

        return StateSchema.model_validate_json(target_json)

    def batch_predict(
            self,
            state_action_pairs: List[Tuple[StateSchema, str]],
            mode: str = "greedy"
    ) -> List[Optional[StateSchema]]:
        results = []
        for current_state, action in state_action_pairs:
            predicted_state = self.predict(current_state, action, mode=mode)
            results.append(predicted_state)
        return results

    def validate_transition(
            self,
            source_state: StateSchema,
            target_state: StateSchema
    ) -> bool:
        """
        Check if a transition between two states is allowed per ENVIRONMENT_LAYOUT.

        Args:
            source_state (StateSchema): Source state object
            target_state (StateSchema): Target state object

        Returns:
            bool: True if transition is allowed, False otherwise
        """
        if not self.env_layout:
            raise ValueError("Environment layout not initialized in TransitionModel.")

        source_loc = source_state.task_context.location
        target_loc = target_state.task_context.location

        zones = self.env_layout.get("zones", [])
        source_zone = next((z for z in zones if z["zone_id"] == source_loc), None)

        if not source_zone:
            return False

        return target_loc in source_zone.get("exit_points", [])

    def save(
            self,
            path: Optional[str] = None
    ):
        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["TRANSITION_MODEL_DEFAULT_CFG"].get("TRANSITION_GRAPH")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "graph": nx.node_link_data(self.graph),
            "state_id_map": self.state_id_map
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # ------------------------------------------------------------------ #
    #                       Persistence & Visualization
    # ------------------------------------------------------------------ #
    def load(
            self,
            path: Optional[str] = None
    ):
        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["TRANSITION_MODEL_DEFAULT_CFG"].get("TRANSITION_GRAPH")
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.graph = nx.node_link_graph(data['graph'])
        self.state_id_map = data['state_id_map']

    def visualize_graph(
            self,
            path: Optional[str] = None
    ):
        pos = nx.spring_layout(self.graph)
        node_labels = {}
        for node_id in self.graph.nodes:
            state_json = self.state_id_map.get(node_id)
            state = StateSchema.model_validate_json(state_json)

            label = f"{state.task_context.location}\n{state.task_context.task_status}\n{state.task_context.current_action}"
            node_labels[node_id] = label

        nx.draw(
            self.graph,
            pos,
            labels=node_labels,
            with_labels=True,
            node_size=1200,
            node_color='lightblue',
            font_size=8
        )
        edge_labels = {
            (u,
             v): f"{d['action']} ({d['metadata'].get('probability', 1.0):.2f}, R={d['metadata'].get('reward', 0.0):.1f})"
            for u, v, d in self.graph.edges(data=True)
        }
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=6)

        if path:
            plt.savefig(path)
        else:
            path = WORLD_MODEL_DEFAULT_CFG["TRANSITION_MODEL_DEFAULT_CFG"].get("GRAPH_VISUALIZATION")
            plt.savefig(path)
            plt.close()

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    def _generate_state_id(
            self,
            state: StateSchema,
            only_location: bool = False
    ) -> str:
        """Generate a unique state id"""
        if only_location:
            essential_state = {
                "task_context": {
                    "location": state.task_context.location
                }
            }
        else:
            essential_state = {
                "meta": {
                    "agent_name": state.meta.get("agent_name", "unknown")
                },
                "task_context": {
                    "location": state.task_context.location,
                    "task_status": state.task_context.task_status,
                    "current_action": state.task_context.current_action,
                }
            }

        state_json = json.dumps(essential_state, sort_keys=True)
        state_hash = hashlib.sha256(state_json.encode('utf-8')).hexdigest()
        self.state_id_map[state_hash] = state_json
        if not self.graph.has_node(state_hash):
            self.graph.add_node(state_hash, embedding=None, state_json=state_json)
        else:
            self.graph.nodes[state_hash]["state_json"] = state_json
        return state_hash
