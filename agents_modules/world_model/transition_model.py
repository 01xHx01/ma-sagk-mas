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
import random
import matplotlib.pyplot as plt
from typing import Optional, Callable, List, Tuple
from datetime import datetime, timezone
from pathlib import Path

# ========== Third-Party Packages ==========
import json
import networkx as nx
from collections import namedtuple

# ========== Internal Application Modules ==========
from .state_model import StateSchema
from config import WORLD_MODEL_DEFAULT_CFG
from agents_modules.memory.memory_item import MemoryItem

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

    # ------------------------------------------------------------------ #
    #                       Static initialization
    # ------------------------------------------------------------------ #
    def initialize_static_transitions(
            self,
            base_state_template: StateSchema,
            default_action: str = "move"
    ) -> None:
        """Initialize static-feasible transitions according to ENVIRONMENT_LAYOUT.

        This function sets up transitions in the transition graph using the environment layout
        specified in `transition_model.env_layout`. For each zone and its exit points, it generates
        corresponding source and target states and records a transition with default parameters.

        Args:
            base_state_template (StateSchema): A state template used to generate initial states (including meta and task_context information).
            default_action (str): initial action name, default is "move"

        Returns:
            None
        """
        if not self.env_layout:
            raise ValueError("Environment layout not initialized in TransitionModel.")

        zones = self.env_layout.get("zones", [])

        for zone in zones:
            source_loc = zone["zone_id"]
            exit_points = zone.get("exit_points", [])

            for target_loc in exit_points:
                source_state = base_state_template.model_copy(deep=True)
                source_state.task_context.location = source_loc

                target_state = base_state_template.model_copy(deep=True)
                target_state.task_context.location = target_loc

                source_id = self._generate_state_id(source_state)
                target_id = self._generate_state_id(target_state)

                self.graph.add_edge(
                    source_id,
                    target_id,
                    action=default_action,
                    metadata={
                        'timestamp': datetime.now(timezone.utc).isoformat(),
                        'probability': 1.0,
                        'reward': 0.0
                    }
                )

    def validate_transition_by_location(
            self,
            source_loc: str,
            target_loc: str
    ) -> bool:
        """Check feasibility based only on zone layout."""
        if not self.env_layout:
            raise ValueError("Environment layout not initialized in TransitionModel.")

        zones = self.env_layout.get("zones", [])
        source_zone = next((z for z in zones if z["zone_id"] == source_loc), None)

        if not source_zone:
            return False

        return target_loc in source_zone.get("exit_points", [])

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

        transition_item = MemoryItem(
            agent_id=source_state.meta.get("agent_name", "agent"),
            task_id=source_state.task_context.task_id or "unknown",
            type="transition_record",
            content=f"Transition from {source_id} to {target_id} via {action}",
            context=f"{source_state.task_context.model_dump()}",
            source="TransitionModel",
            status=source_state.state.task_context.task_status,
            layer="WM",
            meta={
                "source_state": source_state.model_dump(),
                "target_state": target_state.model_dump(),
                "action": action,
                "probability": probability,
                "reward": reward
            }
        )

        if self.event_bus:
            self.event_bus.fire(transition_item)

    def record_transitions(
            self,
            transitions: List[Tuple[StateSchema, str, StateSchema, float, float]]
    ):
        """Batch Recording"""
        for source_state, action, target_state, prob, rew in transitions:
            self.record_transition(source_state, action, target_state, prob, rew)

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
            )
            self.event_bus.fire(probability_item)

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
                )
                self.event_bus.fire(reward_item)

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
                )
                self.event_bus.fire(disable_item)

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
                candidates.append( (neighbor, prob) )

        if not candidates:
            return None

        if mode == 'greedy':
            target_id, _ = max(candidates, key=lambda x: x[1])
        elif mode == 'sampling':
            neighbors, probs = zip(*candidates)
            total = sum(probs)
            if total == 0:
                return None
            probs_norm = [p/total for p in probs]
            target_id = random.choices(neighbors, weights=probs_norm, k=1)[0]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        target_json = self.state_id_map.get(target_id)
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
            state: StateSchema
    ) -> str:
        """Generate a unique state id"""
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
        self.state_id_map[state_hash] = state.model_dump_json()
        return state_hash
