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
from typing import Optional, Callable, List, Any, Tuple
from datetime import datetime, timezone
from pathlib import Path

# ========== Third-Party Packages ==========
import json
import networkx as nx
from collections import namedtuple

# ========== Internal Application Modules ==========
from .state_model import StateSchema
from .constants import TRANSITION_MODEL_DEFAULT_CFG

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
TransitionRecord = namedtuple(
    'TransitionRecord',
    ['source_state_id',
     'action',
     'target_state_id',
     'metadata'])

# ===================================================================
#               CLASS: TransitionModelV3 - WithProbability
# ===================================================================
class TransitionModelV3:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
            self,
            version: str = "v3.0"
    ):
        self.graph = nx.DiGraph()
        self.state_id_map = {}  # Map: state_id -> state json (for lookup)
        self.version = version

    # ------------------------------------------------------------------ #
    #                       Internal Methods
    # ------------------------------------------------------------------ #
    def _generate_state_id(
            self,
            state: StateSchema
    ) -> str:
        """Generate a unique state id"""
        state_dict = state.model_dump()
        state_json = json.dumps(state_dict, sort_keys=True)
        state_hash = hashlib.sha256(state_json.encode('utf-8')).hexdigest()
        self.state_id_map[state_hash] = state_json
        return state_hash

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def record_transition(
            self,
            source_state,
            action,
            target_state,
            probability=1.0,
            reward=0.0
    ):
        """Record a transition"""
        source_id = self._generate_state_id(source_state)
        target_id = self._generate_state_id(target_state)
        timestamp = datetime.now(timezone.utc).isoformat()

        self.graph.add_edge(
            source_id,
            target_id,
            action=action,
            metadata={
                'timestamp': timestamp,
                'version': self.version,
                'probability': probability,
                'reward': reward
            }
        )

    def record_transitions(
            self,
            transitions: List[Tuple[StateSchema, str, StateSchema, float, float]]
    ):
        """Batch Recording"""
        for source_state, action, target_state, prob, rew in transitions:
            self.record_transition(source_state, action, target_state, prob, rew)

    def update_edge_probability(
            self,
            source_state,
            target_state,
            new_probability: float
    ):
        """Online update probability"""
        source_id = self._generate_state_id(source_state)
        target_id = self._generate_state_id(target_state)
        if self.graph.has_edge(source_id, target_id):
            self.graph.edges[source_id, target_id]['metadata']['probability'] = new_probability

    def update_edge_reward(
            self,
            source_state,
            target_state,
            new_reward: float
    ):
        """Online update reward"""
        source_id = self._generate_state_id(source_state)
        target_id = self._generate_state_id(target_state)
        if self.graph.has_edge(source_id, target_id):
            self.graph.edges[source_id, target_id]['metadata']['reward'] = new_reward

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
            # 按 >>>>>> Sort by path cumulative probability <<<<<<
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

    def save(
            self,
            path: Optional[str] = None
    ):
        if path is None:
            path = TRANSITION_MODEL_DEFAULT_CFG["TRANSITION_GRAPH_V3"]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": self.version,
            "graph": nx.node_link_data(self.graph),
            "state_id_map": self.state_id_map
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(
            self,
            path: Optional[str] = None
    ):
        if path is None:
            path = TRANSITION_MODEL_DEFAULT_CFG["TRANSITION_GRAPH_V3"]
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.version = data.get("version", "v3.0")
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

            label = f"{state.task_context.task_status}\n{state.task_context.role}"
            node_labels[node_id] = label

        nx.draw(
            self.graph,
            pos,
            labels=node_labels,
            with_labels=True,
            node_size=500,
            node_color='lightblue',
            font_size=8
        )
        edge_labels = {
            (u,
             v): f"{d['action']} ({d['metadata'].get('probability', 1.0):.2f}, R={d['metadata'].get('reward', 0.0):.1f})"
            for u, v, d in self.graph.edges(data=True)
        }
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels)

        if path:
            plt.savefig(path)
        else:
            path = TRANSITION_MODEL_DEFAULT_CFG["GRAPH_VISUALIZATION"]
            path = Path(path)
            plt.savefig(path)
            plt.show()

# ===================================================================
#                             CLASS: TransitionModelV2
# ===================================================================
class TransitionModelV2:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
            self,
            version: str = "v1.0"
    ):
        self.graph = nx.DiGraph()
        self.state_id_map = {}  # Map: state_id -> state json (for lookup)
        self.version = version

    # ------------------------------------------------------------------ #
    #                       Internal Methods
    # ------------------------------------------------------------------ #
    def _generate_state_id(
            self,
            state: StateSchema
    ) -> str:
        """Generate a unique state id"""
        state_dict = state.model_dump()
        state_json = json.dumps(state_dict, sort_keys=True)
        state_hash = hashlib.sha256(state_json.encode('utf-8')).hexdigest()
        self.state_id_map[state_hash] = state_json
        return state_hash

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def record_transition(
            self,
            source_state: StateSchema,
            action: str,
            target_state: StateSchema
    ):
        """Record a state transition"""
        source_id = self._generate_state_id(source_state)
        target_id = self._generate_state_id(target_state)
        timestamp = datetime.now(timezone.utc).isoformat()

        self.graph.add_edge(
            source_id,
            target_id,
            action=action,
            metadata={
                'timestamp': timestamp,
                'version': self.version
            }
        )

    def record_transitions(
            self,
            transitions: List[Tuple[StateSchema, str, StateSchema]]
    ):
        """Bulk record state transfer"""
        for source_state, action, target_state in transitions:
            self.record_transition(source_state, action, target_state)

    # ---------- Query paths ----------
    def query_paths_bfs(
            self,
            source_state_filter: Optional[Callable[[StateSchema], bool]] = None,
            action_filter: Optional[str] = None,
            max_depth: Optional[int] = None
    ) -> List[List[TransitionRecord]]:
        """
        BFS query path, max_depth can be limited
        Return List[ List[TransitionRecord] ], each path is a list
        """
        result = []

        for source_node in self.graph.nodes:
            # >>>>>> Find the starting point that matches the filter <<<<<<
            source_json = self.state_id_map.get(source_node)
            source_state = StateSchema.model_validate_json(source_json)
            if source_state_filter and not source_state_filter(source_state):
                continue

            # >>>>>> Initialize BFS queue, element: (current_node, path_so_far) <<<<<<
            queue = [(source_node, [])]

            while queue:
                current_node, path_so_far = queue.pop(0)

                # >>>>>> Depth judgment <<<<<<
                if max_depth is not None and len(path_so_far) >= max_depth:
                    continue

                for neighbor in self.graph.successors(current_node):
                    edge_data = self.graph.get_edge_data(current_node, neighbor)

                    # >>>>>> Filter Actions <<<<<<
                    if action_filter and edge_data['action'] != action_filter:
                        continue

                    # >>>>>> Constructing a new path <<<<<<
                    new_record = TransitionRecord(
                        source_state_id=current_node,
                        action=edge_data['action'],
                        target_state_id=neighbor,
                        metadata=edge_data['metadata']
                    )
                    new_path = path_so_far + [new_record]

                    result.append(new_path)

                    # >>>>>> Continue BFS <<<<<<
                    queue.append((neighbor, new_path))

        return result

    def query_paths(
            self,
            source_state_filter: Optional[Callable[[StateSchema], bool]] = None,
            action_filter: Optional[str] = None,
            max_depth: Optional[int] = None
    ) -> List[TransitionRecord]:
        """Query the transition path that meets the conditions"""
        result = []
        for source_node in self.graph.nodes:
            # >>>>>> Find the starting point that matches the filter <<<<<<
            source_json = self.state_id_map.get(source_node)
            source_state = StateSchema.model_validate_json(source_json)
            if source_state_filter and not source_state_filter(source_state):
                continue

            # >>>>>> Starting from this source_node, find paths <<<<<<
            for target_node in self.graph.nodes:
                if source_node == target_node:
                    continue

                try:
                    # >>>>>> Controlling depth with all_simple_paths <<<<<<
                    paths = nx.all_simple_paths(
                        self.graph,
                        source=source_node,
                        target=target_node,
                        cutoff=max_depth
                    )
                    for path in paths:
                        # >>>>>> Converts a path to a List[TransitionRecord] <<<<<<
                        path_records = []
                        valid_path = True
                        for i in range(len(path) - 1):
                            u, v = path[i], path[i + 1]
                            data = self.graph.get_edge_data(u, v)

                            if action_filter and data['action'] != action_filter:
                                valid_path = False
                                break

                            path_records.append(
                                TransitionRecord(
                                    source_state_id=u,
                                    action=data['action'],
                                    target_state_id=v,
                                    metadata=data['metadata']
                                )
                            )
                        if valid_path:
                            result.append(path_records)
                except nx.NetworkXNoPath:
                    continue

        return result

    def save(
            self,
            path: Optional[str] = None
    ):
        """Save transition graph to json"""
        if path is None:
            path = TRANSITION_MODEL_DEFAULT_CFG["TRANSITION_GRAPH_V3"]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": self.version,
            "graph": nx.node_link_data(self.graph),
            "state_id_map": self.state_id_map
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(
            self,
            path: Optional[str] = None
    ):
        """Loading the transition graph"""
        if path is None:
            path = TRANSITION_MODEL_DEFAULT_CFG["TRANSITION_GRAPH_V3"]
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.version = data.get("version", "v1.0")
        self.graph = nx.node_link_graph(data['graph'])
        self.state_id_map = data['state_id_map']

    def visualize_graph(
            self,
            path: Optional[str] = None
    ):
        """Visualizing the graph"""
        pos = nx.spring_layout(self.graph)
        node_labels = {}
        for node_id in self.graph.nodes:
            state_json = self.state_id_map.get(node_id)
            state = StateSchema.model_validate_json(state_json)

            label = f"{state.task_context.task_status}\n{state.task_context.role}"
            node_labels[node_id] = label
        nx.draw(
            self.graph,
            pos,
            labels=node_labels,
            with_labels=True,
            node_size=500,
            node_color='lightblue',
            font_size=8
        )
        edge_labels = nx.get_edge_attributes(self.graph, 'action')
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels)

        if path:
            plt.savefig(path)
        else:
            plt.show()

# ===================================================================
#                             CLASS: TransitionModel
# ===================================================================
class TransitionModel:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self):
        self.transition_graph = []  # List of transitions (source_state, action, target_state)

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict(state: dict, action: str) -> dict:
        next_state = state.copy()
        next_state["predicted_action"] = action
        return next_state

    def record_transition(self, state: dict, action: str, next_state: dict) -> None:
        transition = {
            "source_state": state,
            "action": action,
            "target_state": next_state,
            "metadata": {
                "timestamp": time.time()
            }
        }
        self.transition_graph.append(transition)

    def query_paths(self, source_state_filter=None, action_filter=None):
        paths = []
        for t in self.transition_graph:
            if source_state_filter and not source_state_filter(t["source_state"]):
                continue
            if action_filter and t["action"] != action_filter:
                continue
            paths.append(t)
        return paths

# ===================================================================
#                             CLASS: TransitionModelTemplate
# ===================================================================
class TransitionModelTemplate:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self):
        self.transitions = []  # List of (state, action, next_state)

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def record_transition(self, state: dict, action: str, next_state: dict) -> None:
        self.transitions.append({
            "state": state,
            "action": action,
            "next_state": next_state
        })
    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict(state: dict, action: str) -> dict:
        """Predict the next state (can be improved with ML in the future)."""
        # Placeholder logic: naive copy with action appended
        next_state = state.copy()
        next_state["predicted_action"] = action
        return next_state

