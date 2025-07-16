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
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

# ========== Internal Application Modules ==========
from .state_model import StateSchema
from src.agents_modules.memory.memory_item import MemoryItem
from config import WORLD_MODEL_DEFAULT_CFG, ENV

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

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
        logger.info("[TransitionModel.__init__] Initialized with environment layout and empty graph.")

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
        logger.info("[TransitionModel.initialize_static_transitions] Initializing static transitions.")

        if not self.env_layout:
            logger.error(
                "[TransitionModel.initialize_static_transitions] Environment layout is empty, cannot initialize.")
            raise ValueError("Environment layout not initialized in TransitionModel.")

        zones = self.env_layout.get("zones", [])
        logger.debug(f"[TransitionModel.initialize_static_transitions] Found {len(zones)} zones.")

        for zone in zones:
            source_loc = zone["zone_id"]
            logger.info(f"[TransitionModel.initialize_static_transitions] Processing source zone: {source_loc}")

            queue = [(source_loc, 0)]
            visited = set()

            while queue:
                current_loc, depth = queue.pop(0)
                if depth >= max_depth:
                    logger.debug(f"[TransitionModel.initialize_static_transitions] Max depth reached at {current_loc}.")
                    continue
                if current_loc in visited:
                    logger.debug(
                        f"[TransitionModel.initialize_static_transitions] Already visited {current_loc}, skipping.")
                    continue

                current_zone = next((z for z in zones if z["zone_id"] == current_loc), None)
                if not current_zone:
                    logger.warning(
                        f"[TransitionModel.initialize_static_transitions] Zone {current_loc} not found, skipping.")
                    continue

                exit_points = current_zone.get("exit_points", [])
                logger.debug(
                    f"[TransitionModel.initialize_static_transitions] Zone {current_loc} has exits: {exit_points}")

                for target_loc in exit_points:
                    logger.debug(
                        f"[TransitionModel.initialize_static_transitions] Creating transition: {current_loc} → {target_loc}")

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
                        logger.info(
                            f"[TransitionModel.initialize_static_transitions] Transition recorded: {current_loc} → {target_loc}")
                    except ValueError as e:
                        logger.warning(
                            f"[TransitionModel.initialize_static_transitions] Transition from {current_loc} to {target_loc} skipped: {e}")
                        continue

                    queue.append((target_loc, depth + 1))
                    logger.debug(
                        f"[TransitionModel.initialize_static_transitions] Added {target_loc} to queue at depth {depth + 1}")

                visited.add(current_loc)
                logger.debug(f"[TransitionModel.initialize_static_transitions] Marked {current_loc} as visited.")

        logger.info("[TransitionModel.initialize_static_transitions] Static transition initialization complete.")

    def validate_transition_by_location(
            self,
            source_loc: str,
            target_loc: str
    ) -> bool:
        logger.info(
            f"[TransitionModel.validate_transition_by_location] Validating transition: {source_loc} → {target_loc}")

        if not source_loc or not target_loc:
            logger.warning("[TransitionModel.validate_transition_by_location] Source or target location is empty.")
            return False

        if not self.env_layout:
            logger.error("[TransitionModel.validate_transition_by_location] Environment layout not initialized.")
            raise ValueError("Environment layout not initialized in TransitionModel.")

        zones = self.env_layout.get("zones", [])
        logger.debug(f"[TransitionModel.validate_transition_by_location] Loaded {len(zones)} zones from layout.")

        source_zone = next((z for z in zones if z["zone_id"] == source_loc), None)

        if not source_zone:
            logger.warning(
                f"[TransitionModel.validate_transition_by_location] Source zone '{source_loc}' not found in layout.")
            return False

        exit_points = source_zone.get("exit_points", [])
        logger.debug(
            f"[TransitionModel.validate_transition_by_location] Source zone '{source_loc}' has exit points: {exit_points}")

        can_transition = target_loc in exit_points
        logger.info(f"[TransitionModel.validate_transition_by_location] Transition allowed: {can_transition}")

        return can_transition

    def find_static_node_id(self, state: StateSchema):
        logger.info(f"[TransitionModel.find_static_node_id] Finding node ID for location: {state.task_context.location}")

        for node_id in self.graph.nodes:
            node_json = self.state_id_map.get(node_id)
            if not node_json:
                logger.debug(f"[TransitionModel.find_static_node_id] No state JSON for node: {node_id[:6]}")
                continue
            node_state = StateSchema.model_validate_json(node_json)
            if node_state.task_context.location == state.task_context.location:
                logger.info(f"[TransitionModel.find_static_node_id] Found matching node: {node_id[:6]}")
                return node_id

        logger.warning(f"[TransitionModel.find_static_node_id] No matching node found for location: {state.task_context.location}")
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
            reward=0.0,
            full_mode=False
    ):
        logger.info(f"[TransitionModel.record_transition] Recording transition: {source_state.task_context.location} → {target_state.task_context.location} via action '{action}'")

        source_loc = source_state.task_context.location
        target_loc = target_state.task_context.location

        if not self.validate_transition_by_location(source_loc, target_loc):
            logger.error(f"[TransitionModel.record_transition] Transition not allowed from {source_loc} to {target_loc}")
            raise ValueError(f"Transition from {source_loc} to {target_loc} is not allowed (based on environment layout).")

        source_id = self._generate_state_id(source_state, full_mode=full_mode)
        target_id = self._generate_state_id(target_state, full_mode=full_mode)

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
        logger.debug(f"[TransitionModel.record_transition] Edge added: {source_id[:6]} → {target_id[:6]} with prob={probability}, reward={reward}")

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
        )  # type: ignore

        if self.event_bus:
            logger.debug("[TransitionModel.record_transition] Firing transition_record event.")
            self.event_bus.fire("transition_record", transition_item)

        logger.info(f"[TransitionModel.record_transition] Transition successfully recorded: {source_id[:6]} → {target_id[:6]}")

    def record_transitions(
            self,
            transitions: List[Tuple[StateSchema, str, StateSchema, float, float]],
            full_mode=False
    ):
        """Batch Recording"""
        logger.info(f"[TransitionModel.record_transitions] Starting batch recording of {len(transitions)} transitions.")

        for idx, (source_state, action, target_state, prob, rew) in enumerate(transitions):
            logger.debug(f"[TransitionModel.record_transitions] Recording transition {idx + 1}/{len(transitions)}: {source_state.task_context.location} → {target_state.task_context.location} via '{action}'")
            try:
                self.record_transition(
                    source_state,
                    action,
                    target_state,
                    probability=prob,
                    reward=rew,
                    full_mode=full_mode
                )
            except ValueError as e:
                logger.warning(f"[TransitionModel.record_transitions] Skipping invalid transition {idx + 1}: {e}")

        logger.info("[TransitionModel.record_transitions] Batch recording complete.")

    def add_semantic_transition(
            self,
            state: StateSchema,
            embedding: List[float],
            full_mode=False,
    ):
        logger.info(f"[TransitionModel.add_semantic_transition] Adding semantic transition for state at location: {state.task_context.location}")

        node_id = self._generate_state_id(state, full_mode=full_mode)
        payload = {
            "node_id": node_id,
            "agent_name": state.meta.get("agent_name", "unknown"),
            "location": state.task_context.location,
            "task_status": state.task_context.task_status,
            "current_action": state.task_context.current_action
        }

        try:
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
            logger.info(f"[TransitionModel.add_semantic_transition] Node {node_id[:6]} successfully added to Qdrant.")
        except Exception as e:
            logger.error(f"[TransitionModel.add_semantic_transition] Failed to add node to Qdrant: {e}")

    def update_node_embedding(
            self,
            state: StateSchema,
            embedding: List[float],
            full_mode=False,
    ):
        logger.info(f"[TransitionModel.update_node_embedding] Updating embedding for state at location: {state.task_context.location}")

        node_id = self._generate_state_id(state, full_mode=full_mode)
        if self.graph.has_node(node_id):
            self.graph.nodes[node_id]['embedding'] = embedding
            logger.info(f"[TransitionModel.update_node_embedding] Embedding updated for node {node_id[:6]}.")
        else:
            logger.warning(f"[TransitionModel.update_node_embedding] Node {node_id[:6]} not found in graph. Cannot update embedding.")

    def update_edge_probability(self, source_state: StateSchema, target_state: StateSchema, new_probability: float, full_mode=False):
        """Online update probability"""
        logger.info(f"[TransitionModel.update_edge_probability] Updating probability from {source_state.task_context.location} to {target_state.task_context.location} to {new_probability}")

        source_id = self._generate_state_id(source_state, full_mode=full_mode)
        target_id = self._generate_state_id(target_state, full_mode=full_mode)

        if self.graph.has_edge(source_id, target_id):
            self.graph.edges[source_id, target_id]['metadata']['probability'] = new_probability
            logger.debug(f"[TransitionModel.update_edge_probability] Probability updated on edge {source_id[:6]} → {target_id[:6]}.")
        else:
            logger.warning(f"[TransitionModel.update_edge_probability] Edge {source_id[:6]} → {target_id[:6]} not found.")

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
            )  # type: ignore
            logger.debug("[TransitionModel.update_edge_probability] Firing transition_probability_updated event.")
            self.event_bus.fire("transition_probability_updated", probability_item)

    def update_edge_reward(
            self,
            source_state: StateSchema,
            target_state: StateSchema,
            new_reward: float,
            full_mode=False
    ):
        logger.info(f"[TransitionModel.update_edge_reward] Updating reward from {source_state.task_context.location} to {target_state.task_context.location} to {new_reward}")

        source_id = self._generate_state_id(source_state, full_mode=full_mode)
        target_id = self._generate_state_id(target_state, full_mode=full_mode)

        if self.graph.has_edge(source_id, target_id):
            self.graph.edges[source_id, target_id]['metadata']['reward'] = new_reward
            logger.debug(f"[TransitionModel.update_edge_reward] Reward updated on edge {source_id[:6]} → {target_id[:6]}.")
        else:
            logger.warning(f"[TransitionModel.update_edge_reward] Edge {source_id[:6]} → {target_id[:6]} not found.")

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
            )  # type: ignore
            logger.debug("[TransitionModel.update_edge_reward] Firing transition_reward_updated event.")
            self.event_bus.fire("transition_reward_updated", reward_item)

    def disable_edge(
            self,
            source_state: StateSchema,
            target_state: StateSchema,
            full_mode=False
    ):
        logger.info(f"[TransitionModel.disable_edge] Disabling edge from {source_state.task_context.location} to {target_state.task_context.location}")

        source_id = self._generate_state_id(source_state, full_mode=full_mode)
        target_id = self._generate_state_id(target_state, full_mode=full_mode)

        if self.graph.has_edge(source_id, target_id):
            self.graph.remove_edge(source_id, target_id)
            logger.info(f"[TransitionModel.disable_edge] Edge {source_id[:6]} → {target_id[:6]} disabled.")
        else:
            logger.warning(f"[TransitionModel.disable_edge] Edge {source_id[:6]} → {target_id[:6]} not found.")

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
            )  # type: ignore
            logger.debug("[TransitionModel.disable_edge] Firing transition_disabled event.")
            self.event_bus.fire("transition_disabled", disable_item)

    # ------------------------------------------------------------------ #
    #                       Query & Prediction
    # ------------------------------------------------------------------ #
    def query_paths_bfs(self,
                        source_state_filter: Optional[Callable[[StateSchema], bool]] = None,
                        action_filter: Optional[str] = None,
                        max_depth: Optional[int] = None,
                        mode: str = 'default',  # 'default', 'topk', 'sampling'
                        top_k: int = 5,
                        ) -> List[List[TransitionRecord]]:
        logger.info(f"[TransitionModel.query_paths_bfs] Querying paths (mode={mode}, max_depth={max_depth}, top_k={top_k})")
        result = []

        for source_node in self.graph.nodes:
            source_json = self.state_id_map.get(source_node)
            if not source_json:
                logger.warning(f"[TransitionModel.query_paths_bfs] Missing state_json for node: {source_node[:6]}")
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

        logger.debug(f"[TransitionModel.query_paths_bfs] Total paths found: {len(result)}")

        if mode == 'default':
            return result
        elif mode == 'topk':
            def path_prob(path):
                p = 1.0
                for record in path:
                    p *= record.metadata.get('probability', 1.0)
                return p

            result.sort(key=path_prob, reverse=True)
            logger.info(f"[TransitionModel.query_paths_bfs] Returning top {top_k} paths.")
            return result[:top_k]
        elif mode == 'sampling':
            if not result:
                logger.warning("[TransitionModel.query_paths_bfs] No paths to sample.")
                return []
            weights = []
            for path in result:
                p = 1.0
                for record in path:
                    p *= record.metadata.get('probability', 1.0)
                weights.append(p)
            total = sum(weights)
            if total == 0:
                logger.warning("[TransitionModel.query_paths_bfs] Total probability is zero, cannot sample.")
                return []
            probs = [w / total for w in weights]
            sampled_path = random.choices(result, weights=probs, k=1)[0]
            logger.info("[TransitionModel.query_paths_bfs] Sampled one path.")
            return [sampled_path]
        else:
            logger.error(f"[TransitionModel.query_paths_bfs] Unknown mode: {mode}")
            raise ValueError(f"Unknown mode: {mode}")

    def predict(
            self,
            current_state: StateSchema,
            action: str,
            mode: str = "greedy",
            full_mode=False
    ) -> Optional[StateSchema]:
        logger.info(f"[TransitionModel.predict] Predicting next state from location: {current_state.task_context.location} with action '{action}' and mode '{mode}'")

        source_id = self._generate_state_id(current_state, full_mode=full_mode)

        if source_id not in self.graph:
            logger.warning(f"[TransitionModel.predict] Node {source_id[:6]} not found in graph, returning None.")
            return None

        candidates = []
        for neighbor in self.graph.successors(source_id):
            edge_data = self.graph.get_edge_data(source_id, neighbor)
            if edge_data['action'] == action:
                prob = edge_data['metadata'].get('probability', 1.0)
                candidates.append((neighbor, prob))

        if not candidates:
            logger.warning(f"[TransitionModel.predict] No candidate transitions found for action '{action}'.")
            return None

        if mode == "greedy":
            target_id, _ = max(candidates, key=lambda x: x[1])
            logger.debug(f"[TransitionModel.predict] Greedy mode selected target node {target_id[:6]}.")
        elif mode == "sampling":
            neighbors, probs = zip(*candidates)
            total = sum(probs)
            if total == 0:
                logger.warning("[TransitionModel.predict] Total probability is zero, cannot sample.")
                return None
            probs_norm = [p / total for p in probs]
            target_id = random.choices(neighbors, weights=probs_norm, k=1)[0]
            logger.debug(f"[TransitionModel.predict] Sampling mode selected target node {target_id[:6]}.")
        else:
            logger.error(f"[TransitionModel.predict] Unknown mode: {mode}")
            raise ValueError(f"Unknown mode: {mode}")

        target_json = self.state_id_map.get(target_id)
        if not target_json:
            logger.error(f"[TransitionModel.predict] Target state JSON not found for node {target_id[:6]}.")
            return None

        logger.info(f"[TransitionModel.predict] Prediction successful to node {target_id[:6]}.")
        return StateSchema.model_validate_json(target_json)

    def _filter_candidate_nodes(
        self,
        source_state: StateSchema,
        max_depth: int = 2,
        min_reward: Optional[float] = None,
        min_probability: Optional[float] = None,
        full_mode=False,
    ) -> List[str]:
        logger.info(f"[TransitionModel.filter_candidate_nodes] Filtering candidates from location: {source_state.task_context.location}, max_depth={max_depth}, min_reward={min_reward}, min_probability={min_probability}")

        source_id = self._generate_state_id(source_state, full_mode=full_mode)
        if source_id not in self.graph:
            logger.warning(f"[TransitionModel.filter_candidate_nodes] Source node {source_id[:6]} not found in graph.")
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
                probability = edge_data['metadata'].get('probability', 1.0)

                if min_reward is not None and reward < min_reward:
                    continue

                if min_probability is not None and probability < min_probability:
                    continue

                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
                    candidates.append(neighbor)

        logger.info(f"[TransitionModel.filter_candidate_nodes] Filtered candidates: {len(candidates)}")
        return candidates

    def predict_with_structured_prompt(
        self,
        current_state: StateSchema,
        prompt_embedding: List[float],
        max_depth: int = 2,
        min_reward: Optional[float] = None,
        top_k: int = 5,
        full_mode=False,
    ) -> Optional[StateSchema]:
        logger.info(f"[TransitionModel.predict_with_structured_prompt] Starting prediction with structured prompt, max_depth={max_depth}, min_reward={min_reward}, top_k={top_k}")

        candidates = self._filter_candidate_nodes(
            current_state,
            max_depth=max_depth,
            min_reward=min_reward,
            full_mode=full_mode
        )

        if not candidates:
            logger.warning("[TransitionModel.predict_with_structured_prompt] No candidates after structural filtering.")
            return None

        q_filter = rest.Filter(
            must=[
                rest.FieldCondition(
                    key="node_id",
                    match=rest.MatchAny(any=candidates)
                )
            ]
        )

        try:
            search_result = self.qdrant_client.query_points(
                collection_name=self.qdrant_collection,
                query_vector=prompt_embedding,
                query_filter=q_filter,
                limit=top_k
            )
        except Exception as e:
            logger.error(f"[TransitionModel.predict_with_structured_prompt] Qdrant query failed: {e}")
            return None

        if not search_result:
            logger.warning("[TransitionModel.predict_with_structured_prompt] No result from semantic search.")
            return None

        best_node_id = search_result[0].payload["node_id"]
        target_json = self.state_id_map.get(best_node_id)

        if not target_json:
            logger.error(f"[TransitionModel.predict_with_structured_prompt] Node {best_node_id[:6]} not found in state_id_map.")
            return None

        logger.info(f"[TransitionModel.predict_with_structured_prompt] Prediction successful, selected node {best_node_id[:6]}.")
        return StateSchema.model_validate_json(target_json)

    def batch_predict(
            self,
            state_action_pairs: List[Tuple[StateSchema, str]],
            mode: str = "greedy"
    ) -> List[Optional[StateSchema]]:
        logger.info(f"[TransitionModel.batch_predict] Starting batch prediction for {len(state_action_pairs)} pairs with mode '{mode}'")

        results = []
        for idx, (current_state, action) in enumerate(state_action_pairs):
            logger.debug(f"[TransitionModel.batch_predict] Predicting for pair {idx + 1}: location={current_state.task_context.location}, action='{action}'")
            predicted_state = self.predict(current_state, action, mode=mode)
            if predicted_state:
                logger.debug(f"[TransitionModel.batch_predict] Prediction succeeded for pair {idx + 1}")
            else:
                logger.warning(f"[TransitionModel.batch_predict] Prediction failed for pair {idx + 1}")
            results.append(predicted_state)

        logger.info("[TransitionModel.batch_predict] Batch prediction complete.")
        return results

    def validate_transition(
            self,
            source_state: StateSchema,
            target_state: StateSchema
    ) -> bool:
        logger.info(f"[TransitionModel.validate_transition] Validating transition from {source_state.task_context.location} to {target_state.task_context.location}")

        if not self.env_layout:
            logger.error("[TransitionModel.validate_transition] Environment layout not initialized.")
            raise ValueError("Environment layout not initialized in TransitionModel.")

        source_loc = source_state.task_context.location
        target_loc = target_state.task_context.location

        zones = self.env_layout.get("zones", [])
        source_zone = next((z for z in zones if z["zone_id"] == source_loc), None)

        if not source_zone:
            logger.warning(f"[TransitionModel.validate_transition] Source zone '{source_loc}' not found.")
            return False

        can_transition = target_loc in source_zone.get("exit_points", [])
        logger.info(f"[TransitionModel.validate_transition] Transition allowed: {can_transition}")

        return can_transition

    def save(
            self,
            path: Optional[str] = None
    ):
        logger.info("[TransitionModel.save] Saving transition graph to file.")

        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["TRANSITION_MODEL_DEFAULT_CFG"].get("TRANSITION_GRAPH")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "graph": nx.node_link_data(self.graph),
            "state_id_map": self.state_id_map
        }

        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            logger.info(f"[TransitionModel.save] Transition graph saved successfully at {path}")
        except Exception as e:
            logger.error(f"[TransitionModel.save] Failed to save transition graph: {e}")

    # ------------------------------------------------------------------ #
    #                       Persistence & Visualization
    # ------------------------------------------------------------------ #
    def load(
            self,
            path: Optional[str] = None
    ):
        logger.info("[TransitionModel.load] Loading transition graph from file.")

        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["TRANSITION_MODEL_DEFAULT_CFG"].get("TRANSITION_GRAPH")
        path = Path(path)

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.graph = nx.node_link_graph(data['graph'])
            self.state_id_map = data['state_id_map']
            logger.info(f"[TransitionModel.load] Transition graph loaded successfully from {path}")
        except Exception as e:
            logger.error(f"[TransitionModel.load] Failed to load transition graph: {e}")

    def visualize_graph(
            self,
            path: Optional[str] = None
    ):
        logger.info("[TransitionModel.visualize_graph] Generating visualization of transition graph.")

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
            (u, v): f"{d['action']} ({d['metadata'].get('probability', 1.0):.2f}, R={d['metadata'].get('reward', 0.0):.1f})"
            for u, v, d in self.graph.edges(data=True)
        }
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=6)

        if path:
            plt.savefig(path)
            logger.info(f"[TransitionModel.visualize_graph] Graph visualization saved to {path}")
        else:
            path = WORLD_MODEL_DEFAULT_CFG["TRANSITION_MODEL_DEFAULT_CFG"].get("GRAPH_VISUALIZATION")
            plt.savefig(path)
            logger.info(f"[TransitionModel.visualize_graph] Graph visualization saved to default path {path}")

        plt.close()

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    def _generate_state_id(
            self,
            state: StateSchema,
            full_mode: bool = False
    ) -> str:
        logger.debug("[TransitionModel._generate_state_id] Generating state ID.")

        def extract_non_empty_fields(obj):
            if isinstance(obj, dict):
                return {k: extract_non_empty_fields(v) for k, v in obj.items() if v or v == 0}
            elif hasattr(obj, "__dict__"):
                return extract_non_empty_fields(vars(obj))
            elif hasattr(obj, "model_dump"):
                return extract_non_empty_fields(obj.model_dump())
            elif isinstance(obj, list):
                return [extract_non_empty_fields(i) for i in obj if i or i == 0]
            else:
                return obj

        def extract_whitelist_fields(state_obj: StateSchema) -> dict:
            return {
                "meta": {
                    "agent_name": state_obj.meta.get("agent_name", "unknown")
                },
                "task_context": {
                    "location": state_obj.task_context.location,
                    "task_status": state_obj.task_context.task_status,
                    "current_action": state_obj.task_context.current_action
                }
            }

        if full_mode:
            essential_state = extract_non_empty_fields(state)

        else:
            essential_state = extract_whitelist_fields(state)

        logger.debug("[TransitionModel._generate_state_id] Generating state ID for State:",
                     essential_state)
        state_json = json.dumps(essential_state, sort_keys=True)
        state_hash = hashlib.sha256(state_json.encode('utf-8')).hexdigest()

        self.state_id_map[state_hash] = state_json

        if not self.graph.has_node(state_hash):
            self.graph.add_node(state_hash, embedding=None, state_json=state_json)
            logger.debug(f"[TransitionModel._generate_state_id] New node added: {state_hash[:6]}")
        else:
            self.graph.nodes[state_hash]["state_json"] = state_json
            logger.debug(f"[TransitionModel._generate_state_id] Existing node updated: {state_hash[:6]}")

        return state_hash
