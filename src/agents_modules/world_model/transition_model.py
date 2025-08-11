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
import uuid
import matplotlib.pyplot as plt
import pandas as pd
import pathlib
import time, math
import numpy as np
from functools import lru_cache
from typing import (Any, Dict, List, Tuple, Optional, Iterable, Callable,Union)
from types import MappingProxyType
from enum import Enum
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
import json
import networkx as nx
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest
from neo4j import Session
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser

# ========== Internal Application Modules ==========
from .state_model import StateSchema, TaskContext
from .event_bus import  EventBus
from src.schemas.memory_item import MemoryItem
from src.prompts.prompt_registry import TRANSITION_EXTRACTION_PROMPT
from config import WORLD_MODEL_DEFAULT_CFG, ENV

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.array(vec_a)
    b = np.array(vec_b)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

TransitionRecord = Tuple[str, str, str, Dict[str, Any]]

class TransitionEdge(BaseModel):
    """Schema representing a single transition extracted from an LLM output."""
    source_state: StateSchema = Field(
        ..., description="Partial or full StateSchema describing the origin state"
    )
    action: str = Field(
        ..., description="Action name leading from source to target (e.g., 'move_to_Hallway', 'open_door')"
    )
    target_state: StateSchema = Field(
        ..., description="Partial or full StateSchema describing the destination state"
    )
    probability: float = Field(
        1.0, ge=0.0, le=1.0,
        description="Optional; transition likelihood from 0 to 1, default is 1.0"
    )
    reward: float = Field(
        0.0,
        description="Optional; numerical reward associated with this transition"
    )

class TransitionExtractionResult(BaseModel):
    """Schema for a list of extracted transitions."""
    edges: List[TransitionEdge] = Field(
        ..., description="List of state transitions extracted"
    )

@lru_cache(maxsize=20_000)
def _hash_state_json(state_json: str) -> str:
    """SHA-256 hash for state JSON. Cached to avoid recomputation."""
    return hashlib.sha256(state_json.encode()).hexdigest()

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
        event_bus: Optional[EventBus] = None,
        neo4j_session: Optional[Session] = None,
        qdrant_client: Optional[QdrantClient] = None,
        *,
        agent_id: str = "agent",
        task_id: str = "default",
        embedder: Optional[Any] = None,
        namespace: str = ""
    ):
        """Initialize the TransitionModel with an optional environment, event system, and storage."""
        self.ns = namespace
        self.graph: nx.DiGraph = nx.DiGraph()
        self.state_id_map: Dict[str, str] = {}
        self.hash_index: Dict[Tuple[str, str], str] = {}

        self.env_layout = environment_layout or {}
        self.event_bus = event_bus or EventBus()
        self.neo4j_session = neo4j_session

        # Initialize Qdrant client
        if qdrant_client:
            self.qdrant_client = qdrant_client
        elif QdrantClient:
            self.qdrant_client = QdrantClient(
                host=ENV["QDRANT_HOST"],
                port=ENV["QDRANT_PORT"],
                prefer_grpc=False,
            )
        else:
            self.qdrant_client = None
        self.qdrant_collection = f"{self.ns}_transition_states"

        if not self.qdrant_client.collection_exists(self.qdrant_collection):
            self.qdrant_client.create_collection(
                collection_name=self.qdrant_collection,
                vectors_config=rest.VectorParams(
                    size=384,
                    distance=rest.Distance.COSINE
                ),
            )
        # Initialize sentence embedding model
        if embedder:
            self.embedder = embedder
        else:
            try:
                from sentence_transformers import SentenceTransformer
                self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception:
                self.embedder = None
                logger.warning("[TransitionModel] SentenceTransformer not available. Semantic search disabled.")

        self.agent_id = agent_id
        self.task_id = task_id
        logger.info("[TransitionModel] Initialized successfully with agent_id=%s, task_id=%s", agent_id, task_id)

    def embed_text(self, text: str) -> list[float]:
        """
        Convert arbitrary text into a dense vector using the configured
        SentenceTransformer.
        Returns an empty list when semantic search is disabled.

        Parameters
        ----------
        text : str
            Natural-language query or description.

        Returns
        -------
        list[float]
            384-dimensional embedding (MiniLM), or [] if unavailable.
        """
        if not self.embedder:
            logger.warning("[TransitionModel] embed_text() called but embedder is None.")
            return []
        return self.embedder.encode(text).tolist()

    # ------------------------------------------------------------------ #
    #                       Layout Utilities
    # ------------------------------------------------------------------ #
    def initialize_static_transitions(
            self,
            layout: Dict[str, Any] | List[Dict[str, Any]],
            base_state_template: StateSchema,
            *,
            action_name: str = "move",
            full_mode: bool = False,
    ):
        """
        Populate the transition graph using a predefined static layout.

        Supports two formats:
            - List[Dict{source,target}]
            - Dict{zones: List | Dict}

        Parameters
        ----------
        layout : dict | list
            Layout structure representing zones or links.
        base_state_template : StateSchema
            Template used to clone and assign source/target locations.
        action_name : str, default "move"
            Action name assigned to transitions.
        full_mode : bool, default False
            Whether to hash full state or whitelisted subset.
        """
        transition_count = 0

        # 🔹 Flat list of direct links
        if isinstance(layout, list):
            for link in layout:
                source = link["source"]
                target = link["target"]

                s = base_state_template.model_copy()
                s.task_context.location = source

                t = base_state_template.model_copy()
                t.task_context.location = target

                self.record_transition(s, action_name, t, full_mode=full_mode)
                transition_count += 1

            logger.info("[initialize_static_transitions] ✅ Loaded %d transitions from flat layout.",
                             transition_count)
            return

        # 🔹 Zone-based structure
        zones = layout.get("zones", {})

        if isinstance(zones, list):
            for zone in zones:
                src = zone["zone_id"]
                for dst in zone.get("exit_points", []):
                    s = base_state_template.model_copy()
                    s.task_context.location = src

                    t = base_state_template.model_copy()
                    t.task_context.location = dst

                    self.record_transition(s, action_name, t, full_mode=full_mode)
                    transition_count += 1

        elif isinstance(zones, dict):
            for src, dsts in zones.items():
                for dst in dsts:
                    s = base_state_template.model_copy()
                    s.task_context.location = src

                    t = base_state_template.model_copy()
                    t.task_context.location = dst

                    self.record_transition(s, action_name, t, full_mode=full_mode)
                    transition_count += 1

        logger.info("[initialize_static_transitions] ✅ Loaded %d static transitions from layout zones.",
                         transition_count)

    def initialize_llm_transitions(
            self,
            raw_layout: dict | list | str,
            llm,
            *,
            full_mode: bool = False,
    ) -> int:
        """
        Use an LLM to infer transitions from an environment layout.
        """
        logger.info("[initialize_llm_transitions] 🚀 Initializing LLM-based transition extraction...")

        # Setup parser for structured LLM output
        base_parser = PydanticOutputParser(pydantic_object=TransitionExtractionResult)
        parser = OutputFixingParser.from_llm(llm, base_parser)

        # Serialize layout into JSON string
        import json as _json
        if isinstance(raw_layout, str):
            layout = raw_layout
        else:
            layout = _json.dumps(raw_layout, ensure_ascii=False, indent=2)

        logger.debug("[initialize_llm_transitions] Serialized layout for prompt (length=%d)", len(raw_layout))

        # Render prompt with layout
        prompt = PromptTemplate(
            template=TRANSITION_EXTRACTION_PROMPT,
            input_variables=["layout"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        formatted_prompt = prompt.format_prompt(layout=layout).to_string()

        # Call the LLM
        try:
            llm_response = llm.invoke(formatted_prompt)
        except AttributeError:
            llm_response = llm(formatted_prompt)

        llm_text = getattr(llm_response, "content", llm_response)
        logger.debug("[initialize_llm_transitions] LLM raw output length: %d", len(llm_text))
        print("🧠 LLM raw output:\n", llm_text)
        # Parse LLM output
        try:
            extraction_result: TransitionExtractionResult = parser.parse(llm_text)
            logger.info("[initialize_llm_transitions] ✅ Parsed %d transitions from LLM output.",
                        len(extraction_result.edges))
        except Exception as parse_err:
            logger.error("[initialize_llm_transitions] ❌ Failed to parse LLM output: %s", parse_err)
            raise

        # Write transitions into graph
        transition_count = 0

        for edge in extraction_result.edges:
            # Clone base template
            src_dict = edge.source_state.model_dump()
            minimal_src = StateSchema(
                meta={"agent_name": src_dict.get("meta", {}).get("agent_name")},
                task_context=TaskContext(
                    location=src_dict.get("task_context", {}).get("location")
                )
            )

            tgt_dict = edge.target_state.model_dump()
            minimal_tgt = StateSchema(
                meta={"agent_name": tgt_dict.get("meta", {}).get("agent_name")},
                task_context=TaskContext(
                    location=tgt_dict.get("task_context", {}).get("location")
                )
            )

            # Record into transition graph
            self.record_transition(
                minimal_src,
                edge.action,
                minimal_tgt,
                probability=edge.probability,
                reward=edge.reward,
                full_mode=full_mode,
            )
            transition_count += 1

        logger.info("[initialize_llm_transitions] ✅ %d transitions written to graph.", transition_count)
        return transition_count

    # ------------------------------------------------------------------ #
    #                       Transition Recording & Updating
    # ------------------------------------------------------------------ #
    def record_transition(
            self,
            source_state: StateSchema,
            action: str,
            target_state: StateSchema,
            *,
            probability: float = 1.0,
            reward: float = 0.0,
            metadata: Optional[Dict[str, Any]] = None,
            full_mode: bool = False,
    ):
        """
        Record a transition (source_state, action, target_state) in the graph.

        If edge exists, update cumulative stats (probability, reward, count).
        Otherwise, add a new edge and register the hash/index mapping.
        """
        timestamp = time.time()

        # 1️⃣ Get or create node hashes
        src_id = self._get_or_create_node(source_state, full_mode=full_mode)
        dst_id = self._get_or_create_node(target_state, full_mode=full_mode)

        # 2️⃣ Construct metadata
        edge_meta = {
            "probability": probability,
            "reward": reward,
            "count": 1,
            "timestamp": timestamp,
            "agent_id": self.agent_id,
            "task_id": self.task_id,
        }
        if metadata:
            edge_meta.update(metadata)

        # 3️⃣ Update or insert edge in the transition graph
        if self.graph.has_edge(src_id, dst_id):
            data = self.graph[src_id][dst_id].setdefault("metadata", {})

            old_count = data.get("count", 1)
            old_prob = data.get("probability", probability)
            old_rew = data.get("reward", reward)

            new_count = old_count + 1
            new_prob = (old_prob * old_count + probability) / new_count
            new_rew  = (old_rew  * old_count + reward)      / new_count

            data.update({
                "count": new_count,
                "probability": new_prob,
                "reward": new_rew,
                "timestamp": timestamp,
            })

            logger.debug(
                "[TransitionModel] 🔁 Updated edge %s → %s | count=%d | prob=%.3f | reward=%.3f",
                src_id[:6], dst_id[:6], new_count, new_prob, new_rew
            )
        else:
            self.graph.add_edge(
                src_id,
                dst_id,
                action=action,
                metadata=edge_meta,
            )
            logger.info(
                "[TransitionModel] ➕ New transition recorded: %s → %s (%s)",
                src_id[:6], dst_id[:6], action
            )

        # 4️⃣ Update hash index for a quick lookup
        self.hash_index[(src_id, action)] = dst_id

        # 5️⃣ Register semantic representation (if any)
        self._add_semantic_point(src_id, action, dst_id)

        # 6️⃣ Emit event for external observers
        if self.event_bus:
            self.event_bus.fire(
                "transition_record",
                MemoryItem(
                    agent_id=self.agent_id,
                    task_id=self.task_id,
                    type="transition_record",
                    content=f"{src_id}->{dst_id}:{action}",
                    context=None,
                    source="TransitionModel",
                    status="recorded",
                    layer="WM",
                    meta={
                        "src": src_id,
                        "dst": dst_id,
                        "action": action,
                        "probability": probability,
                        "reward": reward,
                    },
                ),  # type: ignore
            )

    def record_transitions(
        self,
        transitions: List[Tuple[StateSchema, str, StateSchema, float, float]],
        *,
        full_mode: bool = False,
    ):
        """Batch record transitions."""
        for s, a, t, p, r in transitions:
            try:
                self.record_transition(s, a, t, probability=p, reward=r, full_mode=full_mode)
            except Exception as e:
                logger.warning("[TransitionModel] Skipping transition due to error: %s", e)

    def add_semantic_transition(self, state: StateSchema, embedding: List[float], *, full_mode=False):
        """Insert a semantic embedding for a given state node."""
        node_id = self._get_or_create_node(state, full_mode=full_mode)
        if self.qdrant_client:
            try:
                self.qdrant_client.upsert(
                    self.qdrant_collection,
                    [rest.PointStruct(id=node_id, vector=embedding, payload=dict(node_id=node_id))],
                )
                logger.debug("[TransitionModel] Semantic embedding added to node: %s", node_id[:6])
            except Exception as e:
                logger.warning("[TransitionModel] Failed to add semantic embedding: %s", e)

    def _add_semantic_point(self, src_id: str, action: str, dst_id: str):
        """Add a semantic representation of a transition into Qdrant."""
        if not (self.qdrant_client and self.embedder):
            logger.debug("[TransitionModel] Skipping semantic point: embedder or Qdrant client not available.")
            return

        src_json = self.graph.nodes[src_id]["state_json"]
        dst_json = self.graph.nodes[dst_id]["state_json"]
        vec = self.embedder.encode(f"SRC:{src_json}|ACT:{action}|DST:{dst_json}").tolist()

        try:
            self.qdrant_client.upsert(
                collection_name=self.qdrant_collection,
                points=[
                    rest.PointStruct(
                        id=uuid.uuid4().int >> 64,
                        vector=vec,
                        payload=dict(node_id=dst_id, src=src_id, action=action),
                    )
                ],
            )
            logger.debug("[TransitionModel] Semantic point inserted for transition %s → %s", src_id[:6], dst_id[:6])
        except Exception as e:
            logger.warning("[TransitionModel] Failed to insert semantic point: %s", e)

    # ------------------------------------------------------------------ #
    #                       Query & Prediction
    # ------------------------------------------------------------------ #
    def query_by_semantics(
            self,
            query: str,
            *,
            top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Query most relevant state transitions by semantic similarity."""
        if not (self.qdrant_client and self.embedder):
            logger.warning("[TransitionModel] Semantic search is unavailable.")
            return []
        vec = self.embed_text(query)
        hits = self.qdrant_client.search(self.qdrant_collection, query_vector=vec, limit=top_k)
        logger.info("[TransitionModel] Semantic query completed: %s", query)
        return [{"score": h.score, **h.payload} for h in hits]

    def predict(
            self,
            current_state: StateSchema,
            action: str,
            *,
            mode: str = "greedy",
            full_mode: bool = False
    ) -> Optional[StateSchema]:
        """
        Predict the next state given a source state and an action.

        Parameters
        ----------
        current_state : StateSchema
            The current agent state.
        action : str
            Action to simulate.
        mode : str, default "greedy"
            Prediction strategy: "greedy" or "sampling".
        full_mode : bool
            Whether to use full hash of state for ID generation.

        Returns
        -------
        StateSchema | None
            Predicted next state or None if unavailable.
        """
        src_id = self._generate_state_id(current_state, full_mode=full_mode)
        if src_id not in self.graph:
            logger.warning("[predict] ❌ No prediction: source state not in graph (%s)", src_id[:6])
            return None

        # 🔍 Collect candidate transitions
        candidates = []
        for neigh in self.graph.successors(src_id):
            edge_data = self.graph[src_id][neigh]
            if edge_data.get("action") == action:
                prob = edge_data.get("metadata", {}).get("probability", 1.0)
                candidates.append((neigh, prob))

        if not candidates:
            logger.debug("[predict] ⚠️ No candidates found for action '%s' from node %s", action, src_id[:6])
            return None

        # 🎯 Choose destination node
        if mode == "greedy":
            dst_id = max(candidates, key=lambda x: x[1])[0]
        elif mode == "sampling":
            nodes, probs = zip(*candidates)
            total = sum(probs)
            if total == 0:
                logger.debug("[predict] ⚠️ Sampling failed: total probability is zero.")
                return None
            dst_id = random.choices(nodes, weights=[p / total for p in probs])[0]
        else:
            logger.error("[predict] ❌ Unknown prediction mode: '%s'", mode)
            raise ValueError(f"Unknown prediction mode: {mode}")

        logger.info("[predict] ✅ Predicted transition: %s --[%s]→ %s (mode=%s)",
                    src_id[:6], action, dst_id[:6], mode)

        state_json = self.state_id_map.get(dst_id)
        if not state_json:
            logger.error("[predict] ❌ Missing state JSON for dst_id: %s", dst_id)
            return None

        return StateSchema.model_validate_json(state_json)

    def _find_similar_node(
            self,
            query_state: StateSchema,
            *,
            top_k: int = 5,
            threshold: float = 0.85
    ) -> Optional[str]:
        """
        Retrieve the most semantically similar node ID for the given state,
        using embedding-based search in Qdrant.

        Parameters
        ----------
        query_state : StateSchema
            The query state to match against the graph.
        top_k : int
            Number of top similar candidates to consider.
        threshold : float
            Similarity threshold to consider a valid match.

        Returns
        -------
        str | None
            Closest node_id from the graph, or fallback ID if unavailable.
        """
        # 🔍 Check if Qdrant and embedder are configured
        if not self.qdrant_client or not self.embedder:
            logger.warning("[_find_similar_node] ⚠️ Semantic search unavailable. Falling back to hash ID.")
            return self._generate_state_id(query_state)

        # 🧠 Encode state as prompt-like text for embedding
        query_text = f"SRC:{query_state.model_dump_json()}|ACT:__semantic_match__|DST:unknown"
        try:
            query_vector = self.embed_text(query_text)
        except Exception as e:
            logger.error("[_find_similar_node] ❌ Embedding failed: %s", str(e))
            return self._generate_state_id(query_state)

        # 🔎 Perform vector search in Qdrant
        try:
            hits = self.qdrant_client.search(
                self.qdrant_collection,
                query_vector=query_vector,
                limit=top_k,
            )
        except Exception as e:
            logger.error("[_find_similar_node] ❌ Qdrant search failed: %s", str(e))
            return self._generate_state_id(query_state)

        if not hits:
            logger.info("[_find_similar_node] No semantic matches found. Using fallback ID.")
            return self._generate_state_id(query_state)

        # ✅ Return best match if available
        best = hits[0]
        best_score = getattr(best, "score", None)
        best_src_id = best.payload.get("src")

        if best_score is not None and best_score < threshold:
            logger.info("[_find_similar_node] Best match score %.3f below threshold %.2f. Using fallback.",
                        best_score, threshold)
            return self._generate_state_id(query_state)

        if best_src_id:
            logger.debug("[_find_similar_node] ✅ Best match: %s (score=%.4f)", best_src_id[:6], best_score)
            return best_src_id

        logger.warning("[_find_similar_node] Match found but missing 'src' in payload. Using fallback.")
        return self._generate_state_id(query_state)

    def _get_state_by_id(self, node_id: str) -> Optional[StateSchema]:
        """
        Retrieve and parse a StateSchema from a graph node ID.

        Parameters
        ----------
        node_id : str
            The unique identifier of the node in the transition graph.

        Returns
        -------
        StateSchema | None
            Parsed state object, or None if not found or invalid.
        """
        raw = self.graph.nodes[node_id].get("state_json")

        if not raw:
            logger.warning("[_get_state_by_id] No state_json found for node: %s", node_id)
            return None

        try:
            state = StateSchema.model_validate_json(raw)
            logger.debug("[_get_state_by_id] ✅ Successfully parsed state from node: %s", node_id[:6])
            return state
        except Exception as e:
            logger.warning("[_get_state_by_id] ❌ Failed to parse state_json for node %s: %s", node_id, e)
            return None

    def _is_state_semantically_similar(
            self,
            a: StateSchema,
            b: StateSchema,
            threshold: float = 0.75
    ) -> bool:
        """
        Compare two states semantically using embedding similarity.

        Parameters
        ----------
        a : StateSchema
            First state to compare.
        b : StateSchema
            Second state to compare.
        threshold : float, default 0.85
            Similarity threshold above which states are considered similar.

        Returns
        -------
        bool
            True if similarity >= threshold, else False.
        """
        try:
            vec_a = self.embed_text(a.model_dump_json())
            vec_b = self.embed_text(b.model_dump_json())
            similarity = cosine_similarity(vec_a, vec_b)

            logger.debug("[_is_state_semantically_similar] Similarity = %.4f (threshold = %.2f)", similarity, threshold)
            return similarity >= threshold

        except Exception as e:
            logger.warning("[_is_state_semantically_similar] ❌ Semantic comparison failed: %s", str(e))
            return False

    def predict_fuzzy(
            self,
            current_state: StateSchema,
            action_query: str,
            *,
            top_k: int = 5
    ) -> Optional[StateSchema]:
        """
        Predict the next state using semantic similarity for both state and action.

        Parameters
        ----------
        current_state : StateSchema
            The approximate current state (used to find the closest known state).
        action_query : str
            Natural language query describing intended action.
        top_k : int
            Number of top semantic matches to consider.

        Returns
        -------
        StateSchema | None
            Predicted next state, or None if no match is found.
        """
        # 1️⃣ Find similar node ID to current state
        src_id = self._find_similar_node(current_state)
        if not src_id:
            logger.warning("[predict_fuzzy] ❌ No similar source state found.")
            return None

        logger.debug("[predict_fuzzy] 🔍 Found similar source node: %s", src_id[:6])

        # 2️⃣ Run semantic search for matching transitions
        results = self.query_by_semantics(action_query, top_k=top_k)
        if not results:
            logger.info("[predict_fuzzy] ⚠️ No semantic results for action query: '%s'", action_query)
            return None

        logger.debug("[predict_fuzzy] 🎯 Retrieved %d semantic candidates for query: '%s'", len(results), action_query)

        # 3️⃣ Return the first result that matches a source
        for r in results:
            src_id = r.get("src")
            dst_id = r.get("node_id")
            if src_id not in self.graph.nodes or dst_id not in self.graph.nodes:
                logger.warning(f"[predict_fuzzy] ⚠️ Semantic point {dst_id} or its source {src_id} is not in current graph, skipping.")
                continue

            src_state = self._get_state_by_id(r["src"])
            if not src_state:
                continue
            if self._is_state_semantically_similar(src_state, current_state):
                return self._get_state_by_id(r["node_id"])

        logger.info("[predict_fuzzy] ❌ No matching transitions from source %s found.", src_id[:6])
        return None

    def predict_with_structured_prompt(
            self,
            current_state: StateSchema,
            prompt_embedding: List[float],
            *,
            max_depth: int = 2,
            min_reward: Optional[float] = None,
            top_k: int = 5,
            full_mode: bool = False,
    ) -> Optional[StateSchema]:
        """
        Predict next state using a semantic vector (e.g., goal embedding) and a filtered candidate set.

        Parameters
        ----------
        current_state : StateSchema
            The current agent state used for candidate filtering.
        prompt_embedding : List[float]
            Embedding vector representing the semantic goal.
        max_depth : int
            Max search depth for graph traversal.
        min_reward : float | None
            Minimum reward to include a node in the candidate set.
        top_k : int
            Number of top similar vectors to consider in semantic space.
        full_mode : bool
            Whether to use full hash for node ID filtering.

        Returns
        -------
        StateSchema | None
            The most semantically relevant future state, or None if no match found.
        """
        if not self.qdrant_client:
            logger.warning("[TransitionModel] ❌ Semantic prediction aborted: Qdrant client not configured.")
            return None

        # 1️⃣ a Filter candidate reachable nodes from the current state
        candidate_ids = self._filter_candidate_nodes(
            current_state,
            max_depth=max_depth,
            min_reward=min_reward,
            full_mode=full_mode
        )

        if not candidate_ids:
            logger.info("[TransitionModel] ⚠️ No candidate nodes found for semantic prediction.")
            return None

        logger.debug("[TransitionModel] 🎯 Filtering %d candidate nodes for semantic query...", len(candidate_ids))

        # 2️⃣ Construct Qdrant filter & run vector query
        q_filter = rest.Filter(
            must=[rest.FieldCondition(
                key="node_id",
                match=rest.MatchAny(any=candidate_ids)
            )]
        )

        hits = self.qdrant_client.query_points(
            collection_name=self.qdrant_collection,
            query_vector=prompt_embedding,
            query_filter=q_filter,
            limit=top_k,
        )

        if not hits:
            logger.info("[TransitionModel] 🤷 No semantic match found in Qdrant.")
            return None

        # 3️⃣ Parse best match and return reconstructed state
        best_hit = hits[0]
        best_id = best_hit.payload["node_id"]
        score = getattr(best_hit, "score", None)
        logger.info(
            "[TransitionModel] ✅ Semantic match: node_id=%s (score=%s)",
            best_id,
            f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"
        )

        state_json = self.state_id_map.get(best_id)
        if not state_json:
            logger.error("[TransitionModel] ❌ State JSON not found for node_id: %s", best_id)
            return None

        return StateSchema.model_validate_json(state_json)

    def query_paths_bfs(
            self,
            source_state_filter: Optional[Callable[[StateSchema], bool]] = None,
            action_filter: Optional[str | Callable[[str], bool]] = None,
            max_depth: Optional[int] = None,
            mode: str = "default",
            top_k: int = 5,
            full_mode: bool = False,
    ) -> list[list[TransitionRecord]]:
        """
        Breadth-first search all paths from filtered source nodes.

        Parameters
        ----------
        source_state_filter : Callable | StateSchema | dict | str | None
            Function or ID for filtering starting nodes.
        action_filter : str | Callable | None
            Filter on transition actions.
        max_depth : int | None
            Maximum depth for path expansion.
        mode : str
            Ranking mode: "default" (shortest) or "probability" (path likelihood).
        top_k : int
            Number of top paths to return.
        full_mode : bool
            Whether to include full metadata in transition records.

        Returns
        -------
        list of TransitionRecord:
            Each path is a list of transitions (src_id, dst_id, action, metadata).
        """
        logger.info("[query_paths_bfs] 🚀 Starting BFS path search | mode=%s | top_k=%d | max_depth=%s",
                    mode, top_k, max_depth)

        # ---------- Helper filters ----------
        def _action_ok(act: str) -> bool:
            return True if action_filter is None else (
                action_filter(act) if callable(action_filter) else act == action_filter
            )

        def _state_ok(node_id: str) -> bool:
            if source_state_filter is None:
                return True

            if callable(source_state_filter):
                raw = self.graph.nodes[node_id].get("state_json")
                if raw is None:
                    return False
                try:
                    state_obj = StateSchema.model_validate_json(raw)
                    return source_state_filter(state_obj)
                except Exception as e:
                    logger.warning("[query_paths_bfs] Failed to parse state from node %s: %s", node_id, str(e))
                    return False

            # StateSchema / dict / str
            try:
                if isinstance(source_state_filter, StateSchema):
                    wanted_id = self._generate_state_id(source_state_filter,full_mode=full_mode,)
                elif isinstance(source_state_filter, dict):
                    wanted_id = self._generate_state_id(StateSchema.model_validate(source_state_filter),full_mode=full_mode,)
                else:
                    wanted_id = str(source_state_filter)
                return node_id == wanted_id
            except Exception as e:
                logger.error("[query_paths_bfs] Invalid source_state_filter: %s", str(e))
                return False

        # ---------- Find start nodes ----------
        start_nodes = [n for n in self.graph.nodes if _state_ok(n)]
        if not start_nodes:
            logger.warning("[query_paths_bfs] ❌ No valid start nodes found.")
            return []

        logger.debug("[query_paths_bfs] Found %d start nodes.", len(start_nodes))

        # ---------- BFS traversal ----------
        paths: list[list[TransitionRecord]] = []

        for src in start_nodes:
            queue = [(src, [])]  # Each item: (current_node, path_so_far)
            while queue:
                node, path = queue.pop(0)

                if max_depth is not None and len(path) >= max_depth:
                    continue

                for _, dst, data in self.graph.out_edges(node, data=True):
                    action = data.get("action")
                    if not _action_ok(action):
                        continue

                    rec: TransitionRecord = (node, dst, action, data if full_mode else {})
                    new_path = path + [rec]
                    paths.append(new_path)
                    queue.append((dst, new_path))

        logger.info("[query_paths_bfs] ✅ %d total paths collected before ranking.", len(paths))

        # ---------- Ranking ----------
        if mode == "probability":
            from math import prod
            paths.sort(key=lambda p: -prod(step[3].get("probability", 1.0) for step in p))
            logger.debug("[query_paths_bfs] Sorted paths by cumulative probability.")
        else:
            paths.sort(key=len)
            logger.debug("[query_paths_bfs] Sorted paths by shortest length.")

        top_paths = paths[:top_k]
        logger.info("[query_paths_bfs] Returning top-%d paths.", len(top_paths))

        return top_paths

    def embed_state(self, state: StateSchema) -> List[float]:
        """Convert state object into a textual summary and embed it."""
        text = self._summarize_state(state)
        return self.embed_text(text)

    @staticmethod
    def _summarize_state(state: StateSchema) -> str:
        """Generate a compact, meaningful text description for semantic embedding."""
        ctx = state.task_context or TaskContext()
        parts = []
        if ctx.location:
            parts.append(f"location: {ctx.location}")
        if ctx.current_action:
            parts.append(f"doing: {ctx.current_action}")
        if ctx.task_status:
            parts.append(f"task: {ctx.task_status}")
        if ctx.entities:
            parts.append("entities: " + ", ".join(
                e.get("type", str(e)) for e in ctx.entities
            ))
        return " | ".join(parts)

    def query_nodes_by_state_filter(
            self,
            filter: Optional[Union[str, dict, StateSchema, Callable[[StateSchema], bool]]] = None,
            top_k: int = 5,
            threshold: float = 0.5
    ) -> list[str]:
        """
        Flexible node filter for querying states in the graph.

        Supported filter types:
        - str            → semantic query (natural language)
        - dict/StateSchema → structured semantic state
        - callable       → custom function on parsed StateSchema

        Returns
        -------
        list[str]
            List of node_id matching the filter.
        """
        try:
            # No filter = return all node IDs
            if filter is None:
                logger.info("[query_nodes_by_state_filter] No filter provided → return all nodes.")
                return list(self.graph.nodes)

            # Callable filter: structure-based matching
            if callable(filter):
                matches = []
                for nid in self.graph.nodes:
                    raw = self.graph.nodes[nid].get("state_json")
                    if not raw:
                        continue
                    try:
                        state = StateSchema.model_validate_json(raw)
                        if filter(state):
                            matches.append(nid)
                    except Exception as e:
                        logger.debug("[query_nodes_by_state_filter] Skipped node %s: %s", nid[:6], e)
                logger.info("[query_nodes_by_state_filter] ✅ %d nodes matched callable filter.", len(matches))
                return matches

            # dict or StateSchema → embed structured state
            if isinstance(filter, (dict, StateSchema)):
                state = filter if isinstance(filter, StateSchema) else StateSchema.model_validate(filter)
                vec = self.embed_state(state)
                logger.debug("[query_nodes_by_state_filter] Embedded structured state.")

            # str → semantic text embedding
            elif isinstance(filter, str):
                vec = self.embed_text(filter)
                logger.debug("[query_nodes_by_state_filter] Embedded semantic query: '%s'", filter)

            else:
                logger.warning("[query_nodes_by_state_filter] ❌ Unsupported filter type: %s", type(filter))
                return []

            # Semantic search via Qdrant
            hits = self.qdrant_client.search(
                self.qdrant_collection,
                query_vector=vec,
                limit=top_k,
                score_threshold=threshold,
            )
            node_ids = [hit.payload["node_id"] for hit in hits if "node_id" in hit.payload]
            logger.info("[query_nodes_by_state_filter] ✅ Found %d semantic matches (threshold=%.2f)", len(node_ids),
                        threshold)
            return node_ids

        except Exception as e:
            logger.error("[query_nodes_by_state_filter] ❌ Filtering failed: %s", e)
            return []

    def query_paths_bfs_fuzzy(
            self,
            source_state_filter: Optional[Union[str, dict, StateSchema, Callable[[StateSchema], bool]]] = None,
            action_filter: Optional[Union[str, Callable[[str], bool]]] = None,
            target_state_filter: Optional[Union[str, dict, StateSchema, Callable[[StateSchema], bool]]] = None,
            max_depth: Optional[int] = None,
            mode: str = "default",
            top_k: int = 5,
            full_mode: bool = False,
    ) -> list[list[TransitionRecord]]:
        """
        Breadth-First fuzzy path search based on source state, action, and target constraints.

        Supports:
        - Semantic similarity for source/target state and action.
        - Max depth control and top-K result filtering (by length or probability).
        """

        logger.info("[query_paths_bfs_fuzzy] 🚀 Starting fuzzy BFS | mode=%s | top_k=%d | max_depth=%s",
                    mode, top_k, max_depth)

        # ---------------------- 🔍 Action Filter ----------------------
        def _is_action_similar(a: str, b: str, threshold: float = 0.85) -> bool:
            try:
                va, vb = self.embed_text(a), self.embed_text(b)
                sim = cosine_similarity(va, vb)
                logger.debug("[query_paths_bfs_fuzzy] Action similarity %.3f: '%s' <-> '%s'", sim, a, b)
                return sim >= threshold
            except Exception as e:
                logger.warning("[query_paths_bfs_fuzzy] ⚠️ Action similarity check failed: %s", e)
                return False

        def _action_ok(act: str) -> bool:
            if action_filter is None:
                return True
            if callable(action_filter):
                return action_filter(act)
            if isinstance(action_filter, str):
                return act == action_filter or _is_action_similar(act, action_filter)
            return False

        # ---------------------- 🎯 Source Nodes ----------------------
        source_node_ids = self.query_nodes_by_state_filter(source_state_filter, top_k=5)
        if not source_node_ids:
            logger.warning("[query_paths_bfs_fuzzy] ❌ No valid source nodes found.")
            return []
        logger.info("[query_paths_bfs_fuzzy] ✅ %d source node(s) ready", len(source_node_ids))

        # ---------------------- 🎯 Target Filter ----------------------
        candidate_target_ids = set(self.query_nodes_by_state_filter(target_state_filter, top_k=5)) \
            if target_state_filter else None

        def _target_ok(nid: str) -> bool:
            return True if candidate_target_ids is None else nid in candidate_target_ids

        # ---------------------- 🔄 BFS Traversal ----------------------
        paths: list[list[TransitionRecord]] = []

        for src in source_node_ids:
            queue = [(src, [])]
            while queue:
                node, path = queue.pop(0)

                if max_depth is not None and len(path) >= max_depth:
                    continue

                for _, dst, data in self.graph.out_edges(node, data=True):
                    action = data.get("action")
                    if not _action_ok(action):
                        continue

                    new_step = (node, dst, action, data if full_mode else {})
                    new_path = path + [new_step]

                    if _target_ok(dst):
                        paths.append(new_path)

                    queue.append((dst, new_path))

        logger.info("[query_paths_bfs_fuzzy] ✅ Collected %d matching paths", len(paths))

        # ---------------------- 🧠 Ranking ----------------------
        if mode == "probability":
            from math import prod
            paths.sort(key=lambda p: -prod(step[3].get("probability", 1.0) for step in p))
            logger.debug("[query_paths_bfs_fuzzy] 📊 Sorted by cumulative probability.")
        else:
            paths.sort(key=len)
            logger.debug("[query_paths_bfs_fuzzy] 📊 Sorted by path length.")

        top_results = paths[:top_k]
        logger.info("[query_paths_bfs_fuzzy] 🎯 Returning top-%d paths", len(top_results))
        return top_results

    def batch_predict(self, pairs: List[Tuple[StateSchema, str]], *, mode: str = "greedy") -> List[Optional[StateSchema]]:
        """Predict multiple transitions in a batch."""
        return [self.predict(s, a, mode=mode) for s, a in pairs]

    # ------------------------------------------------------------------ #
    #                       Probability / Reward Manipulation
    # ------------------------------------------------------------------ #
    def update_edge_probability(self, src: StateSchema, dst: StateSchema, value: float, *, full_mode=False):
        """Manually update the probability of a transition."""
        u, v = self._get_or_create_node(src, full_mode=full_mode), self._get_or_create_node(dst, full_mode=full_mode)
        if self.graph.has_edge(u, v):
            self.graph[u][v]["metadata"]["probability"] = value
            logger.info("[TransitionModel] Updated probability: %s → %s = %.3f", u[:6], v[:6], value)

    def update_edge_reward(self, src: StateSchema, dst: StateSchema, value: float, *, full_mode=False):
        """Manually update the reward of a transition."""
        u, v = self._get_or_create_node(src, full_mode=full_mode), self._get_or_create_node(dst, full_mode=full_mode)
        if self.graph.has_edge(u, v):
            self.graph[u][v]["metadata"]["reward"] = value
            logger.info("[TransitionModel] Updated reward: %s → %s = %.3f", u[:6], v[:6], value)

    # ------------------------------------------------------------------ #
    #                       Decay & Fault Detection
    # ------------------------------------------------------------------ #
    def decay_probabilities(self, *, half_life_h: float = 24.0, min_prob: float = 1e-6):
        """
        Exponentially decay edge probabilities.

        Args:
            half_life_h: Half-life in hours, after which the probability halves.
            min_prob: Clamp lower bound to avoid numerical underflow.
        """
        now_ts = time.time()
        half_life_sec = half_life_h * 3600
        ln2_over_half = math.log(2.0) / half_life_sec  # pre-compute λ

        for _, _, data in self.graph.edges(data=True):
            meta = data.setdefault("metadata", {})
            last_ts = meta.get("timestamp", now_ts)
            prob = meta.get("probability", 1.0)

            delta_sec = now_ts - last_ts
            if delta_sec <= 0:
                continue  # nothing to decay

            decay_factor = math.exp(-ln2_over_half * delta_sec)
            new_prob = max(prob * decay_factor, min_prob)

            meta["probability"] = new_prob
            meta["timestamp"] = now_ts

        logger.info(
            "[TransitionModel] Decay applied to %d edges (half_life=%.1fh)",
            self.graph.number_of_edges(), half_life_h,
        )

    def disable_edge(self, src: StateSchema, dst: StateSchema, *, full_mode=False):
        """Remove an edge between two states."""
        u, v = self._get_or_create_node(src, full_mode=full_mode), self._get_or_create_node(dst, full_mode=full_mode)
        if self.graph.has_edge(u, v):
            self.graph.remove_edge(u, v)
            logger.info("[TransitionModel] Edge disabled: %s → %s", u[:6], v[:6])

    def detect_degraded_edges(self, *, prob_thr: float = 0.2, min_uses: int = 3) -> List[Tuple[str, str]]:
        """Find transitions with low confidence and frequent use."""
        bad = []
        for u, v, d in self.graph.edges(data=True):
            if d.get("count", 1) >= min_uses and d["metadata"]["probability"] < prob_thr:
                bad.append((u, v))
                logger.warning("[TransitionModel] Degraded transition detected: %s → %s (p=%.2f)", u[:6], v[:6], d["metadata"]["probability"])
        return bad

    def disable_edge_ids(self, edges: Iterable[Tuple[str, str]]):
        """Disable multiple edges by node ID pairs."""
        for u, v in edges:
            if self.graph.has_edge(u, v):
                self.graph.remove_edge(u, v)
                logger.info("[TransitionModel] Edge removed: %s → %s", u[:6], v[:6])

    # ------------------------------------------------------------------ #
    #                       Transition Validation
    # ------------------------------------------------------------------ #
    def validate_transition_by_location(self, source_loc: str, target_loc: str) -> bool:
        """Check if movement from source to target location is allowed."""
        if not self.env_layout:
            return True
        zone = next((z for z in self.env_layout.get("zones", []) if z["zone_id"] == source_loc), None)
        return bool(zone and target_loc in zone.get("exit_points", []))

    def validate_transition(self, src: StateSchema, dst: StateSchema) -> bool:
        """Validate transition between two states."""
        return self.validate_transition_by_location(src.task_context.location, dst.task_context.location)

    # ------------------------------------------------------------------ #
    #                       Graph Persistence & Visualization
    # ------------------------------------------------------------------ #
    def save(self, path: Optional[str] = None):
        """Save the graph to disk."""
        path = pathlib.Path(path
                            or str(WORLD_MODEL_DEFAULT_CFG["TRANSITION_MODEL_DEFAULT_CFG"]["TRANSITION_GRAPH"] / f"{self.ns}_transition_graph.json"))
        path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(
            dict(graph=nx.node_link_data(self.graph), state_id_map=self.state_id_map),
            path.open("w", encoding="utf-8"),
            indent=2,
        )
        logger.info("[TransitionModel] Graph saved to %s", path)

    def load(self, path: Optional[str] = None):
        """Load a transition graph from file."""
        path = pathlib.Path(path or str(WORLD_MODEL_DEFAULT_CFG["TRANSITION_MODEL_DEFAULT_CFG"]["TRANSITION_GRAPH"] / f"{self.ns}_transition_graph.json"))
        data = json.load(path.open(encoding="utf-8"))
        self.graph = nx.node_link_graph(data["graph"])
        self.state_id_map = data["state_id_map"]
        self.hash_index = {
            (u, d["action"]): v for u, v, d in self.graph.edges(data=True)
        }
        logger.info("[TransitionModel] Graph loaded from %s", path)

    def visualize_graph(self, path_png: Optional[str] = None):
        """Visualize the transition graph and save it to PNG."""
        pos = nx.spring_layout(self.graph, seed=42)
        labels = {
            n: json.loads(data["state_json"])["task_context"]["location"]
            for n, data in self.graph.nodes(data=True)
        }
        edge_labels = {
            (u, v): f"{d['action']}:{d['metadata']['probability']:.2f}"
            for u, v, d in self.graph.edges(data=True)
        }

        plt.figure(figsize=(8, 6))
        nx.draw(self.graph, pos, labels=labels, node_size=800, node_color="#8dd3c7")
        nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=edge_labels, font_size=7)
        path_png = path_png or WORLD_MODEL_DEFAULT_CFG["TRANSITION_MODEL_DEFAULT_CFG"]["GRAPH_VISUALIZATION"]
        plt.savefig(path_png, bbox_inches="tight")
        plt.close()
        logger.info("[TransitionModel] Graph visualization saved to %s", path_png)

    # ------------------------------------------------------------------ #
    #                      Dataset Export
    # ------------------------------------------------------------------ #
    def export_dataset(self, path: str | pathlib.Path, *, fmt: str = "parquet"):
        """Export the edge transition data into a dataset file."""
        rows = [
            dict(src=u, dst=v, action=d["action"], **d["metadata"])
            for u, v, d in self.graph.edges(data=True)
        ]
        df = pd.DataFrame(rows)
        path = pathlib.Path(path)

        if fmt == "parquet":
            df.to_parquet(path)
        elif fmt == "csv":
            df.to_csv(path, index=False)
        else:
            df.to_json(path, orient="records", lines=True)

        logger.info("[TransitionModel] Dataset exported to %s", path)

    # ------------------------------------------------------------------ #
    #                       Candidate Filter
    # ------------------------------------------------------------------ #
    def _filter_candidate_nodes(
        self,
        source_state: StateSchema,
        *,
        max_depth: int = 2,
        min_reward: Optional[float] = None,
        min_probability: Optional[float] = None,
        full_mode: bool = False,
    ) -> List[str]:
        src_id = self._generate_state_id(source_state, full_mode=full_mode)
        if src_id not in self.graph:
            return []
        visited, queue, cand = {src_id}, [(src_id, 0)], []
        while queue:
            node, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for neigh in self.graph.successors(node):
                meta = self.graph[node][neigh]["metadata"]
                if min_reward is not None and meta["reward"] < min_reward:
                    continue
                if min_probability is not None and meta["probability"] < min_probability:
                    continue
                if neigh not in visited:
                    visited.add(neigh)
                    queue.append((neigh, depth + 1))
                    cand.append(neigh)
        return cand

    # ------------------------------------------------------------------ #
    #                       State-ID Utilities
    # ------------------------------------------------------------------ #

    # ---------------- canonical extractor -----------------
    @staticmethod
    def _essential_state_dict(state: StateSchema, *, full_mode: bool) -> Dict[str, Any]:
        """Extract minimal or full state dict for hashing/comparison."""

        def extract_non_empty(obj):
            if isinstance(obj, dict):
                return {k: extract_non_empty(v) for k, v in obj.items() if v or v == 0}
            if hasattr(obj, "model_dump"):
                return extract_non_empty(obj.model_dump(exclude_none=True))
            if hasattr(obj, "__dict__"):
                return extract_non_empty(vars(obj))
            if isinstance(obj, list):
                return [extract_non_empty(i) for i in obj if i or i == 0]
            return obj

        if full_mode:
            return extract_non_empty(state)

        # ✅ Whitelisted minimal fields
        return {
            "meta": {
                "agent_name": state.meta.get("agent_name", "unknown")
            },
            "task_context": {
                "location": state.task_context.location,
                "task_status": state.task_context.task_status,
                "current_action": state.task_context.current_action,
            },
        }

    # ---------------- canonical JSON ----------------------
    @staticmethod
    def _canonical_json(obj: Dict[str, Any]) -> str:
        """Generate a stable, whitespace-free JSON string (used for hashing)."""

        def _default(o):
            if isinstance(o, MappingProxyType):
                return dict(o)
            if isinstance(o, Enum):
                return o.value
            if hasattr(o, "model_dump"):
                return o.model_dump(mode="python")
            return str(o)

        return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)

    # ---------------- public helper -----------------------
    def _generate_state_id(
            self,
            state: StateSchema,
            full_mode: bool = False,
    ) -> str:
        """
        Generate a stable, hashed state ID based on the canonical state content.

        Also registers node in the internal graph if not already present.

        Parameters
        ----------
        state : StateSchema
            The state object to serialize & hash.
        full_mode : bool, default False
            Whether to hash based on full model fields or minimal subset.

        Returns
        -------
        str
            SHA-256 hash string representing the state.
        """
        # 1️⃣ Extract canonical content
        canonical_dict = self._essential_state_dict(state, full_mode=full_mode)
        state_json = self._canonical_json(canonical_dict)

        # 2️⃣ Compute (or retrieve) hash
        state_hash = _hash_state_json(state_json)
        logger.debug("[_generate_state_id] Computed state_hash: %s", state_hash)

        # 3️⃣ Store JSON for reverse-lookup / deduplication
        self.state_id_map[state_hash] = state_json

        # 4️⃣ Register in graph if not already present
        if not self.graph.has_node(state_hash):
            logger.info("[_generate_state_id] ➕ New node added to graph: %s", state_hash)
            self.graph.add_node(
                state_hash,
                embedding=None,
                state_json=state_json
            )

        else:
            logger.debug("[_generate_state_id] Node already exists. Updating JSON cache.")
            self.graph.nodes[state_hash]["state_json"] = state_json

        return state_hash

    def _get_or_create_node(self, state: StateSchema, *, full_mode: bool = False) -> str:
        """Wrapper to get or create a node for a given state."""
        return self._generate_state_id(state, full_mode=full_mode)

