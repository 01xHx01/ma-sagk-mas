"""
@File: cognition_adapter$.py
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
import time
from typing import Optional, Dict, List, Union, Any
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
import networkx as nx
from langchain.output_parsers import PydanticOutputParser,OutputFixingParser
from langchain.prompts import PromptTemplate
from neo4j import GraphDatabase

# ========== Internal Application Modules ==========
from src.schemas.memory_item import MemoryItem
from config import COGNITION_ADAPTER_PROMPT, ENV

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

NEO4J_URI=ENV["NEO4J_URI"]
NEO4J_USER=ENV["NEO4J_USERNAME"]
NEO4J_PASSWORD=ENV["NEO4J_PASSWORD"]

# ===================================================================
#                             CLASS: CognitionAdapter
# ===================================================================

# ========== Define Pydantic schema ==========
class AdjustTransition(BaseModel):
    adjust_type: Optional[str] = Field(
        default=None,
        description="probability | reward | disable"
    )
    value: Optional[float] = Field(
        default=None,
        description="Adjustment value if adjust_transition is True",
    )

class MetaInfo(BaseModel):
    source_state: dict = Field(default_factory=dict)
    target_state: dict = Field(default_factory=dict)

class CognitionReflection(BaseModel):
    level: str | None = None
    target: str | None = None
    details: str | None = None
    suggestion: str | None = None

    adjust_transition: AdjustTransition | bool = Field(
        default=False,
        description="If bool: whether to adjust; "
                    "if object: concrete adjustment instruction"
    )
    meta: MetaInfo = Field(
        default_factory=MetaInfo,
        description="Source/target states for this correction"
    )

# ========== CognitionAdapter ==========
class CognitionAdapter:
    def __init__(self, world_model=None):
        self.world_model = world_model

    @staticmethod
    def convert_reflection_to_correction(
            reflection_item: Union[MemoryItem, dict],
            llm
    ) -> dict:
        logger.info("[CognitionAdapter.convert_reflection_to_correction] Converting reflection to correction using LLM.")

        if isinstance(reflection_item, MemoryItem):
            if reflection_item.type != "reflection":
                logger.warning("[CognitionAdapter.convert_reflection_to_correction] Invalid item type, expected 'reflection'.")
                return {}

            try:
                data = json.loads(reflection_item.content)
            except Exception as e:
                logger.error(f"[CognitionAdapter.convert_reflection_to_correction] Failed to parse reflection content: {e}")
                return {}
        elif isinstance(reflection_item, dict):
            data = reflection_item
        else:
            logger.warning("[CognitionAdapter] Unsupported reflection object: %s",type(reflection_item))
            return {}

        max_attempts = 3
        backoff_base = 2.0

        base_parser = PydanticOutputParser(pydantic_object=CognitionReflection)
        parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)
        prompt_template = COGNITION_ADAPTER_PROMPT
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["reflection"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        full_prompt = prompt.format_prompt(reflection=json.dumps(data, ensure_ascii=False)).to_string()

        for attempt in range(1, max_attempts + 1):
            try:
                llm_output = llm.invoke(full_prompt)
                raw_text = llm_output.content if hasattr(llm_output, "content") else str(llm_output)
                parsed = parser.parse(raw_text)
                logger.info("[CognitionAdapter] Parsed reflection on attempt %d/%d", attempt, max_attempts)
                return parsed.model_dump()
            except Exception as e:
                last_err = e
                logger.warning(
                    "[CognitionAdapter] Attempt %d/%d failed: %s", attempt, max_attempts, e
                )
                if attempt < max_attempts:
                    time.sleep(backoff_base ** attempt)
                else:
                    logger.error("[CognitionAdapter] All attempts exhausted. Giving up.")

        if last_err:
            logger.error("[CognitionAdapter] Final error: %s", last_err)
        return {}

# ===================================================================
#                             CLASS: MemoryAdapter
# ===================================================================
class MemoryAdapter:
    def __init__(
            self,
            memory_system=None,
            event_bus=None,
    ):
        self.memory = memory_system
        self.event_bus = event_bus
        # 🟢 Neo4j driver initialization
        self.driver = GraphDatabase.driver(NEO4J_URI,
                                           auth=(NEO4J_USER, NEO4J_PASSWORD))

    def save_to_neo4j(self, transition_model):
        ns = transition_model.ns
        logger.info(
            "[MemoryAdapter.save_to_neo4j] Persisting TransitionModel under namespace '%s'…",
            ns,
        )
        if not self.driver:
            logger.warning("[MemoryAdapter.save_to_neo4j] Neo4j driver not configured.")
            return

        with self.driver.session() as session:
            # Ensure uniqueness for (id, ns)
            session.run(
                "CREATE CONSTRAINT IF NOT EXISTS FOR (n:State) REQUIRE (n.id, n.ns) IS UNIQUE"
            )

            # ------------------- Nodes -------------------
            for node_id in transition_model.graph.nodes:
                props = dict(transition_model.graph.nodes[node_id])
                props["ns"] = ns
                session.run(
                    "MERGE (n:State {id: $id, ns: $ns})\nSET n += $props",
                    id=node_id,
                    ns=ns,
                    props=props,
                )

            # ------------------- Edges -------------------
            for source, target, edge_data in transition_model.graph.edges(data=True):
                action = edge_data.get("action")
                props: Dict[str, Any] = edge_data.get("metadata", {}).copy()
                props.pop("action", None)
                props.pop("ns", None)
                props["ns"] = ns

                session.run(
                    """
                    MATCH (a:State {id: $source_id, ns: $ns}), (b:State {id: $target_id, ns: $ns})
                    MERGE (a)-[r:TRANSITION {action: $action, ns: $ns}]->(b)
                    SET   r += $props
                    """,
                    source_id=source,
                    target_id=target,
                    action=action,
                    ns=ns,
                    props=props,
                )

        logger.info("[MemoryAdapter.save_to_neo4j] TransitionModel graph saved successfully.")

    def load_from_neo4j(self, transition_model):
        ns = transition_model.ns
        logger.info(
            "[MemoryAdapter.load_from_neo4j] Loading TransitionModel graph from namespace '%s'…",
            ns,
        )

        if not self.driver:
            logger.warning("[MemoryAdapter.load_from_neo4j] Neo4j driver not configured.")
            return

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (a:State {ns: $ns})-[r:TRANSITION {ns: $ns}]->(b:State {ns: $ns})
                RETURN a, b, r
                """,
                ns=ns,
            )

            graph = nx.DiGraph()
            state_id_map = {}

            for record in result:
                a = record["a"]
                b = record["b"]
                r = record["r"]

                source_id = a["id"]
                target_id = b["id"]

                node_a_props = {k: v for k, v in dict(a).items() if k != "ns"}
                node_b_props = {k: v for k, v in dict(b).items() if k != "ns"}
                edge_meta = {k: v for k, v in dict(r).items() if k not in ("action", "ns")}

                graph.add_node(source_id, **node_a_props)
                graph.add_node(target_id, **node_b_props)
                graph.add_edge(source_id, target_id, action=r.get("action"), metadata=edge_meta)

                if source_id not in state_id_map and "state_json" in a:
                    state_id_map[source_id] = a["state_json"]
                if target_id not in state_id_map and "state_json" in b:
                    state_id_map[target_id] = b["state_json"]

            transition_model.graph = graph
            transition_model.state_id_map = state_id_map
            transition_model.hash_index = {}

            for source, target, edge_data in graph.edges(data=True):
                action = edge_data.get("action")
                if action:
                    transition_model.hash_index[(source, action)] = target

        logger.info("[MemoryAdapter.load_from_neo4j] TransitionModel graph loaded successfully.")

    def close(self):
        if self.driver is not None:
            self.driver.close()
            self.driver = None
            logger.info("[MemoryAdapter.close] Neo4j driver closed.")