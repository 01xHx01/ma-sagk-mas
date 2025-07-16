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
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
import networkx as nx
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import PromptTemplate
from neo4j import GraphDatabase

# ========== Internal Application Modules ==========
from src.agents_modules.memory.memory_item import MemoryItem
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
    adjust_type: str = Field(description="Type of adjustment: probability, reward, or disable")
    value: float = Field(description="Adjustment value")

class MetaInfo(BaseModel):
    source_state: dict
    target_state: dict

class CognitionReflection(BaseModel):
    adjust_transition: AdjustTransition
    meta: MetaInfo

# ========== CognitionAdapter ==========
class CognitionAdapter:
    def __init__(self, world_model=None):
        self.world_model = world_model

    @staticmethod
    def convert_reflection_to_correction(
            reflection_item: MemoryItem,
            llm
    ) -> dict:
        logger.info("[CognitionAdapter.convert_reflection_to_correction] Converting reflection to correction using LLM.")

        if reflection_item.type != "reflection":
            logger.warning("[CognitionAdapter.convert_reflection_to_correction] Invalid item type, expected 'reflection'.")
            return {}

        try:
            data = json.loads(reflection_item.content)
        except Exception as e:
            logger.error(f"[CognitionAdapter.convert_reflection_to_correction] Failed to parse reflection content: {e}")
            return {}

        parser = PydanticOutputParser(pydantic_object=CognitionReflection)

        prompt_template = COGNITION_ADAPTER_PROMPT
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["reflection"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        full_prompt = prompt.format_prompt(reflection=json.dumps(data, ensure_ascii=False)).to_string()

        try:
            llm_output = llm.invoke(full_prompt)
            raw_text = llm_output.content if hasattr(llm_output, "content") else llm_output
            parsed = parser.parse(raw_text)
            logger.info("[CognitionAdapter.convert_reflection_to_correction] Conversion successful.")
            return parsed.model_dump()
        except Exception as e:
            logger.error(f"[CognitionAdapter.convert_reflection_to_correction] LLM or parser failed: {e}")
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
        logger.info("[MemoryAdapter.save_to_neo4j] Saving TransitionModel graph to Neo4j.")

        if not self.driver:
            logger.warning("[MemoryAdapter.save_to_neo4j] Neo4j driver not configured.")
            return

        with self.driver.session() as session:
            for node_id in transition_model.graph.nodes:
                node_data = transition_model.graph.nodes[node_id]
                session.run("""
                    MERGE (n:State {id: $id})
                    SET n += $props
                """, id=node_id, props=node_data)

            for source, target, edge_data in transition_model.graph.edges(data=True):
                action = edge_data.get("action")
                metadata = edge_data.get("metadata", {}).copy()
                if "action" in metadata:
                    metadata.pop("action")
                session.run("""
                    MATCH (a:State {id: $source_id}), (b:State {id: $target_id})
                    MERGE (a)-[r:TRANSITION {action: $action}]->(b)
                    SET r += $props
                """, source_id=source, target_id=target, action=action, props=edge_data.get("metadata", {}))

        logger.info("[MemoryAdapter.save_to_neo4j] TransitionModel graph saved successfully.")


    def load_from_neo4j(self, transition_model):
        logger.info("[MemoryAdapter.load_from_neo4j] Loading TransitionModel graph from Neo4j.")

        if not self.driver:
            logger.warning("[MemoryAdapter.load_from_neo4j] Neo4j driver not configured.")
            return

        with self.driver.session() as session:
            result = session.run("""
                MATCH (a:State)-[r:TRANSITION]->(b:State)
                RETURN a, b, r
            """)

            graph = nx.DiGraph()
            state_id_map = {}

            for record in result:
                a = record["a"]
                b = record["b"]
                r = record["r"]

                source_id = a["id"]
                target_id = b["id"]

                graph.add_node(source_id, **dict(a))
                graph.add_node(target_id, **dict(b))

                graph.add_edge(source_id, target_id, action=r.get("action"), metadata=dict(r))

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