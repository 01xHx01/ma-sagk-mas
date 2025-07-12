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
#                             Environment & default constants
# ===================================================================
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
        """
        Use an external LLM with LangChain Pydantic parser to generate a strict cognition_reflection structure.
        """
        print("[CognitionAdapter] convert_reflection_to_correction using LangChain parser.")

        if reflection_item.type != "reflection":
            return {}

        try:
            data = json.loads(reflection_item.content)
        except Exception as e:
            print(f"[Adapter] Failed to parse reflection content: {e}")
            return {}

        # Create parser
        parser = PydanticOutputParser(pydantic_object=CognitionReflection)

        # Create prompt
        prompt_template = COGNITION_ADAPTER_PROMPT
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["reflection"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        full_prompt = prompt.format_prompt(reflection=json.dumps(data, ensure_ascii=False)).to_string()

        try:
            llm_output = llm.invoke(full_prompt)
            if hasattr(llm_output, "content"):
                raw_text = llm_output.content
            else:
                raw_text = llm_output
            parsed = parser.parse(raw_text)
            return parsed.model_dump()
        except Exception as e:
            print(f"[Adapter] LLM or parser failed: {e}")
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
        """
        Saving the TransitionModel's NetworkX graph to Neo4j
        """
        if not self.driver:
            print("⚠️ [MemoryAdapter] Neo4j driver not configured.")
            return

        with self.driver.session() as session:
            # Save Nodes
            for node_id in transition_model.graph.nodes:
                node_data = transition_model.graph.nodes[node_id]
                session.run("""
                    MERGE (n:State {id: $id})
                    SET n += $props
                """, id=node_id, props=node_data)

            # Save Edges
            for source, target, edge_data in transition_model.graph.edges(data=True):
                action = edge_data.get("action")
                metadata = edge_data.get("metadata", {}).copy()
                if "action" in metadata:
                    metadata.pop("action")
                session.run("""
                    MATCH (a:State {id: $source_id}), (b:State {id: $target_id})
                    MERGE (a)-[r:TRANSITION {action: $action}]->(b)
                    SET r += $props
                """, source_id=source, target_id=target,
                       action=action, props=edge_data.get("metadata", {}))

        print("✅ [MemoryAdapter] TransitionModel graph saved to Neo4j.")

    def load_from_neo4j(self, transition_model):
        """
        Read graph from Neo4j and rebuild NetworkX + state_id_map
        """
        if not self.driver:
            print("⚠️ [MemoryAdapter] Neo4j driver not configured.")
            return

        with self.driver.session() as session:
            # Query all edges, including node attributes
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

                # Adding nodes and attributes
                graph.add_node(source_id, **dict(a))
                graph.add_node(target_id, **dict(b))

                # Adding edges and attributes
                graph.add_edge(source_id, target_id,
                               action=r.get("action"),
                               metadata=dict(r))

                # Restore state_id_map
                if source_id not in state_id_map and "state_json" in a:
                    state_id_map[source_id] = a["state_json"]
                if target_id not in state_id_map and "state_json" in b:
                    state_id_map[target_id] = b["state_json"]

            # Update TransitionModel internal graph
            transition_model.graph = graph
            transition_model.state_id_map = state_id_map
            transition_model.hash_index = {}

            # Rebuilding hash_index
            for source, target, edge_data in graph.edges(data=True):
                action = edge_data.get("action")
                if action:
                    transition_model.hash_index[(source, action)] = target

        print("✅ [MemoryAdapter] TransitionModel graph loaded from Neo4j.")

    def close(self):
        """Close Neo4j driver cleanly to avoid DeprecationWarning."""
        if self.driver is not None:
            self.driver.close()
            self.driver = None