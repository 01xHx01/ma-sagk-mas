"""
@File: unified_scenario_learning_memory$.py
@Author: 10045
@Date: 2025/7/8
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
import json
import time
from typing import Optional, Dict, List

# ========== Third-Party Packages ==========
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.retrievers import VectorRetriever

# ========== Internal Application Modules ==========
from .memory_item import MemoryItem
from utils.neo4j_store import Neo4jStore
from config import ENV, LOG_DIR, LEARNING_MEMORY_DEFAULT_CFG, SCENARIO_MEMORY_DEFAULT_CFG

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
NEO4J_URI = ENV["NEO4J_URI"]
NEO4J_USER = ENV["NEO4J_USERNAME"]
NEO4J_PASSWORD = ENV["NEO4J_PASSWORD"]

logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: UnifiedScenarioLearningMemory
# ===================================================================
class UnifiedScenarioLearningMemory:
    """A unified memory system for scenario-based learning, integrated with Neo4jStore."""

    def __init__(self):
        self.store = Neo4jStore(label="ScenarioMemoryNode", index_name="ScenarioMemoryIndex")
        self.llm = OpenAILLM(
            model_name=SCENARIO_MEMORY_DEFAULT_CFG["LLM"].get("MODEL_NAME"),
            model_params={"temperature": SCENARIO_MEMORY_DEFAULT_CFG["LLM"].get("TEMPERATURE")}
        )

        self.retriever = VectorRetriever(driver=self.store.driver, embedder=self.store.embedder, index_name=self.store.index_name)
        self.rag = GraphRAG(llm=self.llm, retriever=self.retriever)

        logger.info("[UnifiedScenarioLearningMemory] ✅ UnifiedScenarioLearningMemory initialized with Neo4jStore.")

    def add(self, text: str, scenario_name: str, observation_id: Optional[str] = None):
        """Extract triples from a text and store them in Neo4j."""
        logger.info("[UnifiedScenarioLearningMemory] Extracting triples from text: %s...", text[:100])

        prompt = (
            "Please extract (subject, relation, object) triples from the following text, "
            "and return ONLY a JSON list. "
            "Each triple should be in the format: {\"head\": ..., \"relation\": ..., \"tail\": ...}\n\n"
            f"{text}\n\n"
            "Example output: [{\"head\": \"robot\", \"relation\": \"moves_to\", \"tail\": \"assembly area\"}]"
        )

        raw_resp = self.llm.invoke(prompt)
        text_content = raw_resp.content if hasattr(raw_resp, "content") else str(raw_resp)

        if text_content.startswith("```json"):
            text_content = text_content.replace("```json", "").replace("```", "").strip()

        try:
            triples_json = json.loads(text_content)
            triples = [
                (t.get("head", "").strip(), t.get("relation", "").strip(), t.get("tail", "").strip())
                for t in triples_json
                if t.get("head") and t.get("relation") and t.get("tail")
            ]
        except Exception as e:
            logger.exception("[UnifiedScenarioLearningMemory] Failed to parse triples: %s", e)
            triples = []

        if not triples:
            logger.info("[UnifiedScenarioLearningMemory] No triples extracted.")
            return

        for head, rel, tail in triples:
            node_props = {
                "name": f"{head}_{rel}_{tail}",
                "description": f"{head} {rel} {tail}",
                "context": scenario_name,
                "relation": rel
            }
            node_id = self.store.add_node_with_embedding(node_props)

            if observation_id:
                self.store.add_relation(observation_id, node_id, "MENTIONS")

            logger.info("[UnifiedScenarioLearningMemory] Inserted triple node: %s", node_props["description"])

    def add_observation(self, item: MemoryItem, scenario_name: str) -> str:
        """Add an observation node and link it to the scenario."""
        properties = {
            "name": item.task_id or item.agent_id,
            "description": item.content,
            "context": item.context or scenario_name,
            "task_id": item.task_id,
            "agent_id": item.agent_id,
            "type": item.type,
            "tool": item.tool,
            "args": str(item.args or {}),
            "result": item.result,
            "meta": str(item.meta or {}),
        }
        node_id = self.store.add_node_with_embedding(properties)
        logger.info(f"[UnifiedScenarioLearningMemory] Added observation node: task_id={item.task_id}, node_id={node_id}")
        return node_id

    def add_reflection(self, task_id: str, text: str, scenario_name: str):
        """Add a reflection node and link it to a task and scenario."""
        properties = {
            "name": f"reflection_{task_id}",
            "description": text,
            "context": scenario_name,
            "task_id": task_id,
            "type": "reflection",
        }
        node_id = self.store.add_node_with_embedding(properties)
        logger.info(f"[UnifiedScenarioLearningMemory] Added reflection node: task_id={task_id}, node_id={node_id}")
        return node_id

    def retrieve_similar_observations(self, query: str, top_k: int = 3) -> List[Dict]:
        """Retrieve top-K similar observation nodes from Neo4j."""
        logger.info("[UnifiedScenarioLearningMemory] Retrieving similar observations: '%s' (top_k=%d)", query, top_k)

        embedding = self.store.embedder.embed_query(query)

        with self.store.driver.session() as session:
            result = session.run(
                """
                CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
                YIELD node, score
                RETURN node.name AS name, node.description AS description, score
                """,
                {
                    "index_name": self.store.index_name,
                    "embedding": embedding,
                    "top_k": top_k,
                }
            )
            logger.info("[UnifiedScenarioLearningMemory] Retrieved %d similar observation(s).", len(records))
            return result.data()

    def query(self, task_hint: str, k: int = 3) -> Dict:
        """Perform retrieval-augmented generation using a task hint."""
        logger.info("[UnifiedScenarioLearningMemory] Executing RAG query with hint: %s", task_hint)
        response = self.rag.search(query_text=task_hint, retriever_config={"top_k": k}, return_context=True)
        answer_text = getattr(response, "answer", "")
        logger.info("[UnifiedScenarioLearningMemory] Generated answer: %s", answer_text[:100])
        return {"answer": answer_text}

    def close(self) -> None:
        """Close Neo4j driver connection."""
        self.store.close()
        logger.info("[UnifiedScenarioLearningMemory] Closed Neo4jStore in UnifiedScenarioLearningMemory.")
