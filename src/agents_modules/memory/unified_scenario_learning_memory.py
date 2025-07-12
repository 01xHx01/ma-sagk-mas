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

        logger.info("✅ UnifiedScenarioLearningMemory initialized with Neo4jStore.")

    def add(self, text: str, scenario_name: str, observation_id: Optional[str] = None):
        """Extract triples from a text and store them in Neo4j."""
        logger.info("Extracting triples from text: %s...", text[:100])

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
            logger.exception("Failed to parse triples: %s", e)
            triples = []

        if not triples:
            logger.info("No triples extracted.")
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

            logger.info("Inserted triple node: %s", node_props["description"])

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
        logger.info(f"Added observation node: task_id={item.task_id}, node_id={node_id}")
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
        logger.info(f"Added reflection node: task_id={task_id}, node_id={node_id}")
        return node_id

    def retrieve_similar_observations(self, query: str, top_k: int = 3) -> List[Dict]:
        """Retrieve top-K similar observation nodes from Neo4j."""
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
            return result.data()

    def query(self, task_hint: str, k: int = 3) -> Dict:
        """Perform retrieval-augmented generation using a task hint."""
        logger.info("Executing RAG query with hint: %s", task_hint)
        response = self.rag.search(query_text=task_hint, retriever_config={"top_k": k}, return_context=True)
        answer_text = getattr(response, "answer", "")
        logger.info("Generated answer: %s", answer_text[:100])
        return {"answer": answer_text}

    def close(self) -> None:
        """Close Neo4j driver connection."""
        self.store.close()
        logger.info("Closed Neo4jStore in UnifiedScenarioLearningMemory.")

# ===================================================================
#                             CLASS: UnifiedScenarioLearningMemoryV0
# ===================================================================
# class UnifiedScenarioLearningMemoryV0:
#     """A unified memory system for scenario-based learning."""
#
#     def __init__(self):
#         """Initialize the UnifiedScenarioLearningMemory instance."""
#         self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
#         self.embedder = OpenAIEmbeddings(model=LEARNING_MEMORY_DEFAULT_CFG["EMBEDDING"]["MODEL_NAME"])
#
#         self.index_name = "ScenarioMemoryIndex"
#         self.label = "ScenarioMemoryNode"
#         self.property_name = "embedding"
#
#         assert re.match(r"^\w+$", self.index_name), "Invalid index name"
#         assert re.match(r"^\w+$", self.label), "Invalid label"
#
#         self._ensure_vector_index()
#
#         self.llm = OpenAILLM(
#             model_name=SCENARIO_MEMORY_DEFAULT_CFG["LLM"].get("MODEL_NAME"),
#             model_params={"temperature": SCENARIO_MEMORY_DEFAULT_CFG["LLM"].get("TEMPERATURE")}
#         )
#
#         self.retriever = VectorRetriever(driver=self.driver, embedder=self.embedder, index_name=self.index_name)
#         self.rag = GraphRAG(llm=self.llm, retriever=self.retriever)
#
#         logger.info("UnifiedScenarioLearningMemory initialized.")
#
#     @staticmethod
#     def _extract_content(raw_resp) -> str:
#         """Extract text content from LLM response."""
#         if isinstance(raw_resp, str):
#             return raw_resp
#         if hasattr(raw_resp, "content"):
#             return raw_resp.content
#         return str(raw_resp)
#
#     def _ensure_vector_index(self, similarity_fn: str = "cosine"):
#         """Ensure Neo4j vector index exists and matches embedding dimension."""
#         dim = len(self.embedder.embed_query("probe"))
#
#         with self.driver.session() as session:
#             result = session.run(
#                 """
#                 SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, options
#                 WHERE name = $index_name AND type = 'VECTOR'
#                 RETURN name, options
#                 """,
#                 {"index_name": self.index_name}
#             )
#             record = result.single()
#
#             if record:
#                 options = record["options"]
#                 current_dim = options.get("indexConfig", {}).get("vector.dimensions")
#                 if current_dim and int(current_dim) != dim:
#                     logger.info("Index dimension mismatch! Dropping old index...")
#                     session.run(f"DROP INDEX {self.index_name} IF EXISTS")
#                     logger.info("Old index dropped.")
#                 else:
#                     print(f"✅ Index `{self.index_name}` already exists with matching dimension.")
#                     return
#
#             create_index_query = f"""
#                 CREATE VECTOR INDEX {self.index_name}
#                 FOR (n:{self.label})
#                 ON (n.{self.property_name})
#                 OPTIONS {{
#                     indexConfig: {{
#                         `vector.dimensions`: {dim},
#                         `vector.similarity_function`: '{similarity_fn}'
#                     }}
#                 }}
#             """
#             logger.info("Creating vector index with Cypher: %s", create_index_query)
#             session.run(create_index_query)
#             logger.info("Created vector index: %s (%s)", self.index_name, self.label)
#
#     def add(self, text: str, scenario_name: str, observation_id: Optional[str] = None):
#         """Extract triples from text, check for duplicates, and insert into Neo4j with embeddings."""
#         logger.info("Extracting triples from text: %s...", text[:100])
#
#         prompt = (
#             "Please extract (subject, relation, object) triples from the following text, "
#             "and return ONLY a JSON list. "
#             "Each triple should be in the format: {\"head\": ..., \"relation\": ..., \"tail\": ...}\n\n"
#             f"{text}\n\n"
#             "Example output: [{\"head\": \"robot\", \"relation\": \"moves_to\", \"tail\": \"assembly area\"}]"
#         )
#         raw_resp = self.llm.invoke(prompt)
#         text_content = self._extract_content(raw_resp)
#
#         if text_content.startswith("```json"):
#             text_content = text_content.replace("```json", "").replace("```", "").strip()
#
#         try:
#             triples_json = json.loads(text_content)
#             triples = [
#                 (t.get("head", "").strip(), t.get("relation", "").strip(), t.get("tail", "").strip())
#                 for t in triples_json
#                 if t.get("head") and t.get("relation") and t.get("tail")
#             ]
#         except Exception as e:
#             logger.exception("Failed to parse triples: %s", e)
#             triples = []
#
#         if not triples:
#             logger.info("No triples extracted.")
#             return
#
#         with self.driver.session() as session:
#             for head, rel, tail in triples:
#                 rel_type = re.sub(r"[^A-Za-z0-9]", "_", rel).upper() or "RELATED_TO"
#                 triple_text = f"{head} {rel} {tail}"
#
#                 # Check for duplicate
#                 check_query = "MATCH (tr:Triple {text: $text}) RETURN tr LIMIT 1"
#                 if session.run(check_query, {"text": triple_text}).single():
#                     logger.info("Triple already exists: '%s', skipping.", triple_text)
#                     continue
#
#                 vector = self.embedder.embed_query(triple_text)
#                 if not vector or not isinstance(vector, list):
#                     logger.error("Embedding failed for triple: %s", triple_text)
#                     continue
#
#                 cypher_str = (
#                     "MERGE (h:Entity:ScenarioMemoryNode {name: $head}) "
#                     "MERGE (t:Entity:ScenarioMemoryNode {name: $tail}) "
#                     f"MERGE (h)-[r:`{rel_type}`]->(t) "
#                     "MERGE (s:Scenario {name: $scenario}) "
#                     "MERGE (h)-[:IN_SCENARIO]->(s) "
#                     "MERGE (t)-[:IN_SCENARIO]->(s) "
#                     "CREATE (tr:Triple:ScenarioMemoryNode {text: $triple_text, ts: datetime()}) "
#                     "MERGE (tr)-[:ABOUT_SCENARIO]->(s) "
#                     "MERGE (tr)-[:DESCRIBES]->(h) "
#                     "MERGE (tr)-[:DESCRIBES]->(t) "
#                 )
#
#                 params = {"head": head, "tail": tail, "scenario": scenario_name, "triple_text": triple_text}
#
#                 if observation_id:
#                     cypher_str += (
#                         "WITH h, t, tr "
#                         "MATCH (o) WHERE elementId(o) = $oid "
#                         "MERGE (o)-[:MENTIONS]->(h) "
#                         "MERGE (o)-[:MENTIONS]->(t) "
#                         "MERGE (o)-[:MENTIONS]->(tr) "
#                     )
#                     params["oid"] = observation_id
#
#                 session.run(cypher_str, **params).consume()
#
#                 triple_id_query = "MATCH (tr:Triple {text: $triple_text}) RETURN elementId(tr) AS tid"
#                 record = session.run(triple_id_query, triple_text=triple_text).single()
#                 if record and "tid" in record:
#                     tid = record["tid"]
#                     upsert_vectors(
#                         self.driver,
#                         ids=[tid],
#                         embeddings=[vector],
#                         embedding_property=LEARNING_MEMORY_DEFAULT_CFG["VECTOR_INDEX"]["EMBEDDING_PROPERTY"],
#                         entity_type=EntityType.NODE
#                     )
#                 else:
#                     logger.warning("Triple node not found when retrieving elementId for embedding: %s", triple_text)
#
#         logger.info("Inserted triples linked to scenario '%s'.", scenario_name)
#
#     def add_observation(self, item: MemoryItem, scenario_name: str) -> str:
#         """Add an observation node and its embedding."""
#         obs_txt = item.content.strip()
#         if not obs_txt:
#             logger.warning("Empty observation content skipped.")
#             return "empty-string"
#
#         vector = self.embedder.embed_query(obs_txt)
#         if not vector or not isinstance(vector, list):
#             logger.error("Embedding failed for observation: %s", obs_txt[:50])
#             return "embedding-error"
#
#         meta = item.meta or {}
#         new_uuid = meta.get("uuid") or item.task_id or str(uuid.uuid4())
#
#         cypher_str = """
#             MERGE (c:Context {name: $ctx})
#             MERGE (s:Scenario {name: $scenario})
#             CREATE (o:Observation:ScenarioMemoryNode {
#                 uuid: $uuid,
#                 task_id: $task_id,
#                 agent_id: $agent_id,
#                 type: $type,
#                 tool: $tool,
#                 args: $args,
#                 result: $result,
#                 meta: $meta,
#                 text: $obs,
#                 ts: $ts,
#                 context: $ctx
#             })
#             MERGE (c)-[:RELATED]->(o)
#             MERGE (o)-[:ABOUT_SCENARIO]->(s)
#             RETURN elementId(o) AS oid
#         """
#
#         with self.driver.session() as s:
#             record = s.run(
#                 cypher_str,
#                 ctx=item.context or scenario_name,
#                 scenario=scenario_name,
#                 uuid=new_uuid,
#                 task_id=item.task_id,
#                 agent_id=item.agent_id,
#                 type=item.type,
#                 tool=item.tool,
#                 args=str(item.args or {}),
#                 result=item.result,
#                 meta=str(meta),
#                 obs=obs_txt,
#                 ts=item.ts,
#             ).single()
#
#             if not record or "oid" not in record:
#                 logger.warning("No record returned when adding observation.")
#                 return "no-id"
#
#             oid = record["oid"]
#
#             upsert_vectors(
#                 self.driver,
#                 ids=[oid],
#                 embeddings=[vector],
#                 embedding_property=LEARNING_MEMORY_DEFAULT_CFG["VECTOR_INDEX"]["EMBEDDING_PROPERTY"],
#                 entity_type=EntityType.NODE
#             )
#
#         logger.info("Added observation with uuid=%s linked to scenario '%s'.", new_uuid, scenario_name)
#         return new_uuid
#
#     def add_reflection(self, task_id: str, text: str, scenario_name: str):
#         """Add a reflection node and its embedding."""
#         vector = self.embedder.embed_query(text)
#         if not vector or not isinstance(vector, list):
#             logger.error("Embedding failed for reflection: %s", text[:50])
#             return
#
#         cypher_str = """
#             MERGE (t:Task {id: $task_id})
#             MERGE (s:Scenario {name: $scenario})
#             CREATE (r:Reflection:ScenarioMemoryNode {
#                 task_id: $task_id,
#                 text: $text,
#                 ts: datetime()
#             })
#             MERGE (r)-[:FOR_TASK]->(t)
#             MERGE (r)-[:ABOUT_SCENARIO]->(s)
#             RETURN elementId(r) AS rid
#         """
#
#         with self.driver.session() as s:
#             rec = s.run(cypher_str, task_id=task_id, text=text, scenario=scenario_name).single()
#
#             if not rec or "rid" not in rec:
#                 logger.warning("No record returned when adding reflection.")
#                 return
#
#             rid = rec["rid"]
#
#             upsert_vectors(
#                 self.driver,
#                 ids=[rid],
#                 embeddings=[vector],
#                 embedding_property=LEARNING_MEMORY_DEFAULT_CFG["VECTOR_INDEX"]["EMBEDDING_PROPERTY"],
#                 entity_type=EntityType.NODE
#             )
#
#         logger.info("Added reflection for task_id=%s linked to scenario '%s'.", task_id, scenario_name)
#
#     def retrieve_similar_observations(self, query: str, top_k: int = 3) -> List[Dict]:
#         """Retrieve top-K similar observations using vector similarity."""
#         query_embedding = self.embedder.embed_query(query)
#         if not query_embedding or not isinstance(query_embedding, list):
#             logger.error("Embedding failed for query: %s", query[:50])
#             return []
#
#         with self.driver.session() as session:
#             result = session.run(
#                 """
#                 CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
#                 YIELD node, score
#                 RETURN node.text AS content, labels(node) AS labels, score
#                 """,
#                 {
#                     "index_name": self.index_name,
#                     "embedding": query_embedding,
#                     "top_k": top_k,
#                 }
#             )
#             return result.data()
#
#     def query(self, task_hint: str, k: int = 3) -> Dict:
#         """Perform retrieval-augmented generation using a task hint."""
#         logger.info("Executing query with hint: %s", task_hint)
#         response = self.rag.search(query_text=task_hint, retriever_config={"top_k": k}, return_context=True)
#         answer_text = getattr(response, "answer", "")
#         logger.info("Generated answer: %s", answer_text[:100])
#
#         return {"answer": answer_text}
#
#     def close(self):
#         """Close the Neo4j driver."""
#         logger.info("Closing Neo4j driver.")
#         self.driver.close()
#
def test_unified_scenario_learning_memory():
    memory = UnifiedScenarioLearningMemory()

    # ---------------- Test add_observation ----------------
    obs_item = MemoryItem(
        agent_id="agent_test",
        task_id="task_001",
        type="control_action",
        content="Robot arm picked up part A from station X.",
        context="assembly_line",
        meta={"importance": 0.9}
    )
    obs_node_id = memory.add_observation(obs_item, scenario_name="AssemblyScenario")
    print(f"✅ Observation node added with ID: {obs_node_id}")

    # ---------------- Test add_reflection ----------------
    reflection_text = "The picking process was successful, and alignment was precise."
    reflection_node_id = memory.add_reflection(task_id="task_001", text=reflection_text, scenario_name="AssemblyScenario")
    print(f"✅ Reflection node added with ID: {reflection_node_id}")

    # ---------------- Test add (triple extraction) ----------------
    sample_text = "Robot arm picks part A and moves it to the assembly area for installation."
    memory.add(sample_text, scenario_name="AssemblyScenario", observation_id=obs_node_id)
    print(f"✅ Triples extracted and added.")

    # ---------------- Test retrieve_similar_observations ----------------
    time.sleep(2)  # Wait for embedding index update
    similar_obs = memory.retrieve_similar_observations(query="Pick up part A", top_k=2)
    print("✅ Similar observations retrieved:")
    for rec in similar_obs:
        print(rec)

    # ---------------- Test query (RAG) ----------------
    rag_result = memory.query(task_hint="How does the robot install parts?", k=3)
    print("✅ RAG Query result:")
    print(rag_result)

    # ---------------- Test close ----------------
    memory.close()
    print("✅ Memory closed.")

if __name__ == "__main__":
    test_unified_scenario_learning_memory()