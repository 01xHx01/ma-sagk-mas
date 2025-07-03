# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import re # Regular expression module for string processing
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Union, Optional, Any # Modules for type annotations
from dotenv import load_dotenv

# ========== Third-Party Packages ==========
from neo4j import GraphDatabase
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.indexes import (create_vector_index,
                                    retrieve_vector_index_info,
                                    upsert_vectors)
from neo4j_graphrag.types import EntityType

# ========== Internal Application Modules ==========
from config import ENV, LEARNING_MEMORY_DEFAULT_CFG, LOG_DIR

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
NEO4J_URI=ENV["NEO4J_URI"]
NEO4J_USER=ENV["NEO4J_USERNAME"]
NEO4J_PASSWORD=ENV["NEO4J_PASSWORD"]

load_dotenv()

os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "long_term_learning_memory.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True,
)

logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: LongTermLearningMemory
# ===================================================================
class LongTermLearningMemory:
    def __init__(self,
                 index_name=None,
                 ):
        self.driver = GraphDatabase.driver(NEO4J_URI,
                                           auth=(NEO4J_USER, NEO4J_PASSWORD))
        self.index_name = index_name or LEARNING_MEMORY_DEFAULT_CFG["INDEX_NAME"]["REFLECTION"]
        self.task_index = LEARNING_MEMORY_DEFAULT_CFG["INDEX_NAME"]["TASK"]
        self.scenario_index = LEARNING_MEMORY_DEFAULT_CFG["INDEX_NAME"]["SCENARIO"]
        self.embedder = OpenAIEmbeddings(model=LEARNING_MEMORY_DEFAULT_CFG["EMBEDDING"]["MODEL_NAME"])
        logger.info("Initializing LongTermLearningMemory with index: %s",
                     self.index_name)
        self._ensure_indexes()

    # ------------------------------------------------------------------ #
    #                       Internal Methods
    # ------------------------------------------------------------------ #
    def _ensure_indexes(self):
        dim = len(self.embedder.embed_query("probe"))
        logger.info("Ensuring vector indexes exist with dimension %d", dim)

        for name, label in [
            (self.index_name, LEARNING_MEMORY_DEFAULT_CFG["NODE_TYPE"]["REFLECTION"]),
            (self.task_index, LEARNING_MEMORY_DEFAULT_CFG["NODE_TYPE"]["TASK"]),
            (self.scenario_index, LEARNING_MEMORY_DEFAULT_CFG["NODE_TYPE"]["SCENARIO"])
        ]:
            exists = retrieve_vector_index_info(
                self.driver,
                index_name=name,
                label_or_type=label,
                embedding_property=LEARNING_MEMORY_DEFAULT_CFG["VECTOR_INDEX"]["EMBEDDING_PROPERTY"]
            )
            if not exists:
                logger.info("Creating vector index: %s (%s)", name, label)
                create_vector_index(
                    self.driver,
                    name=name,
                    label=label,
                    embedding_property=LEARNING_MEMORY_DEFAULT_CFG["VECTOR_INDEX"]["EMBEDDING_PROPERTY"],
                    dimensions=dim,
                    similarity_fn=LEARNING_MEMORY_DEFAULT_CFG["VECTOR_INDEX"]["SIMILARITY_FN"]
                )
            else:
                logger.info("Vector index already exists: %s (%s)", name, label)

    def _add(self,
             task_id: str,
             text: str,
             rtype: str):
        logger.info("Adding new %s for task_id: %s", rtype, task_id)
        # ~~~~~~ Scene matching (retrieval from existing scenes) ~~~~~~
        scenario_name = None
        retriever = VectorRetriever(
            self.driver,
            index_name=self.scenario_index,
            embedder=self.embedder,
        )
        try:
            matches = retriever.search(
                query_text=text,
                retriever_config={"top_k": 1}
            )
            if hasattr(matches, "retrieved_chunks") and matches.retrieved_chunks:
                scenario_name = matches.retrieved_chunks[0].text
        except Exception as e:
            logger.warning("Scenario retrieval failed: %s", str(e))
            pass  # fallback below
        if not scenario_name:
            scenario_name = self._extract_scenario(text=text)
            logger.info("Extracted fallback scenario: %s", scenario_name)

        # ~~~~~~ Creating a Node ~~~~~~
        with self.driver.session() as s:
            rec = s.run(
                """
                MERGE (t:Task {id: $task_id})
                MERGE (s:Scenario {name: $scenario})
                CREATE (r:Reflection {
                    task_id: $task_id,
                    text: $text,
                    rtype: $rtype,
                    ts: $ts
                })
                MERGE (r)-[:FOR_TASK]->(t)
                MERGE (r)-[:ABOUT_SCENARIO]->(s)
                MERGE (t)-[:RELATED_TO_SCENARIO]->(s)
                RETURN elementId(r) AS rid, elementId(s) AS sid , elementId(t) AS tid
                """,
                task_id=task_id,
                text=text,
                rtype=rtype,
                ts=datetime.now(timezone.utc).isoformat(),
                scenario=scenario_name
            ).single()
            rid, tid, sid = rec["rid"], rec["tid"], rec["sid"]

        # ~~~~~~ Embed and upsert reflection ~~~~~~
        vec_r = self.embedder.embed_query(text)
        upsert_vectors(
            self.driver,
            ids=[str(rid)],
            embedding_property=LEARNING_MEMORY_DEFAULT_CFG["VECTOR_INDEX"]["EMBEDDING_PROPERTY"],
            embeddings=[vec_r],
            entity_type=EntityType.NODE,
        )
        logger.info("Upserted vector for Reflection: %s", rid)

        # ~~~~~~ Embed and upsert task ~~~~~~
        vec_t = self.embedder.embed_query(task_id)
        upsert_vectors(
            self.driver,
            ids=[str(tid)],
            embedding_property=LEARNING_MEMORY_DEFAULT_CFG["VECTOR_INDEX"]["EMBEDDING_PROPERTY"],
            embeddings=[vec_t],
            entity_type=EntityType.NODE,
        )
        logger.info("Upserted vector for Task: %s", tid)

        # ~~~~~~ Embed and upsert scenario ~~~~~~
        vec_s = self.embedder.embed_query(scenario_name)
        upsert_vectors(
            self.driver,
            ids=[str(sid)],
            embedding_property=LEARNING_MEMORY_DEFAULT_CFG["VECTOR_INDEX"]["EMBEDDING_PROPERTY"],
            embeddings=[vec_s],
            entity_type=EntityType.NODE,
        )
        logger.info("Upserted vector for Scenario: %s", sid)

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def add_summary(self, task_id: str, summary: str):
        logger.info("add_summary called")
        self._add(task_id, summary, "summary")

    def add_reflection(self, task_id: str, text: str):
        logger.info("add_reflection called")
        self._add(task_id, text, "reflection")

    def parse_reflection_to_graph(self, rjson: Dict[str, Any]) -> Dict[str, Any]:
        rid = f"refl_{hash(rjson['suggestion']) & 0xfffffff}"
        emb = self.embedder.embed_query(rjson["suggestion"])

        nodes = [
            {"id": rid,
             "label": "Reflection",
             "props": {"text": rjson["suggestion"],
                       "level": rjson["level"],
                       "embedding": emb}},
            {"id": f"goal_{hash(rjson['goal']) & 0xffff}",
             "label": "Goal",
             "props": {"name": rjson["goal"]}},
            {"id": f"task_{hash(rjson['task_type']) & 0xffff}",
             "label": "TaskType",
             "props": {"name": rjson["task_type"]}},
            {"id": f"fail_{hash(rjson['fail_root']) & 0xffff}",
             "label": "FailRoot",
             "props": {"reason": rjson["fail_root"]}},
        ]
        edges = [
            (rid, "HAS_GOAL", nodes[1]["id"]),
            (rid, "TASK_TYPE", nodes[2]["id"]),
            (rid, "FAIL_CAUSE", nodes[3]["id"]),
        ]
        return {"nodes": nodes, "edges": edges}

    def upsert_graph(self, triples: Dict[str, Any]):
        with self.driver.session() as sess:
            for n in triples["nodes"]:
                sess.run(
                    """
                    CALL apoc.merge.node([$label], {id: $id}, $props, $props)
                    """,
                    label=n["label"],
                    id=n["id"],
                    props=n["props"]
                )
            for src, rel, dst in triples["edges"]:
                sess.run(
                    """
                    MATCH (a {id: $src}), (b {id: $dst})
                    CALL apoc.merge.relationship(a, $rel_type, {}, {}, b)
                    YIELD rel
                    RETURN rel
                    """,
                    src=src,
                    dst=dst,
                    rel_type=rel
                )

    def query(self,
              task_hint: str,
              k: int = 3,
              keywords: Optional[List[str]] = None
              ) -> List[Dict[str, Union[str, float]]]:
        """
        Query relevant reflections for a given task_hint using GraphRAG.
        Returns a list of answer strings (one per retrieval).
        """
        logger.info("query called for task_hint: %s (top_k=%d)", task_hint, k)
        # ~~~~~~ Initialization ~~~~~~
        retriever = VectorRetriever(
            self.driver,
            index_name=self.index_name,
            embedder=self.embedder,
        )

        rag = GraphRAG(
            retriever=retriever,
            llm=OpenAILLM(
                model_name=LEARNING_MEMORY_DEFAULT_CFG["RAG_LLM"]["MODEL_NAME"],
                model_params={"temperature": LEARNING_MEMORY_DEFAULT_CFG["RAG_LLM"]["TEMPERATURE"]}
            ),
        )

        # ~~~~~~ Set the query text ~~~~~~
        query_text = (
            f"You are reviewing past agent experiences for a task similar to: '{task_hint}'. "
            "Retrieve relevant reflections, advice, or lessons that could help with this task."
        )

        if keywords:
            kw = ", ".join(keywords)
            query_text += f" Focus especially on aspects such as: {kw}."

        # ~~~~~~ Perform a RAG search ~~~~~~
        response = rag.search(
            query_text=query_text,
            retriever_config={
                "top_k": k,
            }
        )

        # ~~~~~~ Parsing search results ~~~~~~
        # response.answer is the answer generated by LLM
        # response.sources or response.context_chunks stores the reference path
        results = []
        if hasattr(response, "retrieved_chunks"):
            for item in response.retrieved_chunks:
                results.append({
                    "text": item.text,
                    "score": item.score if hasattr(item, "score") else 0.0,
                    "id": item.id if hasattr(item, "id") else "",
                })
            logger.info("Query returned %d retrieved_chunks", len(results))
        elif hasattr(response, "answer"):
            results.append({
                "text": response.answer,
                "score": 1.0,
                "id": "llm",
            })
            logger.info("Query returned single LLM answer")

        return results

    def close(self):
        logger.info("Closing Neo4j driver")
        self.driver.close()

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extract_scenario(text: str) -> str:
        """
        Use GPT (OpenAILLM) to generate a concise scenario name.
        Returns a sanitized string using lowercase, underscores only; fallback to 'general_logistics'.
        """
        logger.info("Extracting scenario from text")
        llm = OpenAILLM(
            model_name=LEARNING_MEMORY_DEFAULT_CFG["LLM"]["MODEL_NAME"],
            model_params={"temperature": LEARNING_MEMORY_DEFAULT_CFG["LLM"]["TEMPERATURE"]}
        )
        system_prompt = (
            "You are an assistant that extracts concise scenario names from reflections.\n"
            "Given the reflection, return a short lowercase name (1–4 words) using only letters, digits, underscores.\n"
            "Do NOT output sentences or special characters.\n"
            "Only return a short scenario name in lowercase with underscores.\n"
            "No prefix, no punctuation. Just one phrase.\n"
            "Example:\n"
            "Text: 'Forklift delayed because path blocked' → 'forklift_delay'\n"
            "Text: 'Robot recalculated route after shelf obstruction' → 'route_recalculation'\n"
        )

        response = llm.invoke(input=text, system_instruction=system_prompt)
        raw = getattr(response, "content", None)
        if not raw or not isinstance(raw, str):
            fallback = LEARNING_MEMORY_DEFAULT_CFG["NODE_TYPE"]["SCENARIO_FALLBACK"]
            logger.warning("LLM extraction failed, fallback to: %s", fallback)
            return fallback

        if isinstance(raw, str):
            print(raw)
            scenario = raw.strip().lower()
            scenario = re.sub(r"\s+", "_", scenario)
            scenario = re.sub(r"[^\w\d_]", "", scenario)
            if 1 <= len(scenario) <= 50:
                logger.info("Extracted scenario: %s", scenario)
                return scenario
        fallback = LEARNING_MEMORY_DEFAULT_CFG["NODE_TYPE"]["SCENARIO_FALLBACK"]
        logger.warning("Scenario post-processing failed, fallback to: %s", fallback)
        return fallback
