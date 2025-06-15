import re
from datetime import datetime, timezone
from typing import Dict, List, Union, Optional
from dotenv import load_dotenv
load_dotenv()

from neo4j import GraphDatabase
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.indexes import create_vector_index, retrieve_vector_index_info, upsert_vectors
from neo4j_graphrag.types import EntityType
from .constants import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, TYPE_REFLECTION

class LongTermLearningMemory:
    def __init__(self,
                 index_name="reflection-index"
                 ):
        self.driver = GraphDatabase.driver(NEO4J_URI,
                                           auth=(NEO4J_USER, NEO4J_PASSWORD))
        self.index_name = index_name
        self.task_index = "task-index"
        self.scenario_index = "scenario-index"
        self.embedder = OpenAIEmbeddings(model="text-embedding-3-large")
        self._ensure_indexes()

    # ------------------------------------------------------------------ #
    #                       Internal
    # ------------------------------------------------------------------ #
    def _ensure_indexes(self):
        dim = len(self.embedder.embed_query("probe"))

        for name, label in [
            (self.index_name, TYPE_REFLECTION),
            (self.task_index, "Task"),
            (self.scenario_index, "Scenario")
        ]:
            exists = retrieve_vector_index_info(
                self.driver,
                index_name=name,
                label_or_type=label,
                embedding_property="embedding"
            )
            if not exists:
                create_vector_index(
                    self.driver,
                    name=name,
                    label=label,
                    embedding_property="embedding",
                    dimensions=dim,
                    similarity_fn="cosine"
                )

    @staticmethod
    def _extract_scenario(text: str) -> str:
        """
        Use GPT (OpenAILLM) to generate a concise scenario name.
        Returns a sanitized string using lowercase, underscores only; fallback to 'general_logistics'.
        """
        llm = OpenAILLM(model_name="gpt-4o", model_params={"temperature": 0})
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
            return "general"

        if isinstance(raw, str):
            print(raw)
            scenario = raw.strip().lower()
            scenario = re.sub(r"\s+", "_", scenario)
            scenario = re.sub(r"[^\w\d_]", "", scenario)
            if 1 <= len(scenario) <= 50:
                return scenario
        return "general"

    def _add(self, task_id: str, text: str, rtype: str):
        # Scene matching (retrieval from existing scenes)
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
        except Exception:
            pass  # fallback below
        if not scenario_name:
            scenario_name = self._extract_scenario(text=text)

        # Creating a Node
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
                RETURN elementId(r) AS rid, elementId(s) AS sid , elementId(t) AS tid
                """,
                task_id=task_id,
                text=text,
                rtype=rtype,
                ts=datetime.now(timezone.utc).isoformat(),
                scenario=scenario_name
            ).single()
            rid, tid, sid = rec["rid"], rec["tid"], rec["sid"]

        # Embed and upsert reflection
        vec_r = self.embedder.embed_query(text)
        upsert_vectors(
            self.driver,
            ids=[str(rid)],
            embedding_property="embedding",
            embeddings=[vec_r],
            entity_type=EntityType.NODE,
        )
        # Embed and upsert task
        vec_t = self.embedder.embed_query(task_id)
        upsert_vectors(
            self.driver,
            ids=[str(tid)],
            embedding_property="embedding",
            embeddings=[vec_t],
            entity_type=EntityType.NODE,
        )

        # Embed and upsert scenario
        vec_s = self.embedder.embed_query(scenario_name)
        upsert_vectors(
            self.driver,
            ids=[str(sid)],
            embedding_property="embedding",
            embeddings=[vec_s],
            entity_type=EntityType.NODE,
        )
    # ------------------------------------------------------------------ #
    #                       Public
    # ------------------------------------------------------------------ #
    def add_summary(self, task_id: str, summary: str):
        self._add(task_id, summary, "summary")

    def add_reflection(self, task_id: str, text: str):
        self._add(task_id, text, "reflection")

    def query(self,
              task_hint: str,
              k: int = 3,
              keywords: Optional[List[str]] = None
              ) -> List[Dict[str, Union[str, float]]]:
        """
        Query relevant reflections for a given task_hint using GraphRAG.
        Returns a list of answer strings (one per retrieval).
        """
        # 1. Initialization
        retriever = VectorRetriever(
            self.driver,
            index_name=self.index_name,
            embedder=self.embedder,
        )

        rag = GraphRAG(
            retriever=retriever,
            llm=OpenAILLM(model_name="gpt-4o", model_params={"temperature": 0}),
        )

        # 2. Set the query text
        query_text = (
            f"You are reviewing past agent experiences for a task similar to: '{task_hint}'. "
            "Retrieve relevant reflections, advice, or lessons that could help with this task."
        )

        if keywords:
            kw = ", ".join(keywords)
            query_text += f" Focus especially on aspects such as: {kw}."

        # 3. Perform a RAG search
        response = rag.search(
            query_text=query_text,
            retriever_config={
                "top_k": k,
            }
        )

        # 4. Parsing search results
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
        elif hasattr(response, "answer"):
            results.append({
                "text": response.answer,
                "score": 1.0,
                "id": "llm",
            })

        return results

    def close(self): self.driver.close()