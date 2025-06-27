# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import re
import logging
import os
import json
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, cast, LiteralString, TypedDict, Tuple

# ========== Third-Party Packages ==========
from neo4j import GraphDatabase, Query
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.indexes import (create_vector_index,
                                    retrieve_vector_index_info,
                                    upsert_vectors)
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.types import EntityType

# ========== Internal Application Modules ==========
from .constants import (LOG_DIR,
                        NEO4J_URI,
                        NEO4J_USER,
                        NEO4J_PASSWORD,
                        SCENARIO_MEMORY_DEFAULT_CFG,
                        )
from .event_record import EventRecord

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "scenario_memory.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
class QueryResult(TypedDict):
    answer: str
    context_chunks: List[str]

# ===================================================================
#                             CLASS: ScenarioMemory
# ===================================================================
class ScenarioMemory:
    """
    Contextual graph storage for observations / tasks.
    * The first instantiation will automatically create a vector index
      on Observation.embedding (skip if it already exists).
    * add() writes nodes and vectors at the same time;
      it can be hit by new queries with latency of about 200 µs.
    * query() accurately limits the context through filters={"context": …};
      the search fragment is attached to the return dictionary for easy display
      on the front end.
    """
    def __init__(self,
                 embed_model: str = SCENARIO_MEMORY_DEFAULT_CFG["EMBEDDING"].get("MODEL_NAME"),
                 ) -> None:
        self.driver = GraphDatabase.driver(NEO4J_URI,
                                           auth=(NEO4J_USER,
                                                 NEO4J_PASSWORD))
        self.embedder = OpenAIEmbeddings(model=embed_model)
        self.llm = OpenAILLM(model_name=SCENARIO_MEMORY_DEFAULT_CFG["LLM"].get("MODEL_NAME"),
                             model_params=SCENARIO_MEMORY_DEFAULT_CFG["LLM"].get("TEMPERATURE") )

        self.embedding_spaces: Dict[str, str] = {}
        self.retrievers: Dict[str, VectorRetriever] = {}
        self.rags: Dict[str, GraphRAG] = {}

        logger.info("ScenarioMemory initialized with embed_model=%s", embed_model)
        self.register_space(SCENARIO_MEMORY_DEFAULT_CFG["DEFAULT_SEMANTIC_TYPE"])

    # ------------------------------------------------------------------ #
    #                       Public API
    # ------------------------------------------------------------------ #
    def register_space(self,
                       name: str,
                       embedding_property: Optional[str] = None,
                       ):
        """
        Dynamically register a semantic space: create vector fields and indexes.
        """
        if name in self.embedding_spaces:
            logger.info("register_space: space '%s' already exists.", name)
            return  # Already exists

        embedding_property = embedding_property or f"embedding_{name}"
        self.embedding_spaces[name] = embedding_property
        index_name = f"{name}-index"
        dim = len(self.embedder.embed_query("probe dim"))

        exists = retrieve_vector_index_info(
            self.driver,
            index_name,
            label_or_type="Observation",
            embedding_property=embedding_property,
        )
        if not exists:
            create_vector_index(
                self.driver,
                name=index_name,
                label="Observation",
                embedding_property=embedding_property,
                dimensions=dim,
                similarity_fn=SCENARIO_MEMORY_DEFAULT_CFG["VECTOR_INDEX"].get("SIMILARITY_FN"),
                fail_if_exists=False,
            )
            logger.info("Created vector index '%s' with dim=%d", index_name, dim)

        retriever = VectorRetriever(
            self.driver,
            index_name,
            self.embedder,
            return_properties=["text", "context", "ts"],
        )
        self.retrievers[name] = retriever
        self.rags[name] = GraphRAG(retriever=retriever, llm=self.llm)
        logger.info("register_space: space '%s' registered.", name)

    def ingest_context(
        self,
        task_output: Tuple[List[EventRecord], str],
        *,
        context_label: str = "default",
        semantic_type: str = SCENARIO_MEMORY_DEFAULT_CFG["DEFAULT_SEMANTIC_TYPE"],
    ) -> List[str]:
        """High‑level entry point for STM output.

        Splits *context_text* into overlapping chunks, embeds each, extracts
        knowledge triples via LLM, stores everything in Neo4j and the vector
        index.  Returns the list of generated observation UUIDs.
        """
        traj, formatted = task_output
        chunks = self._split_text(formatted)
        uuids: List[str] = []
        for chunk in chunks:
            evt = EventRecord(task_id=traj[0].task_id,
                              agent_id=traj[0].agent_id,
                              type="context_chunk",
                              content=chunk,
                              context=context_label,
                              )
            uuid_str = self.add(evt, semantic_type=semantic_type)
            uuids.append(uuid_str)
        logger.info("ingest_context: %d chunks ingested into space '%s'", len(uuids), semantic_type)
        return uuids

    def ingest_trace(
            self,
            traj: List[EventRecord],
            *,
            semantic_type: str = SCENARIO_MEMORY_DEFAULT_CFG["DEFAULT_SEMANTIC_TYPE"],
    ) -> List[str]:
        """Ingest entire EventRecord trace into graph + vector index."""
        uuids: List[str] = []
        for evt in traj:
            uuid_str = self.add(evt, semantic_type=semantic_type)
            uuids.append(uuid_str)
        logger.info("ingest_trace: %d records ingested into space '%s'", len(uuids), semantic_type)
        return uuids

    def add(self,
            event: EventRecord,
            *,
            semantic_type: str = SCENARIO_MEMORY_DEFAULT_CFG["DEFAULT_SEMANTIC_TYPE"],
            ) -> str:
        """
        Adds an observation to the specified semantic space.
        """
        if semantic_type not in self.embedding_spaces:
            self.register_space(semantic_type)

        obs_txt = event.content.strip()
        if not obs_txt:
            logger.warning("add: empty observation skipped")
            return "empty‑string"

        # ~~~~~~ Vector embedding & duplicate check ~~~~~~
        embedding_property = self.embedding_spaces[semantic_type]
        vector: List[float] = self.embedder.embed_query(obs_txt)

        similar = self.query(obs_txt, context=event.context, k=3)
        for t in similar.get("context_chunks", []):
            if obs_txt == t.strip():
                logger.info("add: duplicate observation skipped: '%s'", obs_txt[:60])
                return "duplicate"

        # ~~~~~~ Write (:Observation) ~~~~~~
        new_uuid = str(uuid.uuid4())
        cypher_str = """
            MERGE (c:Context {name: $ctx})
            CREATE (o:Observation {
                uuid: $uuid,
                task_id: $task_id,
                agent_id: $agent_id,
                type: $type,
                tool: $tool,
                args: $args,
                result: $result,
                meta: $meta,
                text: $obs,
                ts: $ts,
                context: $ctx,
                `""" + embedding_property + """`: null
            })
            MERGE (c)-[:RELATED]->(o)
            RETURN elementId(o) AS oid
        """

        # cypher_str = f"""
        #     MERGE (c:Context {{name: $ctx}})
        #     CREATE (o:Observation {{
        #         uuid: $uuid,
        #         text: $obs,
        #         ts: $ts,
        #         context: $ctx,
        #         `{embedding_property}`: null
        #     }})
        #     MERGE (c)-[:RELATED]->(o)
        #     RETURN elementId(o) AS oid
        # """

        cypher = Query(cast(LiteralString, cypher_str))
        with self.driver.session() as s:
            record = s.run(
                cypher,
                ctx=event.context,
                uuid=new_uuid,
                task_id=event.task_id,
                agent_id=event.agent_id,
                type=event.type,
                tool=event.tool,
                args=json.dumps(event.args or {}),
                result=event.result,
                meta=json.dumps(event.meta or {}),
                obs=obs_txt,
                ts=datetime.now(timezone.utc).isoformat(),
            ).single()
            internal_id = record["oid"]

        # with self.driver.session() as s:
        #     record = s.run(
        #         cypher,
        #         ctx=event.context,
        #         uuid=new_uuid,
        #         obs=obs_txt,
        #         ts=datetime.now(timezone.utc).isoformat(),
        #     ).single()
        #     internal_id = record["oid"]

            # >>>>>> Extract triples → create (:Entity) & relationships <<<<<<
            triples = self._extract_triplets(obs_txt)
            if triples:
                self._create_entities_and_relations(s, triples, internal_id)
                logger.info("add: %d triples extracted for UUID=%s", len(triples), new_uuid)

        # ~~~~~~ Upsert embedding ~~~~~~
        upsert_vectors(
            self.driver,
            ids=[internal_id],
            embeddings=[vector],
            embedding_property=embedding_property,
            entity_type=EntityType.NODE,
        )
        logger.info("add: observation UUID=%s added to space='%s'", new_uuid, semantic_type)
        return new_uuid

    def query(self,
              query: str,
              *,
              context: str = "",
              semantic_type: str = SCENARIO_MEMORY_DEFAULT_CFG["DEFAULT_SEMANTIC_TYPE"],
              k: int = SCENARIO_MEMORY_DEFAULT_CFG["QUERY_DEFAULT_TOP_K"],
              ) -> QueryResult:
        """Hybrid vector + KG RAG search. Returns answer & source chunks."""
        if semantic_type not in self.rags:
            self.register_space(semantic_type)

        retriever_cfg: Dict[str, object] = {"top_k": k}
        if context:
            retriever_cfg["filters"] = {"context": context}

        result = self.rags[semantic_type].search(
            query_text=query,
            retriever_config=retriever_cfg,
            return_context=True,
        )

        doc_list = None
        if getattr(result, "retriever_result", None):
            doc_list = getattr(result.retriever_result, "items", None)
        if doc_list is None:
            for cand_attr in (
                    "contexts",
                    "context",  # 0.3 preview
                    "context_documents",
                    "source_documents",
                    "documents",
            ):
                if hasattr(result, cand_attr):
                    doc_list = getattr(result, cand_attr)
                    break

        if doc_list is None:
            doc_list = []

        chunks = []
        for doc in doc_list:
            if hasattr(doc, "content"):
                chunks.append(doc.content)
            elif hasattr(doc, "page_content"):
                chunks.append(doc.page_content)
            elif isinstance(doc, dict) and "page_content" in doc:
                chunks.append(doc["page_content"])
            else:
                chunks.append(str(doc))
        logger.info("query: '%s', top_k=%d, result_chunks=%d", query, k, len(chunks))
        return {
            "answer": getattr(result, "answer", ""),
            "context_chunks": chunks,
        }

    def query_with_kg_path(
        self,
        query: str,
        *,
        context: str = "",
        semantic_type: str = SCENARIO_MEMORY_DEFAULT_CFG["DEFAULT_SEMANTIC_TYPE"],
        k: int = SCENARIO_MEMORY_DEFAULT_CFG["QUERY_DEFAULT_TOP_K"],
        path_hops: int = SCENARIO_MEMORY_DEFAULT_CFG["QUERY_PATH_HOPS"],
    ) -> QueryResult:
        """
        Hybrid RAG (vector search + KG neighborhood path) query.

        Parameters
        ----
        query : str
        User question text.
        context : str, optional
        Context filter field; only matches nodes where Observation.context == context.
        semantic_type : str, optional
        Semantic space/embedding type to search, defaults to DEFAULT_SEMANTIC_TYPE in config.
        k : int, optional
        Number of Top-K results returned by vector search, defaults to QUERY_DEFAULT_TOP_K.
        path_hops : int, optional
        Maximum number of hops for KG search (1‥path_hops), defaults to QUERY_PATH_HOPS.

        Returns
        ----
        QueryResult
        Contains answer (generated answer) and context_chunks (vector chunks + KG relationship chunks).
        """
        # ~~~~~~ Vector search ~~~~~~
        vec_result = self.query(query,
                                context=context,
                                semantic_type=semantic_type,
                                k=k)

        # ~~~~~~ KG neighborhood hop ~~~~~~
        cypher_str = f"""
        MATCH (o:Observation)-[:MENTIONS]->(e:Entity)
        MATCH path = (e)-[*1..{path_hops}]-(e2:Entity)
        WHERE o.context = $ctx
        RETURN DISTINCT e.name AS e1, relationships(path) AS rels, e2.name AS e2
        LIMIT 20
        """
        cypher = Query(cast(LiteralString, cypher_str))
        with self.driver.session() as s:
            kg_records = s.run(cypher, ctx=context).data()

        # ~~~~~~ Combine KG relation fragments ~~~~~~
        kg_chunks = [
            f"{rec['e1']} --[{', '.join(rel.type for rel in rec['rels'])}]--> {rec['e2']}"
            for rec in kg_records
        ]

        # ~~~~~~ Merge sources ~~~~~~
        all_chunks = vec_result["context_chunks"] + kg_chunks
        logger.info("query_with_kg_path: '%s', top_k=%d, path_hops=%d, vec_chunks=%d, kg_paths=%d",
                    query, k, path_hops, len(vec_result["context_chunks"]), len(kg_chunks))

        return {
            "answer": vec_result["answer"],
            "context_chunks": all_chunks,
        }

    def list_spaces(self) -> List[str]:
        spaces = list(self.embedding_spaces.keys())
        logger.info("list_spaces: %d spaces", len(spaces))
        return spaces

    def close(self):
        logger.info("ScenarioMemory Neo4j driver closed.")
        self.driver.close()

    # ------------------------------------------------------------------ #
    #                       Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _split_text(text: str,
                    max_len: int = SCENARIO_MEMORY_DEFAULT_CFG["CHUNK_CHAR_LEN"]
                    ) -> List[str]:
        """Very greedy splitter on blank lines, then fallback to char length."""
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        chunks: List[str] = []
        for para in paragraphs:
            if len(para) <= max_len:
                chunks.append(para)
            else:
                # naive char slice; could upgrade to token‑based if needed
                for i in range(0, len(para), max_len):
                    chunks.append(para[i : i + max_len])
        return chunks or [text]

    def _extract_triplets(self,
                          chunk: str
                          ) -> List[Tuple[str, str, str]]:
        """Call LLM to pull (head, relation, tail) from *chunk*."""
        prompt = SCENARIO_MEMORY_DEFAULT_CFG["TRIPLET_PROMPT"] + chunk
        raw_resp = self.llm.invoke(prompt)  # type: ignore[arg-type]
        if isinstance(raw_resp, str):
            resp_txt = raw_resp
        else:
            resp_txt = (
                getattr(raw_resp, "content", None)
                or getattr(raw_resp, "text", None)
                or None
            )

            if resp_txt is None and hasattr(raw_resp, "generations"):
                try:
                    resp_txt = raw_resp.generations[0][0].text  # type: ignore[index]
                except Exception:  # noqa: BLE001
                    resp_txt = None

            if resp_txt is None:
                # Fallback – stringify anything unexpected (ensures no crash)
                resp_txt = str(raw_resp)

        try:
            triples_json = json.loads(resp_txt)
            triples: List[Tuple[str, str, str]] = [
                (t["head"], t["relation"], t["tail"]) for t in triples_json
            ]
        except Exception:  # noqa: BLE001
            triples = []
        return triples

    @staticmethod
    def _create_entities_and_relations(
        session,
        triples: List[Tuple[str, str, str]],
        obs_internal_id: str,
    ) -> None:
        """Persist entities + relations; link to Observation."""
        for head, rel, tail in triples:
            rel_type = re.sub(r"[^A-Za-z0-9]", "_", rel).upper() or "RELATED_TO"
            cypher_str = (
                "MERGE (h:Entity {name: $h}) "
                "MERGE (t:Entity {name: $t}) "
                f"MERGE (h)-[r:`{rel_type}`]->(t) "
                "WITH h, t MATCH (o) WHERE elementId(o) = $oid "
                "MERGE (o)-[:MENTIONS]->(h) "
                "MERGE (o)-[:MENTIONS]->(t)"
            )
            cypher = Query(cast(LiteralString, cypher_str))
            session.run(cypher, h=head.strip(), t=tail.strip(), oid=obs_internal_id)
