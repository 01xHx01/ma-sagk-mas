import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, cast, LiteralString

from neo4j import GraphDatabase, Query
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.indexes import (create_vector_index,
                                    retrieve_vector_index_info,
                                    upsert_vectors)
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.types import EntityType

# ---- Internal Dependencies ----
from .constants import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

# ========== Scenario Memory (Neo4j) ==========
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
                 embed_model: str = "text-embedding-3-large",
                 ) -> None:
        self.driver = GraphDatabase.driver(NEO4J_URI,
                                           auth=(NEO4J_USER,
                                                 NEO4J_PASSWORD))
        self.embedder = OpenAIEmbeddings(model=embed_model)
        self.llm = OpenAILLM(model_name="gpt-4o",
                             model_params={"temperature": 0})

        self.embedding_spaces: Dict[str, str] = {}
        self.retrievers: Dict[str, VectorRetriever] = {}
        self.rags: Dict[str, GraphRAG] = {}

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
                similarity_fn="cosine",
                fail_if_exists=False,
            )

        retriever = VectorRetriever(
            self.driver,
            index_name,
            self.embedder,
            return_properties=["text", "context", "ts"],
        )
        self.retrievers[name] = retriever
        self.rags[name] = GraphRAG(retriever=retriever, llm=self.llm)

    def add(self,
            context: str,
            observation: str,
            semantic_type: str = "task"
            ) -> str:
        """
        Adds an observation to the specified semantic space.
        """
        if semantic_type not in self.embedding_spaces:
            self.register_space(semantic_type)

        embedding_property = self.embedding_spaces[semantic_type]
        vector: List[float] = self.embedder.embed_query(observation)

        new_uuid = str(uuid.uuid4())

        cypher_str = f"""
            MERGE (c:Context {{name: $ctx}})
            CREATE (o:Observation {{
                uuid: $uuid,
                text: $obs,
                ts: $ts,
                context: $ctx,
                `{embedding_property}`: null
            }})
            MERGE (c)-[:RELATED]->(o)
            RETURN elementId(o) AS oid
        """
        cypher = Query(cast(LiteralString, cypher_str))

        with self.driver.session() as s:
            record = s.run(
                cypher,
                ctx=context,
                uuid=new_uuid,
                obs=observation,
                ts=datetime.now(timezone.utc).isoformat(),
            ).single()
            internal_id = record["oid"]

        # Update embedding for new node (handled by GraphRAG)
        upsert_vectors(
            self.driver,
            ids=[internal_id],
            embeddings=[vector],
            embedding_property=embedding_property,
            entity_type=EntityType.NODE,
        )
        return new_uuid

    def query(self,
              query: str,
              context: str = "",
              semantic_type: str = "task",
              k: int = 5
              ) -> Dict[str, object]:
        """Run semantic RAG query and return answer and source paths."""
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

        return {
            "answer": getattr(result, "answer", ""),
            "context_chunks": chunks,
        }

    def list_spaces(self) -> List[str]:
        return list(self.embedding_spaces.keys())

    def close(self):
        self.driver.close()
    # ------------------------------------------------------------------ #
    #                       Internal helpers
    # ------------------------------------------------------------------ #
