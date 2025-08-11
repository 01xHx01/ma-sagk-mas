# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import logging
from typing import Any, Dict, List, Union
from datetime import datetime, timezone

# ========== Third-Party Packages ==========
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# ========== Internal Application Modules ==========
from src.schemas.memory_item import MemoryItem
from src.utils.qdrant_store import QdrantStore
from config import SEMANTICS_MEMORY_DEFAULT_CFG

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
def _build_meta_from_item(item: MemoryItem) -> Dict[str, Any]:
    meta = {
        "agent_id": item.agent_id,
        "task_id": item.task_id,
        "episodic_id": item.episodic_id,
        "context": item.context,
        "ts": item.ts,
        "tool": item.tool,
        "args": item.args,
        "result": item.result,
        "source": item.source,
        "status": item.status,
        "feedback_type": item.feedback_type,
        "confidence": item.confidence,
        "entity": item.entity,
        "layer": item.layer,
        "access": item.access,
        "lambdas": item.lambdas,
        "mus": item.mus,
        "quality_score": item.quality_score,
        "privacy_score": item.privacy_score,
        "value_score": item.value_score,
        "relevance_score": item.relevance_score,
        "forget_score": item.forget_score,
        "retain_score": item.retain_score,
        **item.meta
    }
    return meta

# ===================================================================
#                             CLASS: SemanticMemory
# ===================================================================
class SemanticMemory:
    """
    LangChain-based FAISS vector store for semantic memory.
    Handles storing and querying semantically embedded text with associated metadata.
    """
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
            self,
            embedding,
            db_path = SEMANTICS_MEMORY_DEFAULT_CFG["semantic_db"]
    ):
        self.db_path = db_path
        self.index_file = os.path.join(db_path, "index_faiss.faiss")
        self.embedding = embedding

        if os.path.exists(self.index_file):
            self.index = FAISS.load_local(self.db_path, self.embedding, allow_dangerous_deserialization=True)
            logger.info("[SemanticMemory] Loaded existing FAISS index from: %s", self.index_file)
        else:
            self.index = None
            logger.info("[SemanticMemory] Initialized empty index (no existing data).")

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #

    # ---------- write ----------
    def add(
            self,
            item: MemoryItem
    ) -> None:
        logger.debug("[SemanticMemory] Preparing to add item: %s", item.content[:50] + ("..." if len(item.content) > 50 else ""))

        existing = self.query(item.content, k=1)
        if existing and existing[0]["score"] > SEMANTICS_MEMORY_DEFAULT_CFG["SIMILARITY_THRESHOLD"]:
            logger.info("[SemanticMemory] Skipped adding duplicate item: task_id=%s", item.task_id)
            return

        text = item.content
        meta = _build_meta_from_item(item)
        merged_meta = SEMANTICS_MEMORY_DEFAULT_CFG["DEFAULT_META"].copy()
        merged_meta.update(meta)

        if merged_meta["ts"] is None:
            merged_meta["ts"] = datetime.now(timezone.utc).isoformat()

        doc = Document(page_content=text, metadata=meta)

        if self.index is None:
            self.index = FAISS.from_documents([doc], self.embedding)
            logger.info("[SemanticMemory] Created new FAISS index with first document: task_id=%s", item.task_id)
        else:
            self.index.add_documents([doc])
            logger.info("[SemanticMemory] Added document to existing index: task_id=%s", item.task_id)

    # ---------- retrieve ----------
    def query(
            self,
            query: str,
            k: int = SEMANTICS_MEMORY_DEFAULT_CFG["DEFAULT_QUERY_TOP_K"],
    ) -> List[Dict[str, Any]]:
        if self.index is None:
            logger.warning("[SemanticMemory] Query attempted on empty index.")
            return []
        results = self.index.similarity_search_with_score(query, k=k)
        logger.info("[SemanticMemory] Query: '%s' | top_k=%d | results_found=%d", query, k, len(results))
        return [{"text": doc.page_content, "metadata": doc.metadata, "score": score} for doc, score in results]

    # ---------- persistence ----------
    def flush(self) -> None:
        if self.index is not None:
            self.index.save_local(self.db_path)
            logger.info("[SemanticMemory] Flushed FAISS index to: %s", self.db_path)

# ===================================================================
#                             CLASS: SemanticMemoryQdrant
# ===================================================================
class SemanticMemoryQdrant:
    """
    LangChain-based Qdrant vector store for semantic memory.
    Handles storing and querying semantically embedded text with associated metadata.
    """

    def __init__(
            self,
            embedding,
            db_path=SEMANTICS_MEMORY_DEFAULT_CFG["semantic_db"]
    ):
        self.store = QdrantStore(
            collection_name="semantic_memory_collection",
            model_name=SEMANTICS_MEMORY_DEFAULT_CFG["vector_model"],
            db_path=db_path,
            embedding=embedding
        )
        logger.info("[SemanticMemoryQdrant] SemanticMemoryQdrant initialized with global embedding.")

    # ---------- Add ----------
    def add(self, item: Union[str,MemoryItem]) -> None:
        if isinstance(item, str):
            doc = Document(page_content=item)
        else:
            logger.debug("[SemanticMemoryQdrant] Adding item: %s", item.content[:50] + ("..." if len(item.content) > 50 else ""))
            doc = Document(page_content=item.content, metadata=_build_meta_from_item(item))
        self.store.add_documents([doc])
        logger.info("[SemanticMemoryQdrant] Document added to Qdrant store: task_id=%s", item.task_id)

    # ---------- Query ----------
    def query(
            self,
            query: str,
            k: int = SEMANTICS_MEMORY_DEFAULT_CFG["DEFAULT_QUERY_TOP_K"]
    ) -> List[Dict[str, Any]]:
        logger.info("[SemanticMemoryQdrant] Query: '%s' | top_k=%d", query, k)
        results = self.store.query(query_text=query, k=k)
        logger.debug("[SemanticMemoryQdrant] Query returned %d results.", len(results))
        return results

    # ---------- Flush ----------
    def flush(self) -> None:
        self.store.flush()
        logger.info("[SemanticMemoryQdrant] Qdrant store flushed.")
