# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import logging
from typing import Any, Dict, List
from datetime import datetime, timezone

# ========== Third-Party Packages ==========
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# ========== Internal Application Modules ==========
from config import SEMANTICS_MEMORY_DEFAULT_CFG, LOG_DIR
from .memory_item import MemoryItem

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "semantic_memory.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logger = logging.getLogger(__name__)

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
            model_name=SEMANTICS_MEMORY_DEFAULT_CFG["vector_model"],
            db_path = SEMANTICS_MEMORY_DEFAULT_CFG["semantic_db"]
    ):
        """
        Initialize SemanticMemory instance with FAISS backend.
        Load existing index if present.
        """
        self.db_path = db_path
        self.index_file = os.path.join(db_path, "index.faiss")
        self.embedding = HuggingFaceEmbeddings(model_name=model_name)
        if os.path.exists(self.index_file):
            self.index = FAISS.load_local(db_path,
                                          self.embedding,
                                          allow_dangerous_deserialization=True)
            logger.info(f"Loaded existing FAISS index from: {self.index_file}")
        else:
            self.index = None
            logger.info("Initialized empty SemanticMemory (no existing index).")

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #

    # ---------- write ----------
    @staticmethod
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

    def add(
            self,
            item: MemoryItem
    ) -> None:
        existing = self.query(item.content, k=1)
        if existing and existing[0]["score"] > SEMANTICS_MEMORY_DEFAULT_CFG["SIMILARITY_THRESHOLD"]:
            logger.info(f"Skipped adding duplicate event: task_id={item.task_id}")
            return

        text = item.content
        meta = self._build_meta_from_item(item)
        merged_meta = SEMANTICS_MEMORY_DEFAULT_CFG["DEFAULT_META"].copy()
        merged_meta.update(meta)

        if merged_meta["ts"] is None:
            merged_meta["ts"] = datetime.now(timezone.utc).isoformat()

        doc = Document(page_content=text,
                       metadata=meta)

        if self.index is None:
            self.index = FAISS.from_documents([doc],
                                              self.embedding)
            logger.info(f"Created new FAISS index with first document: task_id={item.task_id}")
        else:
            self.index.add_documents([doc])
            logger.info(f"Added document to existing FAISS index: task_id={item.task_id}")

    # ---------- retrieve ----------
    def query(
            self,
            query: str,
            k: int = SEMANTICS_MEMORY_DEFAULT_CFG["DEFAULT_QUERY_TOP_K"],
    ) -> List[Dict[str, Any]]:
        """
        Query top-k most similar records from semantic memory.
        """
        if self.index is None:
            return []
        results = self.index.similarity_search_with_score(query, k=k)
        logger.info(f"Performed query: '{query}' | top_k={k} | results_found={len(results)}")
        return [
            {
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": score,
            }
            for doc, score in results
        ]

    # ---------- persistence ----------
    def flush(self) -> None:
        if self.index is not None:
            self.index.save_local(self.db_path)
            logger.info(f"Flushed FAISS index to: {self.db_path}")
