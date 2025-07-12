# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import logging
from typing import Any, Dict, List
from datetime import datetime, timezone

# ========== Third-Party Packages ==========
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# ========== Internal Application Modules ==========
from .memory_item import MemoryItem
from utils.qdrant_store import QdrantStore
from config import SEMANTICS_MEMORY_DEFAULT_CFG, LOG_DIR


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
        """
        Initialize SemanticMemory instance with FAISS backend.
        Load existing index if present.
        """
        self.db_path = db_path
        self.index_file = os.path.join(db_path, "index.faiss")
        self.embedding = embedding

        if os.path.exists(self.index_file):
            self.index = FAISS.load_local(self.db_path, self.embedding, allow_dangerous_deserialization=True)
            logger.info(f"Loaded existing FAISS index from: {self.index_file}")
        else:
            self.index = None
            logger.info("Initialized empty SemanticMemory (no existing index).")

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #

    # ---------- write ----------
    def add(
            self,
            item: MemoryItem
    ) -> None:
        existing = self.query(item.content, k=1)
        if existing and existing[0]["score"] > SEMANTICS_MEMORY_DEFAULT_CFG["SIMILARITY_THRESHOLD"]:
            logger.info(f"Skipped adding duplicate event: task_id={item.task_id}")
            return

        text = item.content
        meta = _build_meta_from_item(item)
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
        """
        Initialize SemanticMemory instance with Qdrant backend.
        """
        self.store = QdrantStore(
            collection_name="semantic_memory_collection",
            model_name=SEMANTICS_MEMORY_DEFAULT_CFG["vector_model"],
            db_path=db_path,
            embedding=embedding
        )
        logger.info("✅ SemanticMemoryQdrant initialized with global embedding.")

    # ---------- Add ----------
    def add(self, item: MemoryItem) -> None:
        doc = Document(page_content=item.content, metadata=_build_meta_from_item(item))
        self.store.add_documents([doc])
        logger.info(f"Added document to QdrantStore: task_id={item.task_id}")

    # ---------- Query ----------
    def query(self, query: str, k: int = SEMANTICS_MEMORY_DEFAULT_CFG["DEFAULT_QUERY_TOP_K"]) -> List[Dict[str, Any]]:
        return self.store.query(query_text=query, k=k)

    # ---------- Flush ----------
    def flush(self) -> None:
        self.store.flush()
        logger.info("Flushed QdrantStore (automatic local persistence).")

def test_semantic_memory_qdrant():
    import shutil
    db_path = "./test_qdrant_data"
    if os.path.exists(db_path):
        shutil.rmtree(db_path)

    model_name= "sentence-transformers/all-MiniLM-L6-v2"
    model = SentenceTransformer(model_name, device="cuda")
    embedding = HuggingFaceEmbeddings(model_name=model_name)
    embedding._client = model
    memory = SemanticMemoryQdrant(embedding)

    # ---------------- Test Add ----------------
    item = MemoryItem(
        agent_id="test_agent",
        task_id="test_task_001",
        type="dialogue",
        content="The robot successfully assembled part A onto the base frame.",
        context="assembly_line",
        ts=datetime.now().timestamp(),
        meta={"importance": 0.95}
    )
    memory.add(item)
    print("✅ Added first memory item.")

    # ---------------- Test Add (Duplicate) ----------------
    duplicate_item = MemoryItem(
        agent_id="test_agent",
        task_id="test_task_002",
        type="dialogue",
        content="The robot successfully assembled part A onto the base frame.",  # 相同内容
        context="assembly_line",
        ts=datetime.now().timestamp(),
        meta={"importance": 0.95}
    )
    memory.add(duplicate_item)
    print("✅ Attempted to add duplicate item (should skip).")

    # ---------------- Test Query ----------------
    query_text = "assembled part A"
    results = memory.query(query=query_text, k=2)
    print("✅ Query Results:")
    for res in results:
        print(f"Score: {res['score']:.4f}, Text: {res['text']}")

    assert len(results) >= 1, "The query result should contain at least one record"

    # ---------------- Test Flush ----------------
    memory.flush()
    print("✅ Flushed Qdrant collection.")

    # ---------------- Clean up ----------------
    if os.path.exists(db_path):
        shutil.rmtree(db_path)
    print("✅ Test completed and test Qdrant data cleaned up.")


if __name__ == "__main__":
    test_semantic_memory_qdrant()