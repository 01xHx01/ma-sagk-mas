import os
from typing import Any, Dict, List
from datetime import datetime, timezone

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# ---- Internal Dependencies ----
from .constants import DEFAULT_META, DEFAULT_CFG

# ========== Semantic memory: Langchain + Faiss ==========
class SemanticMemory:
    """
    LangChain-based FAISS vector store for semantic memory.
    Handles storing and querying semantically embedded text with associated metadata.
    """
    def __init__(self,
                 model_name: str,
                 db_path = DEFAULT_CFG["embedding_db"]):
        self.db_path = db_path
        self.embedding = HuggingFaceEmbeddings(model_name=model_name)
        if os.path.exists(db_path):
            self.index = FAISS.load_local(db_path,
                                          self.embedding,
                                          allow_dangerous_deserialization=True)
        else:
            self.index = None  # Delay creation until first add

    # ------------------------------------------------------------------ #
    #                       write
    # ------------------------------------------------------------------ #
    def add(self,
            text: str,
            meta: Dict[str, Any]) -> None:
        merged_meta = DEFAULT_META.copy()
        merged_meta.update(meta)
        if merged_meta["timestamp"] is None:
            merged_meta["timestamp"] = datetime.now(timezone.utc).isoformat()
        doc = Document(page_content=text,
                       metadata=meta)
        if self.index is None:
            self.index = FAISS.from_documents([doc],
                                              self.embedding)
        else:
            self.index.add_documents([doc])

    # ------------------------------------------------------------------ #
    #                       retrieve
    # ------------------------------------------------------------------ #
    def query(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if self.index is None:
            return []
        results = self.index.similarity_search_with_score(query, k=k)
        return [
            {
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": score,
            }
            for doc, score in results
        ]

    # ------------------------------------------------------------------ #
    #                       persistence
    # ------------------------------------------------------------------ #
    def flush(self) -> None:
        if self.index is not None:
            self.index.save_local(self.db_path)
