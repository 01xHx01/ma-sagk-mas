from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.memory import (
    CombinedMemory,
    ConversationBufferWindowMemory,
    VectorStoreRetrieverMemory,
)
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.schema import AIMessage, HumanMessage, SystemMessage
from langchain_community.chat_message_histories import RedisChatMessageHistory

TYPE_MAP = {
    "human": HumanMessage,
    "ai": AIMessage,
    "system": SystemMessage
}

# ---- Internal Dependencies ----
from .constants import DEFAULT_CFG, REDIS_URL

__all__ = ["WorkingMemory"]

class WorkingMemory:
    """
    Unified short-term + long-term memory for language agents.
    Built using LangChain memory abstractions: Redis + FAISS + CombinedMemory.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or DEFAULT_CFG
        self.cfg = cfg

        # ---- Short-term WM via Redis ----
        self.msg_history = RedisChatMessageHistory(
            session_id="wm:chat",
            url=REDIS_URL,
        )
        self.conv_memory = ConversationBufferWindowMemory(
            k=cfg["max_wm"],
            memory_key="history",
            chat_memory=self.msg_history,
            return_messages=True,
            input_key="input",
            output_key="output",
        )

        # ---- Long-term WM (prevent interruptions) ----
        self.embed_model = HuggingFaceEmbeddings(model_name=cfg["vector_model"])
        self.vectorstore_path = cfg["working_db"]

        self.vstore = self._load_or_init_vectorstore()
        self.retriever = self.vstore.as_retriever(search_kwargs={"k": cfg["wm_k"]})
        self.vector_memory = VectorStoreRetrieverMemory(
            retriever=self.retriever,
            memory_key="knowledge",
            return_docs=True,
            input_key="input",
        )

        # ---- Combine both memories for unified API ----
        self.memory = CombinedMemory(
            memories=[self.conv_memory, self.vector_memory],
        )

    # ------------------------------------------------------------------ #
    #                       Internal helpers
    # ------------------------------------------------------------------ #
    def _load_or_init_vectorstore(self):
        """Initialize or load FAISS vectorstore from disk."""
        index_path = Path(self.vectorstore_path)
        faiss_file = index_path / "index.faiss"
        pkl_file = index_path / "index.pkl"
        if index_path.is_dir() and faiss_file.exists() and pkl_file.exists():
            return FAISS.load_local(
                self.vectorstore_path,
                self.embed_model,
                allow_dangerous_deserialization=True,
            )
        else:
            os.makedirs(self.vectorstore_path, exist_ok=True)
            vstore = FAISS.from_texts(texts=["__init__"], embedding=self.embed_model)
            vstore.save_local(self.vectorstore_path)
            return vstore

    def _add_document(self,
                      text: str,
                      meta: Optional[Dict[str, Any]] = None
                      ) -> None:
        """Add text + metadata as a document to the vector store."""
        doc = Document(page_content=text, metadata=meta or {})
        self.vstore.add_documents([doc])

    def _persist(self) -> None:
        """Flush current FAISS vector index to disk."""
        self.vstore.save_local(self.vectorstore_path)

    def _get_all_documents(self) -> List[Document]:
        """
        Safely retrieve all documents stored in FAISS vectorstore using public APIs.
        """
        doc_ids = self.vstore.index_to_docstore_id.values()
        docs = []
        for doc_id in doc_ids:
            try:
                doc = self.vstore.docstore.search(doc_id)
                docs.append(doc)
            except KeyError:
                # Skip if document ID is invalid (shouldn't happen)
                continue
        return docs

    # ------------------------------------------------------------------ #
    #                       Public API
    # ------------------------------------------------------------------ #
    def add_message(self,
                    role: str,
                    content: str
                    ) -> None:
        """Add a user or assistant message to both short- and long-term memory."""
        timestamp = time.time()
        meta = {"role": role.lower(), "ts": timestamp, "access": 0}

        if role.lower() == "user":
            self.conv_memory.chat_memory.add_user_message(content)
        else:
            self.conv_memory.chat_memory.add_ai_message(content)

        self._add_document(content, meta)
        self._persist()

    def append_scratchpad(self, content: str) -> None:
        """Append scratchpad text (e.g., agent thought) to short-term memory only."""
        self.msg_history.add_message(SystemMessage(content=f"[scratchpad] {content}"))

    def get_scratchpad(self) -> List[str]:
        """Return scratchpad as an ordered list of message strings."""
        return [
            m.content for m in self.msg_history.messages
            if m.type == "system" and m.content.startswith("[scratchpad]")
        ]

    def get_history(self) -> str:
        """Return a short-term chat window as a single formatted string."""
        return self.conv_memory.load_memory_variables({}).get("history", "")

    def clear_history(self) -> None:
        """Clear conversation buffer (short-term memory only)."""
        self.conv_memory.clear()

    def add_sensory(self,
                    text: str,
                    meta: Optional[Dict[str, Any]] = None
                    ) -> None:
        """Add a non-chat sensory memory to long-term storage."""
        self._add_document(text, meta)
        self._persist()

    def query(self,
              q: str,
              k: int = 3
              ) -> List[Dict[str, Any]]:
        """Return top-k relevant memory fragments (with score & metadata)."""
        results = self.vstore.similarity_search_with_score(q, k=k)
        wrapped = []
        for doc, score in results:
            doc.metadata["access"] = doc.metadata.get("access", 0) + 1
            wrapped.append({
                "text": doc.page_content,
                "score": float(score),
                "meta": doc.metadata,
            })
        return wrapped

    def cleanup(self) -> int:
        """Prune low-access vector entries below the forgotten threshold."""
        threshold = self.cfg.get("forget_threshold", 1.0)
        keep, drop = [], []

        for doc in self._get_all_documents():
            acc = doc.metadata.get("access", 0)
            (keep if acc >= threshold else drop).append(doc)

        if drop:
            if not keep:
                keep = [Document(page_content="__init__", metadata={"access": 999})]
            self.vstore = FAISS.from_documents(keep, self.embed_model)
            self.vstore.save_local(self.vectorstore_path)
            self.retriever = self.vstore.as_retriever(search_kwargs={"k": self.cfg["wm_k"]})
            self.vector_memory = VectorStoreRetrieverMemory(
                retriever=self.retriever,
                memory_key="knowledge",
                return_docs=True,
            )
            self.memory = CombinedMemory(
                memories=[self.conv_memory, self.vector_memory]
            )

        return len(drop)

    def dump_wm(self, task_id: Optional[str] = None) -> None:
        """Persist working memory messages to local disk as JSON."""
        checkpoint_dir=Path(self.cfg.get("wm_checkpoints"))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if task_id:
            filename = f"wm_{task_id}.json"
        else:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"wm_{timestamp}.json"

        path = checkpoint_dir / filename
        chat_data = [m.model_dump() for m in self.msg_history.messages]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(chat_data, f, indent=2, ensure_ascii=False)

        self._persist()

    def load_wm(self, task_id: Optional[str] = None) -> None:
        """Restore short-term memory from JSON file on disk."""
        checkpoint_dir = Path(self.cfg.get("wm_checkpoints"))
        path = checkpoint_dir / f"wm_{task_id}.json"

        if not path.is_file():
            raise FileNotFoundError(f"WM checkpoint not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            messages = json.load(f)
        self.msg_history.clear()
        for msg in messages:
            msg_type = msg["type"]
            content = msg.get("content") or msg.get("data", {}).get("content")
            cls = TYPE_MAP.get(msg_type)
            if cls and content is not None:
                self.msg_history.add_message(cls(content))

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, str]) -> None:
        """Proxy for LangChain chains expecting a memory.save_context method."""
        self.memory.save_context(inputs, outputs)
        self._persist()

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Return variables from both short- and long-term memory."""
        return self.memory.load_memory_variables(inputs)
