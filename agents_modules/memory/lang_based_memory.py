from __future__ import annotations
import json
import math
import os
import sqlite3
import time
import uuid
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv
from pathlib import Path

import faiss
import numpy as np
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.indexes import (create_vector_index,
                                    retrieve_vector_index_info,
                                    upsert_vectors)
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.types import EntityType
from sentence_transformers import SentenceTransformer

from langchain.memory import (
    ConversationBufferWindowMemory,
    ConversationSummaryBufferMemory,
)

try:
    # preferred import since LangChain v0.3
    from langchain_openai import ChatOpenAI  # type: ignore
except ImportError:  # fallback for older LangChain installs
    from langchain_community.chat_models import ChatOpenAI  # type: ignore

# Constants
KNOWLEDGE_BASE_DIR = Path("./KnowledgeBase")
TYPE_EPISODIC = "episodic"
TYPE_REFLECTION = "reflection"
TYPE_PROCEDURE = "procedure"

# Neo4j ENV
load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# ========== Default Config ==========
_DEFAULT_CFG: Dict[str, Any] = {
    # scoring parameters ------------------------------------------------------
    "lambda": [0.5, 0.3, 0.2],  # λ1 λ2 λ3  for forget_score
    "mu": [0.5, 0.3, 0.2],  # μ1 μ2 μ3  for retain_score
    "forget_threshold": 1.2,
    # SM / STM size -----------------------------------------------------------
    "max_sm": 30,  # used as k for ConversationBufferWindowMemory
    "max_stm": 50,  # kept for compatibility (deque size)
    # LangChain STM params ----------------------------------------------------
    "stm_token_limit": 2000,
    "summary_model": "gpt-3.5-turbo",  # model for ConversationSummaryBufferMemory
    # LTM vector store --------------------------------------------------------
    "vector_model": "all-MiniLM-L6-v2",
    "embedding_db": KNOWLEDGE_BASE_DIR / "memory_vectors.db",
    # Procedural memory -------------------------------------------------------
    "procedure_db": KNOWLEDGE_BASE_DIR / "procedure_memory.json",
}


# ========== Config Manager ==========
class ConfigManager:
    """
    Lightweight profile manager for memory hyper‑parameters.
    """

    def __init__(self,
                 fpath: str = "memory_config.json"):
        self.fpath = fpath
        self._data: Dict[str, Any] = {"profiles": {}, "active": None}
        self._load()

    # ------------------------------------------------------------------ #
    #                       IO
    # ------------------------------------------------------------------ #
    def _load(self):
        if os.path.isfile(self.fpath):
            with open(self.fpath, "r", encoding="utf-8") as f:
                self._data = json.load(f)
        self._data.setdefault("profiles", {"default": {}})
        self._data.setdefault("active", "default")

    def get_active(self) -> Dict[str, Any]:
        profile = self._data["profiles"].get(self._data["active"], {})
        cfg = _DEFAULT_CFG.copy()
        cfg.update(profile)
        return cfg

    def switch(self, name: str):
        if name not in self._data["profiles"]:
            raise KeyError(f"Profile '{name}' not found.")
        self._data["active"] = name
        self.save()

    def save(self):
        with open(self.fpath, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    # ------------------------------------------------------------------ #
    #                       Add or update profile / param
    # ------------------------------------------------------------------ #
    def add_profile(self,
                    name: str,
                    cfg: Dict[str, Any]
                    ):
        self._data["profiles"][name] = cfg
        self._data["active"] = name
        self.save()

    def update_param(self,
                     key: str,
                     value: Any,
                     profile: Optional[str] = None
                     ):
        prof = profile or self._data["active"]
        self._data["profiles"].setdefault(prof, {})[key] = value
        self.save()

    # ------------------------------------------------------------------ #
    #                       Auto-selection via LLM
    # ------------------------------------------------------------------ #
    def auto_select(self,
                    llm,
                    context_desc: str
                    ):
        """
        Use the agent's LLM to choose or create a config profile
        given a textual description of current scenario.
        """
        choices = "\n".join(self._data["profiles"].keys())
        prompt = (
            "You are an autonomous agent that can adjust its memory parameters.\n"
            f"Existing profiles:\n{choices}\n"
            "Based on the following scenario, choose the best profile name "
            "or propose a new profile with modified parameters "
            "(output JSON: {\"choose\":\"name\"} or {\"new\":\"name\", \"cfg\":{...}}):\n"
            f"{context_desc}"
        )
        try:
            decision = json.loads(llm.predict(prompt))
        except Exception:
            return  # fail-safe

        if isinstance(decision, dict):
            if ("choose" in decision
                    and decision["choose"] in self._data["profiles"]):
                self.switch(decision["choose"])
            elif ("new" in decision
                  and "cfg" in decision):
                self.add_profile(decision["new"], decision["cfg"])


# ========== Semantic memory: Embedding + Faiss + SQLite ==========
class SemanticMemory:
    """Faiss vector store with SQLite persistence."""

    def __init__(self,
                 model_name: str,
                 db_path: str):
        self.model = SentenceTransformer(model_name)
        self.db_path = db_path
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)
        self.meta: List[Dict[str, Any]] = []

        if os.path.isfile(db_path):
            self._load_db()

    def _embed(self,
               text: str,
               ) -> np.ndarray:
        """
        Generate normalized sentence embedding.
        """
        return self.model.encode([text], normalize_embeddings=True)

    # -------- write --------
    def add(self,
            text: str,
            meta: Dict[str, Any]
            ) -> None:
        vec = self._embed(text)
        self.index.add(vec)
        self.meta.append({"text": text, **meta})

    # -------- retrieve --------
    def query(self,
              query: str,
              k: int = 3
              ) -> List[Dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        vec = self._embed(query)
        D, I = self.index.search(vec, k)
        return [
            {"text": self.meta[i]["text"], "score": float(D[0][rank])}
            for rank, i in enumerate(I[0][:k]) if i < len(self.meta)
        ]

    # -------- persistence --------
    def flush(self):
        self._save_db()

    def _save_db(self):
        """
        Save embeddings and metadata to SQLite.
        """
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS embeddings"
            "(id INTEGER PRIMARY KEY, text TEXT, meta TEXT, vec BLOB)"
        )
        cur.execute("DELETE FROM embeddings")
        for m, vec in zip(self.meta,
                          self.index.reconstruct_n(0, self.index.ntotal)):
            meta_json = json.dumps(m, ensure_ascii=False)
            cur.execute(
                "INSERT INTO embeddings (text, meta, vec) VALUES (?, ?, ?)",
                (m["text"], meta_json, vec.astype(np.float32).tobytes())
            )
        conn.commit()
        conn.close()

    def _load_db(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute("SELECT text, meta, vec FROM embeddings")
        rows = cur.fetchall()

        if not rows:
            conn.close();
            return
        dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(dim)
        for text, meta, vec_bytes in rows:
            vec = np.frombuffer(vec_bytes, dtype=np.float32).reshape(1, -1)
            self.index.add(vec)
            self.meta.append(json.loads(meta))
        conn.close()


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
                 index_name="observation-index",
                 ) -> None:
        self.driver = GraphDatabase.driver(NEO4J_URI,
                                           auth=(NEO4J_USER,
                                                 NEO4J_PASSWORD))
        self.index_name = index_name
        self.embedder = OpenAIEmbeddings(model="text-embedding-3-large")
        self._ensure_vector_index()

        self.retriever = VectorRetriever(
            self.driver,
            self.index_name,
            self.embedder,
            return_properties=["text", "context", "ts"],
        )
        self.llm = OpenAILLM(model_name="gpt-4o",
                             model_params={"temperature": 0})
        self.rag = GraphRAG(retriever=self.retriever,
                            llm=self.llm)

    def add(self,
            context: str,
            observation: str
            ) -> int:
        with self.driver.session() as s:
            node_id = s.run(
                """
                MERGE (c:Context {name: $ctx})
                CREATE (o:Observation {
                    text: $obs,
                    ts: $ts,
                    context: $ctx          // Facilitates filter queries
                })
                MERGE (c)-[:RELATED]->(o)
                RETURN elementId(o) AS oid
                """,
                ctx=context,
                obs=observation,
                ts=datetime.utcnow().isoformat(),
            ).single()["oid"]
        # Update embedding for new node (handled by GraphRAG)
        vector: List[float] = self.embedder.embed_query(observation)
        upsert_vectors(
            self.driver,
            ids=[node_id],
            embeddings=[vector],
            embedding_property="embedding",
            entity_type=EntityType.NODE,
        )
        return node_id

    def query(self,
              query: str,
              context: str = "",
              k: int = 5
              ) -> Dict[str, object]:
        """Run semantic RAG query and return answer and source paths."""
        retriever_cfg: Dict[str, object] = {"top_k": k}
        if context:
            retriever_cfg["filters"] = {"context": context}

        result = self.rag.search(
            query_text=query,
            retriever_config=retriever_cfg,
            return_context=True,
        )
        return {
            "answer": result.answer,
            "context_chunks": [item.content for item in result.context],
        }

    def close(self):
        self.driver.close()

    # ------------------------------------------------------------------ #
    #                       Internal helpers
    # ------------------------------------------------------------------ #
    def _ensure_vector_index(self) -> None:
        """
        Create the Observation vector index if it does not yet exist.
        """
        dim = len(self.embedder.embed_query("dimension probe"))
        exists = retrieve_vector_index_info(
            self.driver,
            self.index_name,
            label_or_type="Observation",
            embedding_property="embedding",
        )
        if not exists:
            # index absent → create it
            create_vector_index(
                self.driver,
                name=self.index_name,
                label="Observation",
                embedding_property="embedding",
                dimensions=dim,
                similarity_fn="cosine",
                fail_if_exists=False,
            )


# ========== Procedural Memory (json) ==========
class ProceduralMemory:
    """
    Very lightweight store for tool / program calls (procedural knowledge).
    """

    def __init__(self, json_path: str):
        self.json_path = json_path
        self.records: List[Dict[str, Any]] = []
        self._load()

    # ------------------------------------------------------------------ #
    #                       core ops
    # ------------------------------------------------------------------ #
    def add(self, record: Dict[str, Any]) -> None:
        """
        record should at minimum contain:
            { "tool": str, "args": {...}, "ts": float, "result": Any }
        """
        self.records.append(record)

    def query(self, keyword: str, k: int = 5) -> List[Dict[str, Any]]:
        keyword_lower = keyword.lower()
        hits = [
            r for r in self.records
            if keyword_lower in json.dumps(r, ensure_ascii=False).lower()
        ]
        return hits[:k]

    # ------------------------------------------------------------------ #
    #                       persistence
    # ------------------------------------------------------------------ #
    def save(self) -> None:
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)

    def _load(self) -> None:
        if os.path.isfile(self.json_path):
            with open(self.json_path, "r", encoding="utf-8") as f:
                self.records = json.load(f)


# ========== Memory Items ==========
class MemoryItem:
    def __init__(
            self,
            mtype: str,
            content: str,
            meta: Dict[str, Any],
            layer: str,
            lambdas: Tuple[float, float, float],
            mus: Tuple[float, float, float],
            ts_acq: Optional[float] = None,
            access: int = 0,
    ):
        self.mtype = mtype
        self.content = content
        self.meta = meta
        self.layer = layer
        self.lambdas = lambdas
        self.mus = mus
        self.ts_acq = ts_acq or time.time()
        self.access = access

    # ------------------------------------------------------------------ #
    #                       scoring
    # ------------------------------------------------------------------ #
    def forget_score(self) -> float:
        lambda1, lambda2, lambda3 = self.lambdas
        age = time.time() - self.ts_acq
        freq = self.access + 1
        redundancy = self.meta.get("redundancy", 0.0)
        return lambda1 * math.log1p(age) + lambda2 / freq + lambda3 * redundancy

    def retain_score(self,
                     relevance: float = 1.0
                     ) -> float:
        mu1, mu2, mu3 = self.mus
        scarcity = self.meta.get("scarcity", 1.0)
        transfer = self.meta.get("transfer", 1.0)
        return mu1 * relevance + mu2 * scarcity + mu3 * transfer

    # ------------------------------------------------------------------ #
    #                       serialization
    # ------------------------------------------------------------------ #
    def to_json(self) -> Dict[str, Any]:
        return {
            "mtype": self.mtype,
            "content": self.content,
            "meta": self.meta,
            "layer": self.layer,
            "ts_acq": self.ts_acq,
            "access": self.access,
        }

    @staticmethod
    def from_json(data: Dict[str, Any],
                  lambdas,
                  mus
                  ) -> "MemoryItem":
        return MemoryItem(
            data["mtype"],
            data["content"],
            data.get("meta", {}),
            data["layer"],
            tuple(lambdas),
            tuple(mus),
            ts_acq=data.get("ts_acq"),
            access=data.get("access", 0),
        )

# ===================================================================
# Langchain-based memory module
# ===================================================================
class LangMemoryModule:
    """Hierarchical memory system (SM / STM / LTM)."""

    def __init__(self, cfg_mgr: ConfigManager, persist_path: Optional[str] = None):
        # ----- configuration -------------------------------------------------
        self.cfg_mgr = cfg_mgr
        self.cfg = cfg_mgr.get_active()
        self.lambdas = tuple(self.cfg["lambda"])
        self.mus = tuple(self.cfg["mu"])
        self.forget_thr = self.cfg["forget_threshold"]

        # ---- LangChain conversational memories (SM / STM) ----
        self.sm_lang = ConversationBufferWindowMemory(
            k=self.cfg["max_sm"],
            return_messages=False,
            memory_key="history_sm",
            input_key="input",
            output_key="output",
        )
        self.stm_lang = ConversationSummaryBufferMemory(
            llm=ChatOpenAI(model_name=self.cfg["summary_model"], temperature=0),
            max_token_limit=self.cfg["stm_token_limit"],
            memory_key="history",
            return_messages=False,
        )

        # ---- STM deque retained for gating logic ----
        self.stm: deque[MemoryItem] = deque(maxlen=self.cfg["max_stm"])

        # ---- LTM stores ----
        self.semantic = SemanticMemory(self.cfg["vector_model"], self.cfg["embedding_db"])
        self.scenario = ScenarioMemory()
        self.procedure = ProceduralMemory(self.cfg["procedure_db"])

        # persistence
        self.persist_path = persist_path

    # ------------------------------------------------------------------ #
    #                       STM → LTM gated transfer
    # ------------------------------------------------------------------ #
    def _gate_stm(self):
        cand = self.stm.pop()
        if cand.forget_score() >= self.forget_thr:
            self.semantic.add(cand.content, {"mtype": cand.mtype})
        else:
            self.stm.appendleft(cand)

    # ------------------------------------------------------------------ #
    #                       routing to LTM
    # ------------------------------------------------------------------ #
    def _route_event_to_ltm(self, event: Dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "reflection":
            txt = event["payload"]["suggestion"]
            self.semantic.add(txt, {"level": event["payload"]["level"]})
            self.scenario.add(event["payload"]["task_type"], txt)
        elif etype in {"tool_call", TYPE_PROCEDURE}:
            record = {
                "tool": event["tool"],
                "args": event.get("args", {}),
                "result": event.get("result"),
                "ts": event.get("ts", time.time()),
            }
            self.procedure.add(record)
            self.semantic.add(json.dumps(record, ensure_ascii=False), {"mtype": TYPE_PROCEDURE})
        else:
            self.semantic.add(json.dumps(event, ensure_ascii=False), {"mtype": etype or "event"})

    # ------------------------------------------------------------------ #
    #                       public API
    # ------------------------------------------------------------------ #
    def save_dialog_turn(self, user_text: str, assistant_text: str):
        """Helper for typical chat turn (updates SM / STM + LTM)."""
        inputs = {"input": user_text}
        outputs = {"output": assistant_text}
        # update LangChain memories
        self.sm_lang.save_context(inputs, outputs)
        self.stm_lang.save_context(inputs, outputs)
        # also push into STM deque for gating/retention scoring
        item = MemoryItem(
            TYPE_EPISODIC,
            json.dumps({"user": user_text, "assistant": assistant_text}, ensure_ascii=False),
            {"rel": 1.0},
            layer="stm",
            lambdas=self.lambdas,
            mus=self.mus,
        )
        self.stm.appendleft(item)
        if len(self.stm) == self.stm.maxlen:
            self._gate_stm()

    def write_event(self, event: Dict[str, Any]):
        """Generic event writer (non‑dialog)."""
        # Pass interaction events to conversational memories
        if event.get("type") == "interaction":
            inp = {"input": event.get("payload", {}).get("input", "")}
            out = {"output": event.get("payload", {}).get("output", "")}
            self.sm_lang.save_context(inp, out)
            self.stm_lang.save_context(inp, out)
        # Still store in STM deque for scoring / retention
        item = MemoryItem(
            "episodic",
            json.dumps(event, ensure_ascii=False),
            {"rel": 1.0},
            layer="stm",
            lambdas=self.lambdas,
            mus=self.mus,
        )
        self.stm.appendleft(item)
        if len(self.stm) == self.stm.maxlen:
            self._gate_stm()
        # Route to LTM
        self._route_event_to_ltm(event)

    # ------------------------------------------------------------------ #
    #                       retrieval
    # ------------------------------------------------------------------ #
    def retrieve_sm(self) -> str:
        return self.sm_lang.load_memory_variables({}).get("history_sm", "")

    def retrieve_stm(self) -> str:
        return self.stm_lang.load_memory_variables({}).get("history", "")

    def retrieve_semantic(self, query: str, k: int = 3) -> List[str]:
        return [m["text"] for m in self.semantic.query(query, k)]

    def retrieve_scenario(self, query: str, context: str = "", k: int = 3) -> List[str]:
        result = self.scenario.query(query=query, context=context, k=k)
        return result.get("context_chunks", [])

    def retrieve_procedure(self, keyword: str, k: int = 5) -> List[Dict[str, Any]]:
        return self.procedure.query(keyword, k)

    # ------------------------------------------------------------------ #
    #                       state & admin
    # ------------------------------------------------------------------ #
    def get_state(self):
        return {
            "sm_lang_turns": len(self.sm_lang.buffer_as_messages)
            if self.sm_lang.return_messages
            else len(self.sm_lang.buffer.splitlines()),
            "stm_summary_chars": len(getattr(self.stm_lang, "moving_summary_buffer", "")),
            "semantic_vectors": self.semantic.index.ntotal,
            "procedure_records": len(self.procedure.records),
        }

    def reconfigure(self, new_cfg: Dict[str, Any]):
        for k in ["lambda", "mu", "forget_threshold", "max_sm", "stm_token_limit", "summary_model"]:
            if k in new_cfg:
                self.cfg[k] = new_cfg[k]
        self.lambdas = tuple(self.cfg["lambda"])
        self.mus = tuple(self.cfg["mu"])
        self.forget_thr = self.cfg["forget_threshold"]
        # resize STM deque if needed
        self.stm = deque(list(self.stm), maxlen=self.cfg["max_stm"])
        # update SM window size (LangChain class does not allow k update → recreate)
        self.sm_lang = ConversationBufferWindowMemory(
            k=self.cfg["max_sm"],
            return_messages=False,
            memory_key="history_sm",
            input_key="input",
            output_key="output",
        )

    def adjust_param(self, key: str, value: Any):
        self.cfg_mgr.update_param(key, value)
        self.reconfigure(self.cfg_mgr.get_active())

    # ------------------------------------------------------------------ #
    #                       persistence
    # ------------------------------------------------------------------ #
    def close(self):
        self.semantic.flush()
        self.scenario.close()
        self.procedure.save()
        # optional: persist LangChain memories if needed (e.g., to disk)
        # self.sm_lang.clear(); self.stm_lang.clear()

    def save(self):
        self.semantic.flush()
        self.procedure.save()
        if self.persist_path:
            json.dump(
                [it.to_json() for it in list(self.stm)],
                open(self.persist_path, "w", encoding="utf-8"),
                ensure_ascii=False,
            )
