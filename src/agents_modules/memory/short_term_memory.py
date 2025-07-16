"""
@File: short_term_memory.py
@Author: 10045
@Date: 2025/6/17
@Description: Brief description of this module's purpose.
"""
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import threading
import json, time, os
from typing import Dict, List, Any, Tuple, Optional

# ========== Third-Party Packages ==========
import logging
import redis
import faiss
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from sentence_transformers import SentenceTransformer

# ========== Internal Application Modules ==========
from .memory_filter import MemoryFilter
from .memory_item import MemoryItem
from src.agents_modules.reflection_pool import ReflectionPool
from config import (
    SHORT_TERM_MEMORY_DEFAULT_CFG,
    MEMORY_GATE_DEFAULT_CFG,
    ENV,
)

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
REDIS_URL=ENV["REDIS_URL"]

logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: ShortTermMemory
# ===================================================================
class ShortTermMemory:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        *,
        prefix: str = "stm",
        use_vectors: bool = False,
        ttl_seconds: int = SHORT_TERM_MEMORY_DEFAULT_CFG["stm_ttl"],
        gate_cfg: dict = None,
        embedding=None
    ):
        """
        Initialize ShortTermMemory instance
        """
        # ~~~~~~ Parameter initialization ~~~~~~
        self.prefix, self.ttl = prefix, ttl_seconds
        self.id_counter_key = f"{prefix}:ctr"
        self.use_vectors = use_vectors

        # ~~~~~~ Redis connection ~~~~~~
        self.redis_url = REDIS_URL
        self.r = redis.from_url(self.redis_url, decode_responses=True)

        # ~~~~~~ Memory item parameters ~~~~~~
        self.gate_cfg = gate_cfg or MEMORY_GATE_DEFAULT_CFG
        self.max_items = SHORT_TERM_MEMORY_DEFAULT_CFG["max_stm"]
        self.lambdas = (self.gate_cfg["lambda"][0],
                        self.gate_cfg["lambda"][1],
                        self.gate_cfg["lambda"][2],
                        self.gate_cfg["lambda"][3]
                        )
        self.mus = (self.gate_cfg["mu"][0],
                    self.gate_cfg["mu"][1],
                    self.gate_cfg["mu"][2],
                    self.gate_cfg["mu"][3])
        self.forget_thr = self.gate_cfg["forget_threshold"]

        # ~~~~~~ Embedding model & vector index ~~~~~~
        if self.use_vectors:
            if embedding is not None:
                self.embedding_model = embedding
                logger.info("[STM] Using externally provided embedding model for STM.")
            else:
                self.embed_model = SHORT_TERM_MEMORY_DEFAULT_CFG["vector_model"]
                self.sent_model = SentenceTransformer(self.embed_model)
                self.embedding_model = HuggingFaceEmbeddings(model_name=self.embed_model)
                self.embedding_model._client = self.sent_model
                logger.info(f"[STM] Initialized default embedding model: {self.embed_model}")

            self.index = self._init_index()
            logger.info(f"[STM] Vector index initialized with model: {getattr(self, 'embed_model', 'external')}")
        else:
            self.index = None
            logger.info("[STM] Vector index not used.")

        # ~~~~~~ MAS Reflection Pool ~~~~~~
        self.internal_reflections: List[MemoryItem] = []
        logger.info(
            f"[STM] ShortTermMemory initialized with prefix={self.prefix}, ttl={self.ttl}, use_vectors={self.use_vectors}")

        # ~~~~~~ Thread control ~~~~~~
        self.running = True
        self.background_interval = SHORT_TERM_MEMORY_DEFAULT_CFG["background_interval"]
        self.thread = threading.Thread(target=self._reflection_loop, daemon=True)
        self.thread.start()
        logger.info("[STM] STM initialization completed, background thread started")

    # ------------------------------------------------------------------ #
    #                       Add Memory(Input: MemoryItem)
    # ------------------------------------------------------------------ #
    def add(self,
            item: MemoryItem,
            ) -> int:
        item.lambdas = self.lambdas
        item.mus = self.mus

        idx = self._next_id()
        self.r.set(self._key(idx),
                   json.dumps(item.to_json(), ensure_ascii=False),
                   ex=self.ttl)

        if self.use_vectors and self.index is not None:
            self.index.add_texts([item.content], metadatas=[item.meta])
            logger.debug("[STM] Added to vector index: id=%d", idx)

        logger.info("[STM] Added new memory item: id=%d, task_id=%s, type=%s, preview=%s", idx, item.task_id, item.type,
                    item.content[:50])
        return idx

    def add_reflection(
            self,
            reflection: MemoryItem
    ):
        self.internal_reflections.append(reflection)
        logger.info("[STM] Added internal reflection: preview=%s", reflection.content[:50])

    def _next_id(self) -> int:
        """Increment and return the new memory ID"""
        return int(self.r.incr(self.id_counter_key))

    # ------------------------------------------------------------------ #
    #                       Retrieve Memory
    # ------------------------------------------------------------------ #
    def query(self,
              query: str,
              k: int = 3
              ) -> List[Dict[str, Any]]:
        """
        Perform a similarity query in the STM vector index
        """
        if not (self.use_vectors and self.index):
            return []
        docs_and_scores = self.index.similarity_search_with_score(query, k=k)
        logger.info(f"[STM] Performed vector query: query='{query}', top_k={k}")
        return [{"text": d.page_content,
                 "meta": d.metadata,
                 "score": score}
                for d, score in docs_and_scores]

    # ------------------------------------------------------------------ #
    #                       Generate snapshot for specific task
    # ------------------------------------------------------------------ #
    def snapshot_records(self, snapshots: List[MemoryItem]):
        for item in snapshots:
            self.add(item)

    def finalize_task(self,
                      task_id: str
                      ) -> Tuple[List[MemoryItem], str]:
        """
        Collect and return the traces of the specified task_id,
        sorted by time, for use by LLM
        """
        # ~~~~~~ Extracting trajectories of the same task ~~~~~~
        traj: List[MemoryItem] = []
        for key in self._scan_valid_keys():
            raw = self.r.get(key)
            if raw is None:
                continue
            itm = MemoryItem.from_json(json.loads(raw))
            if itm.task_id == task_id:
                traj.append(itm)
                self.r.delete(key)
                logger.info(f"[STM] Deleted key: {key}")

        # ~~~~~~ Sort by timestamp ~~~~~~
        traj.sort(key=lambda i: i.ts)

        # ~~~~~~ Convert trace to LLM-friendly prompt ~~~~~~
        formatted_traj = self._format_traj_as_prompt(traj)
        logger.info(f"[STM] Finalized task {task_id}: {len(traj)} items.")
        return traj, formatted_traj

    @staticmethod
    def _format_traj_as_prompt(traj_items: List[MemoryItem]) -> str:
        """Convert trace List[Dict] to LLM-friendly prompt"""
        if not traj_items:
            return "No trajectory found."

        prompt_lines = ["# Task Trajectory\n"]
        for i, item in enumerate(traj_items, start=1):
            ts_readable = time.strftime("%Y-%m-%d %H:%M:%S",
                                        time.localtime(item.ts))
            prompt_lines.append(f"## Step {i} - {ts_readable}\n{item.content}\n")

        return "\n".join(prompt_lines)

    # ------------------------------------------------------------------ #
    #                       Updater
    # ------------------------------------------------------------------ #
    def update_access(self, idx: int) -> None:
        """
        Update the access count of the memory item with the specified ID
        and recalculate the forget/keep score
        """
        key = self._key(idx)
        raw = self.r.get(key)
        if not raw:
            logger.warning(f"[STM] update_access: key not found: {key}")
            return
        doc = json.loads(raw)
        itm = MemoryItem.from_json(doc)
        itm.access += 1
        itm.update_item_scores()
        self.r.set(
            self._key(idx),
            json.dumps(itm.to_json(), ensure_ascii=False),
            ex=self.ttl
        )
        logger.info(f"[STM] Updated access for id={idx}: access={itm.access}")

    def forget(self):
        """
        Clear memory items with forgotten score above a threshold
        """
        forgotten = 0
        for k in self._scan_valid_keys():
            raw = self.r.get(k)
            if raw is None:
                continue
            itm = MemoryItem.from_json(json.loads(raw))
            current_score = itm.compute_forget_score()
            if current_score >= self.forget_thr:
                self.r.delete(k)
                logger.info(f"Deleted key: {k}")
                forgotten += 1
        logger.info(f"[STM] Forgotten {forgotten} items (threshold={self.forget_thr}).")

    def gate_to_reflection_pool(self)  -> List[MemoryItem]:
        """
        Filter memory items in STM according to conditions
        and migrate them to the reflection pool
        """
        pushed: List[MemoryItem] = []
        for key in self._scan_valid_keys():
            raw = self.r.get(key)
            if not raw: continue
            itm = MemoryItem.from_json(json.loads(raw))
            itm.update_item_scores()
            logger.info(
                f"[STM] check item: "
                f"quality={itm.quality_score:.3f}  "
                f"privacy={itm.privacy_score:.3f}"
                f"value={itm.value_score}"
            )
            if self.filter_obj and self.filter_obj.filter(itm):
                pushed.append(itm)
                self.r.delete(key)
                logger.info("[STM] Migrated item to reflection pool: key=%s", key)
        logger.info(f"[STM] Migrated {len(pushed)} items to reflection pool.")

        return pushed

    def _reflection_loop(self):
        while self.running:
            try:
                self._decay_memory()
                self._process_valuable_items()
                time.sleep(self.background_interval)
            except Exception as e:
                logger.warning(f"[STM] ⚠️ STM background loop exception: {e}")

    def _decay_memory(self):
        # internal_reflections
        for ref in self.internal_reflections:
            ref.update_item_scores()

        # Main STM
        for key in self._scan_valid_keys():
            raw = self.r.get(key)
            if not raw:
                continue
            itm = MemoryItem.from_json(json.loads(raw))
            itm.update_item_scores()
            self.r.set(
                key,
                json.dumps(itm.to_json(), ensure_ascii=False),
                ex=self.ttl
            )

        logger.debug("[STM] ✅ STM all memory items have completed decay update")

    def _process_valuable_items(self, pool: Optional[ReflectionPool] = None):
        if pool is None:
            pool = ReflectionPool.get_global_instance()

        # Handling internal_reflections
        for ref in list(self.internal_reflections):
            score = ref.retain_score
            logger.debug("[STM] Processing internal reflection score=%.3f", score)

            if score >= 0.85:
                # Upload to shared pool
                pool.add(level="shared", content=ref.content, meta=ref.meta)
                logger.info(f"[STM] ✅ Internal uploaded to the shared pool: {ref.content[:50]}...")
                self.internal_reflections.remove(ref)
            elif 0.7 <= score < 0.85:
                logger.info(f"[STM] 🟡 Internal is kept in STM, awaiting further evolution: {ref.content[:50]}...")
            else:
                logger.info(f"[STM] ⚠️ Internal projects have low scores and may be forgotten:{ref.content[:50]}...")

        # Processing items in the main STM
        for key in self._scan_valid_keys():
            raw = self.r.get(key)
            if not raw:
                continue
            itm = MemoryItem.from_json(json.loads(raw))
            score = itm.retain_score
            logger.debug("[STM] Processing STM item key=%s score=%.3f", key, score)

            if score >= 0.85:
                pool.add(level="shared", content=itm.content, meta=itm.meta)
                itm.meta["shared"] = True
                self.r.set(key, json.dumps(itm.to_json(), ensure_ascii=False), ex=self.ttl)
                logger.info(f"[STM] ✅ STM project uploaded to the shared pool: {itm.content[:50]}...")
            elif 0.7 <= score < 0.85:
                logger.info(f"[STM] 🟡 STM project continues to be retained: {itm.content[:50]}...")
            else:
                logger.info(f"[STM] ⚠️ STM projects are marked with low scores and may be considered for cleaning in the future: {itm.content[:50]}...")

    # ------------------------------------------------------------------ #
    #                       Persistence and recovery
    # ------------------------------------------------------------------ #
    def flush(self):
        """Save temporary vector index to disk"""
        if self.use_vectors and self.index is not None:
            path =  f"{SHORT_TERM_MEMORY_DEFAULT_CFG['stm_db']}"
            self.index.save_local(path)
            logger.info(f"[STM] Flushed index to: {path}")
        pass

    def save_index(self):
        """Save vector index to the specified path"""
        path = f"{SHORT_TERM_MEMORY_DEFAULT_CFG['stm_db']}"
        if self.use_vectors:
            self.index.save_local(path)
            logger.info(f"[STM] Saved index to: {path}")

    def load_index(self):
        """Load vector index from the specified path"""
        path = f"{SHORT_TERM_MEMORY_DEFAULT_CFG['stm_db']}"
        if self.use_vectors:
            self.index = FAISS.load_local(
                path,
                embeddings=self.embedding_model,
                allow_dangerous_deserialization=True
            )
            logger.info(f"[STM] Loaded index from: {path}")

    def stop(self):
        self.running = False
        self.thread.join()
        logger.info("[STM] ✅ STM background thread has been closed gracefully")

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    def set_filter(self, filter_obj: MemoryFilter):
        self.filter_obj = filter_obj

    def _scan_valid_keys(self):
        """Traverse valid keys in STM (skip counter keys)"""
        for k in list(self.r.scan_iter(f"{self.prefix}:*")):
            if k == self.id_counter_key:
                continue
            yield k

    def _init_index(self) -> FAISS:
        if hasattr(self, 'sent_model') and self.sent_model is not None:
            dim = self.sent_model.get_sentence_embedding_dimension()
        else:
            probe = self.embedding_model.embed_query("probe")
            dim = len(probe)
        logger.info(f"[STM] Initializing FAISS index with dimension: {dim}")
        return FAISS(
            embedding_function=self.embedding_model,
            index=faiss.IndexFlatIP(dim),
            docstore=InMemoryDocstore({}),
            index_to_docstore_id={},
        )

    def _key(self, idx: int) -> str:
        """Generate Redis storage key"""
        return f"{self.prefix}:{idx}"
