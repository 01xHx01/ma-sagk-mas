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
import json, time, os
from typing import Dict, List, Any, Callable, Tuple, Optional

# ========== Third-Party Packages ==========
import logging
import redis
import faiss
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from sentence_transformers import SentenceTransformer

# ========== Internal Application Modules ==========
from config import (
    SHORT_TERM_MEMORY_DEFAULT_CFG,
    MEMORY_GATE_DEFAULT_CFG,
    ENV,
    LOG_DIR,
)
from .memory_item import MemoryItem
from .memory_filter import MemoryFilter

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
REDIS_URL=ENV["REDIS_URL"]

os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "short_term_memory.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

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
        reflection_queue: str = "mas:shared_reflection",
        cfg: dict = MEMORY_GATE_DEFAULT_CFG,
        memory_filter: Optional[MemoryFilter] = None,
    ):
        """
        Initialize ShortTermMemory instance
        """
        self.memory_filter = memory_filter
        # ~~~~~~ Redis connection ~~~~~~
        self.redis_url = REDIS_URL
        self.r = redis.from_url(self.redis_url, decode_responses=True)

        # ~~~~~~ Parameter initialization ~~~~~~
        self.prefix, self.ttl = prefix, ttl_seconds
        self.id_counter_key = f"{prefix}:ctr"
        self.use_vectors = use_vectors

        # ~~~~~~ Memory item parameters ~~~~~~
        self.cfg = cfg
        self.max_items = SHORT_TERM_MEMORY_DEFAULT_CFG["max_stm"]
        self.lambdas = (self.cfg["lambda"][0],
                        self.cfg["lambda"][1],
                        self.cfg["lambda"][2])
        self.mus = (self.cfg["mu"][0],
                    self.cfg["mu"][1],
                    self.cfg["mu"][2])
        self.forget_thr = self.cfg["forget_threshold"]

        # ~~~~~~ Embedding model & vector index ~~~~~~
        if use_vectors:
            self.embed_model = SHORT_TERM_MEMORY_DEFAULT_CFG["vector_model"]
            self.sent_model = SentenceTransformer(self.embed_model)
            self.embedding_model = HuggingFaceEmbeddings(model_name=self.embed_model)
            self.index = self._init_index()
            logger.info(f"Vector index initialized with model: {self.embed_model}")
        else:
            self.index = None
            logger.info("Vector index not used.")

        # ~~~~~~ MAS Reflection Queue ~~~~~~
        self.reflection_queue = reflection_queue
        logger.info(
            f"ShortTermMemory initialized with prefix={self.prefix}, ttl={self.ttl}, use_vectors={self.use_vectors}")

    # ------------------------------------------------------------------ #
    #                       Add Memory(Input: EventRecord)
    # ------------------------------------------------------------------ #
    def add(self,
            item: MemoryItem,
            ) -> int:
        """Add new memory item to STM"""
        item.lambdas = self.lambdas
        item.mus = self.mus

        idx = self._next_id()
        self.r.set(self._key(idx),
                   json.dumps(item.to_json(), ensure_ascii=False),
                   ex=self.ttl)

        if self.use_vectors and self.index is not None:
            self.index.add_texts([item.content], metadatas=[item.meta])
        logger.info(f"Added new memory item: id={idx}, task_id={item.task_id}, type={item.type}")
        return idx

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
        docs = self.index.similarity_search(query, k=k)
        logger.info(f"Performed vector query: query='{query}', top_k={k}")
        return [{"text": d.page_content,
                 "meta": d.metadata,
                 "score": 1.0} for d in docs]

    # ------------------------------------------------------------------ #
    #                       Generate snapshot for specific task
    # ------------------------------------------------------------------ #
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
            if itm.meta.get("task_id") == task_id:
                traj.append(itm)
                self.r.delete(key)
                logger.info(f"Deleted key: {key}")

        # ~~~~~~ Sort by timestamp ~~~~~~
        traj.sort(key=lambda i: i.ts)

        # ~~~~~~ Convert trace to LLM-friendly prompt ~~~~~~
        formatted_traj = self._format_traj_as_prompt(traj)
        logger.info(f"Finalized task {task_id}: {len(traj)} items.")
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
            logger.warning(f"update_access: key not found: {key}")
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
        logger.info(f"Updated access for id={idx}: access={itm.access}")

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
        logger.info(f"Forgotten {forgotten} items (threshold={self.forget_thr}).")

    def gate_to_reflection_pool(self,
                                cond: Callable[[MemoryItem], bool]
                                )  -> List[MemoryItem]:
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
                f"check item: retain={itm.retain_score:.3f}  "
                f"forget={itm.forget_score:.3f}  cond={cond(itm)}"
            )
            if cond(itm):
                pushed.append(itm)
                self.r.delete(key)
        logger.info(f"Migrated {len(pushed)} items to reflection pool.")

        return pushed

    # ------------------------------------------------------------------ #
    #                       Persistence and recovery
    # ------------------------------------------------------------------ #
    def flush(self):
        """Save temporary vector index to disk"""
        if self.use_vectors and self.index is not None:
            path =  f"{SHORT_TERM_MEMORY_DEFAULT_CFG['stm_db']}"
            self.index.save_local(path)
            logger.info(f"Flushed index to: {path}")
        pass

    def save_index(self):
        """Save vector index to the specified path"""
        path = f"{SHORT_TERM_MEMORY_DEFAULT_CFG['stm_db']}"
        if self.use_vectors:
            self.index.save_local(path)
            logger.info(f"Saved index to: {path}")

    def load_index(self):
        """Load vector index from the specified path"""
        path = f"{SHORT_TERM_MEMORY_DEFAULT_CFG['stm_db']}"
        if self.use_vectors:
            self.index = FAISS.load_local(
                path,
                embeddings=self.embedding_model,
                allow_dangerous_deserialization=True
            )
            logger.info(f"Loaded index from: {path}")

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    def _scan_valid_keys(self):
        """Traverse valid keys in STM (skip counter keys)"""
        for k in list(self.r.scan_iter(f"{self.prefix}:*")):
            if k == self.id_counter_key:
                continue
            yield k

    def _init_index(self) -> FAISS:
        """Initialize FAISS vector index"""
        dim = self.sent_model.get_sentence_embedding_dimension()
        logger.info(f"Initializing FAISS index with dimension: {dim}")
        return FAISS(
            embedding_function=self.embedding_model,
            index=faiss.IndexFlatIP(dim),
            docstore=InMemoryDocstore({}),
            index_to_docstore_id={},
        )

    def _key(self, idx: int) -> str:
        """Generate Redis storage key"""
        return f"{self.prefix}:{idx}"
