# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

# ========== Third-Party Packages ==========
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain_openai import ChatOpenAI  # type: ignore
except ImportError:  # fallback for a community edition
    from langchain_community.chat_models import ChatOpenAI  # type: ignore

# ========== Internal Application Modules ==========
from .gate_config_manager import GateConfigManager
from .memory_item import MemoryItem
from .memory_filter import MemoryFilter
from .procedural_memory import ProceduralMemory
from .unified_scenario_learning_memory import UnifiedScenarioLearningMemory
from .semantic_memory import SemanticMemory, SemanticMemoryQdrant
from .short_term_memory import ShortTermMemory
from .working_memory import WorkingMemory
from src.agents_modules.profiling import Profile
from config import (
    BASE_DIR,
    LOG_DIR,
)

# ===================================================================
#                   Environment & default constants
# ===================================================================
import logging
logger = logging.getLogger(__name__)

model_cache_path = os.path.abspath(str(BASE_DIR/ "models"))

os.environ["HF_HOME"] = model_cache_path
os.environ["TRANSFORMERS_CACHE"] = model_cache_path
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", cache_folder=model_cache_path)

logger.info("✅ Model loading completed, cache path:", model_cache_path)

# ===================================================================
#                             CLASS: MemoryModule
# ===================================================================
class MemoryModule:
    def __init__(
            self,
            profile: Optional[Profile] = None,
            llm=None,
            use_vectors: bool = False,
            model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        # ~~~~~~ General config ~~~~~~
        self.agent_id = profile.basic.name
        self.profile = profile
        self.llm = llm

        # ~~~~~~ Meta-strategy management ~~~~~~
        self._gate_mgr = GateConfigManager()
        self.current_context = None
        self._hyper = self._gate_mgr.get_active()

        # ~~~~~~ Sub-module ~~~~~~
        self.wm_pool: Dict[str, WorkingMemory] = {}
        self.global_sentence_model = SentenceTransformer(model_name, device="cuda")
        self.global_embedding = HuggingFaceEmbeddings(model_name=model_name)
        self.global_embedding._client = self.global_sentence_model
        self.stm = ShortTermMemory(
            prefix=f"stm:{self.agent_id}",
            use_vectors=use_vectors,
            gate_cfg=self._hyper,
            embedding=self.global_embedding,
        )
        self.init_filter()
        self.semantic = SemanticMemory(embedding=self.global_embedding)
        self.semantic_qdrant = SemanticMemoryQdrant(embedding=self.global_embedding)
        self.procedure = ProceduralMemory(embedding=self.global_embedding)
        self.learning = UnifiedScenarioLearningMemory()

        logger.info("MemoryModule initialized for agent: %s", self.agent_id)

    # ------------------------------------------------------------------ #
    #                      Initialization
    # ------------------------------------------------------------------ #
    def init_filter(self):
        filter_params = self.profile.get_memory_filter_params()
        filter_obj = MemoryFilter(
            quality_threshold=filter_params["quality_threshold"],
            privacy_threshold=filter_params["privacy_threshold"],
            sensitive_keywords=filter_params["privacy_keywords"]
        )
        self.stm.set_filter(filter_obj)

    # ------------------------------------------------------------------ #
    #                      Working Memory & Dialogue
    # ------------------------------------------------------------------ #
    def get_working_memory(self, task_id: str) -> WorkingMemory:
        if task_id not in self.wm_pool:
            self.wm_pool[task_id] = WorkingMemory(
                agent_id=self.agent_id,
                session_id=task_id,
                llm=self.llm,
            )
        return self.wm_pool[task_id]

    def start_task(self, task_id: str) -> WorkingMemory:
        wm = self.get_working_memory(task_id)

        if not any(m.content.startswith("[profile]") for m in wm.history.messages):
            wm.add_profile(self.profile)

        logger.info("[MemoryModule] Working-memory session started: %s", task_id)
        return wm

    def get_working_memory_history(
        self,
        task_id: str,
        last_n: int = 6,
        as_list: bool = False,
    ) -> str | list[str]:
        wm = self.wm_pool.get(task_id)
        if not wm:
            return [] if as_list else ""

        history = wm.get_history()
        if isinstance(history, list):
            slice_ = history[-last_n:]
            if not as_list:
                str_list = []
                for m in slice_:
                    if hasattr(m, "content"):
                        str_list.append(m.content)
                    else:
                        str_list.append(str(m))
                return "\n".join(str_list)
            else:
                return slice_
        else:
            lines = [ln for ln in history.splitlines() if ln.strip()]
            slice_ = lines[-last_n:]
            return slice_ if as_list else "\n".join(slice_)

    def add_dialogue(self, task_id: str, role: str, content: str):
        wm = self.get_working_memory(task_id)
        wm.add_dialogue(role, content)

    def add_scratch(self, task_id: str, content: str):
        wm = self.get_working_memory(task_id)
        wm.add_scratchpad(content)

    def add_perception(self, task_id: str, item: MemoryItem):
        wm = self.get_working_memory(task_id)
        wm.add_perception_dialogue(item)

    def add_profile(self, task_id: str, profile: Profile):
        wm = self.get_working_memory(task_id)
        wm.add_profile(profile)

    def extract_recent_steps_for_fewshot(self, task_id: str, num_steps: int = 3) -> str:
        wm = self.wm_pool.get(task_id)
        if not wm:
            return ""
        scratchpads = wm.get_scratchpad()[-num_steps:]
        history_text = wm.get_history()

        fewshot_block = f"Conversation History:\n{history_text}\n\nScratchpad Steps:\n" + "\n".join(scratchpads)
        return fewshot_block

    def complete_task(self, task_id: str) -> Tuple[List[MemoryItem], str]:
        wm = self.wm_pool.pop(task_id, None)
        snapshots = wm.snapshot() if wm else []
        self.stm.snapshot_records(snapshots)

        if wm:
            wm.clear()

        traj, formatted = self.stm.finalize_task(task_id)
        return traj, formatted

    # ------------------------------------------------------------------ #
    #                          STM
    # ------------------------------------------------------------------ #
    def add_to_stm(self, item: MemoryItem) -> int:
        return self.stm.add(item)

    def add_reflection_to_stm(self, reflection: MemoryItem):
        return self.stm.add_reflection(reflection)

    # ------------------------------------------------------------------ #
    #                          LTM
    # ------------------------------------------------------------------ #
    def add_to_semantic(self, item: MemoryItem, use_qdrant: bool = False):
        if use_qdrant:
            self.semantic_qdrant.add(item)
        else:
            self.semantic.add(item)

    def add_to_procedural(self, meta: Dict[str, Any], steps: List[Dict[str, Any]]) -> str:
        return self.procedure.add_procedure(meta, steps)

    def evolve_procedure(self, base_name: str, meta: Dict[str, Any], steps: List[Dict[str, Any]]) -> str:
        return self.procedure.evolve_procedure(base_name, meta, steps)

    def add_to_learning(self, task_id: str, text: str, scenario_name: str):
        self.learning.add_reflection(task_id, text, scenario_name)

    def add_observation_to_learning(self, item: MemoryItem, scenario_name: str) -> str:
        return self.learning.add_observation(item, scenario_name)

    def add_triple_to_learning(self, text: str, scenario_name: str, observation_id: Optional[str] = None):
        self.learning.add(text, scenario_name, observation_id)

    def drain_reflections(self, max_items: int = 100) -> List[MemoryItem]:
        items = self.stm.gate_to_reflection_pool()
        for itm in items[:max_items]:
            self.add_to_semantic(itm)
            self.add_to_learning(itm.task_id, itm.content, itm.context or "default")
        logger.info(f"Drained and routed {len(items[:max_items])} items to LTM.")
        return items[:max_items]

    # ------------------------------------------------------------------ #
    #                            Query Interfaces
    # ------------------------------------------------------------------ #
    def query_semantic(self, query: str, top_k: int = 3) -> List[str]:
        return [m["text"] for m in self.semantic.query(query, k=top_k)]

    def query_semantic_qdrant(self, query: str, top_k: int = 3) -> List[str]:
        return [m["text"] for m in self.semantic_qdrant.query(query, k=top_k)]

    def query_procedure(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        return self.procedure.query_procedure_semantic(query, top_k)

    def query_scenario_learning(self, hint: str, k: int = 3) -> Dict:
        return self.learning.query(hint, k)

    def retrieve_similar_observations(self, query: str, k: int = 3) -> List[Dict]:
        return self.learning.retrieve_similar_observations(query, k)

    def recommend_next_procedures(self, current_proc_name: str, top_k: int = 3) -> List[str]:
        return self.procedure.recommend_next_procedures(current_proc_name, top_k)

    # ------------------------------------------------------------------ #
    #                           Config & Lifecycle
    # ------------------------------------------------------------------ #
    def adjust_by_context(self, llm, context_desc: str, context_label: str):
        self._gate_mgr.auto_select(llm, context_desc)
        self._hyper = self._gate_mgr.get_active()
        self.stm.cfg = self._hyper
        self.current_context = context_label
        logger.info(f"[Memory] Context ← {context_label}, Hyper-params updated: {self._hyper}")

    def select_profile(self, scenario_name: str):
        self._gate_mgr.select_or_create_by_scenario(scenario_name)
        self._hyper = self._gate_mgr.get_active()
        self.stm.cfg = self._hyper
        logger.info(f"[MemoryModule] Auto-selected and updated hyper-parameters: {self._hyper}")

    def tune_hyper_params(self, lambda_vals=None, mu_vals=None, forget_thr=None):
        if lambda_vals:
            self._gate_mgr.update_param("lambda", list(lambda_vals))
        if mu_vals:
            self._gate_mgr.update_param("mu", list(mu_vals))
        if forget_thr is not None:
            self._gate_mgr.update_param("forget_threshold", forget_thr)

        self._hyper = self._gate_mgr.get_active()
        self.stm.cfg = self._hyper

    def save_all(self):
        self.semantic.flush()
        self.semantic_qdrant.flush()
        self.procedure.close()
        self.learning.close()
        logger.info("[MemoryModule] Saved all submodules.")

    def shutdown(self):
        self.save_all()
        self.stm.stop()
        for wm in self.wm_pool.values():
            wm.clear()
        logger.info("[MemoryModule] Shutdown complete for all modules.")
