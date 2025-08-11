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
from .memory_filter import MemoryFilter
from .procedural_memory import ProceduralMemory
from .unified_scenario_learning_memory import UnifiedScenarioLearningMemory
from .semantic_memory import SemanticMemory, SemanticMemoryQdrant
from .short_term_memory import ShortTermMemory
from .working_memory import WorkingMemory
from src.schemas.memory_item import MemoryItem
from src.schemas.learning_schema import FewShotExample
from src.agents_modules.profiling import Profile
from config import (
    BASE_DIR,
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

logger.info("[MemoryModule] Model loading completed, cache path:", model_cache_path)

# ===================================================================
#                             CLASS: MemoryModule
# ===================================================================
class MemoryModule:
    def __init__(
            self,
            profile: Optional[Profile] = None,
            llm=None,
            use_vectors: bool = False,
            namespace: str = "",
            model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.ns = namespace.lower().strip() + "_" if namespace else ""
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

        logger.info("[MemoryModule] Initialized for agent: %s", self.agent_id)

    def _pref(self, raw: str) -> str:
        return f"{self.ns}{raw}"

    # ------------------------------------------------------------------ #
    #                      Initialization
    # ------------------------------------------------------------------ #
    def init_filter(self):
        filter_params = self.profile.get_memory_filter_params()
        logger.debug("[MemoryModule] Initializing memory filter with params: %s", filter_params)
        filter_obj = MemoryFilter(
            quality_threshold=filter_params["quality_threshold"],
            privacy_threshold=filter_params["privacy_threshold"],
            sensitive_keywords=filter_params["privacy_keywords"]
        )
        logger.info("[MemoryModule] Memory filter initialized.")

    # ------------------------------------------------------------------ #
    #                      Working Memory & Dialogue
    # ------------------------------------------------------------------ #
    def get_working_memory(self, task_id: str) -> WorkingMemory:
        if task_id not in self.wm_pool:
            logger.debug("[MemoryModule] Creating new WorkingMemory for task: %s", task_id)
            self.wm_pool[task_id] = WorkingMemory(
                agent_id=self.agent_id,
                session_id=task_id,
                llm=self.llm,
            )
        else:
            logger.debug("[MemoryModule] Retrieved existing WorkingMemory for task: %s", task_id)
        return self.wm_pool[task_id]

    def start_task(self, task_id: str) -> WorkingMemory:
        wm = self.get_working_memory(task_id)

        if not any(m.content.startswith("[profile]") for m in wm.history.messages):
            wm.add_profile(self.profile)
            logger.debug("[MemoryModule] Added profile to WorkingMemory for task: %s", task_id)

        logger.info("[MemoryModule] Task started: %s", task_id)
        return wm

    def get_working_memory_history(
        self,
        task_id: str,
        last_n: int = 6,
        as_list: bool = False,
    ) -> str | list[str]:
        wm = self.wm_pool.get(task_id)
        if not wm:
            logger.warning("[MemoryModule] Requested history for non-existent task: %s", task_id)
            return [] if as_list else ""

        logger.debug("[MemoryModule] Fetching last %d entries of history for task: %s", last_n, task_id)
        history = wm.get_history()
        if isinstance(history, list):
            slice_ = history[-last_n:]
            if not as_list:
                str_list = []
                for m in slice_:
                    str_list.append(m.content if hasattr(m, "content") else str(m))
                return "\n".join(str_list)
            else:
                return slice_
        else:
            lines = [ln for ln in history.splitlines() if ln.strip()]
            slice_ = lines[-last_n:]
            return slice_ if as_list else "\n".join(slice_)

    def get_working_memory_history_non_scratchpad(
            self,
            task_id: str,
            last_n: int = 6,
            as_list: bool = False,
    ) -> str | list[str]:
        wm = self.wm_pool.get(task_id)
        if not wm:
            logger.warning("[MemoryModule] Requested history for non-existent task: %s", task_id)
            return [] if as_list else ""

        logger.debug("[MemoryModule] Fetching last %d non-scratchpad entries of history for task: %s", last_n, task_id)

        non_scratchpad_msgs = wm.get_non_scratchpad_messages()
        if not non_scratchpad_msgs:
            logger.warning(
                "[MemoryModule] No non-scratchpad messages found for task: %s. "
                "Returning last %d entries of history instead.",
                task_id, last_n
            )
            return [] if as_list else ""

        slice_ = non_scratchpad_msgs[-last_n:]

        if as_list:
            return slice_
        else:
            return "\n".join(slice_)

    def add_dialogue(
            self,
            task_id: str,
            role: str,
            content: str,
            tags: Optional[List[str]] = None,
            category: Optional[str] = None,
            priority: Optional[str] = None,
    ):
        logger.debug("[MemoryModule] Adding dialogue to task %s: [%s] %s", task_id, role, content)
        wm = self.get_working_memory(task_id)
        wm.add_dialogue(
            role,
            content,
            tags = tags,
            category = category,
            priority = priority,
        )

    def add_scratch(self, task_id: str, content: str):
        logger.debug("[MemoryModule] Adding scratchpad to task %s: %s", task_id, content)
        wm = self.get_working_memory(task_id)
        wm.add_scratchpad(content)

    def add_perception(self, task_id: str, item: MemoryItem):
        logger.debug("[MemoryModule] Adding perception to task %s: %s", task_id, item)
        wm = self.get_working_memory(task_id)
        wm.add_perception_dialogue(item)

    def add_profile(self, task_id: str, profile: Profile):
        logger.debug("[MemoryModule] Adding profile to task %s", task_id)
        wm = self.get_working_memory(task_id)
        wm.add_profile(profile)

    def extract_recent_steps_for_fewshot(self, task_id: str, num_steps: int = 3) -> str:
        logger.debug("[MemoryModule] Extracting few-shot block from task %s (last %d steps)", task_id, num_steps)
        wm = self.wm_pool.get(task_id)
        if not wm:
            logger.warning("[MemoryModule] Cannot extract steps: no WorkingMemory for task %s", task_id)
            return ""
        scratchpads = wm.get_scratchpad()[-num_steps:]
        history_text = wm.get_history()
        return f"Conversation History:\n{history_text}\n\nScratchpad Steps:\n" + "\n".join(scratchpads)

    def complete_task(self, task_id: str) -> Tuple[List[MemoryItem], str]:
        logger.info("[MemoryModule] Completing task: %s", task_id)
        wm = self.wm_pool.pop(task_id, None)
        snapshots = wm.snapshot() if wm else []
        self.stm.snapshot_records(snapshots)
        if wm:
            wm.clear()
            logger.debug("[MemoryModule] Cleared WorkingMemory for task: %s", task_id)
        traj, formatted = self.stm.finalize_task(task_id)
        logger.info("[MemoryModule] Task %s finalized, trajectory size: %d", task_id, len(traj))
        return traj, formatted

    # ------------------------------------------------------------------ #
    #                          STM
    # ------------------------------------------------------------------ #
    def add_to_stm(self, item: MemoryItem) -> int:
        logger.debug("[MemoryModule] Adding item to STM: %s", item)
        return self.stm.add(item)

    def add_fewshot_to_stm(self, example: FewShotExample, task_id: str):
        logger.debug("[MemoryModule] Adding fewshot to STM: %s", example)
        return self.stm.add_fewshot(example, task_id, self.profile)

    def add_reflection_to_stm(self, reflection: MemoryItem):
        logger.debug("[MemoryModule] Adding reflection to STM: %s", reflection)
        return self.stm.add_reflection(reflection)

    # ------------------------------------------------------------------ #
    #                          LTM
    # ------------------------------------------------------------------ #
    def add_to_semantic(self, item: MemoryItem, use_qdrant: bool = False):
        logger.debug("[MemoryModule] Adding item to semantic memory (qdrant=%s): %s", use_qdrant, item)
        if use_qdrant:
            self.semantic_qdrant.add(item)
        else:
            self.semantic.add(item)

    def add_to_procedural(self, ltm_learning_output) -> List[str]:
        logger.debug("[MemoryModule] Adding procedural memory blocks: %d",
                     len(ltm_learning_output.procedural_steps))
        return self.procedure.store_or_evolve_procedure_from_output(ltm_learning_output)

    def evolve_procedure(self, base_name: str, meta: Dict[str, Any], steps: List[Dict[str, Any]]) -> str:
        logger.debug("[MemoryModule] Evolving procedure: base=%s, meta=%s", base_name, meta)
        return self.procedure.evolve_procedure(base_name, meta, steps)

    def add_to_learning(self, task_id: str, text: str, scenario_name: str):
        logger.debug("[MemoryModule] Adding to learning: task=%s, scenario=%s", task_id, scenario_name)
        self.learning.add_reflection(task_id, text, scenario_name)

    def add_observation_to_learning(self, item: MemoryItem, scenario_name: str) -> str:
        logger.debug("[MemoryModule] Adding observation: %s to scenario: %s", item, scenario_name)
        return self.learning.add_observation(item, scenario_name)

    def add_triple_to_learning(self, text: str, scenario_name: str, observation_id: Optional[str] = None):
        logger.debug("[MemoryModule] Adding triple: scenario=%s, text=%s, obs_id=%s", scenario_name, text, observation_id)
        self.learning.add(text, scenario_name, observation_id)

    def drain_short_term_memory(self, max_items: int = 100) -> List[MemoryItem]:
        logger.info("[MemoryModule] Draining reflections, max_items=%d", max_items)
        items = self.stm.gate_to_long_term_memory(k=max_items)
        logger.info("[MemoryModule] Drained and routed %d items to LTM.", len(items[:max_items]))
        return items

    # ------------------------------------------------------------------ #
    #                            Query Interfaces
    # ------------------------------------------------------------------ #
    def query_stm(
            self,
            query: str,
            top_k: int = 3,
            meta_filter: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        logger.info("[MemoryModule] Querying short-term memory: '%s' (top_k=%d)", query, top_k)
        results = self.stm.query(query, k=top_k, meta_filter=meta_filter)
        logger.debug("[MemoryModule] Short-term memory query returned %d results", len(results))
        return [m["text"] for m in results]

    def query_stm_fewshots(
            self,
            query: str,
            task_type: str,
            strategy: Optional[str] = None,
            scenario: Optional[str] = None,
            k: int = 3
    ) -> List[FewShotExample]:
        if not hasattr(self.stm, "query_fewshots"):
            logger.error("[MemoryModule] STM module does not implement query_fewshots.")
            return []

        return self.stm.query_fewshots(
            query=query,
            task_type=task_type,
            strategy=strategy,
            scenario=scenario,
            k=k
        )

    def query_semantic(self, query: str, top_k: int = 3) -> List[str]:
        logger.info("[MemoryModule] Querying semantic memory: '%s' (top_k=%d)", query, top_k)
        results = self.semantic.query(query, k=top_k)
        logger.debug("[MemoryModule] Semantic query returned %d results", len(results))
        return [m["text"] for m in results]

    def query_semantic_qdrant(self, query: str, top_k: int = 3) -> List[str]:
        logger.info("[MemoryModule] Querying semantic Qdrant: '%s' (top_k=%d)", query, top_k)
        results = self.semantic_qdrant.query(query, k=top_k)
        logger.debug("[MemoryModule] Semantic Qdrant query returned %d results", len(results))
        return [m["text"] for m in results]

    def query_procedure(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        logger.info("[MemoryModule] Querying procedure memory: '%s' (top_k=%d)", query, top_k)
        results = self.procedure.query_procedure_semantic(query, top_k)
        logger.debug("[MemoryModule] Procedure query returned %d results", len(results))
        return results

    def query_scenario_learning(self, hint: str, k: int = 3) -> Dict:
        logger.info("[MemoryModule] Querying scenario learning with hint: '%s' (top_k=%d)", hint, k)
        result = self.learning.query(hint, k)
        logger.debug("[MemoryModule] Scenario learning query result keys: %s", list(result.keys()))
        return result

    def retrieve_similar_observations(self, query: str, k: int = 3) -> List[Dict]:
        logger.info("[MemoryModule] Retrieving similar observations: '%s' (top_k=%d)", query, k)
        results = self.learning.retrieve_similar_observations(query, k)
        logger.debug("[MemoryModule] Similar observations returned %d results", len(results))
        return results

    def recommend_next_procedures(self, current_proc_name: str, top_k: int = 3) -> List[str]:
        logger.info("[MemoryModule] Recommending next procedures for: '%s' (top_k=%d)", current_proc_name, top_k)
        recommendations = self.procedure.recommend_next_procedures(current_proc_name, top_k)
        logger.debug("[MemoryModule] Procedure recommendations: %s", recommendations)
        return recommendations

    # ------------------------------------------------------------------ #
    #                           Config & Lifecycle
    # ------------------------------------------------------------------ #
    def adjust_by_context(self, llm, context_desc: str, context_label: str):
        logger.info("[MemoryModule] Adjusting by context: %s", context_label)
        self._gate_mgr.auto_select(llm, context_desc)
        self._hyper = self._gate_mgr.get_active()
        self.stm.cfg = self._hyper
        self.current_context = context_label
        logger.debug("[MemoryModule] Context updated, hyper-params: %s", self._hyper)

    def select_profile(self, scenario_name: str):
        logger.info("[MemoryModule] Selecting profile for scenario: %s", scenario_name)
        self._gate_mgr.select_or_create_by_scenario(scenario_name)
        self._hyper = self._gate_mgr.get_active()
        self.stm.cfg = self._hyper
        logger.debug("[MemoryModule] Profile selected, hyper-params: %s", self._hyper)

    def tune_hyper_params(self, lambda_vals=None, mu_vals=None, forget_thr=None):
        logger.info("[MemoryModule] Tuning hyper-parameters.")
        if lambda_vals:
            logger.debug("[MemoryModule] Updating lambda: %s", lambda_vals)
            self._gate_mgr.update_param("lambda", list(lambda_vals))
        if mu_vals:
            logger.debug("[MemoryModule] Updating mu: %s", mu_vals)
            self._gate_mgr.update_param("mu", list(mu_vals))
        if forget_thr is not None:
            logger.debug("[MemoryModule] Updating forget threshold: %s", forget_thr)
            self._gate_mgr.update_param("forget_threshold", forget_thr)
        self._hyper = self._gate_mgr.get_active()
        self.stm.cfg = self._hyper
        logger.info("[MemoryModule] Hyper-parameters tuned: %s", self._hyper)

    def save_all(self):
        logger.info("[MemoryModule] Saving all submodules.")
        self.semantic.flush()
        self.semantic_qdrant.flush()
        self.procedure.close()
        self.learning.close()
        logger.info("[MemoryModule] All submodules saved successfully.")

    def shutdown(self):
        logger.info("[MemoryModule] Shutting down.")
        self.save_all()
        self.stm.stop()
        for wm in self.wm_pool.values():
            wm.clear()
        logger.info("[MemoryModule] Shutdown complete.")

    def close(self):
        logger.info("[MemoryModule] Qdrant Closing.")
        self.semantic_qdrant.store.close()
        self.procedure.semantic_store.close()
