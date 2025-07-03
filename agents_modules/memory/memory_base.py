# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations

import json
import os
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union

# ========== Third-Party Packages ==========
from instructor import patch
from pydantic import BaseModel, Field, ValidationError

try:
    from langchain_openai import ChatOpenAI  # type: ignore
except ImportError:  # fallback for a community edition
    from langchain_community.chat_models import ChatOpenAI  # type: ignore
from openai import OpenAI

# ========== Internal Application Modules ==========
from .gate_config_manager import GateConfigManager
from config import (
    ENV,
    LOG_DIR,
)

OPENAI_API_KEY = ENV["OPENAI_API_KEY"]
from .memory_item import MemoryItem
from .procedural_memory import ProceduralMemory
from .scenario_memory import ScenarioMemory
from .semantic_memory import SemanticMemory
from .short_term_memory import ShortTermMemory
from .working_memory import WorkingMemory
from .long_term_learning_memory import LongTermLearningMemory
from agents_modules.profiling import Profile

# ===================================================================
#                   Environment & default constants
# ===================================================================
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "memory_base.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True,
)

logger = logging.getLogger(__name__)
# ===================================================================
#                             UTILS
# ===================================================================

# ========== DecayPolicy ==========
class DecayPolicy:
    def __init__(
            self,
            exploration_rate: float = 0.5,
            decay_interval: int = 100
    ):
        self.counter = 0
        self.decay_interval = int(decay_interval * (1.0 - exploration_rate))

    def should_decay(self) -> bool:
        self.counter += 1
        return self.counter % self.decay_interval == 0

# ========== _MemoryTypeOutput ==========
class _MemoryTypeOutput(BaseModel):
    """Structured LLM output used for event classification."""
    category: str = Field(pattern="^(semantics|scenario|procedure)$")

# ===================================================================
#                             CLASS: MemoryModule
# ===================================================================
class MemoryModule:
    def __init__(
            self,
            agent_id: str,
            use_vectors: bool = False,
            profile: Optional[Profile] = None
    ) -> None:
        self.agent_id = agent_id
        self.profile = profile

        self._gate_mgr = GateConfigManager()
        self._hyper = self._gate_mgr.get_active()

        self.stm = ShortTermMemory(
            prefix=f"stm:{agent_id}",
            use_vectors=use_vectors,
            cfg=self._hyper
        )
        self.semantic = SemanticMemory()
        self.scenario = ScenarioMemory()
        self.procedure = ProceduralMemory()
        self.learning = LongTermLearningMemory()

        self._wm_pool: Dict[str, WorkingMemory] = {}

        self.llm = OpenAI(api_key=OPENAI_API_KEY)
        self.structured_llm = patch(self.llm)

        logger.info("MemoryModule initialized for agent: %s", agent_id)

    # ------------------------------------------------------------------ #
    #                      Working Memory & Dialogue
    # ------------------------------------------------------------------ #
    def start_task(self, task_id: str) -> WorkingMemory:
        if task_id not in self._wm_pool:
            self._wm_pool[task_id] = WorkingMemory(agent_id=self.agent_id, session_id=task_id, stm=self.stm)
        return self._wm_pool[task_id]

    def add_dialogue(self, task_id: str, role: str, content: str):
        wm = self.start_task(task_id)
        wm.add_dialogue(role, content)

    def add_scratch(self, task_id: str, content: str):
        wm = self.start_task(task_id)
        wm.add_scratchpad(content)

    def add_perception(self, task_id: str, item: MemoryItem):
        wm = self.start_task(task_id)
        wm.add_perception_dialogue(item)

    def complete_task(self, task_id: str) -> Tuple[List[MemoryItem], str]:
        traj, formatted = self.stm.finalize_task(task_id)
        wm = self._wm_pool.pop(task_id, None)
        if wm:
            wm.clear()
        return traj, formatted

    # ------------------------------------------------------------------ #
    #                          STM & LTM Write
    # ------------------------------------------------------------------ #
    def add_to_stm(self, item: MemoryItem) -> int:
        return self.stm.add(item)

    def route_item_to_ltm(self, item: MemoryItem) -> None:
        self.semantic.add(item)
        self.scenario.add(item)
        if item.type == "procedure":
            self.procedure.add(item)
        self.learning.add_reflection(item.task_id, item.content)

    def drain_reflections(self, cond=None, max_items=100) -> List[MemoryItem]:
        cond = cond or (lambda itm: itm.retain_score > itm.forget_score)
        items = self.stm.gate_to_reflection_pool(cond)
        for itm in items[:max_items]:
            self.route_item_to_ltm(itm)
        logger.info(f"Drained and routed {len(items[:max_items])} items to LTM.")
        return items[:max_items]

    # ------------------------------------------------------------------ #
    #                            Query Interfaces
    # ------------------------------------------------------------------ #
    def query_semantic(self, query: str, top_k: int = 3) -> List[str]:
        return [m["text"] for m in self.semantic.query(query, k=top_k)]

    def query_scenario(self, query: str, context: str = "", top_k: int = 3) -> List[str]:
        try:
            res = self.scenario.query(query=query, context=context, semantic_type="task", k=top_k)
            return res.get("context_chunks", []) if isinstance(res, dict) else []
        except Exception as exc:
            logger.warning("[Scenario retrieval error] %s", exc)
            return []

    def query_procedure(self, keyword: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return self.procedure.query(keyword, k=top_k)

    # ------------------------------------------------------------------ #
    #                           Config & Lifecycle
    # ------------------------------------------------------------------ #
    def tune_hyper_params(
            self,
            lambda_vals=None,
            mu_vals=None,
            forget_thr=None
    ) -> None:
        if lambda_vals:
            self._gate_mgr.update_param("lambda", list(lambda_vals))
        if mu_vals:
            self._gate_mgr.update_param("mu", list(mu_vals))
        if forget_thr is not None:
            self._gate_mgr.update_param("forget_threshold", forget_thr)

        self._hyper = self._gate_mgr.get_active()
        self.stm.cfg = self._hyper

    def save(self) -> None:
        self.semantic.flush()
        self.procedure.save()
        logger.info("MemoryModule saved all submodules.")

    def close(self) -> None:
        self.save()
        self.scenario.close()
        self.learning.close()
        logger.info("MemoryModule closed for agent: %s", self.agent_id)

