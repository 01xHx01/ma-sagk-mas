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
from .constants import (
    TYPE_PROCEDURE,
    TYPE_REFLECTION,
    TYPE_SCENARIO,
    TYPE_SEMANTICS,
    MEMORY_SYSTEM_DEFAULT_CFG,
    OPEN_API_KEY,
    LOG_DIR,
)

from .event_record import EventRecord
from .memory_item import MemoryItem
from .memory_filter import MemoryFilter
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
    """Central façade that unifies WM, STM and LTM operations for an agent."""

    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        agent_id: str,
        *,
        use_vectors: bool = False,
        memory_filter: Optional[MemoryFilter] = None,
        profile: Optional[Profile] = None,
    ) -> None:
        self.agent_id = agent_id
        self.profile = profile
        self.memory_filter = memory_filter or MemoryFilter()
        self.decay_policy = DecayPolicy(profile.psych.exploration_rate)

        # ~~~~~~ Hyper‑parameters ~~~~~~
        self._gate_mgr = GateConfigManager()
        self._hyper = self._gate_mgr.get_active()
        self.lambdas = tuple(self._hyper["lambda"])
        self.mus = tuple(self._hyper["mu"])
        self.forget_thr = self._hyper["forget_threshold"]

        # ~~~~~~ Working memories ~~~~~~
        self._wm_pool: Dict[str, WorkingMemory] = {}

        # ~~~~~~ Short‑term memory ~~~~~~
        self.stm = ShortTermMemory(prefix=f"stm:{agent_id}",
                                   use_vectors=use_vectors,
                                   cfg=self._hyper)
        self.mental_state = None

        # ~~~~~~ Long‑term memory ~~~~~~
        self.semantic = SemanticMemory()
        self.scenario = ScenarioMemory()
        self.procedure = ProceduralMemory()
        self._classify_cache: Dict[str, str] = {}
        self._cache_max = 2048

        # ~~~~~~ Learning memory ~~~~~~
        self.learning = LongTermLearningMemory()

        # ~~~~~~  LLM helpers ~~~~~~
        self.llm = ChatOpenAI(
            model=MEMORY_SYSTEM_DEFAULT_CFG["LLM"].get("MODEL_NAME"),
            temperature=MEMORY_SYSTEM_DEFAULT_CFG["LLM"].get("TEMPERATURE"),
            api_key=OPEN_API_KEY,
        )
        self.raw_client = OpenAI(api_key=OPEN_API_KEY)
        self.structured_llm = patch(self.raw_client)

        logger.info("MemoryBase ready for agent=%s", agent_id)

    # ------------------------------------------------------------------ #
    #                       Working‑memory
    # ------------------------------------------------------------------ #
    def start_task(
            self,
            task_id: str
    ) -> WorkingMemory:
        if task_id not in self._wm_pool:
            self._wm_pool[task_id] = WorkingMemory(
                agent_id=self.agent_id,
                session_id=task_id,
                stm=self.stm,
            )
        return self._wm_pool[task_id]

    def add_perception_dialogue(
            self,
            task_id: str,
            perception_event: Dict[str, Any]
    ) -> None:
        self.start_task(task_id).add_perception_dialogue(perception_event)

    def add_dialogue(
            self,
            task_id: str,
            role: str,
            content: str
    ) -> None:
        self.start_task(task_id).add_dialogue(role, content)

    def add_scratch(
            self,
            task_id: str,
            content: str
    ) -> None:
        self.start_task(task_id).add_scratchpad(content)

    def add_profile(self, task_id: str, profile: Profile):
        self.start_task(task_id).add_profile(profile)

    def complete_task(
            self,
            task_id: str
    ) -> Tuple[List[EventRecord], str]:
        traj, formatted = self.stm.finalize_task(task_id)
        if not traj:
            return [], "No trajectory found."

        wm = self._wm_pool.pop(task_id, None)
        if wm:
            wm.clear()

        return traj, formatted

    def get_working_memory(self,
                           task_id: str
                           ) -> Optional[WorkingMemory]:
        return self._wm_pool.get(task_id)

    # ------------------------------------------------------------------ #
    #                       Short-term memory
    # ------------------------------------------------------------------ #
    def write_event(self, event: EventRecord) -> None:
        self.stm.add(event)

    # ---------- Reflection gate ----------
    def set_mental_state(self, mental_state):
        self.mental_state = mental_state
        self.stm.set_mental_state(mental_state)

    def drain_reflections(self, cond=None, max_items=100) -> List[EventRecord]:
        cond = cond or (lambda itm: itm.retain_score() > itm.forget_score())

        items = self.stm.gate_to_reflection_pool(cond)

        for itm in items[:max_items]:
            self.learning.add_reflection(itm.task_id, itm.content)

        return items[:max_items]

    # ---------- Hyper-parameter tuning ----------
    def tune_hyper_params(self, lambda_vals=None, mu_vals=None, forget_thr=None) -> None:
        if lambda_vals:
            self._gate_mgr.update_param("lambda", list(lambda_vals))
        if mu_vals:
            self._gate_mgr.update_param("mu", list(mu_vals))
        if forget_thr is not None:
            self._gate_mgr.update_param("forget_threshold", forget_thr)

        self._hyper = self._gate_mgr.get_active()
        self.stm.cfg = self._hyper

    def step(self):
        if self.decay_policy.should_decay():
            dropped = self.stm.forget()
            print(f"[MemoryModule] STM decay triggered, dropped {len(dropped)} items.")

    # ------------------------------------------------------------------ #
    #                       Long-term memory
    # ------------------------------------------------------------------ #
    def route_event_to_ltm(self,
                           event: EventRecord) -> None:
        """Send the event to the correct long‑term store(s)."""
        etype = event.type
        if etype == TYPE_REFLECTION:
            self.semantic.add(event)
            self.scenario.add(event)
            return

        txt = event.content.strip()
        if txt in self._classify_cache:
            classification = self._classify_cache[txt]
        else:
            classification = self._classify_event_with_llm(event)
            if len(self._classify_cache) >= self._cache_max:
                self._classify_cache.pop(next(iter(self._classify_cache)))
            self._classify_cache[txt] = classification

        if classification == TYPE_SEMANTICS:
            self.semantic.add(event)
        elif classification == TYPE_SCENARIO:
            self.scenario.add(event)
        elif classification == TYPE_PROCEDURE:
            self.procedure.add(event)
            self.semantic.add(event)
        else:
            self.semantic.add(event)

    def _classify_event_with_llm(self,
                                 event: EventRecord
                                 ) -> str:
        """Classify an event using a tiny structured‑output LLM call."""
        try:
            event_json_str = json.dumps(event.model_dump(), ensure_ascii=False, indent=2)
            prompt = MEMORY_SYSTEM_DEFAULT_CFG["CLASSIFIER_PROMPT"].format(event_json=event_json_str)
            response: _MemoryTypeOutput = self.structured_llm.chat.completions.create(
                model=MEMORY_SYSTEM_DEFAULT_CFG["CLASSIFIER_LLM"].get("MODEL_NAME"),
                response_model=_MemoryTypeOutput,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.category.lower()
        except (ValidationError, Exception) as e:  # fall‑back to semantic
            logger.warning("[LLM classify failed] %s", e)
            return "semantic"

    # ------------------------------------------------------------------ #
    #                       Retrieve
    # ------------------------------------------------------------------ #
    def retrieve_semantic(self,
                          query: str,
                          *,
                          top_k: int = 3
                          ) -> List[str]:
        return [m["text"] for m in self.semantic.query(query, k=top_k)]

    def retrieve_scenario(self,
                          query: str,
                          *,
                          context: str = "",
                          top_k: int = 3
                          ) -> List[str]:
        try:
            res = self.scenario.query(query=query,
                                      context=context,
                                      semantic_type="task",
                                      k=top_k)
            return res.get("context_chunks", []) if isinstance(res, dict) else []
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("[Scenario retrieval error] %s", exc)
            return []

    def retrieve_procedure(self,
                           keyword: str,
                           *,
                           top_k: int = 5
                           ) -> List[Dict[str, Any]]:
        return self.procedure.query(keyword, k=top_k)

    # ------------------------------------------------------------------ #
    #                       Persistence & cleanup
    # ------------------------------------------------------------------ #
    def save(self) -> None:
        # Flush vector indices / JSON stores
        self.semantic.flush()
        self.procedure.save()
        logger.info("MemoryBase saved.")

    def close(self) -> None:
        """Gracefully close all resources."""
        self.save()
        self.scenario.close()
        self.learning.close()
        # STM flushes to Redis automatically; WM are ephemeral
        logger.info("MemoryBase closed for agent=%s", self.agent_id)

    # ------------------------------------------------------------------ #
    #                    Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _to_event_record(event: Dict[str, Any]) -> EventRecord:
        return EventRecord(
            task_id=event.get("task_id", "task_default"),
            agent_id=event.get("agent_id", "agent_default"),
            type=event.get("type", "event"),
            content=event.get("content") or json.dumps(event, ensure_ascii=False),
            context=event.get("context"),
            tool=event.get("tool"),
            args=event.get("args"),
            result=event.get("result"),
            ts=event.get("ts", time.time()),
            meta=event.get("meta") or {},
        )

