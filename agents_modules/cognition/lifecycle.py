# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
from typing import Dict, Any, List

# ========== Internal Application Modules ==========
from .cognition_base import LifecycleManager
from .cognition_react_reflexion import CognitionModuleV2
from agents_modules.memory.memory_item import EventRecord

class ReActReflexionLifecycle(LifecycleManager):
    def __init__(self, max_retries: int = 1):
        self.max_retries = max_retries

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _inject_memory(cognition, obs: str, k: int = 3) -> List[str]:
        """Retrieve memory fragments (semantic/episodic) related to obs."""
        if cognition.memory:
            try:
                return cognition.memory.retrieve_semantic(obs, top_k=k)
            except Exception:
                return []
        return []

    def run_cycle(
        self,
        cognition: "CognitionModuleV2",
        raw_input: str,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:

        context = context or {}
        obs_struct = cognition.perceive(raw_input)
        obs_text = obs_struct  # perception returns str after V2 封装

        if hasattr(cognition, "meta_strategy"):
            cognition.meta_strategy.on_observation(obs_text)

        # ~~~~~~ Main Loop ~~~~~~
        for attempt in range(self.max_retries + 1):

            # >>>>>> Memory injection <<<<<<
            memory_snippets = self._inject_memory(cognition, obs_text, k=3)
            ctx_with_mem = {**context, "memory": memory_snippets}

            # >>>>>> think <<<<<<
            thought = cognition.reasoner.think(cognition, obs_text, ctx_with_mem)

            # >>>>>> Write Thought to STM <<<<<<
            if cognition.memory:
                evt = EventRecord(
                    task_id=cognition.task_id,
                    agent_id=cognition.agent_id,
                    type="thought",
                    content=thought,
                    context="reasoning",
                    tool=None,
                    args=None,
                    result=None,
                    ts=cognition.learning._now_ts(),
                    meta={"observation": obs_text, "attempt": attempt},
                )
                cognition.memory.write_event(evt.model_dump())

            if getattr(cognition, "reflection_pool", None):
                cognition.reflection_pool.add_dialogue(
                    level="action",
                    content=thought,
                    meta={"obs": obs_text, "attempt": attempt},
                )
            # >>>>>> Action & Feedback <<<<<<
            action = cognition.reasoner.decide(cognition, thought)
            action = cognition.validate(action)
            result = cognition.dispatch_action(action)
            cognition.observe_result(result)
            cognition.update_state(obs_text, thought, action, result)

            # >>>>>> learning <<<<<<
            cognition.learning.short_term(cognition, thought, action, result)

            # >>>>>> success <<<<<<
            if "error" not in result:
                cognition.learning.long_term(cognition)

                if hasattr(cognition, "meta_strategy"):
                    cognition.meta_strategy.on_result(
                        cognition.current_reasoner_name,
                        reward=result.get("reward", 1.0),
                    )

                return {
                    "observation": obs_text,
                    "thought": thought,
                    "action": action,
                    "result": result,
                    "reflection": None if attempt == 0 else "success after reflection",
                    "memory_used": memory_snippets,
                }

            # >>>>>> reflection
            reflection_str = f"Action `{action}` failed because {result.get('error', 'unknown')}."
            reflection_item = {
                "level": "action",
                "content": reflection_str,
                "meta": {"obs": obs_text, "attempt": attempt},
            }

            # >>>>>> Write Reflection to Memory <<<<<<
            if cognition.memory:
                evt = EventRecord(
                    task_id=cognition.task_id,
                    agent_id=cognition.agent_id,
                    type="reflection",
                    content=reflection_str,
                    context="reflection",
                    tool=None,
                    args={"observation": obs_text, "attempt": attempt},
                    result=str(result),
                    ts=cognition.learning._now_ts(),
                    meta={},
                )
                cognition.memory.write_event(evt.model_dump())

            # >>>>>> Update ReflectionPool if exists <<<<<<
            if getattr(cognition, "reflection_pool", None):
                cognition.reflection_pool.add_dialogue(
                    level="action",
                    content=reflection_str,
                    meta={"obs": obs_text, "attempt": attempt},
                )

            # >>>>>> Meta-strategy update
            if hasattr(cognition, "meta_strategy"):
                cognition.meta_strategy.on_result(
                    cognition.current_reasoner_name,
                    reward=-1.0,  # penalize
                )

            # >>>>>> Switch Reasoner <<<<<<
            cognition.switch_reasoner()

        # All attempts failed
        return {
            "observation": obs_text,
            "result": {"error": "all attempts failed"},
            "reflection": "max retries reached",
        }