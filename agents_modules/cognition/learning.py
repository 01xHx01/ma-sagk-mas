# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import json
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Literal
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
from instructor import patch
from sentence_transformers import SentenceTransformer
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import PromptTemplate

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_item import MemoryItem
from agents_modules.cognition.reflection_pool import ReflectionPool, SemanticRetriever
from config import (
    LEARNING_DEFAULT_CFG,
    REFLECTION_GENERATION_PROMPT,
    FAILURE_ANALYSE_PROMPT,
    LONG_TERM_LEARNING_PROMPT
)
# ===================================================================
#                              UTILS & TYPES
# ===================================================================
class Reflection(BaseModel):
    goal: str
    level: str  # low | mid | high
    task_type: str
    fail_root: str
    suggestion: str
    meta: Optional[Dict[str, Any]] = None

    @classmethod
    def from_schema(cls, schema_obj: "ReflectionSchema") -> "Reflection":
        return cls(
            goal=schema_obj.goal,
            level=schema_obj.level,
            task_type=schema_obj.task_type,
            fail_root=schema_obj.fail_root,
            suggestion=schema_obj.suggestion,
            meta=schema_obj.meta,
        )

class ReflectionSchema(BaseModel):
    goal: str = Field(description="Task description or objective")
    level: str = Field(pattern="^(low|mid|high)$")
    task_type: str
    fail_root: str
    suggestion: str
    meta: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional extra meta for correction"
    )

class LayeredReflections(BaseModel):
    reflections: List[ReflectionSchema]

class FailureAnalysisSchema(BaseModel):
    failure_chain: List[str] = Field(description="Alternative thought paths to avoid the failure")
    suggested_strategy: Literal[
        "cot", "tot", "dspy_cot", "dspy_react", "dspy_verify", "dspy_bon", "dspy_mcc",
        "cotLC", "totLC", "reactLC", "verifyLC", "self_consistencyLC", "multi_promptLC"
    ] = Field(description="Suggested strategy to try next; must be one of the predefined keys")
    meta_advice: str = Field(description="Meta-level advice for future improvements")

class LongTermSummarySchema(BaseModel):
    key_points: List[str]
    learned_strategies: List[str]
    potential_failures: List[str]
    meta_advice: str

# ===================================================================
#                             CLASS: MixedFewShotCache
# ===================================================================
class MixedFewShotCache:
    """
    Hybrid few-shot cache manager:
    - Load static seeds from file or list (manual seeds)
    - Dynamically update with real-time observations (auto)
    - Provide unified few-shot examples to LangGraph nodes
    """

    def __init__(self, seed_file: Optional[str] = None, max_cache_size: int = 5):
        """
        :param seed_file: Path to JSON file containing initial few-shot seeds (list[str])
        :param max_cache_size: Maximum number of dynamic entries in the cache
        """
        self.max_cache_size = max_cache_size
        self.manual_seeds: List[str] = []
        self.dynamic_cache: List[str] = []

        if seed_file:
            try:
                with open(seed_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.manual_seeds = data
                        print(f"[FewShotCache] Loaded {len(self.manual_seeds)} manual seeds from {seed_file}")
            except Exception as e:
                print(f"[FewShotCache] Failed to load seeds from {seed_file}: {e}")

    def add_observation(self, obs: str, allow_duplicates: bool = False):
        """
        Add new observation to dynamic cache.
        :param obs: Observation text
        :param allow_duplicates: Whether to allow duplicate entries
        """
        if not allow_duplicates and obs in self.dynamic_cache:
            return

        if len(self.dynamic_cache) >= self.max_cache_size:
            self.dynamic_cache.pop(0)  # Remove oldest

        self.dynamic_cache.append(obs)
        print(f"[FewShotCache] Added new observation to dynamic cache. Cache size: {len(self.dynamic_cache)}")

    def get_combined_cache(self) -> List[str]:
        """
        Return combined few-shot list (manual seeds + dynamic cache)
        """
        return self.manual_seeds + self.dynamic_cache

    def reset_dynamic_cache(self):
        """
        Clear dynamic observations
        """
        self.dynamic_cache.clear()
        print("[FewShotCache] Dynamic cache reset.")

    def save_manual_seeds(self, save_path: str):
        """
        Save current manual seeds to a JSON file
        """
        try:
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(self.manual_seeds, f, ensure_ascii=False, indent=2)
            print(f"[FewShotCache] Manual seeds saved to {save_path}")
        except Exception as e:
            print(f"[FewShotCache] Failed to save manual seeds: {e}")

# ===================================================================
#                             CLASS: LearningStrategy
# ===================================================================
class LearningStrategy(ABC):
    @abstractmethod
    def immediate(
            self,
            obs: str,
            *,
            task_id: str,
            agent_id: str
    ) -> MemoryItem: ...

    @abstractmethod
    def short_term(
            self,
            thought: str,
            action: Dict[str, Any],
            result: Dict[str, Any],
            *,
            goal: str,
            task_type: str,
            strategy: str,
            task_id: str,
            agent_id: str,
            llm,
            meta_strategy_controller,
            used_reasoner_name: str
    ) -> List[MemoryItem]: ...

    @abstractmethod
    def long_term(
            self,
            episodes: List[str],
            *,
            task_id: str,
            agent_id: str,
            llm
    ) -> MemoryItem: ...

# ===================================================================
#                             CLASS: MultiTierLearning
# ===================================================================
class MultiTierLearning(LearningStrategy):
    """
    * immediate – observation caching / few-shot
    * short_term – ReAct + Reflexion with hierarchical reflexions
    * long_term – episodic → semantic derivation (summaries/KG)
    """
    def __init__(self,
                 reflections: ReflectionPool,
                 retriever: SemanticRetriever,
                 *,
                 reflect_every: int = LEARNING_DEFAULT_CFG["reflect_every"],
                 summarise_every: int = LEARNING_DEFAULT_CFG["summarise_every"],
                 few_shot_manager: Optional[MixedFewShotCache] = None
                 ):
        self.reflections = reflections
        self.retriever = retriever
        self.reflect_every = max(reflect_every, 1)
        self.summarise_every = max(summarise_every, 10)

        # ~~~~~~ helpers ~~~~~~
        self.embedder = SentenceTransformer(LEARNING_DEFAULT_CFG["vector_model"])
        self._refl_ctr = 0
        self._sum_ctr = 0
        self._typed_llm = None  # lazy init

        self.few_shot_manager = few_shot_manager or MixedFewShotCache()

    # ------------------------------------------------------------------ #
    #                       Immediate Learning
    # ------------------------------------------------------------------ #
    def immediate(
            self,
            obs: str,
            *,
            task_id: str,
            agent_id: str,
            update_few_shot: bool = True,
            few_shot_window: int = 5,
    ) -> MemoryItem:

        item = MemoryItem(
            task_id=task_id,
            agent_id=agent_id,
            type="observation",
            content=obs,
            context="perception",
            ts=self._now_ts(),
        ) # type: ignore

        if update_few_shot and self.few_shot_manager:
            self.few_shot_manager.add_observation(obs)
            # Optional control window size dynamically here
            if len(self.few_shot_manager.dynamic_cache) > few_shot_window:
                self.few_shot_manager.dynamic_cache = self.few_shot_manager.dynamic_cache[-few_shot_window:]
            print(f"[Immediate Learning] Updated few-shot cache. Current combined examples: {len(self.few_shot_manager.get_combined_cache())}")

        return item

    # ------------------------------------------------------------------ #
    #                       Short-Term Learning
    # ------------------------------------------------------------------ #
    def short_term(
        self,
        thought: str,
        action: Dict[str, Any],
        result: Dict[str, Any],
        *,
        goal: str,
        task_type: str,
        strategy: str,
        task_id: str,
        agent_id: str,
        llm,
        meta_strategy_controller,
        used_reasoner_name: str
    ) -> List[MemoryItem]:
        # ~~~~~~ write episodic trace ~~~~~~
        items: List[MemoryItem] = []
        trace_txt = (
            f"[THOUGHT] {thought}\n[ACTION] {json.dumps(action, ensure_ascii=False)}\n"
            f"[RESULT] {json.dumps(result, ensure_ascii=False)}"
        )
        episodic_item = MemoryItem(
            task_id=task_id,
            agent_id=agent_id,
            type="episodic",
            content=trace_txt,
            context="reasoning",
            ts=self._now_ts(),
        ) # type: ignore
        items.append(episodic_item)
        self._sum_ctr += 1

        # ~~~~~~ skip reflections if no error ~~~~~~
        if "error" not in result:
            return items

        # ~~~~~~ cadence gate ~~~~~~
        self._refl_ctr += 1
        if self._refl_ctr % self.reflect_every != 0:
            return items

        # ~~~~~~ analyze failure paths ~~~~~~
        failure_analysis = self.analyze_failure_paths(
            thought=thought,
            action=action,
            result=result,
            goal=goal,
            task_type=task_type,
            strategy=strategy,
            llm=llm
        )

        reflections = self._generate_layered_reflections(
            goal,
            task_type,
            strategy,
            action,
            result,
            llm
        )

        # ~~~~~~ generate layered reflections ~~~~~~
        for refl in reflections:
            refl.meta = failure_analysis
            rjson = refl.model_dump_json()
            content_json = json.dumps(rjson, ensure_ascii=False)

            refl_item = MemoryItem(
                task_id=task_id,
                agent_id=agent_id,
                type="reflection",
                content=content_json,
                context="reflection",
                ts=self._now_ts(),
            ) # type: ignore
            items.append(refl_item)

        meta_strategy_controller.feedback_from_reflection(
            strategy=strategy,
            reflection_meta=failure_analysis,
            base_reward=0.1 if "error" not in result else -0.1
        )

        return items

    @staticmethod
    def analyze_failure_paths(
        thought: str,
        action: Dict[str, Any],
        result: Dict[str, Any],
        *,
        goal: str,
        task_type: str,
        strategy: str,
        llm
    ) -> Dict[str, Any]:
        """
        Use LLM to analyze failure paths and suggest alternative thoughts and strategies.
        """
        parser = PydanticOutputParser(pydantic_object=FailureAnalysisSchema)

        prompt = PromptTemplate(
            template=FAILURE_ANALYSE_PROMPT,
            input_variables=[
                "goal",
                "task_type",
                "strategy",
                "thought",
                "action",
                "failure"
            ],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        formatted_prompt = prompt.format(
            goal=goal,
            task_type=task_type,
            strategy=strategy,
            thought=thought,
            action=json.dumps(action, ensure_ascii=False),
            failure=result.get('error', 'unknown failure')
        )

        try:
            llm_output = llm.invoke(formatted_prompt)
            parsed = parser.parse(llm_output.content)
            return parsed.model_dump()
        except Exception as e:
            print(f"[ShortTermLearning] Failure path analysis failed: {e}")
            # Fallback heuristic
            return {
                "failure_chain": ["Consider reviewing parameters.", "Double-check external dependencies."],
                "suggested_strategy": "verifyLC",
                "meta_advice": "Add explicit verification steps before finalizing action."
            }

    @staticmethod
    def _generate_layered_reflections(
        goal: str,
        task_type: str,
        strategy: str,
        action: Dict[str, Any],
        result: Dict[str, Any],
        llm
    ) -> List[Reflection]:
        fail_reason = result.get("error", "unknown failure")
        parser = PydanticOutputParser(pydantic_object=LayeredReflections)

        prompt = PromptTemplate(
            template=REFLECTION_GENERATION_PROMPT,
            input_variables=["action", "failure", "goal", "strategy"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        formatted_prompt = prompt.format(
            action=json.dumps(action, ensure_ascii=False),
            failure=fail_reason,
            goal=goal,
            strategy=strategy
        )

        try:
            llm_output = llm.invoke(formatted_prompt)
            parsed = parser.parse(llm_output.content)

            return [
                Reflection.from_schema(ref)
                for ref in parsed.reflections
            ]
        except Exception as e:
            print(f"[Reflection Generation] Parser failed: {e}")
            return [
                Reflection(
                    goal=goal,
                    level="low",
                    task_type=task_type,
                    fail_root=fail_reason,
                    suggestion=f"Verify parameters for action {action} are valid.",
                    meta=None
                ),
                Reflection(
                    goal=goal,
                    level="mid",
                    task_type=task_type,
                    fail_root=fail_reason,
                    suggestion=f"Consider switching reasoning strategy from {strategy}.",
                    meta=None
                ),
                Reflection(
                    goal=goal,
                    level="high",
                    task_type=task_type,
                    fail_root=fail_reason,
                    suggestion="Meta-policy bias detected; reinforce 'verify' strategy.",
                    meta=None
                ),
            ]
    @staticmethod
    def _adapt_strategy_from_reflection(self, agent, refl: Reflection):
        """
        Based on reflection content, adjust
        * prompt,
        * reasoner,
        * meta-policy.
        """
        level = refl.level.lower()
        suggestion_lc = refl.suggestion.lower()

        if level == "low":
            if hasattr(agent.reasoner, "injected_reflections"):
                agent.reasoner.injected_reflections.append(f"[Low-level Tip] {refl.suggestion}")
        elif level == "mid":
            # Attempt to detect strategy keyword in the suggestion
            if hasattr(agent, "reasoner_map"):
                for name in agent.reasoner_map:
                    if name.lower() in suggestion_lc:
                        try:
                            agent.current_strategy = name
                            agent.reasoner = agent.reasoner_map[name]()
                        except Exception as exc:
                            print(f"[Warning] unable to switch to strategy '{name}': {exc}")
                        break
        elif level == "high":
            meta_ctrl = getattr(agent, "meta_strategy", None)
            if meta_ctrl:
                # simple heuristic: penalise current, reinforce 'verify' if exists
                meta_ctrl.penalize(getattr(agent, "current_strategy", "unknown"), amount=0.1)
                if "verify" in getattr(agent, "reasoner_map", {}):
                    meta_ctrl.reinforce("verify", amount=0.05)

    # ------------------------------------------------------------------ #
    #                       Long-Term Learning
    # ------------------------------------------------------------------ #
    def long_term(
            self,
            episodes: List[str],
            *,
            task_id: str,
            agent_id: str,
            llm
    ) -> MemoryItem:
        parser = PydanticOutputParser(pydantic_object=LongTermSummarySchema)

        prompt = PromptTemplate(
            template=LONG_TERM_LEARNING_PROMPT,
            input_variables=["episodes"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        formatted_prompt = prompt.format(
            episodes="\n".join(episodes)
        )

        try:
            llm_output = llm.invoke(formatted_prompt)
            parsed = parser.parse(llm_output.content)

            summary_text = (
                    "Key Points:\n" + "\n".join(parsed.key_points) + "\n\n"
                                                                     "Learned Strategies:\n" + "\n".join(
                parsed.learned_strategies) + "\n\n"
                                             "Potential Failures:\n" + "\n".join(parsed.potential_failures) + "\n\n"
                                                                                                              "Meta Advice:\n" + parsed.meta_advice
            )

            mem_item = MemoryItem(
                task_id=task_id,
                agent_id=agent_id,
                type="summary",
                content=summary_text,
                context="summary",
                ts=self._now_ts(),
            ) # type: ignore

            return mem_item

        except Exception as e:
            print(f"[LongTermLearning] Summary generation failed: {e}")
            fallback_summary = "\n".join(episodes)
            return MemoryItem(
                task_id=task_id,
                agent_id=agent_id,
                type="summary",
                content=fallback_summary,
                context="summary",
                ts=self._now_ts(),
            ) # type: ignore

    def task_feedback(
        self,
        feedback: Dict[str, Any],
        *,
        task_id: str,
        agent_id: str
    ) -> MemoryItem:
        text_summary = (
            f"Task Success: {feedback.get('success')}\n"
            f"Completion Time: {feedback.get('completion_time', 'N/A')} seconds\n"
            f"Resource Cost: {feedback.get('resource_cost', 'N/A')}\n"
            f"Errors: {feedback.get('errors', 'N/A')}\n"
            f"Productivity Score: {feedback.get('productivity_score', 'N/A')}\n"
        )

        mem_item = MemoryItem(
            task_id=task_id,
            agent_id=agent_id,
            type="task_feedback",
            content=text_summary,
            context="execution_feedback",
            ts=self._now_ts(),
        ) # type: ignore
        return mem_item

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _now_ts() -> float:
        return datetime.now(timezone.utc).timestamp()

    @staticmethod
    def _derive_semantic_summary(episodes: list) -> str:
        """
        Temporarily use text aggregation method, and KG Builder / DSL template generation can be connected in the future
        """
        lines = []
        for item in episodes[-10:]:
            try:
                event = json.loads(item.content)
                payload = event.get("payload", {})
                thought = payload.get("thought", "")
                result = payload.get("result", {})
                lines.append(f"Thought: {thought} => Result: {result}")
            except Exception:
                lines.append(f"[Unparsed memory item] {item.content}")
        return "\n".join(lines) or "No significant semantic info."
