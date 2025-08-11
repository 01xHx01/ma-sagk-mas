# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import logging
from typing import Any, Dict, Optional, List, Tuple, Type
from pydantic import BaseModel

# ========== Internal Application Modules ==========
from src.schemas.context_schema import ContextSchema
from .learning import MultiTierLearning
from .reasoning_meta_strategy_controller import ReasoningStrategyMetaController, load_reward_config
from .planning_meta_strategy_controller import PlanningStrategyController
from .planning import PLANNER_FACTORY, build_planner
from .reasoning import REASONER_FACTORY
from src.agents_modules.profiling import Profile
from src.schemas.memory_item import MemoryItem
from src.schemas.unified import AgentTaskIdentity, ActionResult, StrategyInfo
from src.schemas.learning_schema import (
Reflection,
LearningInput,
FewShotExample
)

# ===================================================================
#                   Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: CognitionModule
# ===================================================================
class CognitionBase:
    def __init__(
            self,
            llm,
            profile: Optional[Profile] = None
    ):
        self.profile = profile

        self.learning = MultiTierLearning(
            llm=llm,
        )

        self.planner_controller = PlanningStrategyController(
            planners={k: v for k, v in PLANNER_FACTORY.items() if v is not None},
        )
        self._planer_cache: dict[str, Any] = {}
        self._last_planner: Optional[str] = None

        self.reasoning_controller = ReasoningStrategyMetaController(
            reasoner_map={k: v for k, v in REASONER_FACTORY.items() if v is not None},
        )
        self._reasoner_cache: dict[str, Any] = {}
        self._last_reasoner: Optional[str] = None

        self.llm = llm
        logger.info("Initialized CognitionBase with planners and reasoners.")

    def plan(
            self,
            goal: str,
            scenario: str,
            context: Dict[str, Any],
            available_steps: Dict[str, List[str]]
    ) -> Tuple[str,List[Dict[str, Any]]]:
        ctx_label = scenario
        logger.debug(f"[Plan] Context label: {ctx_label}, Goal: {goal}")

        self.planner_controller.select_or_create_by_scenario(ctx_label)
        planner_name = self.planner_controller.select()
        logger.info(f"[Plan] Selected planner: {planner_name}")

        if planner_name not in self._planer_cache:
            try:
                planner_instance = build_planner(planner_name)
                self._planer_cache[planner_name] = planner_instance
            except ValueError as e:
                logger.warning(f"[Plan] Planner '{planner_name}' not found, fallback to 'least_to_most': {e}")
                planner_instance = build_planner(planner_name)
                self._planer_cache[planner_name] = planner_instance

        planner = self._planer_cache[planner_name]

        logger.debug(f"[Plan] Available steps: {available_steps}")

        subtasks = planner.decompose(
            goal=goal,
            context=context,
            llm=self.llm,
            available_steps=available_steps
        )
        logger.info(f"[Plan] Decomposed into {len(subtasks)} subtasks")

        self._last_planner = planner_name
        return planner_name, subtasks

    def reason(
            self,
            scenario: str,
            observation: str,
            ctx: Dict[str, Any],
            schema: Optional[Type[BaseModel]] = None,
            strategy: Optional[str] = None
    ) -> Dict[str, Any]:
        ctx_label = scenario
        logger.debug(f"[Reason] Context label: {ctx_label}, Observation: {observation}")

        if strategy and strategy in self.reasoning_controller.agent_map.keys():
            strategy_name = strategy
            logger.info(f"[Reason] Using explicitly provided strategy: {strategy_name}")
        else:
            self.reasoning_controller.select_or_create_by_scenario(ctx_label)
            strategy_name = self.reasoning_controller.select()
            logger.info(f"[Reason] Selected strategy from controller: {strategy_name}")

        if strategy_name not in self._reasoner_cache:
            cls = (self.reasoning_controller.agent_map.get(strategy_name)
                   or self.reasoning_controller.agent_map["cot"])
            self._reasoner_cache[strategy_name] = cls()
            logger.debug(f"[Reason] Created new reasoner instance for strategy: {strategy_name}")

        reasoner = self._reasoner_cache[strategy_name]

        if hasattr(reasoner, "injected_reflections"):
            if ctx.get("last_reflection"):
                reasoner.injected_reflections.append(ctx["last_reflection"])
                reasoner.injected_reflections = reasoner.injected_reflections[-3:]

        thought = reasoner.think(observation, {"llm": self.llm, **ctx})
        logger.debug(f"[Reason] Generated thought: {thought}")

        decision = reasoner.decide(thought, {"llm": self.llm, **ctx}, schema)
        logger.debug(f"[Reason] Made decision: {decision}")

        self._last_reasoner = strategy_name
        return {
            "strategy": strategy_name,
            "thought": thought,
            "decision": decision
        }

    def convert_reflection_to_fewshot(
        self,
        reflection: Reflection,
        task_type: str,
        scenario: str,
        task_id: str,
        strategy: Optional[str] = None,
    ) -> FewShotExample:
        fewshot = self.learning.reflection_to_fewshot(
            reflection_obj=reflection,
            task_type=task_type,
            strategy=strategy,
            scenario=scenario
        )
        logger.info(f"[Cognition] ✅ Stored few-shot from reflection (task={task_id})")
        return fewshot

    def learn_immediate(
            self,
            task_type: str,
            current_input: str,
            fewshots: List[FewShotExample],
            strategy: Optional[str] = None,
    ):
        logger.info(f"[Learn Immediate] Retrieved {len(fewshots)} few-shots for prompt synthesis")

        prompt = self.learning.immediate(
            task_type=task_type,
            strategy=strategy,
            current_input=current_input,
            examples=fewshots
        )
        logger.debug(f"[Learn Immediate] Prompt ready, length={len(prompt)}")
        return prompt

    def learn_short_term(
            self,
            task_goal: str,
            thought: str,
            action: Dict[str, Any],
            result: Dict[str, Any],
            *,
            level: str,
            context: ContextSchema,
            task_id: str,
            agent_id: str,
            used_reasoner_name: str,
            used_planner_name: str
    ) -> Tuple[dict, Optional[Dict[str, Any]]]:
        logger.debug(f"[Learn Short Term] Level determined: {level}")

        learning_input = LearningInput(
            identity=AgentTaskIdentity(
                agent_id=agent_id,
                task_id=task_id,
                task_type=context.identity.task_type
            ),
            mode="short_term",
            strategy_info=StrategyInfo(
                used_reasoner_name=used_reasoner_name,
                used_planner_name=used_planner_name,
                registered_reasoners=self.reasoning_controller.agent_map,
                registered_planners=self.planner_controller.agent_map,
                used_reasoner_meta=self.reasoning_controller.cfg.get(self.reasoning_controller.current_context, {}),
                used_planner_meta=self.planner_controller.cfg.get(self.planner_controller.current_context, {})
            ),
            level=level,
            execution=ActionResult(
                thought=str(thought),
                action=action,
                input=task_goal,
                result=result,
            ),
            context_snips=[f"The related context are {context.context_snips}.The prediction from world model are {context.predicted_states}"] or []
        )

        learning_output = self.learning.short_term(learning_input)
        logger.debug(f"[Learn Short Term] Output: {learning_output}")

        return learning_output.model_dump(), learning_output.wm_update

    def learn_long_term(self, episodes: List[MemoryItem], *, task_id: str, agent_id: str):
        logger.info(f"[Learn Long Term] Task: {task_id}, Agent: {agent_id}, Episodes count: {len(episodes)}")
        learning_input = LearningInput(
            identity=AgentTaskIdentity(
                agent_id=agent_id,
                task_id=task_id,
                task_type="generic"
            ),
            mode="long_term",
            level="high",
            episodes=episodes
        )
        output = self.learning.long_term(learning_input)
        logger.debug(f"[Learn Long Term] Output: {output}")
        return output

    def learn_task_feedback(
            self,
            feedback: Dict[str, Any],
            *,
            context: ContextSchema,
            agent_id: str,
            reasoner_name: Optional[str] = None,
            planner_name: Optional[str] = None
    ):
        logger.info(f"[Learn Task Feedback] Agent: {agent_id}, Feedback keys: {list(feedback.keys())}")

        cfg = load_reward_config()
        alpha = cfg.get("alpha", 0.7)
        external_reward_r = self.reasoning_controller.compute_task_feedback_score(feedback)

        internal_reward_r = 0.1
        internal_reward_p = 0.1

        if context.meta_strategy_advice:
            for fb in context.meta_strategy_advice.get("reasoner_feedback", []):
                if fb.name == (reasoner_name or self._last_reasoner):
                    internal_reward_r = fb.suggested_reward
            for fb in context.meta_strategy_advice.get("planner_feedback", []):
                if fb.name == (planner_name or self._last_planner):
                    internal_reward_p = fb.suggested_reward

        final_reward_r = alpha * internal_reward_r + (1 - alpha) * external_reward_r
        final_reward_p =alpha * internal_reward_p + (1 - alpha) * external_reward_r
        logger.debug(f"[Learn Task Feedback] Final reasoner reward: {final_reward_r}")

        self.reasoning_controller.on_result(reasoner_name or self._last_reasoner or "cot", final_reward_r)

        if hasattr(self.planner_controller, "compute_task_feedback_score"):
            reward_p = self.planner_controller.compute_task_feedback_score(feedback)
            logger.debug(f"[Learn Task Feedback] Planner reward: {reward_p}")
            self.planner_controller.update_reward(planner_name
                                                  or self._last_planner
                                                  or "least_to_most",
                                                  final_reward_p)

    def update_context(self, context_label: str):
        logger.info(f"[Update Context] Context label: {context_label}")
        self.planner_controller.select_or_create_by_scenario(context_label)
        self.reasoning_controller.select_or_create_by_scenario(context_label)

    def update_meta_strategy(
            self,
            planner_name: Optional[str],
            planner_reward: float,
            reasoner_name: Optional[str],
            reasoner_reward: float,
            reflection_meta: Optional[Dict[str, Any]] = None
    ):
        if planner_name:
            self.update_planner(planner_name, planner_reward)
        if reasoner_name:
            self.reasoning_controller.update_reasoner(reasoner_name, reasoner_reward, reflection_meta)

    def update_planner(self, planner_name: str, reward: float):
        self.planner_controller.update_planner(planner_name, reward)

    def update_reasoner(self, strategy: str, reflection_meta: Dict[str, Any], reward: float = 0.1):
        self.reasoning_controller.update_reasoner(strategy=strategy, reward=reward, reflection_meta=reflection_meta)

    def report_status(self) -> Dict[str, Any]:
        status = {
            "planner": self.planner_controller.report() if hasattr(self.planner_controller, "report") else {},
            "reasoner": self.reasoning_controller.report() if hasattr(self.reasoning_controller, "report") else {},
        }
        logger.debug(f"[Report Status] {status}")
        return status
