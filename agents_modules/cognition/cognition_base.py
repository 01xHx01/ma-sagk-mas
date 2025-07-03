# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
from typing import Any, Dict, Optional, List, Tuple
from copy import deepcopy

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from agents_modules.cognition.reflection_pool import ReflectionPool, SemanticRetriever, ReflectionPolicy
from agents_modules.cognition.learning import MultiTierLearning, MixedFewShotCache
from agents_modules.cognition.reasoning_meta_strategy_controller import ReasoningStrategyMetaController
from agents_modules.cognition.planning_meta_strategy_controller import PlanningStrategyController
from agents_modules.cognition.planning import (
    LeastToMostPlanner,
    FewShotPlanner,
    CoTDecompPlanner,
    FastMinimalPlanner,
)
from agents_modules.cognition.reasoning import REASONER_FACTORY, build_reasoner
from agents_modules.profiling import Profile

# ===================================================================
#                             CLASS: CognitionModule
# ===================================================================
class CognitionBase:
    def __init__(self, llm, profile: Optional[Any] = None):
        self.profile, learning_cfg = self._parse_profile_and_learning(profile)

        self.reflection_pool = ReflectionPool()
        self.semantic_retriever = SemanticRetriever()
        self.few_shot_manager = MixedFewShotCache()

        self.learning = MultiTierLearning(
            reflections=self.reflection_pool,
            retriever=self.semantic_retriever,
            few_shot_manager=self.few_shot_manager,
            **learning_cfg,
        )

        planners = {
            "least_to_most": LeastToMostPlanner(),
            #"few_shot": FewShotPlanner(),
            #"cot_decomp": CoTDecompPlanner(),
            #"fast_minimal": FastMinimalPlanner(),
        }
        self.planner_controller = PlanningStrategyController(planners=planners)
        self._last_planner: Optional[str] = None

        self.reasoning_controller = ReasoningStrategyMetaController(
            llm=llm,
            reasoner_map={k: v for k, v in REASONER_FACTORY.items() if v is not None},
        )
        self._reasoner_cache: dict[str, Any] = {}
        self._last_strategy: Optional[str] = None

        self.reflection_policy = ReflectionPolicy(self.profile)

        self.llm = llm

    @staticmethod
    def _parse_profile_and_learning(profile: Optional[Any]) -> Tuple[Profile, Dict[str, Any]]:
        from agents_modules.profiling import (
            BasicInfo,
            PsychTraits,
            CooperationStyle,
            RiskTolerance,
            CommunicationStyle,
        )

        learning_cfg: Dict[str, Any] = {}

        if profile is None:
            return Profile.default(), learning_cfg

        if isinstance(profile, Profile):
            return profile, learning_cfg

        if isinstance(profile, dict):
            p_dict = deepcopy(profile)
            for k in ("reflect_every", "summarise_every"):
                if k in p_dict:
                    learning_cfg[k] = int(p_dict.pop(k))

            basic_d = p_dict.pop("basic", None)
            psych_d = p_dict.pop("psych", None)
            relations_d = p_dict.pop("relations", None)

            def _build_basic(d: Optional[Dict[str, Any]]) -> BasicInfo:
                if d is None:
                    return Profile.default().basic
                return BasicInfo(**d)

            def _build_psych(d: Optional[Dict[str, Any]]) -> PsychTraits:
                if d is None:
                    return Profile.default().psych
                return PsychTraits(
                    cooperation=CooperationStyle(d["cooperation"]),
                    risk_tolerance=RiskTolerance(d["risk_tolerance"]),
                    exploration_rate=float(d["exploration_rate"]),
                    communication=CommunicationStyle(d["communication"]),
                    privacy_keywords=d.get("privacy_keywords", []),
                )

            basic = _build_basic(basic_d)
            psych = _build_psych(psych_d)
            rels = relations_d or []

            prof = Profile(basic=basic, psych=psych, relations=rels)

            for k, v in p_dict.items():
                if hasattr(prof, k):
                    setattr(prof, k, v)
            return prof, learning_cfg

        return Profile.default(), learning_cfg

    # =============================
    # Planning API
    # =============================
    def plan(
            self,
            goal: str,
            context: Dict[str, Any],
            action_registry: dict = None
    ) -> List[Dict[str, Any]]:
        ctx_label = (
            context.get("task_type")
            or context.get("domain")
            or context.get("project")
            or "default"
        )
        self.planner_controller.current_context = ctx_label
        planner_name = self.planner_controller.select_planner(ctx_label)
        planner = (self.planner_controller.planners.get(planner_name)
                   or self.planner_controller.planners["least_to_most"])
        available_steps = list(action_registry.keys()) if action_registry else []
        subtasks = planner.decompose(
            goal=goal,
            context=context,
            llm=self.llm,
            available_steps=available_steps
        )
        self._last_planner = planner_name
        return subtasks

    def get_available_planners(self):
        return self.planner_controller.planners

    # =============================
    # Reasoning API
    # =============================
    def reason(
            self,
            observation: str,
            ctx: Dict[str, Any]
    ) -> Dict[str, Any]:
        self.reasoning_controller.on_observation(observation)
        strategy_name = self.reasoning_controller.select()
        self._last_strategy = strategy_name

        if strategy_name not in self._reasoner_cache:
            cls = self.reasoning_controller.reasoner_map.get(strategy_name) or self.reasoning_controller.reasoner_map["cot"]
            self._reasoner_cache[strategy_name] = cls()
        reasoner = self._reasoner_cache[strategy_name]

        if "context_snips" not in ctx:
            ctx["context_snips"] = self.semantic_retriever.search(observation, k=3) or []

        # thought: str
        thought = reasoner.think(observation, {"llm": self.llm, **ctx})
        # decision: {"type": "message", "content": answer}
        decision = reasoner.decide(thought, {"llm": self.llm, **ctx})

        return {
            "strategy": strategy_name,
            "thought": thought,
            "decision": decision
        }

    @staticmethod
    def get_reasoner_factory():
        return REASONER_FACTORY

    @staticmethod
    def build_custom_reasoner(name: str, **kwargs):
        return build_reasoner(name, **kwargs)

    # =============================
    # Learning API
    # =============================
    def learn_immediate(self, obs: str, *, task_id: str, agent_id: str, update_few_shot: bool = True):
        return self.learning.immediate(obs=obs, task_id=task_id, agent_id=agent_id, update_few_shot=update_few_shot)

    def learn_short_term(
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
            used_reasoner_name: str
    ):
        return self.learning.short_term(
            thought=thought,
            action=action,
            result=result,
            goal=goal,
            task_type=task_type,
            strategy=strategy,
            task_id=task_id,
            agent_id=agent_id,
            llm=self.llm,
            meta_strategy_controller=self.reasoning_controller,
            used_reasoner_name=used_reasoner_name,
        )

    def learn_long_term(self, episodes: List[str], *, task_id: str, agent_id: str):
        return self.learning.long_term(episodes=episodes, task_id=task_id, agent_id=agent_id, llm=self.llm)

    def learn_task_feedback(
            self,
            feedback: Dict[str, Any],
            *,
            task_id: str,
            agent_id: str,
            strategy: Optional[str] = None,
            planner_name: Optional[str] = None
    ):
        mem_item = self.learning.task_feedback(feedback=feedback, task_id=task_id, agent_id=agent_id)

        reward_r = self.reasoning_controller.compute_task_feedback_score(feedback)
        self.reasoning_controller.on_result(strategy or self._last_strategy or "cot", reward_r)

        if hasattr(self.planner_controller, "compute_task_feedback_score"):
            reward_p = self.planner_controller.compute_task_feedback_score(feedback)
            self.planner_controller.update_reward(planner_name or self._last_planner or "least_to_most", reward_p)
        return mem_item

    @staticmethod
    def analyze_failure(*args, **kwargs):
        return MultiTierLearning.analyze_failure_paths(*args, **kwargs)

    def get_few_shot_examples(self):
        return self.few_shot_manager.get_combined_cache()

    # =============================
    # Reflection & Retrieval API
    # =============================
    def add_reflection(
            self,
            level: str,
            content: str,
            meta: Dict[str, Any]
    ):
        self.reflection_pool.add(level, content, meta)
        payload = {
            "level": level,
            "content": content,
            "meta": meta,
        }
        self.semantic_retriever.add(content, payload)

    def get_reflection(self, query: str, k: int = 3, meta_key: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.reflection_pool.retrieve(query=query, k=k, meta_key=meta_key)

    def semantic_snippets(self, query: str, k: int = 3):
        return self.semantic_retriever.search(query, k)

    # =============================
    # Meta-Controller Helpers
    # =============================
    def update_planner_reward(self, planner_name: str, reward: float):
        self.planner_controller.update_reward(planner_name, reward)

    def decay_reasoner_weights(self, factor: float = 0.99):
        self.reasoning_controller.decay_weights(factor)

    def feedback_reasoner_reflection(self, strategy: str, reflection_meta: Dict[str, Any], reward: float = 0.1):
        self.reasoning_controller.feedback_from_reflection(strategy, reflection_meta, base_reward=reward)

    def report_status(self) -> Dict[str, Any]:
        return {
            "planner": self.planner_controller.report() if hasattr(self.planner_controller, "report") else {},
            "reasoner": self.reasoning_controller.report() if hasattr(self.reasoning_controller, "report") else {},
            "learning": {
                "few_shot_cache_size": len(self.few_shot_manager.get_combined_cache())
            },
            "reflection_pool": {"current_size": len(self.reflection_pool.pool)},
        }
