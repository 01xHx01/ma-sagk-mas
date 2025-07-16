# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import logging
from typing import Any, Dict, Optional, List, Tuple, Type
from pydantic import BaseModel

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from .context_schema import ContextSchema
from .got_manager import GoTManager
from .learning import MultiTierLearning, ImmediateLearningManager
from .reasoning_meta_strategy_controller import ReasoningStrategyMetaController, load_reward_config
from .planning_meta_strategy_controller import PlanningStrategyController
from .planning import PLANNER_FACTORY, build_planner
from .reasoning import REASONER_FACTORY, build_reasoner
from src.agents_modules.profiling import Profile
from src.agents_modules.memory.memory_item import MemoryItem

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

        self.immediate_mgr = ImmediateLearningManager()
        self.learning = MultiTierLearning(
            immediate_mgr=self.immediate_mgr,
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
            action_registry: dict = None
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

        available_steps = list(action_registry.keys()) if action_registry else []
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
            schema: Optional[Type[BaseModel]] = None
    ) -> Dict[str, Any]:
        ctx_label = scenario
        logger.debug(f"[Reason] Context label: {ctx_label}, Observation: {observation}")

        self.reasoning_controller.select_or_create_by_scenario(ctx_label)
        strategy_name = self.reasoning_controller.select()
        logger.info(f"[Reason] Selected strategy: {strategy_name}")

        if strategy_name not in self._reasoner_cache:
            cls = self.reasoning_controller.agent_map.get(strategy_name) or self.reasoning_controller.agent_map["cot"]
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
        return {"strategy": strategy_name, "thought": thought, "decision": decision}

    def learn_immediate(
            self,
            refined_fewshots: List[str],
            strategy: str,
            task_type: str,
    ):
        logger.info(f"[Learn Immediate] Strategy: {strategy}, Task type: {task_type}, Fewshots count: {len(refined_fewshots)}")
        output = self.learning.immediate(refined_fewshots=refined_fewshots, strategy=strategy, task_type=task_type)
        logger.debug(f"[Learn Immediate] Output: {output}")
        return output

    def learn_short_term(
            self,
            thought: str,
            action: Dict[str, Any],
            result: Dict[str, Any],
            *,
            level: str,
            context: ContextSchema,
            strategy: str,
            task_id: str,
            agent_id: str,
            used_reasoner_name: str
    ) -> Tuple[dict, Optional[Dict[str, Any]]]:
        logger.debug(f"[Learn Short Term] Level determined: {level}")

        learning_output = self.learning.short_term(
            thought=thought,
            action=action,
            result=result,
            task_type=context.task_type,
            strategy=strategy,
            task_id=task_id,
            agent_id=agent_id,
            used_reasoner_name=used_reasoner_name,
            used_planner_name=self._last_planner or "least_to_most",
            registered_reasoners=self.reasoning_controller.agent_map,
            reasoner_weights=self.reasoning_controller.cfg.get(self.reasoning_controller.current_context, {}),
            registered_planners=self.planner_controller.agent_map,
            planner_weights=self.planner_controller.cfg.get(self.planner_controller.current_context, {}),
            level=level,
        )
        logger.debug(f"[Learn Short Term] Output: {learning_output}")

        context.last_reflection = learning_output.get("reflection_layer")
        context.meta_strategy_advice = learning_output.get("meta_strategy_feedback")
        logger.debug(f"[Learn Short Term] Updated context reflection and meta strategy advice")

        correction_payload = learning_output.get("correction_payload")
        meta_strategy_feedback = learning_output.get("meta_strategy_feedback")

        if meta_strategy_feedback:
            for fb in meta_strategy_feedback.reasoner_feedback or []:
                self.reasoning_controller.update_reasoner(fb.name, fb.suggested_reward)
            for fb in meta_strategy_feedback.planner_feedback or []:
                self.planner_controller.update_planner(fb.name, fb.suggested_reward)

        return learning_output, correction_payload

    def learn_long_term(self, episodes: List[MemoryItem], *, task_id: str, agent_id: str):
        logger.info(f"[Learn Long Term] Task: {task_id}, Agent: {agent_id}, Episodes count: {len(episodes)}")
        output = self.learning.long_term(episodes=episodes, task_id=task_id, agent_id=agent_id)
        logger.debug(f"[Learn Long Term] Output: {output}")
        return output

    def learn_task_feedback(
            self,
            feedback: Dict[str, Any],
            *,
            context: ContextSchema,
            agent_id: str,
            strategy: Optional[str] = None,
            planner_name: Optional[str] = None
    ):
        logger.info(f"[Learn Task Feedback] Agent: {agent_id}, Feedback keys: {list(feedback.keys())}")

        cfg = load_reward_config()
        alpha = cfg.get("alpha", 0.7)
        external_reward_r = self.reasoning_controller.compute_task_feedback_score(feedback)

        internal_reward_r = 0.1

        if context.meta_strategy_advice:
            for fb in context.meta_strategy_advice.get("reasoner_feedback", []):
                if fb.name == (strategy or self._last_reasoner or "cot"):
                    internal_reward_r = fb.suggested_reward
            for fb in context.meta_strategy_advice.get("planner_feedback", []):
                if fb.name == (planner_name or self._last_planner or "least_to_most"):
                    internal_reward_p = fb.suggested_reward

        final_reward_r = alpha * internal_reward_r + (1 - alpha) * external_reward_r
        logger.debug(f"[Learn Task Feedback] Final reasoner reward: {final_reward_r}")

        self.reasoning_controller.on_result(strategy or self._last_reasoner or "cot", final_reward_r)

        if hasattr(self.planner_controller, "compute_task_feedback_score"):
            reward_p = self.planner_controller.compute_task_feedback_score(feedback)
            logger.debug(f"[Learn Task Feedback] Planner reward: {reward_p}")
            self.planner_controller.update_reward(planner_name
                                                  or self._last_planner
                                                  or "least_to_most",
                                                  reward_p)

    def update_context(self, context_label: str):
        logger.info(f"[Update Context] Context label: {context_label}")
        self.planner_controller.select_or_create_by_scenario(context_label)
        self.reasoning_controller.select_or_create_by_scenario(context_label)

    def update_meta_strategy(self, planner_name: Optional[str], planner_reward: float, reasoner_name: Optional[str], reasoner_reward: float, reflection_meta: Optional[Dict[str, Any]] = None):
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
            "learning": {
                "few_shot_cache_size": len(self.immediate_mgr.fewshot_pool)
            },
        }
        logger.debug(f"[Report Status] {status}")
        return status

# ===================================================================
#                             CLASS: CognitionBaseGraph
# ===================================================================
class CognitionBaseGraph:
    def __init__(self, llm, profile: Optional[Any] = None):
        self.llm = llm

        self.immediate_mgr = ImmediateLearningManager()
        self.learning = MultiTierLearning(immediate_mgr=self.immediate_mgr, llm=self.llm)

        self.planner_controller = PlanningStrategyController(
            planners={k: v for k, v in PLANNER_FACTORY.items() if v is not None},
        )

        self.reasoning_controller = ReasoningStrategyMetaController(
            reasoner_map={k: v for k, v in REASONER_FACTORY.items() if v is not None},
        )

        self.got_manager = GoTManager()
        self._last_thought_id: Optional[str] = None

    def plan(self, goal: str, context: Dict[str, Any], action_registry: dict = None) -> List[Dict[str, Any]]:
        planner_name = self.planner_controller.select()
        planner = self.planner_controller.agent_map.get(planner_name) or self.planner_controller.agent_map[
            "least_to_most"]
        available_steps = list(action_registry.keys()) if action_registry else []
        subtasks = planner.decompose(goal=goal, context=context, llm=self.llm, available_steps=available_steps)
        return subtasks

    def reason(self, observation: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
        strategy_name = self.reasoning_controller.select()

        if strategy_name not in self.reasoning_controller.agent_map:
            cls = self.reasoning_controller.agent_map.get(strategy_name) or self.reasoning_controller.agent_map[
                "cot"]
            self.reasoning_controller.agent_map[strategy_name] = cls()
        reasoner = self.reasoning_controller.agent_map[strategy_name]

        if "context_snips" not in ctx:
            ctx["context_snips"] = []

        thought = reasoner.think(observation, {"llm": self.llm, **ctx})
        decision = reasoner.decide(thought, {"llm": self.llm, **ctx})

        node_id = self.got_manager.add_thought(
            content=thought,
            parent_ids=[] if not self._last_thought_id else [self._last_thought_id],
            score=0.5,
            level="low",
            meta={"strategy": strategy_name, "task_id": ctx.get("task_id")}
        )
        self._last_thought_id = node_id

        return {
            "strategy": strategy_name,
            "thought": thought,
            "decision": decision
        }

    def learn_short_term(self, thought: str, action: Dict[str, Any], result: Dict[str, Any], *,
                         goal: str, context: ContextSchema, strategy: str, task_id: str, agent_id: str,
                         used_reasoner_name: str) -> Tuple[dict, Optional[Dict[str, Any]]]:

        learning_output = self.learning.short_term(
            thought=thought,
            action=action,
            result=result,
            task_type=context.task_type,
            strategy=strategy,
            task_id=task_id,
            agent_id=agent_id,
            used_reasoner_name=used_reasoner_name,
            used_planner_name=self.planner_controller.select(),
            registered_reasoners=self.reasoning_controller.agent_map,
            reasoner_weights=self.reasoning_controller.cfg.get(self.reasoning_controller.current_context, {}),
            registered_planners=self.planner_controller.agent_map,
            planner_weights=self.planner_controller.cfg.get(self.planner_controller.current_context, {}),
            level="mid",
        )

        if self._last_thought_id:
            score = 1.0 if not result.get("error") else 0.2
            self.got_manager.graph.nodes[self._last_thought_id].score = score

        self.got_manager.prune_low_score(threshold=0.3)

        return learning_output, learning_output.get("correction_payload")

    def export_thought_graph(self) -> Dict:
        return self.got_manager.export_graph()

import networkx as nx
import matplotlib.pyplot as plt

def plot_thought_graph(graph_data: Dict):
    G = nx.DiGraph()

    for node_id, node in graph_data["nodes"].items():
        label = f"{node_id[:4]}: {node['score']:.2f}"
        G.add_node(node_id, label=label)

    for node_id, node in graph_data["nodes"].items():
        for child_id in node["children_ids"]:
            G.add_edge(node_id, child_id)

    pos = nx.spring_layout(G)
    labels = nx.get_node_attributes(G, 'label')
    nx.draw(G, pos, with_labels=True, labels=labels, node_size=2000, node_color='lightblue', font_size=8, arrows=True)
    plt.show()