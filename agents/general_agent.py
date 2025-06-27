"""
@File: general_agent$.py
@Author: 10045
@Date: 2025/6/26
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========

# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableLambda

# ========== Internal Application Modules ==========
from agents_modules.profiling import Profile
from agents_modules.perception.perception import PerceptionModule
from agents_modules.cognition.cognition_react_reflexion import CognitionModuleV2
from agents_modules.cognition.reasoning import CoTReasoner
from agents_modules.action_system.action_system_base import ActionSystem
from agents_modules.world_model.world_model_base import WorldModelBase
from agents_modules.memory.memory_base import MemoryModule
from agents_modules.world_model.state_model import StateModel
from agents_modules.world_model.transition_model import TransitionModel
from agents_modules.world_model.correction_model import CorrectionModel
from .base_langgraph_agent import BaseLangGraphAgent

# ===================================================================
#                             CLASS: GeneralAgent
# ===================================================================

class GeneralAgent(BaseLangGraphAgent):
    def __init__(
            self,
            name: str = "agent-general"
    ):
        profile = Profile.default()
        perception = PerceptionModule(
            name="perception",
        )
        memory = MemoryModule(
            agent_id=name,
            use_vectors= True,
            profile= profile,
        )

        state_model = StateModel(profile=profile)
        transition_model = TransitionModel()
        correction_model = CorrectionModel()
        world_model = WorldModelBase(
            state_model,
            transition_model,
            correction_model
        )

        reasoner_map = {"cot": CoTReasoner()}

        cognition = CognitionModuleV2(
            agent_id=name,
            world_model=world_model,
            memory=memory,
            perception_module=perception,
            profiling_module=profile,
            reasoner_map=reasoner_map
        )

        action_system = ActionSystem(
            memory,
            world_model,
            transition_model,
            correction_model,
            cognition,
            planner=cognition.planner,
            reasoner=cognition.reasoner,
            perception=perception
        )

        super().__init__(
            name=name,
            profile=profile,
            perception=perception,
            memory=memory,
            cognition=cognition,
            world_model=world_model,
            action_system=action_system
        )

    def perceive(self, input_data):
        return self.perception.graph.invoke(input_data)

    def think(self, observation):
        reasoning = self.cognition.reasoner.think(self.cognition, observation, context={})
        plan = self.cognition.planner.plan(self.cognition, goal=reasoning)
        return {
            "observation": observation,
            "thought": reasoning,
            "plan": plan
        }

    def reasoning(self, observation):
        return self.cognition.reasoner.think(self.cognition, observation, context={})

    def planning(self, goal):
        return self.cognition.planner.plan(self.cognition, goal)

    def learning(self, observation, thought, action, result):
        return self.cognition.learning.learn(observation, thought, action, result)

    def learning_node(self, state):
        obs = state.get("observation")
        thought = state.get("thought")
        act = state.get("action")
        result = state.get("result")
        self.cognition.learning.learn(obs, thought, act, result)
        return state

    def memory_process(self, state):
        observation = state.get("observation")
        if observation:
            self.memory.write_event(observation)
        return state

    def update_world_model(self, facts):
        return self.world_model.update_state(facts)

    def act(self, plan_or_intent):
        result = self.action_system.run_task(
            task_id="default_task",
            goal=plan_or_intent.get("goal", "demo-goal"),
            toolkit=plan_or_intent.get("toolkit", {})
        )
        return {
            "action": plan_or_intent,
            "result": result,
            "continue": result.get("continue", False)
        }

    def apply_feedback(self, failed_action, feedback_data):
        return self.action_system.feedback(failed_action, feedback_data)

    def archive_long_term(self, state):
        self.memory.write_event({"type": "long_term", "trace": state})
        return state

    def update_meta_strategy(self, result):
        return self.cognition.meta_strategy.update(result)

    def reflexion(self, state):
        thought = state.get("thought", "")
        action = state.get("action", {})
        result = state.get("result", {})
        self.task_id = state.get("task_id", "default_task")
        self.agent_id = state.get("agent_id", "default_agent")
        self.cognition.learning.short_term(self, thought, action, result)
        return state

    def define_graph(self) -> StateGraph:
        graph = StateGraph(dict)

        graph.add_node("perceive", RunnableLambda(self.perceive))
        graph.add_node("memory", RunnableLambda(self.memory_process))
        graph.add_node("think", RunnableLambda(self.think))
        graph.add_node("act", RunnableLambda(self.act))
        graph.add_node("reflexion", RunnableLambda(self.reflexion))
        graph.add_node("learn", RunnableLambda(self.learning_node))
        graph.add_node("long_term", RunnableLambda(self.archive_long_term))
        graph.add_node("meta", RunnableLambda(self.update_meta_strategy))
        graph.add_node("world_model", RunnableLambda(self.update_world_model))

        def should_continue(state):
            return state.get("continue", False)

        graph.set_entry_point("perceive")
        graph.add_node("profile", RunnableLambda(lambda x: self.profile.to_dict()))
        graph.add_edge("profile", "world_model")

        graph.add_edge("perceive", "memory")
        graph.add_edge("perceive", "world_model")
        graph.add_edge("memory", "think")

        graph.add_edge("world_model", "think")
        graph.add_edge("think", "act")
        graph.add_edge("act", "reflexion")
        graph.add_edge("act", "perceive")  # action feedback as new perception

        graph.add_edge("reflexion", "memory")
        graph.add_edge("reflexion", "meta")
        graph.add_edge("meta", "learn")

        # 学习归档
        graph.add_edge("learn", "long_term")
        graph.add_edge("long_term", "memory")

        graph.add_conditional_edges(
            source="long_term",
            path=should_continue,
            path_map={True: "perceive", False: END}
        )

        return graph

