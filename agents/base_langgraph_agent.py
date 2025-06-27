"""
@File: base_langgraph_agent$.py
@Author: 10045
@Date: 2025/6/26
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

# ========== Third-Party Packages ==========
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph import StateGraph, END

# ========== Internal Application Modules ==========

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================

# ===================================================================
#                             UTILS & TYPES
# ===================================================================

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class BaseLangGraphAgent(ABC):
    def __init__(self,
                 name: str,
                 profile=None,
                 perception=None,
                 memory=None,
                 cognition=None,
                 world_model=None,
                 action_system=None):
        self.name = name
        self.profile = profile or self.default_profile()
        self.perception = perception
        self.memory = memory
        self.cognition = cognition
        self.world_model = world_model
        self.action_system = action_system

        self.mental_state = {
            "mem": getattr(self.memory, "stm", {}),
            "wm": self.world_model,
            "emo": {},
            "goal": {},
            "rew": {}
        }

    # ----------------- Profiling -----------------
    def describe(self) -> str:
        return self.profile.to_dict()

    def default_profile(self):
        from agents_modules.profiling import Profile
        return Profile.default()

    # ----------------- Perception Node -----------------
    def perception_node(self) -> Runnable:
        return RunnableLambda(self.perceive)

    @abstractmethod
    def perceive(self, input_data: Any) -> Dict[str, Any]:
        raise NotImplementedError

    # ----------------- Cognition Node -----------------
    def cognition_node(self) -> Runnable:
        return RunnableLambda(self.think)

    @abstractmethod
    def think(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def reasoning(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def planning(self, goal: str) -> Any:
        raise NotImplementedError

    @abstractmethod
    def learning(self, observation, thought, action, result):
        raise NotImplementedError

    # ----------------- Memory -----------------
    def memory_node(self) -> Runnable:
        return RunnableLambda(self.memory_process)

    @abstractmethod
    def memory_process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    # ----------------- World Model -----------------
    def world_model_node(self) -> Runnable:
        return RunnableLambda(self.update_world_model)

    @abstractmethod
    def update_world_model(self, facts: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    # ----------------- Action System -----------------
    def action_node(self) -> Runnable:
        return RunnableLambda(self.act)

    @abstractmethod
    def act(self, plan_or_intent: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    # ----------------- Feedback + Reflexion -----------------
    @abstractmethod
    def apply_feedback(self, failed_action: str, feedback_data: dict) -> None:
        raise NotImplementedError

    @abstractmethod
    def update_meta_strategy(self, result: Dict[str, Any]) -> None:
        raise NotImplementedError

    # ----------------- LangGraph Graph 构建 -----------------
    @abstractmethod
    def define_graph(self) -> StateGraph:
        raise NotImplementedError
