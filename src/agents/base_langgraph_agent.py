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
from typing import Any, Dict, Literal, Optional, TypedDict
from pydantic import BaseModel

# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class GraphAgent(ABC):
    """
    Base class for agents powered by LangGraph.

    Simplified from ExperimentalAgent:
    - Removed GUI perception, human-review, experiment logger.
    - Retained: Profile / Memory / Cognition / WorldModel / ActionSystem.
    - Subclasses must implement `build_graph()` to define internal state graph.
    """

    class AgentState(TypedDict):
        """
        Lightweight agent state passed through LangGraph.

        Attributes:
            world_state (dict): Current state of the simulated environment.
            input (Any): Input to the agent at the beginning of the episode.
            output (Any): Final output after reasoning and action.
            loop_count (int): Step counter for loop-limited execution.
            status (Literal): Execution status of the agent.
        """
        world_state: Optional[Dict[str, Any]]
        input: Optional[Any]
        output: Optional[Any]
        loop_count: Optional[int]
        status: Optional[Literal["init", "running", "done"]]

    def __init__(
        self,
        profile,
        world_model,
        memory=None,
        cognition=None,
        action_sys=None,
        *,
        max_loops: int = 20,
        llm_temperature: float = 0.0
    ):
        """
        Initialize the core agent components.

        Args:
            profile: Agent's static role/identity definition.
            world_model: WorldModel interface (perception + belief system).
            memory: Optional memory system.
            cognition: Optional reasoning/decision-making module.
            action_sys: Optional system for action generation.
            max_loops (int): Max reasoning cycles allowed per episode.
            llm_temperature (float): Temperature setting for internal LLM use.
        """
        self.profile = profile
        self.world_model = world_model
        self.memory = memory
        self.cognition = cognition
        self.action_sys = action_sys
        self.max_loops = max_loops
        self.llm_temperature = llm_temperature

        # Subclasses must define self.graph via build_graph()
        self.graph = self.build_graph()

    @abstractmethod
    def build_graph(self):
        """
        Build and return the compiled LangGraph object.

        This defines the agent's reasoning/action flow.
        """
        sg = StateGraph(self.AgentState)
        return sg.compile()

    async def run_once(self, input_: Any = None) -> Dict[str, Any]:
        """
        Execute the agent's reasoning graph for one episode.

        Args:
            input_ (Any): Input to the episode (e.g., world observation).

        Returns:
            Dict[str, Any]: Final agent state after graph execution.
        """
        if isinstance(input_, dict):
            initial_state = self.AgentState(**input_)
        else:
            initial_state = self.AgentState(input=input_)

        result = await self.graph.ainvoke(initial_state)

        return result