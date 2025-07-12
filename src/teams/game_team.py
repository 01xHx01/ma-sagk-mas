from typing import Sequence
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination

from src.agents.base_agent import BaseAgent
from src.agents import LLMEmbeddedAgent
from src.agents.graph_agent import GraphAgent
from src.meta_strategy import get_settings

from .team_builder import _WrappedAssistant, AutoGenTeamBuilder  

_cfg = get_settings()

class GameTeamBuilder(AutoGenTeamBuilder):
    """
    Build an agent team for game scenarios, based on BaseAgent encapsulated in AutoGen format.
    """
    SUPPORTED_ROLES = {
        "arm":       LLMEmbeddedAgent,
        "belt":      LLMEmbeddedAgent,
        "node":      LLMEmbeddedAgent,
        "assembler": LLMEmbeddedAgent,
        "graph-analyst": GraphAgent
    }

    @classmethod
    def build_team(cls, cfg: Sequence[dict], game_description: str | None = None) -> RoundRobinGroupChat:
        participants = []
        graph_memory = None
        
        for spec in cfg:
            if spec["role"] == "graph-analyst" and game_description:
                spec_copy = spec.copy()
                role = spec_copy.pop("role")
                agent_cls = cls.SUPPORTED_ROLES[role]
                graph_agent: GraphAgent = agent_cls(**spec_copy, role=role)
                suggestion = graph_agent.decide(game_description)
                print(f"[{graph_agent.name}] GraphAgent analyze the results: {suggestion}")
                graph_memory = suggestion
                break  # Only one graph-analyst expected

        for spec in cfg:
            if spec["role"] == "graph-analyst":
                continue  
            spec_copy = spec.copy()
            role = spec_copy.pop("role")
            model = spec_copy.pop("model", "gpt-4o")
            agent_cls = cls.SUPPORTED_ROLES.get(role, LLMEmbeddedAgent)

            base_agent: BaseAgent = agent_cls(**spec_copy, role=role, model=model)

            if graph_memory:
                base_agent.memorize(graph_memory, meta={"source": "graph-analyst"})

            wrapped = _WrappedAssistant(base_agent, model_name=model)
            participants.append(wrapped)

        termination = MaxMessageTermination(8)
        return RoundRobinGroupChat(participants=participants, termination_condition=termination)
