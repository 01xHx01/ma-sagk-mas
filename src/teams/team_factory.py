from __future__ import annotations

import asyncio
from typing import Sequence, Any

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient

from src.agents.base_agent import BaseAgent
from src.agents.graph_agent import GraphAgent
from src.agents import LLMEmbeddedAgent
from src.meta_strategy import get_settings

_cfg = get_settings()

# ────────────────────────────────────────────────────────────────
class _WrappedAssistant(AssistantAgent):
    """
    Package custom BaseAgent into AssistantAgent and make a backdoor speech.
    Autogen calls .arespond(...) → asynchronously.
    """
    def __init__(self, 
                 base: BaseAgent, 
                 model_name: str = "gpt-4o",
                 **kwargs: Any,
                 ):
        self._base = base
  
        model_client = OpenAIChatCompletionClient(model=model_name, 
                                                  api_key=_cfg.openai_api_key)
        super().__init__(name=base.name, model_client=model_client, **kwargs)

    async def arespond(self, message, sender):                # type: ignore[override]
        user_content = getattr(message, "content", str(message))
        print(f"📨 [{self._base.name}] received: {user_content}")
        print(f"⌛ [{self._base.name}] processing...")
        loop = asyncio.get_running_loop()
        answer = await loop.run_in_executor(None, self._base.run, user_content)
        
        return answer                  

# ──────────────────────────────────────────────────────────
class AutoGenTeamBuilder:
    """
    Encapsulate a set of business agents into Autogen GroupChat (polling).
    """
    SUPPORTED_ROLES = {   
        "graph-analyst": GraphAgent,
        "general":       LLMEmbeddedAgent,
        # Register more roles here
    }

    @classmethod
    def build_team(cls, cfg: Sequence[dict], task: str | None = None) -> RoundRobinGroupChat:
        participants = []
        
        for spec in cfg:
            if spec["role"] == "graph-analyst" and task:
                spec_copy = spec.copy()
                role   = spec_copy.pop("role")
                graph_agent: GraphAgent = cls.SUPPORTED_ROLES[role](**spec_copy, role=role)
                suggestion_from_graph_agent = graph_agent.decide(task)
                print(f"[{graph_agent.name}] (GraphAgent RAG Answer): {suggestion_from_graph_agent}")
                break
        for spec in cfg:
            if spec["role"] == "graph-analyst":
                continue
            spec_copy = spec.copy()
            role   = spec_copy.pop("role")
            model  = spec_copy.pop("model", "gpt-4o")               # Leave it to LLMEmbeddedAgent & wrapper
            agent_cls = cls.SUPPORTED_ROLES[role]

            base_agent: BaseAgent = agent_cls(**spec_copy, role=role, model=model)  # Create a custom Agent
            if suggestion_from_graph_agent:
                base_agent.memorize(suggestion_from_graph_agent, meta={"source": "graph-agent"})
            
            participants.append(_WrappedAssistant(base_agent, model)) 
        termination = MaxMessageTermination(6)    
        # Generate a simplest polling group; termination conditions can be added if necessary
        return RoundRobinGroupChat(participants=participants, termination_condition=termination)
