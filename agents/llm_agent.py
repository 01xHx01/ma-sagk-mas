from typing import Any
from .base import BaseAgent
from utils.llm_client import LLMClient

class LLMEmbeddedAgent(BaseAgent):
    def __init__(self, 
                 name: str, 
                 model: str = "gpt-4o", 
                 system_prompt: str | None = None,
                 **kwargs,
                 ):
    
        super().__init__(name, **kwargs)
        self.system_prompt = system_prompt or "You are a helpful AI agent."
        self._llm = LLMClient(model=model)
        print("LLM_agent is initialized.")

    # ------- BaseAgent overrides -------
    def perceive(self, user_input: str) -> str:
        return user_input

    def decide(self, observation: str) -> str:
        return self._llm.chat(
            system=self.system_prompt,
            user=observation,
            context=self.recall(observation, k=3)
        )

    def act(self, decision: str) -> str:
        self.memorize(decision, {"type": "dialog"})
        return decision
