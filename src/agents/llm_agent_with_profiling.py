from .base_agent import BaseAgent
from src.agents_modules.profiling import Profile, PromptBuilder

class ProfilingOnlyLLMAgent(BaseAgent):
    def __init__(self, profile: Profile):
        name = profile.basic.name
        super().__init__(name=name, profile=profile)
        self.system_prompt = PromptBuilder.build_system_prompt(profile)

    def describe(self) -> str:
        return self.system_prompt

    def perceive(self, input_data):
        raise NotImplementedError("Perception module not implemented.")

    def think(self, observation):
        raise NotImplementedError("Cognition module not implemented.")

    def act(self, plan_or_intent):
        raise NotImplementedError("Action module not implemented.")
