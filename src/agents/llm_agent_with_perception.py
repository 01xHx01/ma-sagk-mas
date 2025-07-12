from .base_agent import BaseAgent
from src.agents_modules.profiling import Profile, PromptBuilder
from src.agents_modules.perception import PerceptionModule

class LLM_Agent_WithPerception(BaseAgent):
    def __init__(self, profile: Profile, perception_config: dict):
        system_name = profile.basic.name
        perception = PerceptionModule(
            name=system_name,
            model_name=perception_config.get("model_name", "gpt-4o"),
            temperature=perception_config.get("temperature", 0.2),
            schema_config_path=perception_config.get("schema_config_path")
        )
        super().__init__(
            name=system_name,
            profile=profile,
            perception=perception
        )
        self.system_prompt = PromptBuilder.build_system_prompt(profile)

    def describe(self) -> str:
        return self.system_prompt

    def perceive(self, input_data):
        return self.perception(input_data)

    def think(self, observation):
        raise NotImplementedError("Cognition module not implemented.")

    def act(self, plan_or_intent):
        raise NotImplementedError("Action module not implemented.")
