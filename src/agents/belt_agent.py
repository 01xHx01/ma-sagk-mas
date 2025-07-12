from .llm_agent import LLMEmbeddedAgent

class BeltAgent(LLMEmbeddedAgent):
    def __init__(self, name="Belt", **kwargs):
        super().__init__(name, system_prompt="You are the conveyor belt, deciding whether to forward the material and in which direction.", **kwargs)
