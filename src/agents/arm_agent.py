from .llm_agent import LLMEmbeddedAgent

class ArmAgent(LLMEmbeddedAgent):
    def __init__(self, name="Arm", **kwargs):
        super().__init__(name, system_prompt="You are the raw material robot arm, deciding whether to pick up the material and choosing the sending path.", **kwargs)

    def perceive(self, sensor_input: str) -> str:
        return sensor_input

    def decide(self, obs: str) -> dict:
        response = super().decide(obs)
        return eval(response)

    def act(self, decision: dict) -> str:
        self.memorize(str(decision), {"type": "arm_decision"})
        return f"[{self.name}] decision: {decision}"
