from .base_agent import BaseAgent

class CoordinatorAgent(BaseAgent):
    def perceive(self, *args, **kwargs):
        return kwargs.get("decisions", {})

    def decide(self, observation: dict) -> dict:
        return {"final_plan": observation}

    def act(self, decision: dict):
        return f"[Coordinator] Final merged strategy: {decision}"
