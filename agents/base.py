from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class BaseAgent(ABC):
    def __init__(self,
                 name: str,
                 profile=None,
                 perception=None,
                 cognition=None,
                 memory=None,
                 world_model=None,
                 action_system=None):
        self.name = name
        self.profile = profile
        self.perception = perception
        self.cognition = cognition
        self.memory = memory
        self.world_model = world_model
        self.action_system = action_system
        self.mental_state = {
            "mem": {},
            "wm": {},
            "emo": {},
            "goal": {},
            "rew": {}
        }
        self.last_observation = None
        self.last_action = None

    # Module 1: Profiling
    def get_profile(self) -> Dict[str, Any]:
        if hasattr(self.profile, "to_dict"):
            return self.profile.to_dict()
        return str(self.profile)

    @abstractmethod
    def describe(self) -> str:
        """Returns the agent's profile, role, and personalized behavior settings"""
        pass

    # Module 2: Perception
    @abstractmethod
    def perceive(self, input_data: Any) -> Dict[str, Any]:
        """Perceive input and generate structured observations"""
        pass

    # Module 3: Cognition (Learning, Reasoning, Planning)
    @abstractmethod
    def think(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process observations to perform reasoning, learning, planning, 
        and generate intermediate intentions or plans
        """
        pass

    # Module 4: Memory
    def remember(self, key: str, value: Any) -> None:
        if self.memory is not None:
            self.memory.store(key, value)
        else:
            self.mental_state["mem"][key] = value

    def recall(self, key: str) -> Optional[Any]:
        if self.memory is not None:
            return self.memory.retrieve(key)
        return self.mental_state["mem"].get(key)

    # Module 5: World Model
    def update_world_model(self, facts: Dict[str, Any]) -> None:
        if self.world_model is not None:
            self.world_model.update(facts)
        else:
            self.mental_state["wm"].update(facts)

    # Module 6: Action System
    @abstractmethod
    def act(self, plan_or_intent: Dict[str, Any]) -> Any:
        """Perform actions and have an impact"""
        pass

    # Agent Status Update
    def update_mental_state(self, updates: Dict[str, Any]) -> None:
        for key, value in updates.items():
            if key in self.mental_state:
                self.mental_state[key].update(value)
            else:
                self.mental_state[key] = value

# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----                 