# ===================================================================
#                             IMPORTS
# ===================================================================
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

# ===================================================================
#                             CLASS: BaseAgent
# ===================================================================
class BaseAgent(ABC):

    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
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
            "mem": self.memory.stm,
            "wm": self.world_model,
            "emo": {},
            "goal": {},
            "rew": {}
        }
        self.last_observation = None
        self.last_action = None

    # ------------------------------------------------------------------ #
    #                       Module 1: Profiling
    # ------------------------------------------------------------------ #
    def get_profile(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def describe(self) -> str:
        """Returns the agent's profile, role, and personalized behavior settings"""
        pass

    # ------------------------------------------------------------------ #
    #                       Module 2: Perception
    # ------------------------------------------------------------------ #
    @abstractmethod
    def perceive(self, input_data: Any) -> Dict[str, Any]:
        """Perceive input and generate structured observations"""
        pass

    # ------------------------------------------------------------------ #
    #     Module 2: Module 3: Cognition (Learning, Reasoning, Planning)
    # ------------------------------------------------------------------ #
    @abstractmethod
    def think(
            self,
            observation: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Process observations to perform reasoning, learning, planning, 
        and generate intermediate intentions or plans
        """
        pass

    @abstractmethod
    def reasoning(self,observation: Dict[str, Any]) -> Dict[str, Any]:
        pass

    @abstractmethod
    def planning(self, goal: str) -> Any:
        pass

    @abstractmethod
    def learning(self, observation: Dict[str, Any], thought: Dict[str, Any], action: Dict[str, Any], result: Dict[str, Any]) -> None:
        pass

    # ------------------------------------------------------------------ #
    #                          Module 4: Memory
    # ------------------------------------------------------------------ #
    @abstractmethod
    def remember(self, key: str, value: Any) -> None:
        pass

    @abstractmethod
    def recall(self, key: str) -> Optional[Any]:
        pass

    # ------------------------------------------------------------------ #
    #                          Module 5: World Model
    # ------------------------------------------------------------------ #
    @abstractmethod
    def update_world_model(self, facts: Dict[str, Any]) -> None:
        pass

    # ------------------------------------------------------------------ #
    #                          Module 6: Action System
    # ------------------------------------------------------------------ #
    @abstractmethod
    def act(self, plan_or_intent: Dict[str, Any]) -> Any:
        """Perform actions and have an impact"""
        pass

    # ------------------------------------------------------------------ #
    #                          Agent Status Update
    # ------------------------------------------------------------------ #

    # ---------- Feedback ----------
    @abstractmethod
    def apply_feedback(self, failed_action: str, feedback_data: dict) -> None:
        pass

    # ---------- Reflexion / Meta ----------
    @abstractmethod
    def update_meta_strategy(self, result: Dict[str, Any]) -> None:
        pass

    # ---------- Mental State ----------
    def update_mental_state(self, updates: Dict[str, Any]) -> None:
        for key, value in updates.items():
            if key in self.mental_state:
                self.mental_state[key].update(value)
            else:
                self.mental_state[key] = value

    # ---------- Core Loop ----------
    @abstractmethod
    def run_task(self, task_id: str, goal: str, toolkit: Optional[dict] = None) -> None:
        pass