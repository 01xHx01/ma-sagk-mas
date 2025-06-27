"""
@File: cognition_adapter$.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import time
from typing import Optional

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from .event_bus import EventBus
from .world_model_base import WorldModelBase
from .constants import SAVE_THRESHOLD_TRANSITION
from .state_model import StateModelV2
from .transition_model import TransitionModelV3
from agents_modules.memory.memory_base import MemoryModule

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================

# ===================================================================
#                             UTILS
# ===================================================================

# ===================================================================
#                             CLASS: CognitionAdapter
# ===================================================================
class CognitionAdapter:
    def __init__(self, world_model):
        self.world_model = world_model

    def insert_prediction(self, current_state: dict, planned_action: str) -> dict:
        """Insert World Model prediction into cognition/planning loop."""
        predicted_state = self.world_model.predict_future(current_state, planned_action)
        return predicted_state

    def apply_feedback(self, feedback_data: dict) -> None:
        """Apply feedback from cognition reflection to a world model."""
        self.world_model.correct_model(feedback_data)

# ===================================================================
#                             CLASS: MemoryAdapter
# ===================================================================
class MemoryAdapter:
    def __init__(
            self,
            memory_system: MemoryModule,
            event_bus: Optional[EventBus] = None,
    ):
        self.memory = memory_system
        self.event_bus = event_bus

    def save_state(
            self,
            state: dict,
            use_task_scope: bool = True
    ) -> None:
        task_id = state.get("task_context", {}).get("task_id", "unknown_task")

        if use_task_scope:
            wm = self.memory.start_task(task_id)
            wm.add_scratchpad(str(state))
        else:
            event = {
                "task_id": task_id,
                "type": "world_state",
                "content": str(state),
                "meta": {}
            }
            self.memory.write_event(event)

        if self.event_bus:
            self.event_bus.fire('world_state_saved', {
                "task_id": task_id,
                "content": str(state)
            })

    def save_transition(
            self,
            transition_data: dict,
            score: float = 1.0,
            use_task_scope: bool = True,
    ) -> None:
        task_id = transition_data.get("source_state", {}).get("task_context", {}).get("task_id", "unknown_task")
        if score >= SAVE_THRESHOLD_TRANSITION:
            if use_task_scope:
                wm = self.memory.start_task(task_id)
                wm.add_scratchpad(str(transition_data))
            else:
                event = {
                    "task_id": task_id,
                    "type": "state_transition",
                    "content": str(transition_data),
                    "score": score,
                    "meta": transition_data.get("metadata", {})
                }
                self.memory.write_event(event)

            if self.event_bus:
                self.event_bus.fire('high_value_transition_saved', {
                    "task_id": task_id,
                    "content": str(transition_data)
                })

    def load_recent_states(
            self,
            top_k: int = 5
    ) -> list:
        return self.memory.retrieve_semantic("world_state", top_k=top_k)

    def load_recent_transitions(
            self,
            top_k: int = 5
    ) -> list:
        return self.memory.retrieve_scenario("state_transition", top_k=top_k)

    def replay_states_to_state_model(
            self,
            state_model: StateModelV2,
            top_k: int = 50
    ):
        states = self.load_recent_states(top_k)
        for item in states:
            state_model.update_state(eval(item.get("content", "{}")))

    def replay_transitions_to_transition_model(
            self,
            transition_model: TransitionModelV3,
            top_k: int = 100):
        transitions = self.load_recent_transitions(top_k)
        for item in transitions:
            t_data = eval(item.get("content", "{}"))
            transition_model.record_transition(
                t_data.get("source_state", {}),
                t_data.get("action", "unknown"),
                t_data.get("target_state", {})
            )

# ===================================================================
#                             CLASS: PerceptionAdapter
# ===================================================================
class PerceptionAdapter:
    def __init__(self, perception_module):
        self.perception = perception_module

    def get_abstract_state(self, raw_input) -> dict:
        """Run perception module and return abstract state."""
        perception_output = self.perception(raw_input)
        return perception_output.get("events", {})

# ===================================================================
#                             CLASS: ProfileAdapter
# ===================================================================
class ProfileAdapter:
    def __init__(self, memory_system, event_bus=None):
        self.memory = memory_system
        self.event_bus = event_bus

    def save_profile(self, profile, agent_id: str) -> None:
        profile_text = profile.build_system_prompt()
        item = {
            "type": "agent_profile",
            "content": profile_text,
            "metadata": {
                "agent_id": agent_id,
                "timestamp": time.time()
            }
        }
        self.memory.add_dialogue(item, )
        if self.event_bus:
            self.event_bus.fire('agent_profile_saved', item)

    def load_profile(self, agent_id: str) -> list:
        # Simple query for demonstration purposes
        results = self.memory.retrieve("agent_profile", top_k=5)
        return [item for item in results if item.get("metadata", {}).get("agent_id") == agent_id]
