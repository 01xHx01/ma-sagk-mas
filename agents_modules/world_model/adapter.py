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
import json
import time
from typing import Optional
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import PromptTemplate

# ========== Internal Application Modules ==========
from config import WORLD_MODEL_DEFAULT_CFG, COGNITION_ADAPTER_PROMPT
from .event_bus import EventBus
from .state_model import StateSchema, StateModel
from .transition_model import TransitionModel
from agents_modules.memory.memory_base import MemoryModule
from agents_modules.memory.memory_item import MemoryItem

# ===================================================================
#                             CLASS: CognitionAdapter
# ===================================================================

# ========== Define Pydantic schema ==========
class AdjustTransition(BaseModel):
    adjust_type: str = Field(description="Type of adjustment: probability, reward, or disable")
    value: float = Field(description="Adjustment value")

class MetaInfo(BaseModel):
    source_state: dict
    target_state: dict

class CognitionReflection(BaseModel):
    adjust_transition: AdjustTransition
    meta: MetaInfo

# ========== CognitionAdapter ==========
class CognitionAdapter:
    def __init__(self, world_model=None):
        self.world_model = world_model

    def insert_prediction(self, current_state: dict, planned_action: str) -> dict:
        """Hook: Insert World Model prediction into cognition/planning loop."""
        print("[CognitionAdapter] insert_prediction hook called.")
        return {}

    @staticmethod
    def convert_reflection_to_correction(
            reflection_item: MemoryItem,
            llm
    ) -> dict:
        """
        Use an external LLM with LangChain Pydantic parser to generate a strict cognition_reflection structure.
        """
        print("[CognitionAdapter] convert_reflection_to_correction using LangChain parser.")

        if reflection_item.type != "reflection":
            return {}

        try:
            data = json.loads(reflection_item.content)
        except Exception as e:
            print(f"[Adapter] Failed to parse reflection content: {e}")
            return {}

        # Create parser
        parser = PydanticOutputParser(pydantic_object=CognitionReflection)

        # Create prompt
        prompt_template = COGNITION_ADAPTER_PROMPT
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["reflection"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        full_prompt = prompt.format_prompt(reflection=json.dumps(data, ensure_ascii=False)).to_string()

        try:
            llm_output = llm.invoke(full_prompt)
            parsed = parser.parse(llm_output.content)
            return parsed.model_dump()
        except Exception as e:
            print(f"[Adapter] LLM or parser failed: {e}")
            return {}

    def apply_feedback(self, feedback_data: dict) -> None:
        """Hook: Apply feedback from cognition reflection to World Model."""
        print("[CognitionAdapter] apply_feedback hook called.")
        pass

# ===================================================================
#                             CLASS: MemoryAdapter
# ===================================================================
class MemoryAdapter:
    def __init__(self, memory_system=None, event_bus=None):
        self.memory = memory_system
        self.event_bus = event_bus

    def save_state(self, state, use_task_scope: bool = True) -> None:
        """Hook: Save state to memory system."""
        print("[MemoryAdapter] save_state hook called.")
        pass

    def save_transition(self, transition_data: dict, score: float = 1.0, use_task_scope: bool = True) -> None:
        """Hook: Save transition data to memory system."""
        print("[MemoryAdapter] save_transition hook called.")
        pass

    def load_recent_states(self, top_k: int = 5) -> list:
        """Hook: Load recent states from memory."""
        print("[MemoryAdapter] load_recent_states hook called.")
        return []

    def load_recent_transitions(self, top_k: int = 5) -> list:
        """Hook: Load recent transitions from memory."""
        print("[MemoryAdapter] load_recent_transitions hook called.")
        return []

    def replay_states_to_state_model(self, state_model, top_k: int = 50):
        """Hook: Replay recent states to StateModel."""
        print("[MemoryAdapter] replay_states_to_state_model hook called.")
        pass

    def replay_transitions_to_transition_model(self, transition_model, top_k: int = 100):
        """Hook: Replay transitions to TransitionModel."""
        print("[MemoryAdapter] replay_transitions_to_transition_model hook called.")
        pass

# ===================================================================
#                             CLASS: ProfileAdapter
# ===================================================================
class ProfileAdapter:
    def __init__(self, memory_system=None, event_bus=None):
        self.memory = memory_system
        self.event_bus = event_bus

    def save_profile(self, profile, agent_id: str) -> None:
        """Hook: Save agent profile to memory."""
        print("[ProfileAdapter] save_profile hook called.")
        pass

    def load_profile(self, agent_id: str) -> list:
        """Hook: Load agent profile from memory."""
        print("[ProfileAdapter] load_profile hook called.")
        return []