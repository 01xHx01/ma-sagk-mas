"""
@File: correction_model.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from pydantic import ValidationError

# ========== Internal Application Modules ==========
from .adapter import CognitionReflection
from src.agents_modules.memory.memory_item import MemoryItem

# ===================================================================
#                             CLASS: CorrectionModel
# ===================================================================
class CorrectionModel:
    def __init__(
            self,
            event_bus=None,
            transition_model=None,
    ):
        self.event_bus = event_bus
        self.transition_model = transition_model

    def apply_feedback(
            self,
            failed_action: str,
            feedback_data: MemoryItem,
            cognition_reflection: dict = None,
    ) -> None:
        print(f"Applying correction for action {failed_action} with feedback {feedback_data}")

        if not cognition_reflection:
            print("[CorrectionModel] No cognition_reflection provided, skipping correction.")
            return

        try:
            parsed = CognitionReflection(**cognition_reflection)
        except ValidationError as e:
            print(f"[CorrectionModel] Invalid cognition_reflection format: {e}")
            return

        # ---------- Corrected TransitionModel ----------
        source_state = parsed.meta.source_state
        target_state = parsed.meta.target_state
        adjust_type = parsed.adjust_transition.adjust_type
        value = parsed.adjust_transition.value

        from .state_model import StateSchema
        if isinstance(source_state, dict):
            source_state = StateSchema.model_validate(source_state)

        if isinstance(target_state, dict):
            target_state = StateSchema.model_validate(target_state)

        print(f"🔁 [CorrectionModel] Adjusting transition: type={adjust_type}, value={value}")

        if adjust_type == "probability":
            self.transition_model.update_edge_probability(source_state, target_state, value)
        elif adjust_type == "reward":
            self.transition_model.update_edge_reward(source_state, target_state, value)
        elif adjust_type == "disable":
            self.transition_model.disable_edge(source_state, target_state)

        # ---------- Event Bus Notification ----------
        adjust_item = MemoryItem(
            agent_id=feedback_data.agent_id,
            task_id=feedback_data.task_id or "unknown",
            type="feedback_correction",
            content=f"Corrected action {failed_action}",
            source="CorrectionModel",
            status=feedback_data.status,
            layer="WM",
            meta={
                "feedback": feedback_data,
                "reflection": cognition_reflection
            }
        )
        if self.event_bus:
            self.event_bus.fire("feedback_correction", adjust_item)

# ===================================================================
#                             CLASS: CorrectionModelTemplate
# ===================================================================
class CorrectionModelTemplate:
    @staticmethod
    def apply_feedback(failed_action: str, feedback_data: dict) -> None:
        """Apply feedback to adjust internal transition patterns."""
        print(f"Applying correction for action {failed_action} with feedback {feedback_data}")
