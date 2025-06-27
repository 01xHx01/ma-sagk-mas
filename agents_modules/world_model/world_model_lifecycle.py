"""
@File: world_model_lifecycle$.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Internal Application Modules ==========
from .state_model import StateSchema
# ===================================================================
#                             CLASS: WorldModelLifecycle
# ===================================================================
class WorldModelLifecycle:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self, world_model, memory_adapter=None, adapter_registry=None, event_bus=None):
        self.world_model = world_model
        self.memory_adapter = memory_adapter
        self.adapter_registry = adapter_registry
        self.event_bus = event_bus

        # Hooks for cognition/meta-strategy controller
        self.on_cycle_completed_hook = None
        self.on_feedback_applied_hook = None

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def run_cycle(
            self,
            perception_output: dict,
            action: str,
            target_state: StateSchema,
            reward: float = 1.0,
            probability: float = 1.0
    ):
        if hasattr(target_state, 'model_dump'):
            target_state = target_state.model_dump()
        elif target_state is None:
            target_state = {}
        current_state = self.world_model.update_state(perception_output)

        self.world_model.update_transition(
            source_state=current_state,
            action=action,
            target_state=target_state,
            reward=reward,
            probability=probability
        )

        # Save to memory
        memory_adapter = self.adapter_registry.get_adapter("memory") if self.adapter_registry else self.memory_adapter
        if memory_adapter:
            task_id = current_state.get("task_context", {}).get("task_id", "unknown_task")
            memory_adapter.save_state(current_state, task_id=task_id)

            transition_data = {
                "source_state": current_state,
                "action": action,
                "target_state": target_state,
                "metadata": {
                    "reward": reward,
                    "probability": probability
                }
            }
            memory_adapter.save_transition(transition_data, task_id=task_id, score=reward)

        if self.event_bus:
            self.event_bus.fire('cycle_completed', {
                "current_state": current_state,
                "action": action,
                "target_state": target_state
            })

        if callable(self.on_cycle_completed_hook):
            self.on_cycle_completed_hook(
                current_state=current_state,
                action=action,
                target_state=target_state
            )

    def apply_feedback(self, failed_action: str, feedback_data: dict, reflection_meta: dict = None):
        self.world_model.apply_feedback(
            failed_action=failed_action,
            feedback_data=feedback_data,
            reflection_meta=reflection_meta
        )

        if self.event_bus:
            self.event_bus.fire('feedback_applied', {
                "failed_action": failed_action,
                "feedback_data": feedback_data
            })

        if callable(self.on_feedback_applied_hook):
            self.on_feedback_applied_hook(
                failed_action=failed_action,
                feedback_data=feedback_data,
                reflection_meta=reflection_meta
            )
