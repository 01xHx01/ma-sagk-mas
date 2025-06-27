"""
@File: demo_world_model$.py
@Author: 10045
@Date: 2025/6/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Internal Application Modules ==========
from agents_modules.world_model.state_model import StateModelV2
from agents_modules.world_model.transition_model import TransitionModelV3
from agents_modules.world_model.correction_model import CorrectionModel
from agents_modules.world_model.world_model_lifecycle import WorldModelLifecycle
from agents_modules.world_model.adapter import (
    CognitionAdapter,
    MemoryAdapter,
    PerceptionAdapter
)
from agents_modules.world_model.event_bus import EventBus
from agents_modules.world_model.world_model_base import WorldModelBase
from agents_modules.profiling import Profile, BasicInfo,PsychTraits,SocialRelation,CooperationStyle,RiskTolerance,CommunicationStyle
from agents_modules.world_model.adapter_registry import AdapterRegistry
from agents_modules.memory.memory_base import MemoryModule
from agents_modules.perception import PerceptionModule

# ===================================================================
#                             MAIN
# ===================================================================

# === 1️⃣ Initialize core modules ===
profile = Profile(
    basic=BasicInfo(
        name="Agent_X",
        role="explorer",
        capabilities=["navigation", "observation"],
        description="An exploratory agent navigating unknown environments"
    ),
    psych=PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.MEDIUM,
        exploration_rate=0.75,
        communication=CommunicationStyle.CONCISE
    ),
    relations=[
        SocialRelation(
            target_agent_id="Agent_Y",
            relation=CooperationStyle.COMPETITIVE
        )
    ]
)
state_model = StateModelV2(profile)

transition_model = TransitionModelV3()
event_bus = EventBus()

correction_model = CorrectionModel(event_bus, transition_model)

world_model = WorldModelBase(state_model, transition_model, correction_model)

# === 2️⃣ Initialize adapters ===
perception_module = PerceptionModule("perception_schema_config.json")
perception_adapter = PerceptionAdapter(perception_module)

memory_system = MemoryModule(agent_id=profile.basic.name)
memory_adapter = MemoryAdapter(memory_system, event_bus)

cognition_adapter = CognitionAdapter(world_model)

adapter_registry = AdapterRegistry(
    perception_adapter=perception_adapter,
    memory_adapter=memory_adapter,
    cognition_adapter=cognition_adapter
)

# === 3️⃣ Initialize Lifecycle ===
lifecycle = WorldModelLifecycle(
    world_model=world_model,
    adapter_registry=adapter_registry,
    event_bus=event_bus
)

# Register hooks
def on_cycle_completed_hook(current_state, action, target_state):
    print(f"[HOOK] Cycle completed - Action: {action}")

def on_feedback_applied_hook(failed_action, feedback_data, reflection_meta):
    print(f"[HOOK] Feedback applied - Failed Action: {failed_action}")

lifecycle.on_cycle_completed_hook = on_cycle_completed_hook
lifecycle.on_feedback_applied_hook = on_feedback_applied_hook

# === 4️⃣ Run one cycle ===
raw_input = {
    "user_input": "Move to sector B2",
    "env_change": {"event": "door_open", "location": "sector_B", "entities": ["door"]},
    "self_state": {
        "task_id": "task_001",
        "role": "explorer",
        "task_status": "in_progress",
        "current_action": "navigating"
    }
}

# Perception phase
perception_output = perception_adapter.get_abstract_state(raw_input)

# Plan action
planned_action = "move_to_sector_B2"

# Run world model cycle
lifecycle.run_cycle(
    perception_output=perception_output,
    action=planned_action,
    target_state=None,
    reward=1.0,
    probability=0.9
)

# Predict future state
predicted_target_state = transition_model.predict(
    state_model.extract_state_features(perception_output),
    planned_action
)


# === 5️⃣ Apply feedback ===
reflection_meta = {
    "source_state": state_model.get_state(),
    "target_state": predicted_target_state,
    "adjust_type": "probability",
    "value": 0.7
}

feedback_data = {
    "failed_action": planned_action,
    "feedback_data": {
        "error": "obstacle_detected",
        "details": "Blocked by fallen debris"
    }
}

# Apply correction based on reflection
lifecycle.apply_feedback(
    failed_action=planned_action,
    feedback_data=feedback_data,
    reflection_meta=reflection_meta
)

print("\n✅ World Model Demo finished!")