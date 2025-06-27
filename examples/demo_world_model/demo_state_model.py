"""
@File: demo_state_model$.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle
)
from agents_modules.world_model.state_model import (
    StateModelV2,
    StateModelRunnable
)

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
profile = Profile(
    basic=BasicInfo(
        name="agent_007",
        role="observer",
        capabilities=["monitor", "report"],
        description="An intelligent observer agent."
    ),
    psych=PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.MEDIUM,
        exploration_rate=0.6,
        communication=CommunicationStyle.CONCISE
    )
)

state_model = StateModelV2(profile)

perception_output_1 = {
    "category": "user_input",
    "processed": {
        "intent": "clarify_request",
        "target": "robot_arm_1",
        "constraints": ["time < 5s", "priority high"]
    }
}

state_model.extract_state_features(perception_output_1)

perception_output_2 = {
    "category": "self_state",
    "processed": {
        "role": "observer",
        "task_status": "in_progress",
        "current_action": "monitoring"
    }
}
state_model.extract_state_features(perception_output_2)

perception_output_3 = {
    "category": "env_change",
    "processed": {
        "event": "conveyor_started",
        "location": "zone_3",
        "entities": ["robot_arm_1", "package_42"]
    }
}
state_model.extract_state_features(perception_output_3)

planner_observation = {
    "task_context": {
        "task_status": "paused",
        "pause_reason": "safety_check"
    },
    "agent_profile": {
        "custom_notes": "entered fallback mode"
    }
}
state_model.recursion_update_state(planner_observation)

# ===================================================================
#                             MAIN
# ===================================================================
print("=== Current State ===")
print(state_model.to_json())
checkpoint_name=state_model.save()
print("State saved to demo_agent_state.json")
state_model.reset_state()
print("=== After Reset ===")
print(state_model.to_json())
loaded_state_model = StateModelV2.load(profile,
                                       checkpoint_name,
                                       max_history=5)
print("=== Loaded State ===")
print(loaded_state_model.to_json())
print("=== Using Runnable ===")
state_runnable = StateModelRunnable(loaded_state_model)
result = state_runnable.invoke(perception_output_1)
print(result)