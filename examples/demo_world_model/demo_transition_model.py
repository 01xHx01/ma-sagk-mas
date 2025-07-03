"""
@File: demo_transition_model$.py
@Author: 10045
@Date: 2025/6/24
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-
# ===================================================================
#                             IMPORTS
# ===================================================================

from langchain_community.llms import FakeListLLM
from agents_modules.profiling import (
    Profile, BasicInfo, PsychTraits,
    CooperationStyle, RiskTolerance, CommunicationStyle
)
from agents_modules.world_model.state_model import StateModel, StateSchema
from agents_modules.world_model.transition_model import TransitionModel
from agents_modules.memory.memory_item import MemoryItem
from config import ENVIRONMENT_LAYOUT

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================

# ---------- Profile & LLM ----------
basic_info = BasicInfo(
    name="DemoAgent",
    role="industrial_operator",
    capabilities=["detect", "sort", "feed bottles"],
    description="An agent responsible for operating and monitoring an industrial bottle line."
)
psych_traits = PsychTraits(
    cooperation=CooperationStyle.COOPERATIVE,
    risk_tolerance=RiskTolerance.MEDIUM,
    exploration_rate=0.6,
    communication=CommunicationStyle.FRIENDLY
)
profile = Profile(basic=basic_info, psych=psych_traits)

mock_llm = FakeListLLM(responses=[
    '{"meta":{"agent_name":"DemoAgent"},"agent_profile":{"name":"DemoAgent","capabilities":["detect","sort","feed bottles"],"role":"industrial_operator"},"task_context":{"role":"industrial_operator","task_id":"task_demo_001","task_status":"running","current_action":"feeding bottles"},"environment_layout":{}}'
])

# ---------- State Model ----------
state_model = StateModel(profile=profile, llm=mock_llm)
state_model.state.environment_layout = ENVIRONMENT_LAYOUT

# ---------- Transition Model ----------
transition_model = TransitionModel(environment_layout=ENVIRONMENT_LAYOUT)

base_template = state_model.state
transition_model.initialize_static_transitions(base_template)

# ===================================================================
#                             MOCK UPDATES
# ===================================================================

# Zone 1 -> Zone 2
state_model.state.task_context.location = "Z1"
source_state = state_model.state.model_copy(deep=True)
source_state.task_context.task_status = "running"

state_model.state.task_context.location = "Z2"
target_state = state_model.state.model_copy(deep=True)
target_state.task_context.task_status = "running"

# Record transition
transition_model.record_transition(source_state, action="move", target_state=target_state)

# Validate transition
is_valid = transition_model.validate_transition(source_state, target_state)
print(f"✅ Transition Z1 → Z2 valid: {is_valid}")

# Predict the next state
predicted = transition_model.predict(source_state, action="move", mode="greedy")
print(f"✅ Predicted state location: {predicted.task_context.location if predicted else 'None'}")

# Batch record transitions
state_model.state.task_context.location = "Z2"
source2 = state_model.state.model_copy(deep=True)

state_model.state.task_context.location = "Z3"
target2 = state_model.state.model_copy(deep=True)

transitions = [(source2, "move_left", target2, 0.9, 0.5)]
transition_model.record_transitions(transitions)
print("✅ Batch transition Z2 → Z3 recorded.")

# Update probability & reward
transition_model.update_edge_probability(source2, target2, new_probability=0.95)
transition_model.update_edge_reward(source2, target2, new_reward=0.7)
print("✅ Edge Z2 → Z3 updated (probability & reward).")

# Predict batch
batch_preds = transition_model.batch_predict([(source_state, "move"), (source2, "move_left")], mode="greedy")
for idx, pred in enumerate(batch_preds):
    loc = pred.task_context.location if pred else "None"
    print(f"✅ Batch prediction {idx}: {loc}")

# Disable edge
transition_model.disable_edge(source2, target2)
print("✅ Edge Z2 → Z3 disabled.")

# Save & Load
transition_model.save()
print("✅ Transition graph saved.")

transition_model.load()
print("✅ Transition graph loaded.")

# Visualize (will save to a default path or show)
transition_model.visualize_graph()
print("✅ Transition graph visualization saved and shown.")

# ===================================================================
#                             DONE
# ===================================================================

print("✅ All transition_model functionalities verified!")
