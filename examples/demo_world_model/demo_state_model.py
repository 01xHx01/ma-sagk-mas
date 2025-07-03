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

# ========== Third-Party Packages ==========
from langchain_community.llms import FakeListLLM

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
    StateModel,
)
from agents_modules.memory.memory_item import MemoryItem
from config import ENVIRONMENT_LAYOUT

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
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
    '{"meta":{"agent_name":"DemoAgent"},"agent_profile":{"name":"DemoAgent","capabilities":["detect","sort","feed bottles"],"role":"industrial_operator"},"task_context":{"role":"industrial_operator","task_id":"task_demo_001","task_status":"running","current_action":"feeding bottles"},"environment_layout":{}}',
    '{"meta":{"agent_name":"DemoAgent"},"agent_profile":{"name":"DemoAgent","capabilities":["detect","sort","feed bottles"],"role":"industrial_operator"},"task_context":{"role":"industrial_operator","task_id":"task_demo_001","task_status":"running","current_action":"feeding bottles","event":"bottle_detected","location":"zone_1","entities":["bottle_001"]},"environment_layout":{}}',
    '{"meta":{"agent_name":"DemoAgent"},"agent_profile":{"name":"DemoAgent","capabilities":["detect","sort","feed bottles"],"role":"industrial_operator"},"task_context":{"role":"industrial_operator","task_id":"task_demo_001","task_status":"paused","current_action":"feeding bottles","event":"bottle_detected","location":"zone_1","entities":["bottle_001"],"pause_reason":"user_requested"},"environment_layout":{}}',
    '{"meta":{"agent_name":"DemoAgent"},"agent_profile":{"name":"DemoAgent","capabilities":["detect","sort","feed bottles"],"role":"industrial_operator"},"task_context":{"role":"industrial_operator","task_id":"task_demo_001","task_status":"paused","current_action":"feeding bottles","event":"bottle_detected","location":"zone_1","entities":["bottle_001"],"pause_reason":"user_requested"},"environment_layout":{}}'
])

state_model = StateModel(profile=profile, llm=mock_llm)
state_model.state.environment_layout = ENVIRONMENT_LAYOUT

memory_self_state = MemoryItem(
    task_id="task_demo_001",
    episodic_id="task_demo_001_episodic_1",
    agent_id="DemoAgent",
    type="self_state",
    content="Operator feeding bottles, system running smoothly.",
    context="startup_phase",
    status="active",
    entity="bottle_line_01",
    source="controller_main",
    confidence=0.99,
    feedback_type="positive",
    tool=None,
    args={},
    result=None,
    layer="STM",
    access=0,
    quality_score=1.0,
    privacy_score=1.0,
    value_score=1.0,
    relevance_score=1.0,
    forget_score=0.0,
    retain_score=0.0,
    meta={"importance": 0.9, "intent": "init_feed", "entities": ["bottle_line_01"]}
)
memory_self_state.update_item_scores()

memory_env_change = MemoryItem(
    task_id="task_demo_001",
    episodic_id="task_demo_001_episodic_2",
    agent_id="DemoAgent",
    type="env_change",
    content="Bottle detected in zone_1, ready for barcode scanning.",
    context="detection_phase",
    status="success",
    entity="bottle_001",
    source="sensor_S1",
    confidence=0.95,
    feedback_type="positive",
    tool=None,
    args={},
    result=None,
    layer="STM",
    access=0,
    quality_score=1.0,
    privacy_score=1.0,
    value_score=1.0,
    relevance_score=1.0,
    forget_score=0.0,
    retain_score=0.0,
    meta={"importance": 0.8, "entities": ["bottle_001"], "relevance": 0.9}
)
memory_env_change.update_item_scores()

memory_user_input = MemoryItem(
    task_id="task_demo_001",
    episodic_id="task_demo_001_episodic_3",
    agent_id="DemoAgent",
    type="user_input",
    content="Pause requested for inspection.",
    context="manual_override",
    status="pending",
    entity=None,
    source="HMI_panel",
    confidence=0.9,
    feedback_type="neutral",
    tool=None,
    args={},
    result=None,
    layer="STM",
    access=0,
    quality_score=1.0,
    privacy_score=1.0,
    value_score=1.0,
    relevance_score=1.0,
    forget_score=0.0,
    retain_score=0.0,
    meta={"importance": 0.7, "intent": "pause_request"}
)
memory_user_input.update_item_scores()

memory_feedback = MemoryItem(
    task_id="task_demo_001",
    episodic_id="task_demo_001_episodic_4",
    agent_id="DemoAgent",
    type="feedback",
    content="Light barrier misalignment in zone_3, requires adjustment.",
    context="quality_check",
    status="warning",
    entity="light_barrier_zone_3",
    source="sensor_S3",
    confidence=0.88,
    feedback_type="negative",
    tool=None,
    args={},
    result=None,
    layer="STM",
    access=0,
    quality_score=1.0,
    privacy_score=1.0,
    value_score=1.0,
    relevance_score=1.0,
    forget_score=0.0,
    retain_score=0.0,
    meta={"importance": 0.85, "intent": "fix_alignment"}
)
memory_feedback.update_item_scores()

# ===================================================================
#                             MAIN
# ===================================================================
state_model.extract_state_features(memory_self_state)
print("==== After self_state ====")
print(state_model.to_json())

state_model.extract_state_features(memory_env_change)
print("==== After env_change ====")
print(state_model.to_json())

state_model.extract_state_features(memory_user_input)
print("==== After user_input ====")
print(state_model.to_json())

state_model.extract_state_features(memory_feedback)
print("==== After feedback ====")
print(state_model.to_json())

state_model.save()
print("✅ State saved to file.")