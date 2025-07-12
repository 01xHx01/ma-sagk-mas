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
import asyncio

# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph, END
from langchain_community.llms import FakeListLLM

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle
)
from src.agents_modules.memory.memory_item import MemoryItem
from src.agents_modules.world_model.world_model_base import WorldModelBase
from config import ENVIRONMENT_LAYOUT

# ===================================================================
#                           AGENT PROFILE CONFIG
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

# ===================================================================
#                          MOCK LLM SETUP
# ===================================================================
mock_llm = FakeListLLM(responses=[
    '{"meta":{"agent_name":"DemoAgent"},"agent_profile":{"name":"DemoAgent","capabilities":["detect","sort","feed bottles"],"role":"industrial_operator"},"task_context":{"role":"industrial_operator","task_id":"demo_task_001","task_status":"running","current_action":"feeding bottles"},"environment_layout":{}}'
])

# ===================================================================
#                    INIT WORLD MODEL BASE
# ===================================================================
wm = WorldModelBase(profile, mock_llm, ENVIRONMENT_LAYOUT)

# ===================================================================
#                   EVENT BUS CALLBACK SETUP
# ===================================================================
def memory_item_printer(item):
    print("🔥 [EventBus Callback] MemoryItem Fired:")
    if hasattr(item, "to_json"):
        print(item.to_json())
    else:
        print(item)

events_to_subscribe = [
    "self_state", "env_change", "user_input", "feedback",
    "state_update", "transition_record", "feedback_correction",
    "export_current_state", "transition_probability_updated",
    "transition_reward_updated", "transition_disabled",
    "world_state_saved", "high_value_transition_saved",
    "agent_profile_saved"
]

for evt in events_to_subscribe:
    wm.subscribe_event(evt, memory_item_printer)

# ===================================================================
#                       DEFINE LANGGRAPH NODES
# ===================================================================
graph = StateGraph(dict)

def input_node(state):
    print("🚩 Received MemoryItem input:", state["memory_item"].content)
    return state

async def update_state_node(state):
    # Update the agent's state based on perception
    new_state = await wm.update_state(state["memory_item"])
    state["current_state"] = new_state
    return state

async def predict_node(state):
    # Predict future state based on planned action
    if "planned_action" in state:
        predicted = await wm.predict_future(state["current_state"], state["planned_action"])
        print("🔮 Predicted future state:", predicted)
        state["predicted_state"] = predicted
    return state

async def correction_node(state):
    # Apply correction feedback if available
    if "feedback" in state:
        await wm.correct_model(state["feedback"])
    return state

def final_node(state):
    # Final output of the current state
    print("✅ Exported final state:")
    print(state["current_state"])
    return state

# ===================================================================
#                           GRAPH CONFIGURATION
# ===================================================================
graph.add_node("input", input_node)
graph.add_node("update_state", update_state_node)
graph.add_node("predict", predict_node)
graph.add_node("correct", correction_node)
graph.add_node("final", final_node)

graph.set_entry_point("input")
graph.add_edge("input", "update_state")
graph.add_edge("update_state", "predict")
graph.add_edge("predict", "correct")
graph.add_edge("correct", "final")
graph.add_edge("final", END)

# Compile LangGraph
demo_graph = graph.compile()

# ===================================================================
#                           DEMO DATA
# ===================================================================
memory_item = MemoryItem(
    task_id="demo_task_001",
    episodic_id="demo_ep_001",
    agent_id="DemoAgent",
    type="self_state",
    content="Initialization: Starting bottle conveyor line and preparing for detection.",
    context="startup_phase",
    status="active",
    entity="bottle_line_01",
    source="controller_main",
    confidence=0.99,
    feedback_type="positive",
    layer="STM",
    meta={"importance": 0.9}
)
memory_item.update_item_scores()

feedback_data = {
    "failed_action": "feed_bottle",
    "memory_item": memory_item,
    "cognition_reflection": {
        "adjust_transition": {"adjust_type": "probability", "value": 0.5},
        "meta": {
            "source_state": {},  # You can provide a specific source state if needed
            "target_state": {}
        }
    }
}

state_input = {
    "memory_item": memory_item,
    "planned_action": "feed_bottle",
    "feedback": feedback_data
}

# ===================================================================
#                             MAIN
# ===================================================================
async def main():
    await demo_graph.ainvoke(state_input)

if __name__ == "__main__":
    asyncio.run(main())
