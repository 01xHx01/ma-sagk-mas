"""
@File: demo_graph_state_model$.py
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
from langgraph.graph import StateGraph
from langchain_core.runnables import RunnableLambda

# ========== Internal Application Modules ==========
from agents_modules.profiling import Profile, BasicInfo, PsychTraits, CooperationStyle, RiskTolerance, CommunicationStyle
from agents_modules.world_model.state_model import StateModelV2, StateModelRunnable
from agents_modules.world_model.constants import MAX_HISTORY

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

task_id = "mission_alpha"
state_model = StateModelV2(profile, max_history=5)
state_model_runnable = StateModelRunnable(state_model)

def mock_perception_node(state: dict) -> dict:
    print("[Perception Node] input:", state)
    perception_output = {
        "category": "user_input",
        "processed": {
            "intent": "clarify_request",
            "target": "robot_arm_1",
            "constraints": ["priority high", "time < 5s"]
        }
    }
    return perception_output

def mock_planner_node(state: dict) -> dict:
    print("[Planner Node] input:", state)
    planner_obs = {
        "task_context": {
            "task_status": "completed",
            "completion_note": "monitoring done"
        },
        "agent_profile": {
            "custom_notes": "ready for next mission"
        }
    }
    state_model.update_state(planner_obs)
    print("[Planner Node] updated state:")
    print(state_model.to_json())
    return state_model.get_state()

# ===================================================================
#                             MAIN
# ===================================================================
graph = StateGraph(dict)
graph.add_node("perception", RunnableLambda(mock_perception_node))
graph.add_node("state_updater", state_model_runnable)
graph.add_node("planner", RunnableLambda(mock_planner_node))
graph.set_entry_point("perception")
graph.add_edge("perception", "state_updater")
graph.add_edge("state_updater", "planner")
graph.set_finish_point("planner")
graph_runner = graph.compile()
print("\n=== Running LangGraph Demo ===")
final_state = graph_runner.invoke({"input": "start mission"})
print("\n=== Final State ===")
print(final_state)